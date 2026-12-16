"""Derives native/src/asset/legacy_texture_names.inl: the names older
Minecraft versions gave each texture that 26.x still has.

A rename is proven by bytes: a texture that disappears from one release and
appears, byte for byte, under a new name in the next is the same image moved.
Releases are compared in order, from 1.6.4 (the first resource packs) to the
target version, and renames are chained to the target's names. Where several
identical images change names together (1.12's leaves were one grey image),
each old name is paired with the new name it shares most words with. Renames
whose image also changed come from the changelogs (MANUAL); an image whose
meaning changed (1.13's water became greyscale for biome tint) is never
aliased, since an old pack's texture would then be tinted twice.

Client jars come from the Fabric Loom cache when present, otherwise from
Mojang's version manifest into .tmp/legacy-texture-names/.

    python tools/legacy-texture-names.py [target-version]
"""

import collections
import hashlib
import itertools
import json
import os
import re
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOM = os.path.join(os.path.expanduser("~"), ".gradle", "caches", "fabric-loom")
CACHE = os.path.join(ROOT, ".tmp", "legacy-texture-names")
OUT = os.path.join(ROOT, "native", "src", "asset", "legacy_texture_names.inl")
MANIFEST = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"
TEXTURES = "assets/minecraft/textures/"

# The last release of each pack format era, and every release that renamed.
RELEASES = [
    "1.6.4", "1.7.10", "1.8.9", "1.9.4", "1.10.2", "1.11.2", "1.12.2", "1.13", "1.13.2", "1.14",
    "1.14.4", "1.15.2", "1.16", "1.16.5", "1.17", "1.17.1", "1.18.2", "1.19", "1.19.2", "1.19.3",
    "1.19.4", "1.20", "1.20.1", "1.20.2", "1.20.4", "1.20.6", "1.21", "1.21.1", "1.21.3", "1.21.4",
    "1.21.5", "1.21.8", "1.21.10", "1.21.11", "26.1", "26.1.2", "26.2", "26.3",
]

# Renames whose image changed in the same release (Minecraft Wiki, Java
# Edition 18w43a: the 1.14 dye and sign renames, and smooth stone).
MANUAL = {
    ("1.13.2", "1.14"): {
        "item/rose_red": ["item/red_dye"],
        "item/dandelion_yellow": ["item/yellow_dye"],
        "item/cactus_green": ["item/green_dye"],
        "item/sign": ["item/oak_sign"],
        "block/stone_slab_side": ["block/smooth_stone_slab_side"],
        "block/stone_slab_top": ["block/smooth_stone"],
    },
}

# Identical images whose word overlap ties (Minecraft Wiki, Java Edition
# 1.13/Resource pack changes).
TIES = {
    "items/potion_bottle_drinkable": ["item/potion"],
    "items/potion_bottle_empty": ["item/glass_bottle"],
}


def client_jar(version):
    loom = os.path.join(LOOM, version, "minecraft-client.jar")
    if os.path.exists(loom):
        return loom
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, version + ".jar")
    if not os.path.exists(path):
        versions = {v["id"]: v for v in json.load(urllib.request.urlopen(MANIFEST))["versions"]}
        client = json.load(urllib.request.urlopen(versions[version]["url"]))["downloads"]["client"]
        data = urllib.request.urlopen(client["url"]).read()
        if hashlib.sha1(data).hexdigest() != client["sha1"]:
            raise SystemExit(version + ": client jar sha1 mismatch")
        with open(path, "wb") as out:
            out.write(data)
    return path


def textures(version):
    with zipfile.ZipFile(client_jar(version)) as jar:
        return {
            name[len(TEXTURES):-4]: hashlib.sha1(jar.read(name)).hexdigest()
            for name in jar.namelist()
            if name.startswith(TEXTURES) and name.endswith(".png")
        }


def words(name):
    base = name.split("/")[-1]
    return {w for w in re.split(r"_|(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])", base) if w}


def similarity(a, b):
    wa, wb = words(a), words(b)
    return len(wa & wb) / max(1, len(wa | wb))


def renames(before, after, manual):
    """Old name -> its names in `after`, for each name `after` dropped."""
    removed = set(before) - set(after)
    added = set(after) - set(before)
    old_by_hash = collections.defaultdict(list)
    new_by_hash = collections.defaultdict(list)
    for name in removed:
        old_by_hash[before[name]].append(name)
    for name in added:
        new_by_hash[after[name]].append(name)
    successors = {name: [] for name in removed}
    for image, olds in old_by_hash.items():
        news = sorted(new_by_hash.get(image, []))
        olds = sorted(olds)
        if not news:
            continue
        few, many, flipped = (olds, news, False) if len(olds) <= len(news) else (news, olds, True)
        best = max(itertools.permutations(many, len(few)),
                   key=lambda perm: sum(similarity(x, y) for x, y in zip(few, perm)))
        pairs = [(y, x) if flipped else (x, y) for x, y in zip(few, best)]
        for old, new in pairs:
            successors[old].append(new)
        paired_old = {old for old, _ in pairs}
        paired_new = {new for _, new in pairs}
        for new in news:
            if new not in paired_new:
                successors[max(olds, key=lambda old: similarity(old, new))].append(new)
        for old in olds:
            if old not in paired_old:
                successors[old].append(max(news, key=lambda new: similarity(old, new)))
    successors.update(manual)
    for old, news in TIES.items():
        if old in successors:
            successors[old] = news
    return successors


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "26.4-snapshot-2"
    versions = RELEASES + [target]
    images = [textures(v) for v in versions]
    steps = [renames(images[i], images[i + 1], MANUAL.get((versions[i], versions[i + 1]), {}))
             for i in range(len(versions) - 1)]
    current = set(images[-1])
    memo = {}

    def descendants(i, name):
        key = (i, name)
        if key not in memo:
            if i == len(versions) - 1:
                memo[key] = {name} if name in current else set()
            elif name in steps[i]:
                memo[key] = set().union(*[descendants(i + 1, n) for n in steps[i][name]]) if steps[i][name] else set()
            else:
                memo[key] = descendants(i + 1, name)
        return memo[key]

    newest = collections.defaultdict(dict)
    for i in range(len(versions) - 1):
        for name in images[i]:
            if name in current:
                continue
            for now in descendants(i, name):
                newest[now][name] = max(newest[now].get(name, -1), i)

    rows = []
    for now in sorted(newest):
        for old, _ in sorted(newest[now].items(), key=lambda item: (-item[1], item[0])):
            rows.append((now, old))
    with open(OUT, "w", encoding="utf-8", newline="\n") as out:
        out.write("// Generated by tools/legacy-texture-names.py for " + target + "; do not edit.\n")
        out.write("// {name in " + target + ", an older name of the same image}, sorted by the first,\n")
        out.write("// then newest older name first. Paths are under assets/minecraft/textures/.\n")
        for now, old in rows:
            out.write('{"' + now + '", "' + old + '"},\n')
    print(len(newest), "textures,", len(rows), "older names ->", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
