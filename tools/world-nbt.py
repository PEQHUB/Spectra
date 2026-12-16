"""Inspect or edit a Minecraft world's level.dat for dev worlds.

Usage:
  python tools/world-nbt.py dump <world-dir> [path ...]
  python tools/world-nbt.py creative <world-dir>

`creative` sets the world default and every saved player to creative with
commands enabled and the player alive. Each edited file gets a one-time
<name>.radser2-backup copy before the first edit.
Only run it while the world is not open in a running client.
"""
import gzip
import io
import shutil
import struct
import sys
from pathlib import Path

END, BYTE, SHORT, INT, LONG, FLOAT, DOUBLE, BYTE_ARRAY, STRING, LIST, COMPOUND, INT_ARRAY, LONG_ARRAY = range(13)


class NbtList:
    __slots__ = ("list_type", "items")

    def __init__(self, list_type, items):
        self.list_type = list_type
        self.items = items


class Tag:
    __slots__ = ("type", "value")

    def __init__(self, type_, value):
        self.type = type_
        self.value = value


def read_payload(f, t):
    if t == BYTE:
        return struct.unpack(">b", f.read(1))[0]
    if t == SHORT:
        return struct.unpack(">h", f.read(2))[0]
    if t == INT:
        return struct.unpack(">i", f.read(4))[0]
    if t == LONG:
        return struct.unpack(">q", f.read(8))[0]
    if t == FLOAT:
        return struct.unpack(">f", f.read(4))[0]
    if t == DOUBLE:
        return struct.unpack(">d", f.read(8))[0]
    if t == BYTE_ARRAY:
        n = struct.unpack(">i", f.read(4))[0]
        return f.read(n)
    if t == STRING:
        n = struct.unpack(">H", f.read(2))[0]
        return f.read(n).decode("utf-8", "surrogateescape")
    if t == LIST:
        lt = f.read(1)[0]
        n = struct.unpack(">i", f.read(4))[0]
        return NbtList(lt, [Tag(lt, read_payload(f, lt)) for _ in range(n)])
    if t == COMPOUND:
        out = {}
        while True:
            ct = f.read(1)[0]
            if ct == END:
                return out
            name = read_payload(f, STRING)
            out[name] = Tag(ct, read_payload(f, ct))
    if t == INT_ARRAY:
        n = struct.unpack(">i", f.read(4))[0]
        return list(struct.unpack(f">{n}i", f.read(4 * n)))
    if t == LONG_ARRAY:
        n = struct.unpack(">i", f.read(4))[0]
        return list(struct.unpack(f">{n}q", f.read(8 * n)))
    raise ValueError(f"unknown NBT tag type {t}")


def write_payload(f, t, v):
    if t == BYTE:
        f.write(struct.pack(">b", v))
    elif t == SHORT:
        f.write(struct.pack(">h", v))
    elif t == INT:
        f.write(struct.pack(">i", v))
    elif t == LONG:
        f.write(struct.pack(">q", v))
    elif t == FLOAT:
        f.write(struct.pack(">f", v))
    elif t == DOUBLE:
        f.write(struct.pack(">d", v))
    elif t == BYTE_ARRAY:
        f.write(struct.pack(">i", len(v)))
        f.write(v)
    elif t == STRING:
        b = v.encode("utf-8", "surrogateescape")
        f.write(struct.pack(">H", len(b)))
        f.write(b)
    elif t == LIST:
        f.write(bytes([v.list_type]))
        f.write(struct.pack(">i", len(v.items)))
        for item in v.items:
            write_payload(f, v.list_type, item.value)
    elif t == COMPOUND:
        for name, tag in v.items():
            f.write(bytes([tag.type]))
            write_payload(f, STRING, name)
            write_payload(f, tag.type, tag.value)
        f.write(bytes([END]))
    elif t == INT_ARRAY:
        f.write(struct.pack(">i", len(v)))
        f.write(struct.pack(f">{len(v)}i", *v))
    elif t == LONG_ARRAY:
        f.write(struct.pack(">i", len(v)))
        f.write(struct.pack(f">{len(v)}q", *v))
    else:
        raise ValueError(f"unknown NBT tag type {t}")


def load(path):
    with gzip.open(path, "rb") as g:
        f = io.BytesIO(g.read())
    root_type = f.read(1)[0]
    root_name = read_payload(f, STRING)
    return root_name, Tag(root_type, read_payload(f, root_type))


def save(path, root_name, root):
    f = io.BytesIO()
    f.write(bytes([root.type]))
    write_payload(f, STRING, root_name)
    write_payload(f, root.type, root.value)
    with gzip.open(path, "wb") as g:
        g.write(f.getvalue())


def show(tag, indent=0, depth=2):
    pad = "  " * indent
    if tag.type == COMPOUND:
        for name, child in tag.value.items():
            if child.type in (COMPOUND, LIST) and depth > 0:
                print(f"{pad}{name}:")
                show(child, indent + 1, depth - 1)
            elif child.type in (COMPOUND, LIST):
                print(f"{pad}{name}: <{'compound' if child.type == COMPOUND else 'list'}>")
            else:
                value = child.value
                if isinstance(value, (bytes, list)) and len(value) > 8:
                    value = f"<{len(value)} items>"
                print(f"{pad}{name} = {value!r}")
    elif tag.type == LIST:
        print(f"{pad}<list of {len(tag.value.items)}>")


def child(tag, name):
    return tag.value.get(name) if tag.type == COMPOUND else None


def set_value(compound, name, type_, value):
    existing = compound.value.get(name)
    if existing is not None and existing.type != type_:
        raise ValueError(f"{name} has tag type {existing.type}, expected {type_}")
    compound.value[name] = Tag(type_, value)


def make_player_creative(player):
    set_value(player, "playerGameType", INT, 1)
    for name, type_, value in (("Health", FLOAT, 20.0), ("DeathTime", SHORT, 0),
                               ("HurtTime", SHORT, 0), ("Air", SHORT, 300)):
        if name in player.value:
            set_value(player, name, type_, value)
    abilities = child(player, "abilities")
    if abilities is not None:
        for name in ("mayfly", "instabuild", "invulnerable"):
            set_value(abilities, name, BYTE, 1)


def backup_once(path):
    backup = path.with_name(path.name + ".radser2-backup")
    if not backup.exists():
        shutil.copy2(path, backup)


def make_creative(world):
    world = Path(world)
    level = world / "level.dat"
    backup_once(level)
    root_name, root = load(level)
    data = child(root, "Data")
    if data is None:
        raise SystemExit("level.dat has no Data compound")
    # New players join in the world's default game type; commands allow
    # switching freely afterwards.
    set_value(data, "GameType", INT, 1)
    set_value(data, "allowCommands", BYTE, 1)
    legacy_player = child(data, "Player")
    if legacy_player is not None:
        make_player_creative(legacy_player)
    save(level, root_name, root)
    # 26.x keeps players in players/data/<uuid>.dat (older: playerdata/).
    players = sorted((world / "players" / "data").glob("*.dat")) + sorted((world / "playerdata").glob("*.dat"))
    for path in players:
        backup_once(path)
        name, player = load(path)
        make_player_creative(player)
        save(path, name, player)
    print(f"creative: {level}; existing players updated={len(players)}")


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    command, world = argv[1], argv[2]
    if command == "dump":
        _, root = load(Path(world) / "level.dat")
        node = child(root, "Data")
        for name in argv[3:]:
            node = child(node, name)
        show(node, depth=1)
    elif command == "creative":
        make_creative(world)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
