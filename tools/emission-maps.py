"""RADSER2's emission maps for vanilla's emitting textures (GOAL.md G2).

Usage: python tools/emission-maps.py <minecraft-client.jar> [<sheet.png>]

The jar is the client of the version the mod targets; Fabric Loom keeps it as
~/.gradle/caches/fabric-loom/<version>/minecraft-client.jar. For each texture
below the tool writes a LabPBR specular map, <texture>_s.png, into
mod/src/main/resources/pbr: RADSER2's own pack, which only the native renderer
reads (ResourceSourceManifestCapture), below every selected resource pack.

A map leaves the material as the renderer takes it without one (smoothness 0,
F0 code 10 = 0.039, no porosity) and marks in alpha the texels that give off
the block's light: 254 where the texel glows in any animation frame, else 0,
in one frame for the whole animation. The texel's own colour sets how bright
it glows and the block's light level how strongly
(native/shaders/world_rt.rchit). A map marks only: a block that gives off no
light stays dark, so lit and unlit blocks may share a texture.

The sheet, if asked for, shows each texture beside its glowing texels.
"""
import io
import pathlib
import sys
import zipfile

import numpy as np
from PIL import Image

TEXTURES = "assets/minecraft/textures/block/"
OUT = pathlib.Path(__file__).resolve().parent.parent / "mod/src/main/resources/pbr" / TEXTURES

# Which texels glow, physical intent first. A texel glows when it is visible
# (alpha above 0) and passes every test of its texture's rule:
#   all              every visible texel: flames, lava, portals, froglights.
#   none             no texel: a block whose glow lies on its other textures.
#   rect x0 y0 x1 y1 texels in [x0, x1) x [y0, y1): a torch's flame and hot
#                    coal, the 2x2 head atop its stick.
#   otsu             the brighter of the texture's two luminance populations
#                    (Otsu 1979): a glow inside a housing or matrix.
#   bright t         a linear luminance of t or more.
#   lit <texture>    what lights up: texels the texture shows brighter than
#                    vanilla's unlit counterpart.
#   changed <texture>  texels the texture shows otherwise than its unlit
#                    counterpart.
#   red t            saturated red with a linear red of t or more: redstone.
#   warm             flame colours: yellow to orange from a luminance of 0.15,
#                    or near white from 0.8. Fire seen through an opening,
#                    not what it lights inside; a blaze rod.
#   cyan             saturated cyan, luminance 0.1 or more: sculk's glow.
#   purple           saturated purple: a dragon egg's specks.
RULES = {}


def rule(names, *tests):
    for name in names:
        RULES[name] = tests


rule(["torch", "soul_torch", "copper_torch", "redstone_torch"], ("rect", 7, 6, 9, 8))
rule(["lantern", "soul_lantern", "copper_lantern", "exposed_copper_lantern",
      "weathered_copper_lantern", "oxidized_copper_lantern", "glowstone", "magma",
      "sea_lantern", "shroomlight", "end_rod", "crying_obsidian"], ("otsu",))
rule(["dragon_egg"], ("purple",))
rule(["fire_0", "fire_1", "soul_fire_0", "soul_fire_1", "campfire_fire", "soul_campfire_fire",
      "lava_still", "lava_flow", "nether_portal", "glow_lichen", "beacon", "brown_mushroom",
      "ochre_froglight_side", "ochre_froglight_top", "verdant_froglight_side",
      "verdant_froglight_top", "pearlescent_froglight_side", "pearlescent_froglight_top",
      "amethyst_cluster", "large_amethyst_bud", "medium_amethyst_bud", "small_amethyst_bud",
      "calibrated_sculk_sensor_amethyst", "firefly_bush_emissive"], ("all",))
rule(["end_portal_frame_top"], ("none",))
rule(["end_portal_frame_eye"], ("bright", 0.15))
rule(["enchanting_table_top", "enchanting_table_side"], ("bright", 0.25))
rule(["sea_pickle"], ("bright", 0.4))
rule(["redstone_ore", "deepslate_redstone_ore"], ("red", 0.15))
rule(["vault_front_off", "vault_front_off_ominous"], ("red", 0.05))
rule(["brewing_stand"], ("rect", 7, 0, 9, 16), ("warm",))
rule(["sculk_catalyst_top", "sculk_catalyst_side", "sculk_catalyst_top_bloom",
      "sculk_catalyst_side_bloom", "sculk_sensor_top", "sculk_sensor_side",
      "sculk_sensor_tendril_active", "calibrated_sculk_sensor_top",
      "calibrated_sculk_sensor_input_side"], ("cyan",))
for colour in ("", "white_", "orange_", "magenta_", "light_blue_", "yellow_", "lime_", "pink_",
               "gray_", "light_gray_", "cyan_", "purple_", "blue_", "brown_", "green_", "red_",
               "black_"):
    rule([f"{colour}candle_lit"], ("lit", f"{colour}candle"))
for oxidation in ("", "exposed_", "weathered_", "oxidized_"):
    rule([f"{oxidation}copper_bulb_lit"], ("lit", f"{oxidation}copper_bulb"))
    rule([f"{oxidation}copper_bulb_lit_powered"], ("lit", f"{oxidation}copper_bulb_powered"))
for lit, unlit in {
        "furnace_front_on": "furnace_front", "blast_furnace_front_on": "blast_furnace_front",
        "smoker_front_on": "smoker_front", "campfire_log_lit": "campfire_log",
        "jack_o_lantern": "carved_pumpkin"}.items():
    rule([lit], ("changed", unlit), ("warm",))
rule(["soul_campfire_log_lit"], ("changed", "campfire_log"), ("cyan",))
for lit, unlit in {
        "redstone_lamp_on": "redstone_lamp", "cave_vines_lit": "cave_vines",
        "cave_vines_plant_lit": "cave_vines_plant", "respawn_anchor_top": "respawn_anchor_top_off",
        "respawn_anchor_side1": "respawn_anchor_side0", "respawn_anchor_side2": "respawn_anchor_side0",
        "respawn_anchor_side3": "respawn_anchor_side0", "respawn_anchor_side4": "respawn_anchor_side0",
        "vault_front_on": "vault_front_off", "vault_front_on_ominous": "vault_front_off_ominous",
        "vault_front_ejecting": "vault_front_off",
        "vault_front_ejecting_ominous": "vault_front_off_ominous",
        "vault_side_on": "vault_side_off", "vault_side_on_ominous": "vault_side_off_ominous",
        "trial_spawner_side_active": "trial_spawner_side_inactive",
        "trial_spawner_side_active_ominous": "trial_spawner_side_inactive_ominous",
        "trial_spawner_top_active": "trial_spawner_top_inactive",
        "trial_spawner_top_active_ominous": "trial_spawner_top_inactive_ominous",
        "trial_spawner_top_ejecting_reward": "trial_spawner_top_inactive",
        "trial_spawner_top_ejecting_reward_ominous": "trial_spawner_top_inactive_ominous",
}.items():
    rule([lit], ("lit", unlit))

REC709 = np.array([0.2126, 0.7152, 0.0722])


def linear(srgb):
    c = srgb / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def otsu_threshold(values):
    values = np.sort(values)
    best, threshold = -1.0, values[-1]
    for i in range(1, len(values)):
        if values[i] == values[i - 1]:
            continue
        low, high = values[:i], values[i:]
        between = len(low) * len(high) * (low.mean() - high.mean()) ** 2
        if between > best:
            best, threshold = between, (values[i - 1] + values[i]) / 2
    return threshold


def frames(rgba):
    """The texture's animation frames, square strips stacked downwards."""
    size = rgba.shape[1]
    return [rgba[top:top + size] for top in range(0, rgba.shape[0] - size + 1, size)]


def glowing(tests, frame, load):
    lin = linear(frame[..., :3])
    lum = lin @ REC709
    mask = frame[..., 3] > 0
    for test in tests:
        kind = test[0]
        if kind == "none":
            mask = np.zeros_like(mask)
        elif kind == "rect":
            x0, y0, x1, y1 = test[1:]
            inside = np.zeros_like(mask)
            inside[y0:y1, x0:x1] = True
            mask &= inside
        elif kind == "otsu":
            mask &= lum >= otsu_threshold(lum[frame[..., 3] > 0])
        elif kind == "bright":
            mask &= lum >= test[1]
        elif kind in ("lit", "changed"):
            unlit = linear(frames(load(test[1]))[0][..., :3])
            mask &= np.abs(lin - unlit).sum(axis=-1) > 0.05
            if kind == "lit":
                mask &= lum > unlit @ REC709
        elif kind == "red":
            mask &= (lin[..., 0] > 3 * lin[..., 1]) & (lin[..., 0] > 3 * lin[..., 2]) & (lin[..., 0] >= test[1])
        elif kind == "warm":
            mask &= ((lin[..., 0] >= lin[..., 1]) & (lin[..., 2] < lin[..., 0] / 4) & (lum >= 0.15)) | (lum >= 0.8)
        elif kind == "cyan":
            mask &= (lin[..., 1] > 2 * lin[..., 0]) & (lin[..., 2] > 2 * lin[..., 0]) & (lum >= 0.1)
        elif kind == "purple":
            mask &= (lin[..., 0] > 3 * lin[..., 1]) & (lin[..., 2] > 3 * lin[..., 1])
        elif kind != "all":
            raise ValueError(test)
    return mask


def main():
    jar = zipfile.ZipFile(sys.argv[1])
    sheet_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None

    def load(name):
        with jar.open(f"{TEXTURES}{name}.png") as file:
            return np.asarray(Image.open(io.BytesIO(file.read())).convert("RGBA"), dtype=np.float64)

    OUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    for name, tests in sorted(RULES.items()):
        rgba = load(name)
        mask = np.logical_or.reduce([glowing(tests, frame, load) for frame in frames(rgba)])
        specular = np.zeros(mask.shape + (4,), np.uint8)
        specular[..., 1] = 10
        specular[..., 3] = np.where(mask, 254, 0)
        Image.fromarray(specular, "RGBA").save(OUT / f"{name}_s.png", optimize=True)
        described = " & ".join(" ".join(map(str, test)) for test in tests)
        print(f"{name:42s} {described:40s} {int(mask.sum()):4d} glowing texels")
        if sheet_path is not None:
            frame = frames(rgba)[0]
            alpha = frame[..., 3:] / 255.0
            texture = frame[..., :3] * alpha + 40.0 * (1.0 - alpha)
            marked = np.where(mask[..., None], texture * 0.4 + np.array([255.0, 0.0, 255.0]) * 0.6, texture)
            tiles.append(np.kron(np.concatenate([texture, np.full((mask.shape[0], 1, 3), 255.0), marked], 1),
                                 np.ones((8, 8, 1))))
    if sheet_path is not None:
        columns = 6
        height = max(tile.shape[0] for tile in tiles) + 6
        width = max(tile.shape[1] for tile in tiles) + 6
        rows = (len(tiles) + columns - 1) // columns
        sheet = np.full((rows * height, columns * width, 3), 20.0)
        for i, tile in enumerate(tiles):
            row, column = divmod(i, columns)
            sheet[row * height:row * height + tile.shape[0], column * width:column * width + tile.shape[1]] = tile
        Image.fromarray(np.clip(sheet, 0, 255).astype(np.uint8)).save(sheet_path)
        print("sheet", sheet_path, "in the order above")


main()
