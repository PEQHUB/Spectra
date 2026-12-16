#include "black_body_emitters.h"

#include <algorithm>
#include <cmath>

#include "cie_colour.h"

namespace renderer::material {
namespace {

struct IncandescentBlock {
    std::string_view block;
    std::int32_t group = 0;
};

// Flames. Their soot is too thin to glow as a grey body: it gives off less
// red than a black body, so a flame's light has the colour of a black body
// hotter than its soot, and a flame takes the colour temperature its light
// was measured at. A paraffin candle's flame, seen through tracing paper,
// averages 1819 K at CIE 1931 (0.55, 0.41) (Jou et al. 2020, "Unveiling the
// mythical candles", Building and Environment 169:106565). No measured colour
// temperature of a wood or pitch flame was found; those sooty diffusion
// flames take the candle's.
constexpr double kFlame = 1819.0;
// Embers glow nearly as a grey body (emissivity times ash transmittance 0.73
// across the visible) at their surface temperature: maple embers measured
// 750 to 1070 C by colour pyrometry, 930 C on average (Kim and Sunderland
// 2019, "Fire ember pyrometry using a color camera", Fire Safety Journal
// 106:88-93).
constexpr double kEmbers = 1203.15;
// The hearth of a bloomery smelting iron passed 1200 C, its thermocouple's
// limit, early in the smelt and stayed there (Marks et al. 2020, "Smelting
// conditions and smelting products", EXARC Journal 2020/2).
constexpr double kSmeltingHearth = 1473.15;
// Molten basalt: Kilauea's lava erupts at about 1170 C (USGS, "How hot is a
// Hawaiian volcano?").
constexpr double kMoltenBasalt = 1443.15;
// The incandescent cracks between the crust plates of a lava lake, 700 to
// 1070 C as a thermal camera saw them (Spampinato et al. 2008, "Lava lake
// surface characterization by thermal imaging: Erta 'Ale volcano
// (Ethiopia)", Geochemistry, Geophysics, Geosystems 9:Q12008), the 300 to
// 500 C crust blurring all but the hottest into lower readings.
constexpr double kLavaCracks = 1343.15;

// GOAL.md G3 (owner, 2026-10-03): incandescent emitters radiate Planck
// spectra at their measured temperatures, and emitters with no physical
// counterpart (soul fire, copper and redstone light, glowstone and the like)
// keep their texture's colour. Blocks by resource id (G2: an explicit table,
// no guesses from names). A torch, a lantern and a jack o'lantern burn a
// torch's flame; a furnace and a smoker show their fire's embers.
constexpr IncandescentBlock kIncandescentBlocks[] = {
    {"minecraft:torch", kEmitterGroupFlame},
    {"minecraft:wall_torch", kEmitterGroupFlame},
    {"minecraft:lantern", kEmitterGroupFlame},
    {"minecraft:jack_o_lantern", kEmitterGroupFlame},
    {"minecraft:fire", kEmitterGroupFlame},
    {"minecraft:campfire", kEmitterGroupFlame},
    {"minecraft:candle", kEmitterGroupFlame},
    {"minecraft:white_candle", kEmitterGroupFlame},
    {"minecraft:orange_candle", kEmitterGroupFlame},
    {"minecraft:magenta_candle", kEmitterGroupFlame},
    {"minecraft:light_blue_candle", kEmitterGroupFlame},
    {"minecraft:yellow_candle", kEmitterGroupFlame},
    {"minecraft:lime_candle", kEmitterGroupFlame},
    {"minecraft:pink_candle", kEmitterGroupFlame},
    {"minecraft:gray_candle", kEmitterGroupFlame},
    {"minecraft:light_gray_candle", kEmitterGroupFlame},
    {"minecraft:cyan_candle", kEmitterGroupFlame},
    {"minecraft:purple_candle", kEmitterGroupFlame},
    {"minecraft:blue_candle", kEmitterGroupFlame},
    {"minecraft:brown_candle", kEmitterGroupFlame},
    {"minecraft:green_candle", kEmitterGroupFlame},
    {"minecraft:red_candle", kEmitterGroupFlame},
    {"minecraft:black_candle", kEmitterGroupFlame},
    {"minecraft:candle_cake", kEmitterGroupFlame},
    {"minecraft:white_candle_cake", kEmitterGroupFlame},
    {"minecraft:orange_candle_cake", kEmitterGroupFlame},
    {"minecraft:magenta_candle_cake", kEmitterGroupFlame},
    {"minecraft:light_blue_candle_cake", kEmitterGroupFlame},
    {"minecraft:yellow_candle_cake", kEmitterGroupFlame},
    {"minecraft:lime_candle_cake", kEmitterGroupFlame},
    {"minecraft:pink_candle_cake", kEmitterGroupFlame},
    {"minecraft:gray_candle_cake", kEmitterGroupFlame},
    {"minecraft:light_gray_candle_cake", kEmitterGroupFlame},
    {"minecraft:cyan_candle_cake", kEmitterGroupFlame},
    {"minecraft:purple_candle_cake", kEmitterGroupFlame},
    {"minecraft:blue_candle_cake", kEmitterGroupFlame},
    {"minecraft:brown_candle_cake", kEmitterGroupFlame},
    {"minecraft:green_candle_cake", kEmitterGroupFlame},
    {"minecraft:red_candle_cake", kEmitterGroupFlame},
    {"minecraft:black_candle_cake", kEmitterGroupFlame},
    {"minecraft:furnace", kEmitterGroupEmbers},
    {"minecraft:smoker", kEmitterGroupEmbers},
    {"minecraft:blast_furnace", kEmitterGroupSmeltingHearth},
    {"minecraft:lava", kEmitterGroupMoltenBasalt},
    {"minecraft:lava_cauldron", kEmitterGroupMoltenBasalt},
    {"minecraft:magma_block", kEmitterGroupLavaCracks},
};

}  // namespace

std::array<double, 3> black_body_rec709(const double kelvin, const double purity_nm, const double purity) {
    const std::array<double, 3> body = planckian_xyz(kelvin);
    const std::array<double, 3> line = cie_1931_xyz(purity_nm);
    const double body_sum = body[0] + body[1] + body[2];
    const double line_sum = line[0] + line[1] + line[2];
    // Excitation purity measured from the black body: its xy moved the
    // fraction `purity` of the way to the spectral locus.
    const double x = body[0] / body_sum + purity * (line[0] / line_sum - body[0] / body_sum);
    const double y = body[1] / body_sum + purity * (line[1] / line_sum - body[1] / body_sum);
    std::array<double, 3> rgb = rec709_from_xyz(x / y, 1.0, (1.0 - x - y) / y);
    // White, rgb (1, 1, 1), has the same unit luminance, and a mixture of
    // two lights lies on the line between their chromaticities (Grassmann's
    // laws): 1 + k (rgb - 1) keeps the luminance and the dominant wavelength,
    // and k = 1 / (1 - lowest) brings the lowest channel to 0.
    const double lowest = std::min({rgb[0], rgb[1], rgb[2]});
    if (lowest < 0.0) {
        const double k = 1.0 / (1.0 - lowest);
        for (double& channel : rgb) {
            channel = 1.0 + k * (channel - 1.0);
        }
    }
    return rgb;
}

std::array<double, kEmitterGroupCount> emitter_group_kelvins() {
    return {kFlame, kEmbers, kSmeltingHearth, kMoltenBasalt, kLavaCracks};
}

std::int32_t block_emitter_group(const std::string_view block_name) {
    for (const IncandescentBlock& entry : kIncandescentBlocks) {
        if (entry.block == block_name) {
            return entry.group;
        }
    }
    return 0;
}

}  // namespace renderer::material
