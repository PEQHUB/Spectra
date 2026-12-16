#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace renderer::material {

// A black body's colour at a temperature (K) in linear Rec.709, at unit
// luminance: its Planck spectrum summed against the CIE 1931 observer,
// moved by `purity` (0 to 1) of the way from its chromaticity towards the
// spectral colour at `purity_nm` in CIE 1931 xy. A colour outside Rec.709
// (a black body below about 1900 K has a negative blue) is mixed with white
// of the same luminance just enough to enter the gamut, which keeps its
// luminance and dominant wavelength.
std::array<double, 3> black_body_rec709(double kelvin, double purity_nm = 589.0, double purity = 0.0);

// The wavelength a group's colour purity points at by default: the sodium D
// lines, whose yellow most flames carry.
constexpr double kDefaultPurityNanometres = 589.0;

// The groups of blocks that glow as black bodies, each at one measured
// temperature (black_body_emitters.cpp), which the renderer settings can
// change. Group 0 is none: its light keeps its texture's colour.
constexpr std::int32_t kEmitterGroupFlame = 1;
constexpr std::int32_t kEmitterGroupEmbers = 2;
constexpr std::int32_t kEmitterGroupSmeltingHearth = 3;
constexpr std::int32_t kEmitterGroupMoltenBasalt = 4;
constexpr std::int32_t kEmitterGroupLavaCracks = 5;
constexpr std::int32_t kEmitterGroupCount = 5;

// Each group's measured temperature (K), group 1 first.
std::array<double, kEmitterGroupCount> emitter_group_kelvins();

// The group a block's quads give off their light in, as material records
// carry it (scene/world_rt_material_layout.h, kWorldRtMaterialEmitterGroup):
// 0 for a block whose light keeps its texture's colour.
std::int32_t block_emitter_group(std::string_view block_name);

}  // namespace renderer::material
