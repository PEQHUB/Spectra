#pragma once

#include <array>
#include <cstddef>

namespace renderer::material {

// Water's inherent optical properties in linear Rec.709 (GOAL.md G6): for
// each biome water colour Minecraft ships, the beam attenuation of a natural
// water whose chlorophyll and coloured dissolved organic matter (CDOM) match
// that colour's water, split into absorption and scattering, with the
// scattering's Henyey-Greenstein asymmetry. The path tracer selects among
// them by the water's biome tint (shaders/world_rt_media.glsl; RTXPT's by the
// tint of each column's water, shaders/rtxpt/minecraft_water.hlsl,
// WaterClassMedium).
struct WaterOpticalClass {
    // The biome water colour (sRGB-encoded, 0-1) that selects the class.
    std::array<float, 3> anchor{};
    // Absorption and scattering coefficients (1/m) and the phase function's
    // asymmetry g.
    std::array<float, 3> absorption{};
    std::array<float, 3> scattering{};
    float asymmetry = 0.0f;
};

inline constexpr std::size_t kWaterOpticalClassCount = 12;

// The classes, computed once from the spectral model in water_optics.cpp.
const std::array<WaterOpticalClass, kWaterOpticalClassCount>& water_optical_classes();

// One water's spectral coefficients (1/m) at a wavelength (nm): the model
// behind each class, given its chlorophyll (mg/m^3) and CDOM absorption at
// 440 nm (1/m).
struct WaterSpectralCoefficients {
    double absorption = 0.0;
    double scattering = 0.0;
};
WaterSpectralCoefficients water_spectral_coefficients(
    double nanometres,
    double chlorophyll,
    double cdom_440);

}  // namespace renderer::material
