#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace renderer::sky {

// One of the Bright Star Catalogue's stars (bright_star_catalogue.cpp).
struct BrightStar {
    // Its J2000 right ascension (tenths of a second of time) and declination
    // (seconds of arc).
    std::int32_t right_ascension;
    std::int32_t declination;
    // Its V magnitude and B-V colour (hundredths of a magnitude).
    std::int16_t v;
    std::int16_t b_minus_v;
};

std::span<const BrightStar> bright_star_catalogue();

// Ballesteros 2012, "New insights into black bodies", EPL 97: 34008: the
// temperature of the black body of a B-V colour (K).
inline double black_body_kelvin(const double b_minus_v) {
    const double x = 0.92 * b_minus_v;
    return 4600.0 * (1.0 / (x + 1.7) + 1.0 / (x + 0.62));
}

// The stars are filed by the cube about the equatorial frame
// (shaders/world_rt_sky.glsl, starRadiance): each face cut into this many
// cells a side, each star in every cell within kBrightStarReachDegrees of it,
// the farthest the shaders spread a star's light.
inline constexpr std::uint32_t kBrightStarCells = 32;
inline constexpr double kBrightStarReachDegrees = 0.5;

// The stars' table for the shaders, read through two device addresses:
// - words: per cell (face, row, column), the word its star indices start at
//   and their count, then the indices;
// - vectors: per star, its J2000 equatorial direction (x toward right
//   ascension 0 on the equator, z the north celestial pole; w 0), then its
//   light above the atmosphere over the sun's, per linear Rec.709 component
//   (w 0).
struct BrightStarTable {
    std::vector<std::uint32_t> words;
    std::vector<float> vectors;
};

// The table, with the sun's light above the atmosphere (CIE 1931 XYZ, Y in
// lux), whose V magnitude is -26.76.
BrightStarTable bright_star_table(const std::array<double, 3>& sun_xyz);

}  // namespace renderer::sky
