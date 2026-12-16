#pragma once

#include <cstdint>
#include <vector>

namespace renderer::sky {

// The moon's albedo map (moon_albedo.cpp): equirectangular, longitude 0 at
// the centre and east to the right, rows from the north, one byte (0-255) a
// texel, its values in proportion to the albedo.
inline constexpr std::uint32_t kMoonAlbedoWidth = 512;
inline constexpr std::uint32_t kMoonAlbedoHeight = 256;

// Its near side's mean (0-1), each texel by the area it shows the earth
// (cos^2 latitude cos longitude over longitudes -90 to 90 degrees).
inline constexpr double kMoonAlbedoNearSideMean = 0.487524;

// The map, kMoonAlbedoWidth by kMoonAlbedoHeight bytes.
std::vector<std::uint8_t> moon_albedo_map();

}  // namespace renderer::sky
