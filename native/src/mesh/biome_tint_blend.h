#pragma once

#include <cstdint>

// Biome tint colours exactly as Minecraft 26.4 computes them per block column.

namespace renderer::mesh {

// One R2BiomeColor (0xRRGGBB colours).
struct BiomeColorEntry {
    std::uint32_t grass = 0;
    std::uint32_t foliage = 0;
    std::uint32_t water = 0;
    std::uint32_t grass_modifier = 0;
};

// Biome.getGrassColor(x, z) for the block column (x, z): the table colour,
// except R2_GRASS_MODIFIER_SWAMP, which picks by BIOME_INFO_NOISE.
std::uint32_t biome_grass_color(const BiomeColorEntry& biome, int block_x, int block_z) noexcept;

}  // namespace renderer::mesh
