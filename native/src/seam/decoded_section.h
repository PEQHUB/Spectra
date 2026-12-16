#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "r2/r2_packet.h"

// Mesher input for one 16^3 section: block-state ids, the one-cell halo of
// its 26 neighbours (six face slices, twelve edge rows, eight corner cells)
// and one grass/foliage/water tint per 4x4x4 cell. The terrain store builds
// it from Minecraft's own section encoding (scene/terrain_store.h).

namespace renderer::seam {

// Cells of one neighbour that touch the section: 256 for a face, 16 for an
// edge, 1 for a corner (section_neighbor_context.h orders them).
struct DecodedNeighborCells {
    bool present = false;
    std::vector<std::uint32_t> block_state_ids;
};

struct DecodedSection {
    R2SectionKey key{};
    std::uint64_t section_generation = 0;
    std::vector<std::uint32_t> block_palette;      // global block-state ids
    std::vector<std::uint16_t> block_indices;      // R2_SECTION_BLOCK_COUNT palette indices, (y<<8)|(z<<4)|x
    std::vector<std::uint32_t> biome_tint_colors;  // empty, or 64 cells x grass/foliage/water RGB
    std::array<DecodedNeighborCells, 6> neighbor_faces{};  // down, up, north, south, west, east
    std::array<DecodedNeighborCells, 12> neighbor_edges{};
    std::array<DecodedNeighborCells, 8> neighbor_corners{};

    // x, y, z in [0, 16).
    std::uint32_t block_state_id(int x, int y, int z) const {
        const std::size_t i = (static_cast<std::size_t>(y) << 8)
            | (static_cast<std::size_t>(z) << 4) | static_cast<std::size_t>(x);
        return block_palette[block_indices[i]];
    }

    bool has_biome_tint_colors() const {
        return biome_tint_colors.size() == R2_SECTION_BIOME_TINT_COLOR_COUNT;
    }

    // bx, by, bz in [0, 4); cell order (by << 4) | (bz << 2) | bx.
    std::uint32_t biome_tint_color(int bx, int by, int bz, int tint_kind) const {
        const std::size_t cell = (static_cast<std::size_t>(by) << 4)
            | (static_cast<std::size_t>(bz) << 2) | static_cast<std::size_t>(bx);
        return biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT
            + static_cast<std::size_t>(tint_kind)] & 0xFFFFFFu;
    }
};

}  // namespace renderer::seam
