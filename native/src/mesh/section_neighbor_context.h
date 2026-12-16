#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "asset/model_geometry.h"
#include "seam/decoded_section.h"

namespace renderer::mesh {

constexpr int kSectionSize = 16;

inline int section_cell_index(int x, int y, int z) {
    return (y << 8) | (z << 4) | x;  // LevelChunkSection entry order
}

inline std::array<int, 3> section_face_offset(renderer::asset::CubeFace face) {
    using CF = renderer::asset::CubeFace;
    switch (face) {
        case CF::Down:  return {0, -1, 0};
        case CF::Up:    return {0, 1, 0};
        case CF::North: return {0, 0, -1};
        case CF::South: return {0, 0, 1};
        case CF::West:  return {-1, 0, 0};
        case CF::East:  return {1, 0, 0};
    }
    return {0, 0, 0};
}

inline int section_neighbor_face_index(renderer::asset::CubeFace face) {
    using CF = renderer::asset::CubeFace;
    switch (face) {
        case CF::Down:  return 0;
        case CF::Up:    return 1;
        case CF::North: return 2;
        case CF::South: return 3;
        case CF::West:  return 4;
        case CF::East:  return 5;
    }
    return 0;
}

inline int section_neighbor_cell_index(renderer::asset::CubeFace face, int x, int y, int z) {
    using CF = renderer::asset::CubeFace;
    switch (face) {
        case CF::Down:
        case CF::Up:
            return (z << 4) | x;
        case CF::North:
        case CF::South:
            return (y << 4) | x;
        case CF::West:
        case CF::East:
            return (y << 4) | z;
    }
    return 0;
}

// Neighbour offsets (-1 or 1 per axis that leaves the section, 0 where it
// stays inside) of the halo's edge rows and corner cells. Edge rows 0-3 run
// along x (bit 1: y, bit 0: z), 4-7 along y (bit 1: z, bit 0: x), 8-11
// along z (bit 1: y, bit 0: x), each indexed by its in-section coordinate.
// Corner bits: 2 y, 1 z, 0 x. A set bit is the high side.
inline std::array<int, 3> section_edge_offset(int edge) {
    const int hi = (edge & 2) != 0 ? 1 : -1;
    const int lo = (edge & 1) != 0 ? 1 : -1;
    switch (edge >> 2) {
        case 0: return {0, hi, lo};
        case 1: return {lo, 0, hi};
        default: return {lo, hi, 0};
    }
}

inline std::array<int, 3> section_corner_offset(int corner) {
    return {(corner & 1) != 0 ? 1 : -1, (corner & 4) != 0 ? 1 : -1, (corner & 2) != 0 ? 1 : -1};
}

// The block state one step outside the section, from the halo: face slice,
// edge row or corner cell. Nothing for a cell inside the section or further
// out, and nothing when that neighbour is absent or short, which the
// callers read as air (the boundary stays visible).
inline std::optional<std::uint32_t> boundary_block_state(
    const renderer::seam::DecodedSection& section,
    int qx,
    int qy,
    int qz) {
    const auto side = [](int q) { return q < 0 ? -1 : (q >= kSectionSize ? 1 : 0); };
    if (qx < -1 || qx > kSectionSize || qy < -1 || qy > kSectionSize
        || qz < -1 || qz > kSectionSize) {
        return std::nullopt;
    }
    const int sx = side(qx);
    const int sy = side(qy);
    const int sz = side(qz);
    const int high_x = sx > 0 ? 1 : 0;
    const int high_y = sy > 0 ? 1 : 0;
    const int high_z = sz > 0 ? 1 : 0;
    const renderer::seam::DecodedNeighborCells* cells = nullptr;
    int cell = 0;
    switch ((sx != 0 ? 1 : 0) + (sy != 0 ? 1 : 0) + (sz != 0 ? 1 : 0)) {
        case 1: {
            using CF = renderer::asset::CubeFace;
            const CF face = sx < 0 ? CF::West : sx > 0 ? CF::East
                : sy < 0 ? CF::Down : sy > 0 ? CF::Up
                : sz < 0 ? CF::North : CF::South;
            cells = &section.neighbor_faces[static_cast<std::size_t>(section_neighbor_face_index(face))];
            cell = section_neighbor_cell_index(face, qx, qy, qz);
            break;
        }
        case 2:
            if (sx == 0) {
                cells = &section.neighbor_edges[static_cast<std::size_t>((high_y << 1) | high_z)];
                cell = qx;
            } else if (sy == 0) {
                cells = &section.neighbor_edges[static_cast<std::size_t>(4 + ((high_z << 1) | high_x))];
                cell = qy;
            } else {
                cells = &section.neighbor_edges[static_cast<std::size_t>(8 + ((high_y << 1) | high_x))];
                cell = qz;
            }
            break;
        case 3:
            cells = &section.neighbor_corners[static_cast<std::size_t>((high_y << 2) | (high_z << 1) | high_x)];
            break;
        default:
            return std::nullopt;
    }
    if (!cells->present || static_cast<std::size_t>(cell) >= cells->block_state_ids.size()) {
        return std::nullopt;
    }
    return cells->block_state_ids[static_cast<std::size_t>(cell)];
}

}  // namespace renderer::mesh
