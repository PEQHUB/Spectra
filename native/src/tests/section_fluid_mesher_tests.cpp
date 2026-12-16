#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mesh/section_fluid_mesher.h"
#include "test_support.h"

namespace {

using renderer::tests::require;
using renderer::tests::require_equal;
using renderer::tests::require_near;
using renderer::asset::BakedQuad;
using renderer::asset::BakedVertex;
using renderer::asset::CubeFace;
using renderer::mesh::FluidCell;
using renderer::mesh::FluidKind;

int count_face(const std::vector<BakedQuad>& quads, CubeFace face) {
    int n = 0;
    for (const BakedQuad& quad : quads) {
        if (quad.face == face) {
            ++n;
        }
    }
    return n;
}

void test_own_height_matches_vanilla() {
    require_near(renderer::mesh::fluid_own_height(0), 8.0f / 9.0f, "source own height is 8/9");
    require_near(renderer::mesh::fluid_own_height(1), 7.0f / 9.0f, "flowing level 1 is 7/9");
    require_near(renderer::mesh::fluid_own_height(7), 1.0f / 9.0f, "flowing level 7 is 1/9");
    require_near(renderer::mesh::fluid_own_height(8), 8.0f / 9.0f, "falling level 8 keeps amount 8/9");
    require_near(renderer::mesh::fluid_own_height(15), 1.0f / 9.0f, "falling level 15 keeps amount 1/9");
}

const renderer::mesh::FaceCoverAtFn no_cover = [](int, int, int) -> const renderer::mesh::ModelFaceCover* {
    return nullptr;
};

// A water source surrounded by water (and water below), air above: vanilla shows only the
// flat surface at the source height. No sides (neighbors are the same fluid), no bottom
// (the same fluid is below).
void test_submerged_source_emits_only_flat_top() {
    auto fluid_at = [](int, int y, int) -> std::optional<FluidCell> {
        if (y > 1) {
            return std::nullopt;  // air above the surface (the cell is at y=1)
        }
        return FluidCell{FluidKind::Water, 0};  // water at and below the cell
    };
    auto solid_at = [](int, int, int) { return false; };

    std::vector<BakedQuad> out;
    renderer::mesh::append_fluid_cell_quads(0, 1, 0, FluidCell{FluidKind::Water, 0},
                                            fluid_at, solid_at, solid_at, no_cover, out);

    require_equal(static_cast<int>(out.size()), 1, "submerged source emits exactly one quad");
    require(out[0].face == CubeFace::Up, "the one quad is the top surface");
    require(renderer::asset::texture_id(out[0].texture) == "minecraft:block/water_still", "uses the water still sprite");
    require(out[0].tintindex == 0, "water carries a tintindex for the biome color");
    for (const BakedVertex& vertex : out[0].vertices) {
        // 8/9 * 16 ~= 14.22: clearly the source height, not a full block and not drooped.
        require(vertex.position[1] > 14.0f && vertex.position[1] < 14.3f,
                "flat top near the source height");
    }
}

// A lava source ringed by glass over solid ground: glass hides no side and, being
// isSolid, stays out of the corner heights, so the top is flat at 8/9. Untinted.
void test_isolated_lava_emits_top_and_four_sides() {
    auto fluid_at = [](int x, int y, int z) -> std::optional<FluidCell> {
        if (x == 0 && y == 0 && z == 0) {
            return FluidCell{FluidKind::Lava, 0};
        }
        return std::nullopt;  // glass all around, air above
    };
    auto occludes_at = [](int, int y, int) { return y < 0; };  // only the ground hides a face
    auto solid_at = [](int, int y, int) { return y <= 0; };  // the ground and the glass

    std::vector<BakedQuad> out;
    renderer::mesh::append_fluid_cell_quads(0, 0, 0, FluidCell{FluidKind::Lava, 0},
                                            fluid_at, occludes_at, solid_at, no_cover, out);

    require_equal(count_face(out, CubeFace::Down), 0, "no bottom face over solid ground");
    for (const CubeFace face : {CubeFace::Up, CubeFace::North, CubeFace::South, CubeFace::West, CubeFace::East}) {
        require_equal(count_face(out, face), 1, "a top, and glass hides no side");
    }
    for (const BakedQuad& quad : out) {
        require(renderer::asset::texture_id(quad.texture)
                == (quad.face == CubeFace::Up ? "minecraft:block/lava_still" : "minecraft:block/lava_flow"),
            "a level top shows the still sprite, the sides the flowing one");
        require(quad.tintindex == -1, "lava is untinted");
        for (const BakedVertex& vertex : quad.vertices) {
            if (quad.face == CubeFace::Up) require_near(vertex.position[1], 16.0f * (8.0f / 9.0f - 0.001f), "glass stays out of the heights");
        }
    }
}

// A lavafall showed a gap at every block: a cell capped by the same fluid has
// no top and is full at every corner (vanilla FluidRenderer), so its sides
// meet the cell above.
void test_falling_column_has_no_gaps() {
    auto fluid_at = [](int x, int, int z) -> std::optional<FluidCell> {
        if (x == 0 && z == 0) {
            return FluidCell{FluidKind::Lava, 8};  // the column, above and below too
        }
        return std::nullopt;  // air around it
    };
    auto solid_at = [](int, int, int) { return false; };

    std::vector<BakedQuad> out;
    renderer::mesh::append_fluid_cell_quads(0, 1, 0, FluidCell{FluidKind::Lava, 8},
                                            fluid_at, solid_at, solid_at, no_cover, out);

    require_equal(count_face(out, CubeFace::Up), 0, "no top under the same fluid");
    require_equal(static_cast<int>(out.size()), 4, "four exposed sides");
    for (const BakedQuad& quad : out) {
        for (const BakedVertex& vertex : quad.vertices) {
            require(vertex.position[1] == 0.0f || vertex.position[1] == 16.0f, "the sides span the whole cell");
        }
    }
}

// Beside what lies against it, water's side keeps only what is left bare: a sheet of
// air between water and a solid face would turn back the light coming down through
// the water.
void test_water_draws_no_side_where_a_solid_face_lies_against_it() {
    auto fluid_at = [](int x, int y, int z) -> std::optional<FluidCell> {
        if (x == 0 && y == 0 && z == 0) {
            return FluidCell{FluidKind::Water, 0};
        }
        return std::nullopt;
    };
    auto occludes_at = [](int, int y, int) { return y < 0; };
    auto solid_at = [](int, int y, int) { return y <= 0; };  // out of the corner heights: a level top
    renderer::mesh::ModelFaceCover cover{};
    auto& east = cover.faces[static_cast<std::size_t>(CubeFace::East)];
    const auto cover_west = [&cover](int x, int, int) -> const renderer::mesh::ModelFaceCover* {
        return x == -1 ? &cover : nullptr;
    };
    const auto west_side = [&]() {
        std::vector<BakedQuad> out;
        renderer::mesh::append_fluid_cell_quads(0, 0, 0, FluidCell{FluidKind::Water, 0},
                                                fluid_at, occludes_at, solid_at, cover_west, out);
        require_equal(count_face(out, CubeFace::North), 1, "the bare sides stay whole");
        std::vector<BakedQuad> west;
        for (const BakedQuad& quad : out) {
            if (quad.face == CubeFace::West) {
                west.push_back(quad);
            }
        }
        return west;
    };
    // A bottom slab: bare from its top, 8/16, to the water's, 8/9 of the cell.
    for (std::size_t row = 0; row < 8u; ++row) {
        east[row] = 0xFFFFu;
    }
    std::vector<BakedQuad> side = west_side();
    require_equal(static_cast<int>(side.size()), 1, "over a slab, one piece of side");
    float low = 16.0f;
    float high = 0.0f;
    for (const BakedVertex& vertex : side[0].vertices) {
        low = std::min(low, vertex.position[1]);
        high = std::max(high, vertex.position[1]);
    }
    require_near(low, 8.0f, "it starts at the slab's top");
    require_near(high, 16.0f * (8.0f / 9.0f - 0.001f), "and ends at the water's");
    // A stair's side, the upper half covered at z 8..16: bare only at z 0..8.
    for (std::size_t row = 8u; row < 16u; ++row) {
        east[row] = 0xFF00u;
    }
    side = west_side();
    require_equal(static_cast<int>(side.size()), 1, "beside a stair, one piece of side");
    for (const BakedVertex& vertex : side[0].vertices) {
        require(vertex.position[2] <= 8.001f, "it stays clear of the stair's upper half");
        require(vertex.position[1] >= 7.999f, "and of its lower");
    }
    // A stair's back, covering the face whole: no side at all.
    for (std::size_t row = 8u; row < 16u; ++row) {
        east[row] = 0xFFFFu;
    }
    require(west_side().empty(), "against a whole face, no side");
}

// The slope a water top's corner UV holds (scene/world_rt_material_layout.h):
// the unorm16 code the GPU packs it to, less 32768, over 16384.
std::array<float, 2> corner_slope(const BakedVertex& vertex) {
    return {static_cast<float>(std::lround(vertex.uv[0] * 65535.0f) - 32768) / 16384.0f,
            static_cast<float>(std::lround(vertex.uv[1] * 65535.0f) - 32768) / 16384.0f};
}

// A water quad's code for a corner, its fluid kind's 7 bits from 3 + 7 k.
int corner_code(const BakedQuad& quad, int corner) {
    return (quad.fluid_kind >> (3 + 7 * corner)) & 127;
}

BakedQuad water_top(int x, const renderer::mesh::FluidAtFn& fluid_at) {
    auto ground = [](int, int y, int) { return y <= 0; };
    std::vector<BakedQuad> out;
    renderer::mesh::append_fluid_cell_quads(x, 1, 0, *fluid_at(x, 1, 0), fluid_at, ground, ground, no_cover, out);
    for (const BakedQuad& quad : out) {
        if (quad.face == CubeFace::Up) {
            return quad;
        }
    }
    throw std::runtime_error("no water top");
}

// A flowing surface broke into tiles, each triangle shaded by its own tilt
// and each block's waves carried along its own flow, and a waterfall's flat
// sides mirrored each other without end (owner, 11-23): a water top's
// corners hold the surface's slope and the way it flows there, level and
// still on a level pool, a plane of heights' gradient and its steepest way
// down, and the same at a corner for both quads that meet there; a side's,
// how much of its water falls.
void test_water_corners() {
    const renderer::mesh::FluidAtFn pool = [](int, int y, int) -> std::optional<FluidCell> {
        return y == 1 ? std::optional<FluidCell>(FluidCell{FluidKind::Water, 0}) : std::nullopt;
    };
    const BakedQuad still = water_top(0, pool);
    require_equal(still.fluid_kind, 1, "a level pool lies still");
    for (const BakedVertex& vertex : still.vertices) {
        require(corner_slope(vertex) == std::array<float, 2>{0.0f, 0.0f}, "a level pool's corners are level");
    }
    // Levels 3 + x + z, heights (5 - x - z) / 9: all under 0.8, so each
    // corner is the plain mean of its cells', a plane of slope -1/9 each way,
    // flowing toward +x +z, an eighth of the turn: 64 | 8.
    const renderer::mesh::FluidAtFn plane = [](int x, int y, int z) -> std::optional<FluidCell> {
        return y == 1 ? std::optional<FluidCell>(FluidCell{FluidKind::Water, std::clamp(3 + x + z, 1, 7)}) : std::nullopt;
    };
    const BakedQuad sloped = water_top(0, plane);
    for (int k = 0; k < 4; ++k) {
        const std::array<float, 2> slope = corner_slope(sloped.vertices[static_cast<std::size_t>(k)]);
        require(std::abs(slope[0] + 1.0f / 9.0f) <= 0.5f / 16384.0f && std::abs(slope[1] + 1.0f / 9.0f) <= 0.5f / 16384.0f,
            "a plane's corners hold its gradient");
        require_equal(corner_code(sloped, k), 64 | 8, "and flow down it");
    }
    // Sources at x <= 0, flowing on down from level 1 at x = 1: the source's
    // east corners and the flowing cell's west ones are the same corners.
    const renderer::mesh::FluidAtFn outflow = [](int x, int y, int) -> std::optional<FluidCell> {
        return y == 1 ? std::optional<FluidCell>(FluidCell{FluidKind::Water, std::clamp(x, 0, 7)}) : std::nullopt;
    };
    const BakedQuad source = water_top(0, outflow);
    const BakedQuad flowing = water_top(1, outflow);
    for (const auto& [east, west] : {std::pair{3, 0}, std::pair{2, 1}}) {
        const std::array<float, 2>& a = source.vertices[static_cast<std::size_t>(east)].uv;
        const std::array<float, 2>& b = flowing.vertices[static_cast<std::size_t>(west)].uv;
        require(a == b, "both quads hold the same slope at a corner they share");
        require(corner_slope(source.vertices[static_cast<std::size_t>(east)])[0] < 0.0f, "falling toward the flow");
        require_equal(corner_code(source, east), corner_code(flowing, west), "and the same flow");
        require_equal(corner_code(source, east), 64, "flowing east, out of the pool");
    }
    require_equal(corner_code(source, 0) | corner_code(source, 1), 0, "the pool's far corners lie still");
    // A waterfall's column, falling all the way, in the air: its sides' every
    // corner falls whole (127); a lone source's sides, none.
    for (const int level : {8, 0}) {
        const renderer::mesh::FluidAtFn column = [level](int x, int, int z) -> std::optional<FluidCell> {
            return x == 0 && z == 0 ? std::optional<FluidCell>(FluidCell{FluidKind::Water, level}) : std::nullopt;
        };
        auto nothing = [](int, int, int) { return false; };
        std::vector<BakedQuad> out;
        renderer::mesh::append_fluid_cell_quads(0, 1, 0, FluidCell{FluidKind::Water, level}, column, nothing, nothing,
                                                no_cover, out);
        int sides = 0;
        for (const BakedQuad& quad : out) {
            if (quad.face == CubeFace::Up || quad.face == CubeFace::Down) {
                continue;
            }
            ++sides;
            for (int k = 0; k < 4; ++k) {
                require_equal(corner_code(quad, k), level == 8 ? 127 : 0, "a side falls as much as its water");
            }
        }
        require_equal(sides, 4, "four sides in the air");
    }
}

}  // namespace

int main() {
    try {
        test_own_height_matches_vanilla();
        test_submerged_source_emits_only_flat_top();
        test_isolated_lava_emits_top_and_four_sides();
        test_falling_column_has_no_gaps();
        test_water_draws_no_side_where_a_solid_face_lies_against_it();
        test_water_corners();
        std::cout << "section_fluid_mesher_tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "section_fluid_mesher_tests FAILED: " << e.what() << "\n";
        return 1;
    }
}
