#include "section_fluid_mesher.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "scene/world_rt_material_layout.h"

namespace renderer::mesh {
namespace {

using renderer::asset::BakedQuad;
using renderer::asset::CubeFace;

constexpr float kCell = 16.0f;  // per-cell model space [0,16]

renderer::asset::TextureHandle still_texture(FluidKind kind) {
    static const renderer::asset::TextureHandle lava =
        renderer::asset::intern_texture("minecraft:block/lava_still");
    static const renderer::asset::TextureHandle water =
        renderer::asset::intern_texture("minecraft:block/water_still");
    return kind == FluidKind::Lava ? lava : water;
}

// Vanilla FluidRenderer's second sprite: a sloped top and every side show
// the fluid flowing.
renderer::asset::TextureHandle flow_texture(FluidKind kind) {
    static const renderer::asset::TextureHandle lava =
        renderer::asset::intern_texture("minecraft:block/lava_flow");
    static const renderer::asset::TextureHandle water =
        renderer::asset::intern_texture("minecraft:block/water_flow");
    return kind == FluidKind::Lava ? lava : water;
}

// Water tints from the biome water color (tintindex >= 0 drives the biome tint source);
// lava is untinted (and emissive via its texture id downstream).
int fluid_tintindex(FluidKind kind) {
    return kind == FluidKind::Water ? 0 : -1;
}

bool same_fluid(const std::optional<FluidCell>& cell, FluidKind kind) {
    return cell.has_value() && cell->kind == kind;
}

void add_weighted(float& sum, float& weight, float height) {
    if (height >= 0.8f) {
        sum += height * 10.0f;
        weight += 10.0f;
    } else if (height >= 0.0f) {
        sum += height;
        weight += 1.0f;
    }
    // height < 0 (a solid neighbor): contributes nothing.
}

// Vanilla FluidRenderer.calculateAverageHeight for one corner: average the cell's
// own height with the two edge neighbors meeting at the corner, plus the diagonal when an
// edge carries fluid. Near-full (>= 0.8) samples weigh 10x; a full edge/diagonal forces a
// full corner so connected surfaces stay flat at the top.
float corner_height(float own, float edge1, float edge2, float diagonal) {
    if (edge1 >= 1.0f || edge2 >= 1.0f) {
        return 1.0f;
    }
    float sum = 0.0f;
    float weight = 0.0f;
    if (edge1 > 0.0f || edge2 > 0.0f) {
        if (diagonal >= 1.0f) {
            return 1.0f;
        }
        add_weighted(sum, weight, diagonal);
    }
    add_weighted(sum, weight, own);
    add_weighted(sum, weight, edge1);
    add_weighted(sum, weight, edge2);
    return weight > 0.0f ? sum / weight : own;
}

// A cell at a fluid cell's level, as its corners read it: whether it holds
// the same fluid, and that fluid's own height (FluidState.getOwnHeight); and
// FluidRenderer.getHeight, the own height or 1 under the same fluid, and for
// any other cell -1 where BlockState.isSolid (left out of the corner
// heights), else 0. And the height FlowingFluid.getFlow takes it at, where it
// takes one: the same fluid's own height, or an empty cell's that does not
// block motion over the same fluid, that fluid's own height less 8/9.
struct LevelCell {
    bool fluid = false;
    float own = 0.0f;
    float height = 0.0f;
    bool flows = false;
    float flow_height = 0.0f;
};

// The fluid cell (x, y, z) and the eight about it at its level,
// [dz + 1][dx + 1].
using LevelCells = std::array<std::array<LevelCell, 3>, 3>;

LevelCells level_cells(int x, int y, int z, const FluidCell& cell, bool fluid_above,
                       const FluidAtFn& fluid_at, const SolidAtFn& solid_at) {
    LevelCells cells{};
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            LevelCell& at = cells[static_cast<std::size_t>(dz + 1)][static_cast<std::size_t>(dx + 1)];
            const bool own_cell = dx == 0 && dz == 0;
            const std::optional<FluidCell> here = own_cell ? std::optional<FluidCell>(cell) : fluid_at(x + dx, y, z + dz);
            if (same_fluid(here, cell.kind)) {
                at.fluid = true;
                at.own = fluid_own_height(here->level);
                const bool capped = own_cell ? fluid_above : same_fluid(fluid_at(x + dx, y + 1, z + dz), cell.kind);
                at.height = capped ? 1.0f : at.own;
                at.flows = true;
                at.flow_height = at.own;
            } else if (solid_at(x + dx, y, z + dz)) {
                at.height = -1.0f;
            } else if (!here.has_value()) {
                const std::optional<FluidCell> below = fluid_at(x + dx, y - 1, z + dz);
                if (same_fluid(below, cell.kind)) {
                    at.flows = true;
                    at.flow_height = fluid_own_height(below->level) - 8.0f / 9.0f;
                }
            }
        }
    }
    return cells;
}

// The four cells about the fluid cell's corner toward ex and ez (each -1 or
// 1), in the world's order: cell i is the one further along x of the two
// where bit 0 of i is set and further along z where bit 1 is, so the cells
// across the corner's two edges from cell i are i ^ 1 and i ^ 2 and the one
// across the corner is i ^ 3. Every quad of the fluid that meets at the
// corner reads the same four in the same order, and so takes the same values
// there to the bit.
using CornerCells = std::array<LevelCell, 4>;

CornerCells corner_cells(const LevelCells& level, int ex, int ez) {
    CornerCells cells{};
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const int dx = (i & 1u) != 0 ? std::max(ex, 0) : std::min(ex, 0);
        const int dz = (i & 2u) != 0 ? std::max(ez, 0) : std::min(ez, 0);
        cells[i] = level[static_cast<std::size_t>(1 + dz)][static_cast<std::size_t>(1 + dx)];
    }
    return cells;
}

// Which of the four the fluid cell itself is.
int own_corner_cell(int ex, int ez) {
    return (ex < 0 ? 1 : 0) | (ez < 0 ? 2 : 0);
}

// The height FluidRenderer gives fluid cell i's corner where the four meet:
// 1 under the same fluid, else calculateAverageHeight's.
float cell_corner_height(const CornerCells& cells, int i) {
    const LevelCell& own = cells[static_cast<std::size_t>(i)];
    if (own.height >= 1.0f) {
        return 1.0f;
    }
    return corner_height(own.own, cells[static_cast<std::size_t>(i ^ 1)].height,
                         cells[static_cast<std::size_t>(i ^ 2)].height, cells[static_cast<std::size_t>(i ^ 3)].height);
}

// The slope (dh/dx, dh/dz) of the fluid's surface at the corner, the same for
// every quad that meets there. Cell i's centre lies half a block from the
// corner along each axis, at o_i = (+-1/2, +-1/2) (+ where bit 0, bit 1 of i
// is set), and the surface there stands at the cell's height h_i; its corner
// at the corner at H_i. A plane of slope g through the corner has
// g . o_i = h_i - H_i at each centre. The centres lie on the corner's two
// diagonals, one opposite the other on each, so the least squares slope is
// the sum of the two diagonals' own, each from the one or two fluid cells on
// it: g . o_a = ((h_a - H_a) - (h_b - H_b)) / n, with b = a ^ 3 across the
// corner from a, n of them fluid and an absent one adding 0; and
// g = (g . o_a) o_a / |o_a|^2, |o_a|^2 = 1/2. Level fluid, its corners at
// its cells' heights, has slope 0; a plane of heights whose corners are their
// plain mean (all under 0.8, FluidRenderer) has its own. Heights are
// fractions of a block and o is in blocks: g is dimensionless.
std::array<float, 2> corner_slope(const CornerCells& cells) {
    float slope_x = 0.0f;
    float slope_z = 0.0f;
    for (const int a : {0, 1}) {
        const int b = a ^ 3;
        float drop = 0.0f;
        int count = 0;
        for (const int i : {a, b}) {
            const LevelCell& at = cells[static_cast<std::size_t>(i)];
            if (at.fluid) {
                drop += (i == a ? 1.0f : -1.0f) * (at.height - cell_corner_height(cells, i));
                ++count;
            }
        }
        if (count == 0) {
            continue;
        }
        const float along = drop / static_cast<float>(count) / 0.5f;
        slope_x += along * ((a & 1) != 0 ? 0.5f : -0.5f);
        slope_z += along * ((a & 2) != 0 ? 0.5f : -0.5f);
    }
    return {slope_x, slope_z};
}

// The way the fluid flows at the corner (unit, x and z; 0 where it lies
// still), the same for every quad that meets there: vanilla
// FlowingFluid.getFlow over the four cells about the corner, each pair of
// them beside each other along an axis, one at least of the fluid, adding
// the drop from the one to the other along it, and the sum normalized. Its
// cells' own heights alone decide it, as they decide a cell's flow, so still
// water, level at its own heights, has none, under a waterfall too.
std::array<float, 2> corner_flow(const CornerCells& cells) {
    float flow_x = 0.0f;
    float flow_z = 0.0f;
    for (const int a : {0, 1, 2}) {
        for (const int step : {1, 2}) {
            if ((a & step) != 0) {
                continue;
            }
            const LevelCell& from = cells[static_cast<std::size_t>(a)];
            const LevelCell& to = cells[static_cast<std::size_t>(a | step)];
            if (!from.flows || !to.flows || (!from.fluid && !to.fluid)) {
                continue;
            }
            (step == 1 ? flow_x : flow_z) += from.flow_height - to.flow_height;
        }
    }
    const float length = std::sqrt(flow_x * flow_x + flow_z * flow_z);
    if (!(length > 1.0e-4f)) {
        return {0.0f, 0.0f};
    }
    return {flow_x / length, flow_z / length};
}

// How much of the water about a corner of a side face of the fluid cell
// (x, y, z) falls: of the same fluid's cells among the four that meet at the
// corner in the face's plane (the cell; the one beside it, a step of
// (along_x, along_z); the one above or below it, a step of up; and the one
// across the corner), the share whose level falls (8 and up). Every side
// face meeting at the corner in that plane reads the same four.
float side_corner_fall(int x, int y, int z, const FluidCell& cell, int along_x, int along_z, int up,
                       const FluidAtFn& fluid_at) {
    int fluid = 0;
    int falling = 0;
    for (int i = 0; i < 4; ++i) {
        const int dx = (i & 1) != 0 ? along_x : 0;
        const int dz = (i & 1) != 0 ? along_z : 0;
        const int dy = (i & 2) != 0 ? up : 0;
        const std::optional<FluidCell> here = i == 0 ? std::optional<FluidCell>(cell) : fluid_at(x + dx, y + dy, z + dz);
        if (same_fluid(here, cell.kind)) {
            ++fluid;
            falling += here->level >= 8 ? 1 : 0;
        }
    }
    return static_cast<float>(falling) / static_cast<float>(fluid);
}

BakedQuad make_quad(FluidKind kind,
                    renderer::asset::TextureHandle texture,
                    const std::array<std::array<float, 3>, 4>& positions,
                    const std::array<std::array<float, 2>, 4>& uvs,
                    const std::array<float, 3>& normal,
                    CubeFace face) {
    BakedQuad quad{};
    quad.face = face;
    quad.normal = normal;
    quad.texture = texture;
    quad.tintindex = fluid_tintindex(kind);
    quad.fluid_kind = kind == FluidKind::Lava ? 2 : 1;
    // A water surface refracts and lets light through whatever its texture's
    // alpha (GOAL.md G6): its rays and shadow rays always reach the any-hit.
    quad.force_translucent = kind == FluidKind::Water;
    quad.cullface = std::nullopt;  // exposure is decided here; never re-culled
    for (int i = 0; i < 4; ++i) {
        quad.vertices[i].position = positions[i];
        quad.vertices[i].uv = uvs[i];
    }
    return quad;
}

// The rectangles, half open in squares of 1/16 of a block, that a face's cover
// leaves bare: each row's runs of bare squares, a run going on over the rows that
// repeat it.
struct BareRectangle {
    int a0 = 0;
    int a1 = 0;
    int b0 = 0;
    int b1 = 0;
};

std::vector<BareRectangle> bare_rectangles(const std::array<std::uint16_t, 16>& rows) {
    std::vector<BareRectangle> done;
    std::vector<BareRectangle> open;
    for (int b = 0; b <= 16; ++b) {
        const std::uint32_t bare = b < 16 ? (~static_cast<std::uint32_t>(rows[static_cast<std::size_t>(b)]) & 0xFFFFu) : 0u;
        std::vector<BareRectangle> going_on;
        for (int a = 0; a < 16;) {
            if (((bare >> a) & 1u) == 0u) {
                ++a;
                continue;
            }
            int end = a + 1;
            while (end < 16 && ((bare >> end) & 1u) != 0u) {
                ++end;
            }
            const auto same = std::find_if(open.begin(), open.end(), [&](const BareRectangle& rectangle) {
                return rectangle.a0 == a && rectangle.a1 == end;
            });
            if (same != open.end()) {
                going_on.push_back(*same);
                open.erase(same);
            } else {
                going_on.push_back(BareRectangle{a, end, b, 0});
            }
            a = end;
        }
        for (BareRectangle& rectangle : open) {
            rectangle.b1 = b;
            done.push_back(rectangle);
        }
        open = std::move(going_on);
    }
    return done;
}

// Vanilla FlowingFluid.getFlow: the surface's slope over the cell's four
// sides, toward a lower neighbour of the same fluid, or toward an empty
// cell that does not block motion and has the same fluid below it; at a
// falling cell beside a solid face, steeply down. Normalized; zero for a
// level surface. BlockState.blocksMotion is taken as isSolid, and a solid
// face as an occluding neighbour.
std::array<float, 3> fluid_flow(int x, int y, int z, const FluidCell& cell,
                                const FluidAtFn& fluid_at,
                                const SolidAtFn& occludes_at,
                                const SolidAtFn& solid_at) {
    constexpr int kSides[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
    const float own = fluid_own_height(cell.level);
    double dx = 0.0;
    double dz = 0.0;
    for (const auto& side : kSides) {
        const int nx = x + side[0];
        const int nz = z + side[1];
        const std::optional<FluidCell> next = fluid_at(nx, y, nz);
        if (next.has_value() && next->kind != cell.kind) {
            continue;
        }
        float drop = 0.0f;
        if (next.has_value()) {
            drop = own - fluid_own_height(next->level);
        } else if (!solid_at(nx, y, nz)) {
            const std::optional<FluidCell> below = fluid_at(nx, y - 1, nz);
            if (below.has_value() && below->kind == cell.kind) {
                drop = own - (fluid_own_height(below->level) - 8.0f / 9.0f);
            }
        }
        dx += side[0] * drop;
        dz += side[1] * drop;
    }
    double length = std::sqrt(dx * dx + dz * dz);
    double flow[3] = {length > 1.0e-4 ? dx / length : 0.0, 0.0, length > 1.0e-4 ? dz / length : 0.0};
    if (cell.level >= 8) {
        for (const auto& side : kSides) {
            if (occludes_at(x + side[0], y, z + side[1]) || occludes_at(x + side[0], y + 1, z + side[1])) {
                flow[1] -= 6.0;
                break;
            }
        }
        length = std::sqrt(flow[0] * flow[0] + flow[1] * flow[1] + flow[2] * flow[2]);
        if (length > 1.0e-4) {
            for (double& axis : flow) {
                axis /= length;
            }
        }
    }
    return {static_cast<float>(flow[0]), static_cast<float>(flow[1]), static_cast<float>(flow[2])};
}

}  // namespace

float fluid_own_height(int level) {
    if (level <= 0) {
        return 8.0f / 9.0f;  // source
    }
    if (level <= 7) {
        return static_cast<float>(8 - level) / 9.0f;  // flowing
    }
    // Legacy LiquidBlock.LEVEL encodes falling fluids as 8 + (8 - amount).
    // FluidState.getOwnHeight is still amount/9; only same-fluid-above makes height full.
    return static_cast<float>(std::max(1, 16 - level)) / 9.0f;
}

void append_fluid_cell_quads(int x, int y, int z,
                             const FluidCell& cell,
                             const FluidAtFn& fluid_at,
                             const SolidAtFn& occludes_at,
                             const SolidAtFn& solid_at,
                             const FaceCoverAtFn& face_cover_at,
                             std::vector<BakedQuad>& out) {
    const FluidKind kind = cell.kind;
    // Vanilla draws a face wherever its neighbour's occlusion shape leaves any of
    // it open, in front of the rest, under which a raster sees nothing. A ray meets
    // it: a sheet of air 1/1000 of a block thick between the water and a solid face,
    // which turns back the light that comes down through the water (past asin(1/n)
    // from the face's normal, 48.8 degrees; water's light all comes within that of
    // the vertical). So water draws no face where an opaque model lies against it.
    const auto cover_of = [&](int dx, int dy, int dz, CubeFace face) -> const std::array<std::uint16_t, 16>* {
        if (kind != FluidKind::Water) {
            return nullptr;
        }
        const ModelFaceCover* cover = face_cover_at(x + dx, y + dy, z + dz);
        return cover != nullptr ? &cover->faces[static_cast<std::size_t>(face)] : nullptr;
    };
    const bool fluid_above = same_fluid(fluid_at(x, y + 1, z), kind);
    // Faces where the neighbor is neither the same fluid nor an occluding block.
    auto exposed = [&](int dx, int dy, int dz) -> bool {
        return !same_fluid(fluid_at(x + dx, y + dy, z + dz), kind) && !occludes_at(x + dx, y + dy, z + dz);
    };
    const bool bottom_exposed = exposed(0, -1, 0);
    const bool north_exposed = exposed(0, 0, -1);
    const bool south_exposed = exposed(0, 0, +1);
    const bool west_exposed = exposed(-1, 0, 0);
    const bool east_exposed = exposed(+1, 0, 0);
    // Corner heights shape only the top and the sides: a cell capped by the
    // same fluid with no exposed side skips them.
    const bool shaped = !fluid_above || north_exposed || south_exposed || west_exposed || east_exposed;
    // The top's corners in its quad's order, (x, z) = (0, 0), (0, 16),
    // (16, 16), (16, 0), as the steps toward them.
    constexpr int kCornerX[4] = {-1, -1, +1, +1};
    constexpr int kCornerZ[4] = {-1, +1, +1, -1};
    std::array<CornerCells, 4> corners{};
    float h00 = 0.0f;  // x=0,  z=0
    float h01 = 0.0f;  // x=0,  z=16
    float h11 = 0.0f;  // x=16, z=16
    float h10 = 0.0f;  // x=16, z=0
    if (shaped && fluid_above) {
        // Vanilla FluidRenderer: a cell whose own height is full (the same
        // fluid above it) is full at every corner, so a falling column meets
        // the cell above it.
        h00 = h01 = h11 = h10 = 1.0f;
    } else if (shaped) {
        // Corner heights (0..1) over the cell's x-z footprint, each from the
        // four cells about the corner.
        const LevelCells level = level_cells(x, y, z, cell, fluid_above, fluid_at, solid_at);
        for (std::size_t k = 0; k < corners.size(); ++k) {
            corners[k] = corner_cells(level, kCornerX[k], kCornerZ[k]);
        }
        h00 = cell_corner_height(corners[0], own_corner_cell(kCornerX[0], kCornerZ[0]));
        h01 = cell_corner_height(corners[1], own_corner_cell(kCornerX[1], kCornerZ[1]));
        h11 = cell_corner_height(corners[2], own_corner_cell(kCornerX[2], kCornerZ[2]));
        h10 = cell_corner_height(corners[3], own_corner_cell(kCornerX[3], kCornerZ[3]));
    }

    // FluidRenderer's 0.001-block insets: a drawn top sits 0.001 below its
    // corners (the sides follow), a drawn bottom 0.001 above the floor, and
    // every side 0.001 inside the cell. No fluid face is then coplanar with
    // the block face beside it (glass beside the fluid).
    constexpr float kInset = 0.001f * kCell;
    const float floor = bottom_exposed ? kInset : 0.0f;

    // Top surface, unless the same fluid caps the cell or, at full height
    // on every corner, an occluding block does (isFaceOccludedByNeighbor).
    const bool top_capped = std::min({h00, h01, h11, h10}) >= 1.0f && occludes_at(x, y + 1, z);
    if (!fluid_above && !top_capped) {
        h00 -= 0.001f;
        h01 -= 0.001f;
        h11 -= 0.001f;
        h10 -= 0.001f;
        const std::array<std::array<float, 3>, 4> positions = {{
            {0.0f, h00 * kCell, 0.0f},
            {0.0f, h01 * kCell, kCell},
            {kCell, h11 * kCell, kCell},
            {kCell, h10 * kCell, 0.0f}}};
        // FluidRenderer: a level surface shows the still sprite whole; one
        // that flows, the flowing sprite's centre half, turned so that it
        // runs along the flow.
        const std::array<float, 3> flow = fluid_flow(x, y, z, cell, fluid_at, occludes_at, solid_at);
        const bool level = flow[0] == 0.0f && flow[2] == 0.0f;
        std::array<std::array<float, 2>, 4> uvs = {{
            {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}}};
        if (!level) {
            const float angle = std::atan2(flow[2], flow[0]) - 3.14159265f / 2.0f;
            const float s = std::sin(angle) * 0.25f;
            const float c = std::cos(angle) * 0.25f;
            uvs = {{
                {0.5f + (-c - s), 0.5f + (-c + s)},
                {0.5f + (-c + s), 0.5f + (c + s)},
                {0.5f + (c + s), 0.5f + (c - s)},
                {0.5f + (c - s), 0.5f + (-c - s)}}};
        }
        if (kind == FluidKind::Water) {
            // Water's texture is never read: its UVs hold its surface's slope
            // at each corner, which every quad that meets there shares, and
            // the trace shades it by that in place of each triangle's own
            // tilt (scene/world_rt_material_layout.h).
            for (std::size_t k = 0; k < uvs.size(); ++k) {
                const std::array<float, 2> slope = corner_slope(corners[k]);
                uvs[k] = {scene::world_rt_water_slope_uv(slope[0]), scene::world_rt_water_slope_uv(slope[1])};
            }
        }
        out.push_back(make_quad(kind, level ? still_texture(kind) : flow_texture(kind), positions, uvs,
                                {0.0f, 1.0f, 0.0f}, CubeFace::Up));
        // And its material the way it flows at each corner, which every quad
        // that meets there shares: the trace carries its waves along it
        // (scene/world_rt_material_layout.h).
        if (kind == FluidKind::Water) {
            for (std::size_t k = 0; k < corners.size(); ++k) {
                const std::array<float, 2> way = corner_flow(corners[k]);
                out.back().fluid_kind |= scene::world_rt_water_corner_code(
                    static_cast<int>(k), scene::world_rt_water_flow_code(way[0], way[1]));
            }
        }
    }

    // Bottom, only when exposed.
    if (bottom_exposed) {
        const auto bottom = [&](float x0, float x1, float z0, float z1) {
            const std::array<std::array<float, 3>, 4> positions = {{
                {x0 * kCell, floor, z0 * kCell},
                {x1 * kCell, floor, z0 * kCell},
                {x1 * kCell, floor, z1 * kCell},
                {x0 * kCell, floor, z1 * kCell}}};
            // Water's, level, of slope 0 (as its top's).
            const float level = scene::world_rt_water_slope_uv(0.0f);
            const std::array<std::array<float, 2>, 4> uvs = kind == FluidKind::Water
                ? std::array<std::array<float, 2>, 4>{{{level, level}, {level, level}, {level, level}, {level, level}}}
                : std::array<std::array<float, 2>, 4>{{{x0, z0}, {x1, z0}, {x1, z1}, {x0, z1}}};
            out.push_back(make_quad(kind, still_texture(kind), positions, uvs, {0.0f, -1.0f, 0.0f}, CubeFace::Down));
        };
        if (const auto* rows = cover_of(0, -1, 0, CubeFace::Up)) {
            for (const BareRectangle& bare : bare_rectangles(*rows)) {
                bottom(static_cast<float>(bare.a0) / 16.0f, static_cast<float>(bare.a1) / 16.0f,
                       static_cast<float>(bare.b0) / 16.0f, static_cast<float>(bare.b1) / 16.0f);
            }
        } else {
            bottom(0.0f, 1.0f, 0.0f, 1.0f);
        }
    }

    // Exposed side faces. The top edge follows the two corner heights on that
    // side. FluidRenderer draws them with the flowing sprite's top left
    // quarter, the fluid filling its bottom (v 0.5) up to (1 - height) / 2.
    // A piece of the side, from t0 to t1 of the way from bottom0 to bottom1, up from
    // `low` to the top edge or `high` (in the cell's model units).
    // A water side's corners also carry how much of the water about them
    // falls (scene/world_rt_material_layout.h): `fall` is the share at the
    // face's own corners, in its quad's order (from bottom0 up, then from
    // bottom1's top down), bilinear between them.
    auto side_piece = [&](CubeFace face, const std::array<float, 3>& normal,
                          const std::array<float, 3>& bottom0, const std::array<float, 3>& bottom1,
                          float height0, float height1, float t0, float t1, float low, float high,
                          const std::array<float, 4>& fall) {
        const auto along = [&](float t, float at_y) {
            return std::array<float, 3>{bottom0[0] + (bottom1[0] - bottom0[0]) * t, at_y,
                                        bottom0[2] + (bottom1[2] - bottom0[2]) * t};
        };
        const float top0 = std::min(high, (height0 + (height1 - height0) * t0) * kCell);
        const float top1 = std::min(high, (height0 + (height1 - height0) * t1) * kCell);
        if (top0 <= low && top1 <= low) {
            return;
        }
        const float edge0 = std::max(top0, low);
        const float edge1 = std::max(top1, low);
        const std::array<std::array<float, 3>, 4> positions = {{
            along(t0, low), along(t0, edge0), along(t1, edge1), along(t1, low)}};
        const float v_low = (1.0f - low / kCell) * 0.5f;
        const std::array<std::array<float, 2>, 4> uvs = {{
            {t0 * 0.5f, v_low}, {t0 * 0.5f, (1.0f - edge0 / kCell) * 0.5f},
            {t1 * 0.5f, (1.0f - edge1 / kCell) * 0.5f}, {t1 * 0.5f, v_low}}};
        out.push_back(make_quad(kind, flow_texture(kind), positions, uvs, normal, face));
        if (kind == FluidKind::Water) {
            for (std::size_t k = 0; k < positions.size(); ++k) {
                const float t = k < 2 ? t0 : t1;
                const float v = positions[k][1] / kCell;
                const float share = (fall[0] * (1.0f - t) + fall[3] * t) * (1.0f - v) + (fall[1] * (1.0f - t) + fall[2] * t) * v;
                out.back().fluid_kind |= scene::world_rt_water_corner_code(
                    static_cast<int>(k), static_cast<std::int32_t>(std::lround(share * 127.0f)));
            }
        }
    };
    // `rows` is what the neighbour's face across it covers, its squares running the
    // other way from bottom0 to bottom1 where `reversed`.
    auto side_quad = [&](CubeFace face, const std::array<float, 3>& normal,
                         const std::array<float, 3>& bottom0, const std::array<float, 3>& bottom1,
                         float height0, float height1, const std::array<std::uint16_t, 16>* rows, bool reversed) {
        // The face's corners' shares of falling water, from bottom0's
        // bottom and top to bottom1's top and bottom: the cell beside each
        // corner lies a step from bottom0 back toward it, or from bottom1 on.
        std::array<float, 4> fall{};
        if (kind == FluidKind::Water) {
            const int along_x = (bottom1[0] > bottom0[0]) - (bottom1[0] < bottom0[0]);
            const int along_z = (bottom1[2] > bottom0[2]) - (bottom1[2] < bottom0[2]);
            constexpr int kAlong[4] = {-1, -1, +1, +1};
            constexpr int kUp[4] = {-1, +1, +1, -1};
            for (std::size_t k = 0; k < fall.size(); ++k) {
                fall[k] = side_corner_fall(x, y, z, cell, kAlong[k] * along_x, kAlong[k] * along_z, kUp[k], fluid_at);
            }
        }
        if (rows == nullptr) {
            side_piece(face, normal, bottom0, bottom1, height0, height1, 0.0f, 1.0f, floor, kCell, fall);
            return;
        }
        for (const BareRectangle& bare : bare_rectangles(*rows)) {
            const int from = reversed ? 16 - bare.a1 : bare.a0;
            const int to = reversed ? 16 - bare.a0 : bare.a1;
            side_piece(face, normal, bottom0, bottom1, height0, height1,
                       static_cast<float>(from) / 16.0f, static_cast<float>(to) / 16.0f,
                       std::max(floor, static_cast<float>(bare.b0) * kCell / 16.0f),
                       static_cast<float>(bare.b1) * kCell / 16.0f, fall);
        }
    };
    const float lo = kInset;
    const float hi = kCell - kInset;
    if (north_exposed) {  // z=0
        side_quad(CubeFace::North, {0.0f, 0.0f, -1.0f}, {0.0f, floor, lo}, {kCell, floor, lo}, h00, h10,
                  cover_of(0, 0, -1, CubeFace::South), false);
    }
    if (south_exposed) {  // z=16
        side_quad(CubeFace::South, {0.0f, 0.0f, 1.0f}, {kCell, floor, hi}, {0.0f, floor, hi}, h11, h01,
                  cover_of(0, 0, 1, CubeFace::North), true);
    }
    if (west_exposed) {  // x=0
        side_quad(CubeFace::West, {-1.0f, 0.0f, 0.0f}, {lo, floor, kCell}, {lo, floor, 0.0f}, h01, h00,
                  cover_of(-1, 0, 0, CubeFace::East), true);
    }
    if (east_exposed) {  // x=16
        side_quad(CubeFace::East, {1.0f, 0.0f, 0.0f}, {hi, floor, 0.0f}, {hi, floor, kCell}, h10, h11,
                  cover_of(1, 0, 0, CubeFace::West), false);
    }
}

}  // namespace renderer::mesh
