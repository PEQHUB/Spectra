#include "mesh/section_mesher.h"
#include "mesh/block_render_resolver.h"
#include "mesh/section_neighbor_context.h"
#include "r2/r2_packet.h"
#include "scene/native_asset_mesh_table.h"
#include "texture_pack_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using renderer::asset::ModelSource;
using renderer::asset::ModelApplication;
using renderer::mesh::BlockModelResolver;
using renderer::mesh::SectionMesh;
using renderer::mesh::boundary_block_state;
using renderer::mesh::mesh_section;
using renderer::scene::NativeAssetMeshTableBuildInput;
using renderer::scene::build_native_asset_mesh_table;
using renderer::seam::BlockStateEntry;
using renderer::seam::DecodedBlockStateRegistry;
using renderer::seam::DecodedSection;

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

constexpr std::uint32_t AIR_ID = 0;
constexpr std::uint32_t STONE_ID = 1000;
constexpr std::uint32_t MULTIPART_ID = 1001;
constexpr std::uint32_t ROTATED_ID = 1002;
constexpr std::uint32_t PARTIAL_ID = 1003;
constexpr std::uint32_t VINE_PANE_ID = 1004;
constexpr std::uint32_t REDSTONE_OVERLAY_ID = 1005;
constexpr std::uint32_t WATERLOGGED_PANE_ID = 1006;
constexpr std::uint32_t WEIGHTED_CUBE_ID = 1007;
constexpr std::uint32_t LAYERED_CUBE_ID = 1008;
constexpr std::uint32_t LAYER_TEST_WATER_ID = 1009;
constexpr std::uint32_t TABLE_AIR_ID = 2000;
constexpr std::uint32_t TABLE_STONE_ID = 2001;
constexpr std::uint32_t TABLE_OCCLUDER_ID = 2002;
constexpr std::uint32_t TABLE_WEIGHTED_CUBE_ID = 2003;
constexpr std::uint32_t TABLE_SLAB_ID = 2004;
constexpr std::uint32_t TABLE_SEE_THROUGH_SLAB_ID = 2005;
constexpr std::uint32_t TABLE_WATER_ID = 2006;

// A full-cube model chain so each block has 6 cullface'd faces.
ModelSource make_source() {
    static const std::map<std::string, std::string> models = {
        {"block/block", R"({})"},
        {"block/cube", R"({"parent":"block/block","elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#all","cullface":"down"},"up":{"texture":"#all","cullface":"up"},
            "north":{"texture":"#all","cullface":"north"},"south":{"texture":"#all","cullface":"south"},
            "west":{"texture":"#all","cullface":"west"},"east":{"texture":"#all","cullface":"east"}}}]})"},
        {"block/stone", R"({"parent":"block/cube","textures":{"all":"minecraft:block/stone"}})"},
        {"block/layered_cube", R"({"parent":"block/block","textures":{"all":"minecraft:block/dirt","layer":"minecraft:block/stone"},"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#all","cullface":"down"},"up":{"texture":"#all","cullface":"up"},
            "north":{"texture":"#all","cullface":"north"},"south":{"texture":"#all","cullface":"south"},
            "west":{"texture":"#all","cullface":"west"},"east":{"texture":"#all","cullface":"east"}}},
            {"from":[0,0,0],"to":[16,16,16],"faces":{
            "north":{"texture":"#layer","cullface":"north"},"south":{"texture":"#layer","cullface":"south"},
            "west":{"texture":"#layer","cullface":"west"},"east":{"texture":"#layer","cullface":"east"}}}]})"},
        {"block/bottom_half", R"({"parent":"block/block","textures":{"all":"minecraft:block/stone"},"elements":[{"from":[0,0,0],"to":[16,8,16],"faces":{
            "down":{"texture":"#all","cullface":"down"},"up":{"texture":"#all"},
            "north":{"texture":"#all","cullface":"north"},"south":{"texture":"#all","cullface":"south"},
            "west":{"texture":"#all","cullface":"west"},"east":{"texture":"#all","cullface":"east"}}}]})"},
        {"block/half_north", R"({"parent":"block/block","textures":{"all":"minecraft:block/stone"},"elements":[{"from":[0,0,0],"to":[16,16,8],"faces":{
            "down":{"texture":"#all","cullface":"down"},"up":{"texture":"#all","cullface":"up"},
            "north":{"texture":"#all","cullface":"north"},"south":{"texture":"#all","cullface":"south"},
            "west":{"texture":"#all","cullface":"west"},"east":{"texture":"#all","cullface":"east"}}}]})"},
        {"block/vine_pane_test", R"({"parent":"block/block","textures":{"all":"minecraft:block/vine"},"elements":[{"from":[0,0,16],"to":[16,16,16],"faces":{
            "north":{"texture":"#all"},"south":{"texture":"#all"}}}]})"},
        {"block/redstone_overlay_test", R"({"parent":"block/block","textures":{"all":"minecraft:block/redstone_dust_line0"},"elements":[{"from":[0,16,0],"to":[16,16,16],"faces":{
            "up":{"texture":"#all"}}}]})"},
    };
    return [](const std::string& id) -> std::optional<std::string> {
        const auto it = models.find(id);
        if (it == models.end()) return std::nullopt;
        return it->second;
    };
}

BlockModelResolver make_resolver() {
    return [](std::uint32_t id) -> std::optional<std::vector<ModelApplication>> {
        if (id == STONE_ID) return std::vector<ModelApplication>{{"block/stone", 0, 0, false}};
        if (id == MULTIPART_ID) {
            return std::vector<ModelApplication>{
                {"block/stone", 0, 0, false},
                {"block/stone", 0, 90, true},
            };
        }
        if (id == ROTATED_ID) return std::vector<ModelApplication>{{"block/half_north", 0, 90, false}};
        if (id == PARTIAL_ID) return std::vector<ModelApplication>{{"block/half_north", 0, 0, false}};
        if (id == LAYERED_CUBE_ID) return std::vector<ModelApplication>{{"block/layered_cube", 0, 0, false}};
        if (id == VINE_PANE_ID) return std::vector<ModelApplication>{{"block/vine_pane_test", 0, 0, false}};
        if (id == WATERLOGGED_PANE_ID) {
            return std::vector<ModelApplication>{{"block/vine_pane_test", 0, 0, false}};
        }
        if (id == REDSTONE_OVERLAY_ID) {
            return std::vector<ModelApplication>{{"block/redstone_overlay_test", 0, 0, false}};
        }
        if (id == WEIGHTED_CUBE_ID) {
            return std::vector<ModelApplication>{
                {"block/stone", 0, 0, false, 1, 1, 2},
                {"block/stone", 0, 90, false, 1, 1, 2},
            };
        }
        return std::nullopt;  // air / unknown
    };
}

DecodedBlockStateRegistry make_table_registry() {
    DecodedBlockStateRegistry registry;
    registry.registry_generation = 17;
    registry.base_state_id = TABLE_AIR_ID;
    registry.entries = {
        BlockStateEntry{"minecraft:air", "", R2_BLOCKSTATE_FLAG_AIR},
        BlockStateEntry{"minecraft:stone", "", 0},
        BlockStateEntry{"minecraft:occluder", "", 0},
        BlockStateEntry{"minecraft:weighted_cube", "", 0},
        BlockStateEntry{"minecraft:slab", "", R2_BLOCKSTATE_FLAG_NOT_OCCLUDING | R2_BLOCKSTATE_FLAG_CAN_OCCLUDE},
        BlockStateEntry{"minecraft:see_through_slab", "", R2_BLOCKSTATE_FLAG_NOT_OCCLUDING},
        BlockStateEntry{"minecraft:water", "", R2_BLOCKSTATE_FLAG_INVISIBLE | R2_BLOCKSTATE_FLAG_FLUID},
    };
    return registry;
}

renderer::mesh::BlockStatesSource make_table_blockstates_source() {
    return [](const std::string& name) -> std::optional<std::string> {
        if (name == "minecraft:stone" || name == "minecraft:occluder") {
            return R"({"variants":{"":{"model":"block/stone"}}})";
        }
        if (name == "minecraft:slab" || name == "minecraft:see_through_slab") {
            return R"({"variants":{"":{"model":"block/bottom_half"}}})";
        }
        if (name == "minecraft:weighted_cube") {
            return R"({"variants":{"": [
                {"model":"block/stone"},
                {"model":"block/stone","y":90}
            ]}})";
        }
        return std::nullopt;
    };
}

int cell_index(int x, int y, int z) { return (y << 8) | (z << 4) | x; }

// Section with palette [air, stone]; all cells air unless set to stone.
DecodedSection make_section() {
    DecodedSection s;
    s.block_palette = {AIR_ID, STONE_ID};
    s.block_indices.assign(4096, 0);  // all air
    return s;
}

DecodedSection make_section_for(std::uint32_t block_state_id) {
    DecodedSection s;
    s.block_palette = {AIR_ID, block_state_id};
    s.block_indices.assign(4096, 0);
    return s;
}

void set_stone(DecodedSection& s, int x, int y, int z) {
    s.block_indices[static_cast<std::size_t>(cell_index(x, y, z))] = 1;  // palette index of stone
}

void set_present(DecodedSection& s, int x, int y, int z) {
    s.block_indices[static_cast<std::size_t>(cell_index(x, y, z))] = 1;
}

void set_neighbor(DecodedSection& s, int face, int a, int b, std::uint32_t block_state_id) {
    auto& neighbor = s.neighbor_faces[static_cast<std::size_t>(face)];
    neighbor.present = true;
    if (neighbor.block_state_ids.empty()) {
        neighbor.block_state_ids.assign(256, AIR_ID);
    }
    neighbor.block_state_ids[static_cast<std::size_t>((a << 4) | b)] = block_state_id;
}

}  // namespace

int main() {
    const ModelSource source = make_source();
    const BlockModelResolver resolver = make_resolver();

    // The final native asset table path feeds section meshing from generation-scoped,
    // already-baked entries. A resolver that would render nothing must not be consulted.
    {
        const DecodedBlockStateRegistry table_registry = make_table_registry();
        const auto table =
            build_native_asset_mesh_table(
                NativeAssetMeshTableBuildInput{
                    table_registry.registry_generation,
                    31,
                    &table_registry,
                    {TABLE_AIR_ID, TABLE_STONE_ID},
                    make_table_blockstates_source(),
                    source});
        DecodedSection s;
        s.block_palette = {TABLE_AIR_ID, TABLE_STONE_ID};
        s.block_indices.assign(4096, 0);
        s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;
        int resolver_calls = 0;
        const BlockModelResolver poison_resolver =
            [&resolver_calls](std::uint32_t) -> std::optional<std::vector<ModelApplication>> {
                ++resolver_calls;
                return std::nullopt;
            };

        const SectionMesh m =
            mesh_section(
                s,
                poison_resolver,
                source,
                renderer::mesh::FluidResolver{},
                nullptr,
                &table);
        check(m.quads.size() == 6, "native asset table: section meshes from prepared table entries");
        check(resolver_calls == 0, "native asset table: palette mesh path does not call resolver");
    }

    // Boundary occlusion from the native asset table, without resolver lookups. The engine's
    // facts decide it: glass hides no face and skips faces against glass that skips back.
    {
        DecodedBlockStateRegistry table_registry = make_table_registry();
        const auto table_for = [&](std::uint64_t generation) {
            return build_native_asset_mesh_table(NativeAssetMeshTableBuildInput{
                table_registry.registry_generation, generation, &table_registry,
                {TABLE_AIR_ID, TABLE_STONE_ID, TABLE_OCCLUDER_ID}, make_table_blockstates_source(), source});
        };
        DecodedSection s;
        s.block_palette = {TABLE_AIR_ID, TABLE_STONE_ID, TABLE_OCCLUDER_ID};
        s.block_indices.assign(4096, 0);
        s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;
        set_neighbor(s, 4, 0, 0, TABLE_OCCLUDER_ID);
        int resolver_calls = 0;
        const BlockModelResolver poison_resolver =
            [&resolver_calls](std::uint32_t) -> std::optional<std::vector<ModelApplication>> {
                ++resolver_calls;
                return std::nullopt;
            };
        const auto quads = [&](const renderer::scene::NativeAssetMeshTable& table) {
            return mesh_section(s, poison_resolver, source, renderer::mesh::FluidResolver{}, nullptr, &table).quads.size();
        };
        check(quads(table_for(32)) == 5, "native asset table: boundary occluder hides one face");
        table_registry.entries[2].flags = R2_BLOCKSTATE_FLAG_NOT_OCCLUDING | R2_BLOCKSTATE_SKIP_OWN_MASK;
        s.block_indices[static_cast<std::size_t>(cell_index(1, 0, 0))] = 2;  // glass, glass east of the stone
        s.block_indices[static_cast<std::size_t>(cell_index(2, 0, 0))] = 2;
        check(quads(table_for(34)) == 6 + 4 + 5, "glass hides no stone face and skips the glass beside it");
        table_registry.entries[2].flags &= ~(1u << (R2_BLOCKSTATE_SKIP_OWN_SHIFT + 4));  // a pane open to the west
        check(quads(table_for(36)) == 6 + 5 + 6, "a side is skipped only when the neighbour skips back");
        check(resolver_calls == 0, "native asset table: boundary occlusion does not call resolver");
    }

    // Connected textures in the mesher (asset/ctm_rules.h): a ctm rule over a
    // row of stone reads the neighbours from the section and its halo, so the
    // row's west end joins the stone beyond the section; an overlay takes
    // its tintBlock's colour (spruce leaves' fixed one) on every face.
    {
        const renderer::tests::TexturePackFixture pack;
        const auto rule = [&pack](const std::string& folder, const std::string& properties, int count) {
            const std::string base = "assets/minecraft/optifine/ctm/" + folder + "/";
            pack.file(base + folder + ".properties", std::vector<std::uint8_t>(properties.begin(), properties.end()));
            for (int i = 0; i < count; ++i) {
                pack.png(base + std::to_string(i) + ".png", 2, 2, std::vector<std::uint32_t>(4, 0xFF808080u));
            }
        };
        rule("stone", "method=ctm\nmatchBlocks=stone\ntiles=0-46\n", 47);
        rule("occluder", "method=overlay_fixed\nmatchBlocks=occluder\ntiles=0\ntintIndex=0\ntintBlock=spruce_leaves\n", 1);
        const auto tile = [](const std::string& folder, int i) {
            return renderer::asset::intern_texture(
                "minecraft:continuity_reserved/ctm/" + folder + "/" + std::to_string(i));
        };
        DecodedBlockStateRegistry table_registry = make_table_registry();
        table_registry.entries.push_back(BlockStateEntry{"minecraft:spruce_leaves", "", 0});
        NativeAssetMeshTableBuildInput input{table_registry.registry_generation, 38, &table_registry,
            {TABLE_AIR_ID, TABLE_STONE_ID, TABLE_OCCLUDER_ID}, make_table_blockstates_source(), source};
        input.ctm_rules = renderer::asset::CtmRules::load(*pack.packs());
        const auto table = build_native_asset_mesh_table(input);
        DecodedSection s;
        s.block_palette = {TABLE_AIR_ID, TABLE_STONE_ID, TABLE_OCCLUDER_ID};
        s.block_indices.assign(4096, 0);
        for (int x = 0; x < 3; ++x) {
            s.block_indices[static_cast<std::size_t>(cell_index(x, 0, 0))] = 1;
        }
        set_neighbor(s, 4, 0, 0, TABLE_STONE_ID);  // west of (0, 0, 0)
        s.block_indices[static_cast<std::size_t>(cell_index(8, 8, 8))] = 2;
        const SectionMesh m = mesh_section(s, resolver, source, renderer::mesh::FluidResolver{}, nullptr, &table);
        // The texture of the up face over cell (x, 0, 0).
        const auto up = [&m](int x) {
            for (const auto& q : m.quads) {
                const float west = std::min({q.vertices[0].position[0], q.vertices[1].position[0],
                    q.vertices[2].position[0], q.vertices[3].position[0]});
                if (q.normal[1] > 0.5f && std::abs(q.vertices[0].position[1] - 1.0f) < 1.0e-3f
                    && std::abs(west - static_cast<float>(x)) < 1.0e-3f) {
                    return q.texture;
                }
            }
            return renderer::asset::kNoTexture;
        };
        check(up(0) == tile("stone", 2) && up(1) == tile("stone", 2) && up(2) == tile("stone", 3),
              "ctm in the mesher: a row's west end joins the stone in the halo");
        std::size_t tinted = 0;
        for (const auto& q : m.quads) {
            tinted += q.texture == tile("occluder", 0) && q.tint_color == 0x619961 ? 1u : 0u;
        }
        check(tinted == 6, "ctm in the mesher: an overlay over each face, tinted by its tintBlock");
    }

    // air-only -> nothing
    {
        const DecodedSection s = make_section();
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.empty(), "air-only section emits no quads");
    }

    // single block -> all 6 faces (3 air neighbors + 3 section boundaries)
    {
        DecodedSection s = make_section();
        set_stone(s, 0, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 6, "single block emits 6 faces");
    }

    // two adjacent blocks -> shared face pair culled (6+6-2 = 10)
    {
        DecodedSection s = make_section();
        set_stone(s, 0, 0, 0);
        set_stone(s, 1, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 10, "two adjacent blocks cull the shared face pair");
    }

    // full section -> only the outer shell (6 * 16 * 16 = 1536)
    {
        DecodedSection s = make_section();
        s.block_indices.assign(4096, 1);  // all stone
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 1536, "full section emits only the 1536-face shell");
    }

    // A full cube with a layer over its sides (grass_block): the 6 faces and 4
    // layers of each of the shell's blocks' outer sides, no more.
    {
        DecodedSection s = make_section_for(LAYERED_CUBE_ID);
        s.block_indices.assign(4096, 1);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 6 * 256 + 4 * 256, "a layered full cube hides the faces against it");
    }

    // Water beside it draws no face against it: a sheet of air between them would
    // turn the light coming down through the water back by total reflection.
    {
        DecodedSection s = make_section_for(LAYERED_CUBE_ID);
        s.block_palette.push_back(LAYER_TEST_WATER_ID);
        s.block_indices[static_cast<std::size_t>(cell_index(4, 4, 4))] = 1;
        s.block_indices[static_cast<std::size_t>(cell_index(5, 4, 4))] = 2;
        const renderer::mesh::FluidResolver fluid_resolver =
            [](std::uint32_t id) -> std::optional<renderer::mesh::FluidCell> {
                if (id == LAYER_TEST_WATER_ID) {
                    return renderer::mesh::FluidCell{renderer::mesh::FluidKind::Water, 0, true};
                }
                return std::nullopt;
            };
        const SectionMesh m = mesh_section(s, resolver, source, fluid_resolver, nullptr);
        check(m.quads.size() == (6 - 1) + (6 + 4), "water draws no face against a layered full cube");
    }

    // Minecraft 26.2 randomizes common opaque blocks through weighted model arrays.
    // When every alternative is a full cube, that state still occludes neighbors.
    {
        DecodedSection s = make_section_for(WEIGHTED_CUBE_ID);
        s.block_indices.assign(4096, 1);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 1536,
              "weighted full-cube section culls internal faces across all alternatives");
    }

    {
        const DecodedBlockStateRegistry table_registry = make_table_registry();
        const auto table = build_native_asset_mesh_table(
            NativeAssetMeshTableBuildInput{
                table_registry.registry_generation,
                33,
                &table_registry,
                {TABLE_WEIGHTED_CUBE_ID},
                make_table_blockstates_source(),
                source});
        const auto* weighted = table.lookup(TABLE_WEIGHTED_CUBE_ID);
        check(weighted != nullptr && weighted->renderable && weighted->occludes
                  && weighted->weighted_groups.size() == 1,
              "native asset table preserves full-cube occlusion for weighted alternatives");
    }

    // Water beside an opaque half cube draws its side only over it; beside a
    // see-through one, whole, as it lets light past.
    {
        const DecodedBlockStateRegistry table_registry = make_table_registry();
        const auto table = build_native_asset_mesh_table(
            NativeAssetMeshTableBuildInput{
                table_registry.registry_generation,
                35,
                &table_registry,
                {TABLE_AIR_ID, TABLE_SLAB_ID, TABLE_SEE_THROUGH_SLAB_ID, TABLE_WATER_ID},
                make_table_blockstates_source(),
                source});
        const renderer::mesh::FluidResolver fluid_resolver =
            [](std::uint32_t id) -> std::optional<renderer::mesh::FluidCell> {
                if (id == TABLE_WATER_ID) {
                    return renderer::mesh::FluidCell{renderer::mesh::FluidKind::Water, 0, true};
                }
                return std::nullopt;
            };
        const auto lowest_west_side = [&](std::uint32_t neighbour) {
            DecodedSection s;
            s.block_palette = {TABLE_AIR_ID, neighbour, TABLE_WATER_ID};
            s.block_indices.assign(4096, 0);
            s.block_indices[static_cast<std::size_t>(cell_index(4, 4, 4))] = 1;
            s.block_indices[static_cast<std::size_t>(cell_index(5, 4, 4))] = 2;
            float low = 16.0f;  // in blocks from the section's floor
            for (const auto& q : mesh_section(s, resolver, source, fluid_resolver, nullptr, &table).quads) {
                if (renderer::asset::texture_id(q.texture) == "minecraft:block/water_flow" && q.normal[0] == -1.0f) {
                    for (const auto& vertex : q.vertices) {
                        low = std::min(low, vertex.position[1]);
                    }
                }
            }
            return low;
        };
        check(std::abs(lowest_west_side(TABLE_SLAB_ID) - 4.5f) < 1e-3f, "water's side starts at an opaque slab's top");
        check(std::abs(lowest_west_side(TABLE_SEE_THROUGH_SLAB_ID) - 4.0f) < 0.01f, "beside a see-through one it stays whole");
    }

    // boundary faces cull against an adjacent section only when the neighbor is an exact full cube.
    {
        DecodedSection s = make_section();
        set_stone(s, 0, 0, 0);
        set_neighbor(s, 4, 0, 0, STONE_ID);  // west face slice uses (y,z)
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 5, "cross-section full cube neighbor culls boundary face");
    }

    // Partial cross-section neighbors do not occlude; this prevents seams from becoming holes.
    {
        DecodedSection s = make_section();
        set_stone(s, 0, 0, 0);
        set_neighbor(s, 4, 0, 0, PARTIAL_ID);  // west face slice uses (y,z)
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 6, "cross-section partial neighbor does not cull boundary face");
    }

    // Boundary lookup reads the halo one step out: a face slice, an edge row or a
    // corner cell. Absent or short neighbor data is no block; the edge stays visible.
    {
        DecodedSection s = make_section();
        check(!boundary_block_state(s, 1, 2, 3).has_value(),
              "boundary context: in-section lookup is not a boundary neighbor");
        check(!boundary_block_state(s, -1, 2, 3).has_value(),
              "boundary context: absent face slice is explicit");
        set_neighbor(s, 4, 2, 3, STONE_ID);  // west face slice uses (y,z)
        check(boundary_block_state(s, -1, 2, 3) == STONE_ID,
              "boundary context: present face slice resolves the matching block state");

        DecodedSection malformed = make_section();
        malformed.neighbor_faces[4].present = true;
        malformed.neighbor_faces[4].block_state_ids.assign(1, STONE_ID);
        check(!boundary_block_state(malformed, -1, 1, 0).has_value(),
              "boundary context: short face slice is malformed, not opaque");
    }

    {
        DecodedSection s = make_section();
        set_stone(s, 0, 1, 0);
        s.neighbor_faces[4].present = true;  // west slice is too short for (y=1,z=0).
        s.neighbor_faces[4].block_state_ids.assign(1, STONE_ID);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 6, "malformed boundary slice keeps the section face visible");
    }

    // multipart states emit every selected model application, not just the first.
    {
        DecodedSection s = make_section_for(MULTIPART_ID);
        set_stone(s, 0, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 12, "multipart: two full-cube applications emit 12 faces");
    }

    // Partial models are not opaque full cubes; keep their neighbor faces instead of hiding holes.
    {
        DecodedSection s = make_section_for(PARTIAL_ID);
        set_stone(s, 0, 0, 0);
        set_stone(s, 1, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 12, "partial: adjacent non-full cubes do not cull each other");
    }

    // Cutout-style flat cards are geometry, but they are not opaque full cubes.
    // TODO(native asset parity): replace these synthetic pane/overlay models with selected-pack
    // short_grass/vine/redstone blockstate fixtures once production model discovery is ready.
    {
        DecodedSection s = make_section_for(VINE_PANE_ID);
        set_present(s, 0, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 2, "vine pane: two flat card faces emit");
        for (const auto& q : m.quads) {
            check(!q.cullface.has_value(), "vine pane: flat cards carry no cullface");
            for (const auto& v : q.vertices) {
                check(v.position[2] > 0.999f && v.position[2] < 1.001f,
                      "vine pane: placed on the block south boundary");
            }
        }
    }

    {
        DecodedSection s;
        s.block_palette = {AIR_ID, VINE_PANE_ID, STONE_ID};
        s.block_indices.assign(4096, 0);
        s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;
        s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 1))] = 2;
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 8, "vine pane: adjacent full cube keeps its face behind cutout card");
    }

    {
        DecodedSection s = make_section_for(REDSTONE_OVERLAY_ID);
        set_present(s, 0, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 1, "redstone overlay: one flat top card emits");
        check(!m.quads.empty() && !m.quads[0].cullface.has_value(),
              "redstone overlay: flat card carries no cullface");
    }

    {
        DecodedSection s = make_section_for(WATERLOGGED_PANE_ID);
        set_present(s, 0, 0, 0);
        const renderer::mesh::FluidResolver fluid_resolver =
            [](std::uint32_t id) -> std::optional<renderer::mesh::FluidCell> {
                if (id == WATERLOGGED_PANE_ID) {
                    return renderer::mesh::FluidCell{
                        renderer::mesh::FluidKind::Water,
                        0,
                        false};
                }
                return std::nullopt;
            };
        const SectionMesh m = mesh_section(
            s,
            resolver,
            source,
            fluid_resolver,
            nullptr);
        int water_quads = 0;
        int model_quads = 0;
        for (const auto& q : m.quads) {
            if (renderer::asset::texture_id(q.texture) == "minecraft:block/water_still"
                || renderer::asset::texture_id(q.texture) == "minecraft:block/water_flow") {
                ++water_quads;
            } else if (renderer::asset::texture_id(q.texture) == "minecraft:block/vine") {
                ++model_quads;
            }
        }
        check(m.quads.size() == 8, "waterlogged pane: water and block model both emit");
        check(water_quads == 6, "waterlogged pane: source water emits all exposed faces");
        check(model_quads == 2, "waterlogged pane: authored pane card remains");
        // A lake of sources stays flat (8/9, not 0.86) across a section corner: the halo holds the diagonal.
        set_neighbor(s, 4, 0, 0, WATERLOGGED_PANE_ID);  // west (y 0, z 0)
        set_neighbor(s, 2, 0, 0, WATERLOGGED_PANE_ID);  // north (y 0, x 0)
        s.neighbor_edges[4] = {true, {WATERLOGGED_PANE_ID, AIR_ID}};  // low x, low z: y 0 and 1
        float corner = 0.0f;  // the top's vertex 0 is (0, h00, 0)
        for (const auto& q : mesh_section(s, resolver, source, fluid_resolver, nullptr).quads) {
            corner = q.normal[1] == 1.0f ? q.vertices[0].position[1] : corner;
        }
        check(std::abs(corner - (8.0f / 9.0f - 0.001f)) < 1e-4f, "lake corner across a section corner stays flat");
    }

    {
        DecodedSection s;
        s.block_palette = {AIR_ID, REDSTONE_OVERLAY_ID, STONE_ID};
        s.block_indices.assign(4096, 0);
        s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;
        s.block_indices[static_cast<std::size_t>(cell_index(0, 1, 0))] = 2;
        const SectionMesh m = mesh_section(s, resolver, source);
        check(m.quads.size() == 7, "redstone overlay: full cube above is not culled by flat cutout card");
    }

    // blockstates y-rotation is applied before block placement.
    {
        DecodedSection s = make_section_for(ROTATED_ID);
        set_stone(s, 0, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        bool saw_rotated_half = false;
        for (const auto& q : m.quads) {
            for (const auto& v : q.vertices) {
                if (v.position[0] > 0.499f && v.position[0] < 0.501f) {
                    saw_rotated_half = true;
                }
            }
        }
        check(saw_rotated_half, "rotation: y=90 moves north half-cuboid to x=0.5 plane");
    }

    // translation: a block at x=2 has its west face on the x=2.0 plane
    {
        DecodedSection s = make_section();
        set_stone(s, 2, 0, 0);
        const SectionMesh m = mesh_section(s, resolver, source);
        bool found_west = false;
        for (const auto& q : m.quads) {
            if (q.cullface == renderer::asset::CubeFace::West) {
                found_west = true;
                for (int v = 0; v < 4; ++v) {
                    check(q.vertices[v].position[0] > 1.999f && q.vertices[v].position[0] < 2.001f,
                          "translation: west face at x=2.0");
                }
            }
        }
        check(found_west, "translation: west face present");
    }

    if (g_failures == 0) {
        std::printf("native_section_mesher_tests: all passed\n");
        return 0;
    }
    std::printf("native_section_mesher_tests: %d failure(s)\n", g_failures);
    return 1;
}
