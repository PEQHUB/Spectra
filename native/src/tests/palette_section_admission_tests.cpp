#include "mesh/palette_section_admission.h"

#include "asset/block_model.h"  // CubeFace / ModelSource
#include "asset/resource_pack_stack.h"
#include "material/black_body_emitters.h"
#include "mesh/block_render_resolver.h"
#include "scene/baked_section_geometry.h"
#include "scene/world_rt_material_layout.h"
#include "mesh/section_biome_tint.h"  // special_block_tint
#include "r2/r2_packet.h"

#include "texture_pack_fixture.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using renderer::asset::ModelSource;
using renderer::asset::ModelApplication;
using renderer::asset::ResourcePackLayer;
using renderer::asset::ResourcePackSource;
using renderer::asset::ResourcePackStack;
using renderer::asset::ResourceSourceKind;
using renderer::mesh::build_palette_section_admission;
using renderer::mesh::BlockModelResolver;
using renderer::mesh::BlockStatesSource;
using renderer::scene::NativeSectionAdmission;
using renderer::scene::TintColorSource;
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

constexpr std::uint32_t STONE_ID = 1000;
constexpr std::uint32_t REGISTRY_AIR_ID = 999;
constexpr std::uint32_t LAVA_ID = 1001;
constexpr std::uint32_t GRASS_ID = 1002;
constexpr std::uint32_t SHORT_GRASS_LEAF_TEXTURE_ID = 1003;
constexpr std::uint32_t VINE_PANE_ID = 1004;
constexpr int kWorldRtFlagLight = 32;
constexpr int kWorldRtFlagCutout = 4;

ModelSource make_model_source() {
    static const std::map<std::string, std::string> models = {
        {"block/block", R"({})"},
        {"block/cube", R"({"parent":"block/block","elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#all","cullface":"down"},"up":{"texture":"#all","cullface":"up"},
            "north":{"texture":"#all","cullface":"north"},"south":{"texture":"#all","cullface":"south"},
            "west":{"texture":"#all","cullface":"west"},"east":{"texture":"#all","cullface":"east"}}}]})"},
        {"block/stone", R"({"parent":"block/cube","textures":{"all":"minecraft:block/stone"}})"},
        {"block/lava_test", R"({"parent":"block/cube","textures":{"all":"minecraft:block/lava_still"}})"},
        {"block/tinted_cube", R"({"parent":"block/block","elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#all","cullface":"down","tintindex":0},
            "up":{"texture":"#all","cullface":"up","tintindex":0},
            "north":{"texture":"#all","cullface":"north","tintindex":0},
            "south":{"texture":"#all","cullface":"south","tintindex":0},
            "west":{"texture":"#all","cullface":"west","tintindex":0},
            "east":{"texture":"#all","cullface":"east","tintindex":0}}}],"textures":{"all":"minecraft:block/grass_block_top"}})"},
        {"block/leaf_textured_tinted_cube", R"({"parent":"block/block","elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#all","cullface":"down","tintindex":0},
            "up":{"texture":"#all","cullface":"up","tintindex":0},
            "north":{"texture":"#all","cullface":"north","tintindex":0},
            "south":{"texture":"#all","cullface":"south","tintindex":0},
            "west":{"texture":"#all","cullface":"west","tintindex":0},
            "east":{"texture":"#all","cullface":"east","tintindex":0}}}],"textures":{"all":"minecraft:block/oak_leaves"}})"},
        {"block/vine_pane_test", R"({"parent":"block/block","textures":{"all":"minecraft:block/vine"},"elements":[{"from":[0,0,16],"to":[16,16,16],"faces":{
            "north":{"texture":"#all"},"south":{"texture":"#all"}}}]})"},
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
        if (id == LAVA_ID) return std::vector<ModelApplication>{{"block/lava_test", 0, 0, false}};
        if (id == GRASS_ID) return std::vector<ModelApplication>{{"block/tinted_cube", 0, 0, false}};
        if (id == SHORT_GRASS_LEAF_TEXTURE_ID) {
            return std::vector<ModelApplication>{{"block/leaf_textured_tinted_cube", 0, 0, false}};
        }
        if (id == VINE_PANE_ID) return std::vector<ModelApplication>{{"block/vine_pane_test", 0, 0, false}};
        return std::nullopt;
    };
}

int cell_index(int x, int y, int z) { return (y << 8) | (z << 4) | x; }

DecodedSection one_stone_section(int sx, int sy, int sz) {
    DecodedSection s;
    s.key.dimensionIdHash = 0xABCD;
    s.key.sectionX = sx;
    s.key.sectionY = sy;
    s.key.sectionZ = sz;
    s.block_palette = {0u, STONE_ID};  // air, stone
    s.block_indices.assign(4096, 0);
    s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;  // stone at (0,0,0)
    return s;
}

DecodedSection all_registry_air_section(int sx, int sy, int sz) {
    DecodedSection s;
    s.key.dimensionIdHash = 0xABCD;
    s.key.sectionX = sx;
    s.key.sectionY = sy;
    s.key.sectionZ = sz;
    s.block_palette = {REGISTRY_AIR_ID};
    s.block_indices.assign(4096, 0);
    return s;
}

DecodedSection sealed_stone_section(int sx, int sy, int sz) {
    DecodedSection s;
    s.key.dimensionIdHash = 0xABCD;
    s.key.sectionX = sx;
    s.key.sectionY = sy;
    s.key.sectionZ = sz;
    s.block_palette = {STONE_ID};
    s.block_indices.assign(4096, 0);
    for (auto& face : s.neighbor_faces) {
        face.present = true;
        face.block_state_ids.assign(256, STONE_ID);
    }
    return s;
}

DecodedSection one_lava_section(int sx, int sy, int sz) {
    DecodedSection s;
    s.key.dimensionIdHash = 0xABCD;
    s.key.sectionX = sx;
    s.key.sectionY = sy;
    s.key.sectionZ = sz;
    s.block_palette = {0u, LAVA_ID};  // air, lava test cube
    s.block_indices.assign(4096, 0);
    s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;  // lava at (0,0,0)
    return s;
}

DecodedSection one_grass_section(int sx, int sy, int sz) {
    DecodedSection s;
    s.key.dimensionIdHash = 0xABCD;
    s.key.sectionX = sx;
    s.key.sectionY = sy;
    s.key.sectionZ = sz;
    s.block_palette = {0u, GRASS_ID};  // air, tinted grass test cube
    s.block_indices.assign(4096, 0);
    s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;
    return s;
}

DecodedSection one_short_grass_leaf_texture_section(int sx, int sy, int sz) {
    DecodedSection s;
    s.key.dimensionIdHash = 0xABCD;
    s.key.sectionX = sx;
    s.key.sectionY = sy;
    s.key.sectionZ = sz;
    s.block_palette = {0u, SHORT_GRASS_LEAF_TEXTURE_ID};
    s.block_indices.assign(4096, 0);
    s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;
    return s;
}

DecodedSection one_vine_pane_section(int sx, int sy, int sz) {
    DecodedSection s;
    s.key.dimensionIdHash = 0xABCD;
    s.key.sectionX = sx;
    s.key.sectionY = sy;
    s.key.sectionZ = sz;
    s.block_palette = {0u, VINE_PANE_ID};
    s.block_indices.assign(4096, 0);
    s.block_indices[static_cast<std::size_t>(cell_index(0, 0, 0))] = 1;
    return s;
}

void fill_grass_biome_tints(DecodedSection& s, std::uint32_t grass_rgb) {
    s.biome_tint_colors.assign(R2_SECTION_BIOME_TINT_COLOR_COUNT, 0xFFFFFFu);
    for (std::uint32_t cell = 0; cell < R2_SECTION_BIOME_COUNT; ++cell) {
        s.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT + R2_BIOME_TINT_GRASS] = grass_rgb;
    }
}

void fill_biome_tints(DecodedSection& s, std::uint32_t grass_rgb, std::uint32_t foliage_rgb) {
    s.biome_tint_colors.assign(R2_SECTION_BIOME_TINT_COLOR_COUNT, 0xFFFFFFu);
    for (std::uint32_t cell = 0; cell < R2_SECTION_BIOME_COUNT; ++cell) {
        const std::uint32_t base = cell * R2_BIOME_TINT_KIND_COUNT;
        s.biome_tint_colors[base + R2_BIOME_TINT_GRASS] = grass_rgb;
        s.biome_tint_colors[base + R2_BIOME_TINT_FOLIAGE] = foliage_rgb;
    }
}

DecodedBlockStateRegistry make_tint_registry() {
    DecodedBlockStateRegistry registry;
    registry.base_state_id = 0;
    registry.entries.assign(SHORT_GRASS_LEAF_TEXTURE_ID + 1,
        BlockStateEntry{"minecraft:air", "", R2_BLOCKSTATE_FLAG_AIR});
    registry.entries[STONE_ID] = {"minecraft:stone", "", 0};
    registry.entries[LAVA_ID] = {"minecraft:lava", "", R2_BLOCKSTATE_FLAG_INVISIBLE | R2_BLOCKSTATE_FLAG_FLUID,
        R2_FLUID_KIND_LAVA | (8u << R2_FLUID_AMOUNT_SHIFT) | R2_FLUID_SOURCE | R2_FLUID_REPLACE_MODEL};
    registry.entries[GRASS_ID] = {"minecraft:grass_block", "", 0};
    registry.entries[SHORT_GRASS_LEAF_TEXTURE_ID] = {"minecraft:short_grass", "", 0};
    return registry;
}

DecodedBlockStateRegistry make_air_stone_registry() {
    auto registry = make_tint_registry();
    registry.entries.resize(STONE_ID + 1);
    return registry;
}


}  // namespace

int run_test_suite() {
    const ModelSource source = make_model_source();
    const BlockModelResolver resolver = make_resolver();

    {
        auto s = all_registry_air_section(0, 4, 0);
        auto registry = make_air_stone_registry();
        const auto missing = static_cast<std::uint32_t>(registry.entries.size());
        registry.entries.push_back({"minecraft:jukebox", "", 0});
        s.block_palette = {REGISTRY_AIR_ID, STONE_ID, missing};
        s.block_indices[512] = 1;
        const auto definitions = [](const std::string& block) -> std::optional<std::string> {
            return block == "minecraft:stone" ? R"({"variants":{"":{"model":"block/stone"}}})"
                : R"({"variants":{"":{"model":"block/missing"}}})";
        };
        for (int used = 0; used <= 1; ++used) {
            s.block_indices[513] = used ? 2 : 0;
            renderer::mesh::PaletteSectionAdmissionTimings timings{};
            const auto admission = build_palette_section_admission(
                s, resolver, source, nullptr, {}, &registry, nullptr, &timings, definitions);
            check(admission.available && admission.geometry.quad_count == 6
                && timings.omitted_cells == static_cast<unsigned>(used),
                "a missing model neither hides its stone neighbour nor counts an unused palette entry");
        }
    }

    // Tint-indexed native-palette geometry remains explicit but incomplete until a real tint source exists.
    {
        const DecodedSection s = one_grass_section(0, 0, 0);
        const NativeSectionAdmission a = build_palette_section_admission(s, resolver, source);

        check(a.available, "tint: admission available");
        check(a.geometry.quad_count == 6, "tint: 6 cube faces");
        for (int q = 0; q < a.geometry.quad_count; ++q) {
            const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
            check(a.geometry.materials[material_base + 6u] == 0xFFFFFF,
                  "tint: unresolved tint color stays white");
            check(a.geometry.materials[material_base + 10u] == 0,
                  "tint: tint index preserved");
        }
    }

    // Once a native tint source is provided, palette admission carries resolved tint into material records.
    {
        int tint_calls = 0;
        const TintColorSource tint_source =
            [&tint_calls](int tint_index, int block_x, int block_y, int block_z,
                renderer::asset::TextureHandle texture)
                -> std::optional<std::int32_t> {
                ++tint_calls;
                check(tint_index == 0, "tint resolved: tint index passed through");
                check(block_x == 0 && block_y == 0 && block_z == 0, "tint resolved: block position passed through");
                check(renderer::asset::texture_id(texture) == "minecraft:block/grass_block_top",
                    "tint resolved: texture passed through");
                return 0x224466;
            };
        const DecodedSection s = one_grass_section(0, 0, 0);
        const NativeSectionAdmission a =
            build_palette_section_admission(s, resolver, source, nullptr, tint_source);

        check(tint_calls == 6, "tint resolved: one call per tinted cube face");
        for (int q = 0; q < a.geometry.quad_count; ++q) {
            const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
            check(a.geometry.materials[material_base + 6u] == 0x224466,
                  "tint resolved: material tint color");
            check(a.geometry.materials[material_base + 10u] == 0,
                  "tint resolved: tint index preserved");
        }
    }

    // Packet-7 biome tint colors feed the native-palette tint source without a test-only resolver.
    {
        DecodedSection s = one_grass_section(0, 0, 0);
        fill_grass_biome_tints(s, 0x446622);
        const NativeSectionAdmission a = build_palette_section_admission(s, resolver, source);

        for (int q = 0; q < a.geometry.quad_count; ++q) {
            const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
            check(a.geometry.materials[material_base + 6u] == 0x446622,
                  "biome tint: material tint color");
        }
    }

    // Registry block identity wins over texture-name fallback for packet biome tint classification.
    {
        DecodedSection s = one_short_grass_leaf_texture_section(0, 0, 0);
        fill_biome_tints(s, 0x224400, 0x003355);
        const DecodedBlockStateRegistry registry = make_tint_registry();
        const NativeSectionAdmission a = build_palette_section_admission(
            s, resolver, source, nullptr, TintColorSource{}, &registry);

        for (int q = 0; q < a.geometry.quad_count; ++q) {
            const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
            check(a.geometry.materials[material_base + 6u] == 0x224400,
                  "registry biome tint: block name selects grass over leaf texture");
        }
    }

    // The engine's per-state light emission becomes material emitter data, for
    // model quads and for a liquid block's fluid quads, not lightmap brightness,
    // with the block's emission colour (material/black_body_emitters.h).
    {
        DecodedBlockStateRegistry registry = make_tint_registry();
        registry.entries[STONE_ID].flags |= 9u << R2_BLOCKSTATE_LIGHT_EMISSION_SHIFT;
        registry.entries[LAVA_ID].flags |= 15u << R2_BLOCKSTATE_LIGHT_EMISSION_SHIFT;
        const auto definitions = [](const std::string& name) -> std::optional<std::string> {
            if (name == "minecraft:stone") return R"({"variants":{"":{"model":"block/stone"}}})";
            return std::nullopt;
        };
        const auto check_emission = [](const NativeSectionAdmission& a, int level,
                                       std::string_view block, const char* label) {
            check(a.available && a.geometry.quad_count > 0, label);
            for (int q = 0; q < a.geometry.quad_count; ++q) {
                const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
                check((a.geometry.materials[material_base + 1u] & kWorldRtFlagLight) != 0
                          && a.geometry.materials[material_base + 2u] == level,
                      label);
                check(a.geometry.materials[material_base + 12u] == 0
                          && a.geometry.materials[material_base + 13u] == 0
                          && a.geometry.materials[material_base + 14u] == 0,
                      "emissive: no lightmap");
                check(a.geometry.materials[material_base + 15u]
                          == renderer::material::block_emitter_group(block),
                      "emissive: the block's emission colour");
            }
        };
        check_emission(
            build_palette_section_admission(one_stone_section(0, 0, 0), resolver, source,
                nullptr, TintColorSource{}, &registry, nullptr, nullptr, definitions),
            9, "minecraft:stone", "emissive: model quads carry the state's emission");
        check_emission(
            build_palette_section_admission(one_lava_section(0, 0, 0), resolver, source,
                nullptr, TintColorSource{}, &registry, nullptr, nullptr, definitions),
            15, "minecraft:lava", "emissive: liquid fluid quads carry the state's emission");
    }

    // The native path names a selected-pack texture by its slot in the
    // generation's texture store, which loads it once.
    {
        const renderer::tests::TexturePackFixture pack;
        pack.texture("minecraft:block/stone", 1, 1, {0xFF336699u});
        const auto store = pack.store();
        const DecodedSection s = one_stone_section(0, 0, 0);
        const NativeSectionAdmission a = build_palette_section_admission(s, resolver, source, store);

        check(store->counters().textures == 1, "texture: one unique load for stone");
        check(a.geometry.texture_slots.size() == 1, "texture: one texture slot");
        const auto texels = a.geometry.texture_slots.empty() ? nullptr : store->texels(a.geometry.texture_slots[0]);
        check(texels != nullptr && texels->albedo.width == 1 && texels->albedo.height == 1
                  && texels->albedo.texels == std::vector<std::uint8_t>{0x33, 0x66, 0x99, 0xFF},
              "texture: the selected pack's texel");
        for (int q = 0; q < a.geometry.quad_count; ++q) {
            const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
            check(!a.geometry.texture_slots.empty()
                      && a.geometry.materials[material_base + 4u]
                          == static_cast<std::int32_t>(a.geometry.texture_slots[0]),
                  "texture: quad material names the slot");
            check((a.geometry.materials[material_base + 1u] & 256) != 0,
                  "texture: quad material sampled flag");
            check((a.geometry.materials[material_base + 1u] & 128) == 0,
                  "texture: quad material no fallback flag");
        }
    }

    // Fractional alpha (1..254) is translucent, matching the engine's
    // NativeImage.computeTransparency; it never forces a binary cutout.
    {
        const renderer::tests::TexturePackFixture pack;
        pack.texture("minecraft:block/stone", 1, 1, {0x80336699u});
        const auto store = pack.store();
        const DecodedSection s = one_stone_section(0, 0, 0);
        const NativeSectionAdmission a = build_palette_section_admission(s, resolver, source, store);

        check(a.geometry.texture_slots.size() == 1, "alpha-threshold: one texture slot");
        const std::uint32_t flags =
            a.geometry.texture_slots.empty() ? 0u : store->facts(a.geometry.texture_slots[0]).flags;
        check((flags & renderer::texture::kTextureFlagCutout) == 0
                  && (flags & renderer::texture::kTextureFlagTranslucent) != 0,
              "alpha-threshold: the texture is translucent, not cut out");
        for (int q = 0; q < a.geometry.quad_count; ++q) {
            const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
            check((a.geometry.materials[material_base + 1u] & 4) == 0,
                  "alpha-threshold: material cutout flag off");
            check((a.geometry.materials[material_base + 1u] & renderer::scene::kWorldRtFlagTranslucent) != 0,
                  "alpha-threshold: material translucent flag");
            check(a.geometry.materials[material_base + 3u] == renderer::scene::kWorldRtLayerTranslucent,
                  "alpha-threshold: material layer is translucent");
            check(a.geometry.materials[material_base + 7u] == 0,
                  "alpha-threshold: material alpha cutoff not set");
        }
    }

    // Binary holes (alpha 0, no fractional texels) are cutout so world_rt.rahit can alpha-test them.
    {
        const renderer::tests::TexturePackFixture pack;
        pack.texture("minecraft:block/stone", 1, 1, {0x00336699u});
        const auto store = pack.store();
        const DecodedSection s = one_stone_section(0, 0, 0);
        const NativeSectionAdmission a = build_palette_section_admission(s, resolver, source, store);

        check(a.geometry.texture_slots.size() == 1
                  && (store->facts(a.geometry.texture_slots[0]).flags & renderer::texture::kTextureFlagCutout) != 0,
              "cutout: the texture is cut out");
        for (int q = 0; q < a.geometry.quad_count; ++q) {
            const std::size_t material_base = static_cast<std::size_t>(q) * 16u;
            check((a.geometry.materials[material_base + 1u] & 4) != 0,
                  "cutout: material cutout flag");
            check(a.geometry.materials[material_base + 3u] == 2,
                  "cutout: material layer is cutout");
            check(a.geometry.materials[material_base + 7u] == 128,
                  "cutout: material alpha cutoff set");
        }
    }

    // Flat cutout cards reach the same native-palette material path as full cubes.
    // Both authored sides remain in the GPU payload.
    {
        const renderer::tests::TexturePackFixture pack;
        pack.texture("minecraft:block/vine", 1, 1, {0x00336699u});
        const auto store = pack.store();
        const DecodedSection s = one_vine_pane_section(0, 0, 0);
        const NativeSectionAdmission a = build_palette_section_admission(s, resolver, source, store);

        check(a.available, "flat cutout pane: admission available");
        check(store->counters().textures == 1, "flat cutout pane: one unique load");
        check(a.geometry.quad_count == 2, "flat cutout pane: authored front/back cards preserved");
        check(a.geometry.texture_slots.size() == 1, "flat cutout pane: one texture slot");
        check(a.geometry.materials.size() == 32, "flat cutout pane: two material records");
        check((a.geometry.materials[1u] & kWorldRtFlagCutout) != 0,
              "flat cutout pane: material cutout flag");
        check(a.geometry.materials[3u] == 2, "flat cutout pane: material layer is cutout");
        check(!a.geometry.texture_slots.empty()
                  && a.geometry.materials[4u] == static_cast<std::int32_t>(a.geometry.texture_slots[0])
                  && a.geometry.materials[20u] == a.geometry.materials[4u],
              "flat cutout pane: both cards name the slot");
        check(a.geometry.materials[7u] == 128, "flat cutout pane: material alpha cutoff set");
    }

    // Section origin is applied to the world bounds (section (1,0,0) -> x in [16,17]).
    {
        const DecodedSection s = one_stone_section(1, 0, 0);
        const NativeSectionAdmission a = build_palette_section_admission(s, resolver, source);
        check(a.status.compiled_geometry_min_x > 15.99f && a.status.compiled_geometry_min_x < 16.01f,
              "translate: world bounds min x ~ 16");
        check(a.status.compiled_geometry_max_x > 16.99f && a.status.compiled_geometry_max_x < 17.01f,
              "translate: world bounds max x ~ 17");
    }

    // Registry-known air skips before geometry packing or texture work.
    {
        const DecodedSection s = all_registry_air_section(0, 0, 0);
        const DecodedBlockStateRegistry registry = make_air_stone_registry();
        const renderer::tests::TexturePackFixture pack;
        const auto store = pack.store();
        const NativeSectionAdmission a = build_palette_section_admission(
            s,
            resolver,
            source,
            store,
            TintColorSource{},
            &registry);

        check(!a.available, "preflight air: admission not available");
        check(a.geometry.quad_count == 0, "preflight air: no quads");
        check(store->counters().textures == 0, "preflight air: no texture lookup");
    }

    // A full non-air section whose six neighbor slices are non-air is only skipped after
    // the native mesher verifies there are truly no exposed quads.
    {
        const DecodedSection s = sealed_stone_section(0, 0, 0);
        const DecodedBlockStateRegistry registry = make_air_stone_registry();
        const renderer::tests::TexturePackFixture pack;
        const auto store = pack.store();
        const NativeSectionAdmission a = build_palette_section_admission(
            s,
            resolver,
            source,
            store,
            TintColorSource{},
            &registry);

        check(!a.available, "sealed full section: admission not available");
        check(a.surface_resolution == renderer::scene::SectionSurfaceResolution::Occluded,
              "sealed full section: explicit verified occlusion proof");
        check(a.geometry.quad_count == 0, "sealed full section: no exposed quads");
        check(store->counters().textures == 0, "sealed full section: no texture lookup");
        const BlockModelResolver missing = [](std::uint32_t)
            -> std::optional<std::vector<ModelApplication>> { return std::nullopt; };
        const auto unresolved = build_palette_section_admission(s, missing, source,
            store, TintColorSource{}, &registry);
        check(!unresolved.available
            && unresolved.surface_resolution == renderer::scene::SectionSurfaceResolution::Unresolved,
            "missing model cannot be certified as a no-surface section");
    }

    // TEX-4: constant / parameterized block tints (not the biome colormap).
    {
        using renderer::mesh::special_block_tint;
        check(special_block_tint("minecraft:spruce_leaves", "") == std::optional<std::int32_t>(0x619961),
              "spruce leaves use the fixed evergreen color, not biome foliage");
        check(special_block_tint("minecraft:birch_leaves", "") == std::optional<std::int32_t>(0x80A755),
              "birch leaves use the fixed birch color, not biome foliage");
        check(special_block_tint("minecraft:lily_pad", "") == std::optional<std::int32_t>(0x208030),
              "lily pad uses its fixed green");
        check(special_block_tint("minecraft:attached_melon_stem", "facing=north")
                  == std::optional<std::int32_t>(0xE0C71C),
              "attached stem uses the fully grown stem color");
        check(special_block_tint("minecraft:melon_stem", "age=7") == std::optional<std::int32_t>(0xE0C71C),
              "age-7 melon stem matches the attached stem color");
        check(special_block_tint("minecraft:pumpkin_stem", "age=0") == std::optional<std::int32_t>(0x00FF00),
              "age-0 stem is pure green");
        check(special_block_tint("minecraft:redstone_wire", "power=0") == std::optional<std::int32_t>(0x4C0000),
              "redstone wire at power 0 is dark red");
        check(special_block_tint("minecraft:redstone_wire", "power=15").has_value(),
              "redstone wire at power 15 is tinted");
        check(!special_block_tint("minecraft:oak_leaves", "").has_value(),
              "oak leaves fall through to the biome foliage colormap");
        check(!special_block_tint("minecraft:grass_block", "snowy=false").has_value(),
              "grass block falls through to the biome grass colormap");
    }


    {
        auto section = all_registry_air_section(0, 3, 0);
        DecodedBlockStateRegistry registry;
        registry.base_state_id = REGISTRY_AIR_ID;
        registry.entries = {{"minecraft:barrier", "", R2_BLOCKSTATE_FLAG_INVISIBLE}};
        bool resolved = false;
        auto invisible = build_palette_section_admission(section,
            [&resolved](std::uint32_t) -> std::optional<std::vector<ModelApplication>> {
                resolved = true; throw std::runtime_error("invisible must not resolve models");
            }, source, nullptr, TintColorSource{}, &registry);
        check(!invisible.available && invisible.surface_resolution == renderer::scene::SectionSurfaceResolution::Invisible
            && !resolved, "non-air invisible barrier resolves without fabricated geometry or asset lookup");
        registry.entries[0].flags |= R2_BLOCKSTATE_FLAG_FLUID;
        bool rejected = false;
        try { (void)build_palette_section_admission(section,resolver,source,
            nullptr,TintColorSource{},&registry); }
        catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "unknown invisible fluid intent fails before any surface-free certificate");
    }
    if (g_failures == 0) {
        std::printf("native_palette_section_admission_tests: all passed\n");
        return 0;
    }
    std::printf("native_palette_section_admission_tests: %d failure(s)\n", g_failures);
    return 1;
}

int main() {
    try { return run_test_suite(); }
    catch (const std::exception& error) { std::fprintf(stderr, "Test suite failed: %s\n", error.what()); return 1; }
}
