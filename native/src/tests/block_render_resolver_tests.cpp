#include "mesh/block_render_resolver.h"

#include "mesh/section_mesher.h"
#include "r2/r2_packet.h"  // R2_BLOCKSTATE_FLAG_AIR
#include "scene/native_asset_mesh_table.h"

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include "mesh/section_fluid_mesher.h"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using renderer::asset::ModelSource;
using renderer::asset::ModelApplication;
using renderer::mesh::BlockRenderResolverCacheStats;
using renderer::mesh::BlockModelResolver;
using renderer::mesh::BlockStatesSource;
using renderer::mesh::block_render_resolver_cache_stats;
using renderer::mesh::make_block_render_resolver;
using renderer::mesh::make_block_render_resolver_cache;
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

// Full-cube model chain so a resolved block yields 6 cullface'd faces.
ModelSource make_model_source() {
    static const std::map<std::string, std::string> models = {
        {"block/block", R"({})"},
        {"block/cube", R"({"parent":"block/block","elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#all","cullface":"down"},"up":{"texture":"#all","cullface":"up"},
            "north":{"texture":"#all","cullface":"north"},"south":{"texture":"#all","cullface":"south"},
            "west":{"texture":"#all","cullface":"west"},"east":{"texture":"#all","cullface":"east"}}}]})"},
        {"block/stone", R"({"parent":"block/cube","textures":{"all":"minecraft:block/stone"}})"},
        {"block/glass", R"({"parent":"block/cube","textures":{"all":"minecraft:block/glass"}})"},
        {"block/empty", R"({"parent":"block/block"})"},
    };
    return [](const std::string& id) -> std::optional<std::string> {
        const auto it = models.find(id);
        if (it == models.end()) return std::nullopt;
        return it->second;
    };
}

// blockstates definitions keyed by block resource name.
BlockStatesSource make_blockstates_source() {
    static const std::map<std::string, std::string> defs = {
        {"minecraft:stone", R"({"variants":{"":{"model":"block/stone"}}})"},
        {"minecraft:oak_log", R"({"variants":{"axis=x":{"model":"block/stone","x":90,"y":90},"axis=y":{"model":"block/stone"}}})"},
        {"minecraft:pane", R"({"multipart":[
            {"apply":{"model":"block/stone"}},
            {"when":{"north":"true"},"apply":{"model":"block/glass","y":90,"uvlock":true}}]})"},
        {"minecraft:weighted_variant", R"({"variants":{"":[
            {"model":"block/empty","weight":1},
            {"model":"block/stone","weight":1024}]}})"},
        // "minecraft:unknownblock" intentionally absent -> explicit error.
    };
    return [](const std::string& name) -> std::optional<std::string> {
        const auto it = defs.find(name);
        if (it == defs.end()) return std::nullopt;
        return it->second;
    };
}

DecodedBlockStateRegistry make_registry() {
    DecodedBlockStateRegistry reg;
    reg.base_state_id = 100;
    reg.entries = {
        BlockStateEntry{"minecraft:air", "", R2_BLOCKSTATE_FLAG_AIR},  // id 100
        BlockStateEntry{"minecraft:stone", "", 0},                     // id 101
        BlockStateEntry{"minecraft:oak_log", "axis=x", 0},             // id 102
        BlockStateEntry{"minecraft:unknownblock", "", 0},              // id 103 (no def)
        BlockStateEntry{"minecraft:pane", "north=true", 0},            // id 104
        BlockStateEntry{"minecraft:oak_log", "axis=y", 0},             // id 105 (same blockstates json)
        BlockStateEntry{"minecraft:pane", "north=true,waterlogged=true", R2_BLOCKSTATE_FLAG_FLUID,
            R2_FLUID_KIND_WATER | (8u << R2_FLUID_AMOUNT_SHIFT) | R2_FLUID_SOURCE},  // id 106
        BlockStateEntry{"minecraft:trapped_chest", "facing=north,type=single,waterlogged=false", 0},  // id 107
        BlockStateEntry{"minecraft:weighted_variant", "", 0},          // id 108
    };
    return reg;
}

#include "fluid_state_reference_tests.inl"

int cell_index(int x, int y, int z) { return (y << 8) | (z << 4) | x; }

}  // namespace

int run_test_suite() {
    test_engine_fluid_reference();
    const DecodedBlockStateRegistry registry = make_registry();
    const ModelSource model_source = make_model_source();
    const BlockStatesSource blockstates_source = make_blockstates_source();
    const BlockModelResolver resolver = make_block_render_resolver(registry, blockstates_source);

    // id -> model id mappings via the registry + blockstates chain.
    {
        const auto stone = resolver(101);
        check(stone.has_value() && stone->size() == 1 && (*stone)[0].model == "block/stone",
              "stone id -> block/stone via variants \"\"");

        const auto log = resolver(102);
        check(log.has_value() && log->size() == 1 && (*log)[0].model == "block/stone",
              "oak_log axis=x -> model via variant key");
        check(log.has_value() && (*log)[0].x == 90 && (*log)[0].y == 90,
              "oak_log axis=x preserves blockstates x/y rotation");

        const auto pane = resolver(104);
        check(pane.has_value() && pane->size() == 2, "multipart pane -> both matching applications");
        check(pane.has_value() && (*pane)[1].model == "block/glass" && (*pane)[1].y == 90,
              "multipart pane preserves side model rotation");

        const auto weighted = resolver(108);
        check(weighted.has_value() && weighted->size() == 2,
              "weighted variant id -> all weighted alternatives");
        check(weighted.has_value()
                  && (*weighted)[0].model == "block/empty"
                  && (*weighted)[1].model == "block/stone"
                  && (*weighted)[0].choice_group == (*weighted)[1].choice_group
                  && (*weighted)[1].weight == 1024,
              "weighted variant preserves non-first model and weight");

        check(!resolver(100).has_value(), "air id -> nothing (AIR flag)");
        for (auto id : {103u, 999u, 103u}) {
            bool rejected = false;
            try { (void)resolver(id); } catch (const std::exception&) { rejected = true; }
            check(rejected, "missing model identity fails explicitly, including repeated cached lookup");
        }
    }

    test_waterlogged_static_model(registry);

    {
        DecodedBlockStateRegistry concurrent_cache_registry;
        concurrent_cache_registry.base_state_id = 400;
        concurrent_cache_registry.entries = {
            BlockStateEntry{"minecraft:stone", "", 0},
        };
        std::atomic<int> source_calls{0};
        const BlockStatesSource counted_source =
            [&source_calls](const std::string& name) -> std::optional<std::string> {
                source_calls.fetch_add(1, std::memory_order_relaxed);
                if (name == "minecraft:stone") {
                    return R"({"variants":{"":{"model":"block/stone"}}})";
                }
                return std::nullopt;
            };
        const auto shared_cache = make_block_render_resolver_cache();
        const BlockModelResolver cached_resolver =
            make_block_render_resolver(concurrent_cache_registry, counted_source, shared_cache);

        constexpr int kConcurrentResolverCount = 8;
        std::atomic<int> ready_count{0};
        std::atomic<bool> start{false};
        std::array<int, kConcurrentResolverCount> result_counts{};
        std::vector<std::thread> threads;
        threads.reserve(kConcurrentResolverCount);
        for (int i = 0; i < kConcurrentResolverCount; ++i) {
            threads.emplace_back([&, i]() {
                ready_count.fetch_add(1, std::memory_order_release);
                while (!start.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                const auto applications = cached_resolver(400);
                result_counts[static_cast<std::size_t>(i)] =
                    applications.has_value() ? static_cast<int>(applications->size()) : 0;
            });
        }
        while (ready_count.load(std::memory_order_acquire) != kConcurrentResolverCount) {
            std::this_thread::yield();
        }
        start.store(true, std::memory_order_release);
        for (std::thread& thread : threads) {
            thread.join();
        }
        bool all_resolved = true;
        for (int count : result_counts) {
            all_resolved = all_resolved && count == 1;
        }
        const BlockRenderResolverCacheStats stats =
            block_render_resolver_cache_stats(shared_cache);
        check(all_resolved, "shared cache: concurrent same-state lookups all resolve");
        check(source_calls.load(std::memory_order_relaxed) == 1,
              "shared cache: concurrent same-state lookups single-flight blockstates source");
        check(
            stats.definition_uncached_lookup_count == 1
                && stats.definition_store_count == 1
                && stats.application_uncached_lookup_count == 1
                && stats.application_store_count == 1
                && stats.application_hit_count == kConcurrentResolverCount - 1,
            "shared cache: concurrent same-state lookups single-flight application selection");
    }

    // Final-architecture prep: build a resource-generation-scoped immutable table
    // that section meshing/residency can read without asking the shared resolver cache
    // for the same blockstates/model facts on every section job.
    {
        DecodedBlockStateRegistry table_registry;
        table_registry.registry_generation = 91;
        table_registry.base_state_id = 600;
        table_registry.entries = {
            BlockStateEntry{"minecraft:shared_log", "axis=x", 0},
            BlockStateEntry{"minecraft:shared_log", "axis=y", 0},
            BlockStateEntry{"minecraft:rotated_half", "", 0},
            BlockStateEntry{"minecraft:weighted_variant", "", 0},
            BlockStateEntry{"minecraft:missing_definition", "", 0},
        };
        int blockstates_source_calls = 0;
        const BlockStatesSource counted_blockstates_source =
            [&blockstates_source_calls](const std::string& name)
            -> std::optional<std::string> {
            ++blockstates_source_calls;
            if (name == "minecraft:shared_log") {
                return R"({"variants":{
                    "axis=x":{"model":"block/shared_cube"},
                    "axis=y":{"model":"block/shared_cube"}}})";
            }
            if (name == "minecraft:rotated_half") {
                return R"({"variants":{"":{"model":"block/half_north","y":90}}})";
            }
            if (name == "minecraft:weighted_variant") {
                return R"({"variants":{"":[
                    {"model":"block/empty","weight":1},
                    {"model":"block/shared_cube","weight":7}]}})";
            }
            return std::nullopt;
        };
        std::map<std::string, int> model_source_calls;
        const ModelSource counted_model_source =
            [&model_source_calls](const std::string& model_id) -> std::optional<std::string> {
            ++model_source_calls[model_id];
            if (model_id == "block/shared_cube") {
                return R"({"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
                    "down":{"texture":"minecraft:block/stone","cullface":"down"},
                    "up":{"texture":"minecraft:block/stone","cullface":"up"},
                    "north":{"texture":"minecraft:block/stone","cullface":"north"},
                    "south":{"texture":"minecraft:block/stone","cullface":"south"},
                    "west":{"texture":"minecraft:block/stone","cullface":"west"},
                    "east":{"texture":"minecraft:block/stone","cullface":"east"}}}]})";
            }
            if (model_id == "block/half_north") {
                return R"({"elements":[{"from":[0,0,0],"to":[16,16,8],"faces":{
                    "north":{"texture":"minecraft:block/stone","cullface":"north"},
                    "south":{"texture":"minecraft:block/stone","cullface":"south"}}}]})";
            }
            if (model_id == "block/empty") {
                return R"({})";
            }
            return std::nullopt;
        };

        const auto table =
            build_native_asset_mesh_table(
                NativeAssetMeshTableBuildInput{
                    table_registry.registry_generation,
                    7331,
                    &table_registry,
                    {600u, 601u, 602u, 603u, 604u, 600u},
                    counted_blockstates_source,
                    counted_model_source});
        const auto* axis_x = table.lookup(600u);
        const auto* axis_y = table.lookup(601u);
        const auto* rotated = table.lookup(602u);
        const auto* weighted_prepared = table.lookup(603u);
        const auto* missing = table.lookup(604u);

        check(axis_x != nullptr && axis_y != nullptr
                  && axis_x->renderable
                  && axis_y->renderable
                  && axis_x->baked_quads == axis_y->baked_quads
                  && axis_x->occludes
                  && axis_y->occludes,
              "native asset table: same unrotated model shares immutable baked quads");
        check(rotated != nullptr
                  && rotated->renderable
                  && rotated->baked_quads != nullptr
                  && rotated->baked_quads != axis_x->baked_quads
                  && !rotated->occludes,
              "native asset table: rotated application gets state-specific immutable quads");
        check(weighted_prepared != nullptr
                  && weighted_prepared->renderable
                  && weighted_prepared->baked_quads == nullptr
                  && weighted_prepared->weighted_groups.size() == 1
                  && weighted_prepared->weighted_groups[0].alternatives.size() == 2
                  && weighted_prepared->weighted_groups[0].alternatives[1].weight == 7,
              "native asset table: weighted alternatives stay grouped for per-cell choice");
        check(missing != nullptr
                  && !missing->renderable && missing->failed,
              "native asset table: missing blockstates produce no renderable entry");
        check(table.lookup(999u) == nullptr,
              "native asset table: lookup misses outside the prepared set");
        check(blockstates_source_calls == 4,
              "native asset table: blockstates source reads once per distinct block name");
        check(model_source_calls["block/shared_cube"] == 1
                  && model_source_calls["block/half_north"] == 1
                  && model_source_calls["block/empty"] == 1,
              "native asset table: model JSON reads once per distinct model id");

    }

    // End-to-end: weighted variants are chosen per cell instead of dropping the
    // whole state to the first weighted entry. The first entry intentionally has
    // no elements; the high-weight second entry should still produce real quads.
    {
        DecodedSection section;
        section.block_palette = {100u, 108u};  // air, weighted variant
        section.block_indices.assign(4096, 0);
        for (int z = 0; z < 8; ++z) {
            for (int x = 0; x < 8; ++x) {
                section.block_indices[static_cast<std::size_t>(cell_index(x, 0, z))] = 1;
            }
        }
        const renderer::mesh::SectionMesh mesh = mesh_section(section, resolver, model_source);
        bool saw_stone = false;
        for (const auto& quad : mesh.quads) {
            saw_stone = saw_stone || renderer::asset::texture_id(quad.texture) == "minecraft:block/stone";
        }
        check(!mesh.quads.empty() && saw_stone,
              "end-to-end: weighted variant reaches non-first geometry");
    }

    if (g_failures == 0) {
        std::printf("native_block_render_resolver_tests: all passed\n");
        return 0;
    }
    std::printf("native_block_render_resolver_tests: %d failure(s)\n", g_failures);
    return 1;
}

int main() {
    try { return run_test_suite(); }
    catch (const std::exception& error) { std::fprintf(stderr, "Test suite failed: %s\n", error.what()); return 1; }
}
