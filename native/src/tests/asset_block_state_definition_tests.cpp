#include "asset/block_state_definition.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <map>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

using renderer::asset::BlockStateDefinitionCacheStats;
using renderer::asset::ModelApplication;
using renderer::asset::block_state_definition_cache_stats;
using renderer::asset::clear_block_state_definition_cache;
using renderer::asset::parse_variant_key;
using renderer::asset::select_model_applications;

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

std::map<std::string, std::string> props(const std::string& key) { return parse_variant_key(key); }

#include "model_quadrant_parse_tests.inl"

}  // namespace

int main() {
    test_variant_keys_and_model_quadrants();

    // variants: axis selection with whole-model rotation.
    const std::string log = R"({"variants":{
        "axis=x":{"model":"minecraft:block/oak_log_horizontal","x":90,"y":90},
        "axis=y":{"model":"minecraft:block/oak_log"},
        "axis=z":{"model":"minecraft:block/oak_log_horizontal","x":90}}})";
    {
        auto ax = select_model_applications(log, props("axis=x"));
        check(ax.size() == 1 && ax[0].model == "minecraft:block/oak_log_horizontal", "variants: axis=x model");
        check(ax.size() == 1 && ax[0].x == 90 && ax[0].y == 90, "variants: axis=x rotation");

        auto ay = select_model_applications(log, props("axis=y"));
        check(ay.size() == 1 && ay[0].model == "minecraft:block/oak_log" && ay[0].x == 0 && ay[0].y == 0,
              "variants: axis=y default no rotation");

        auto az = select_model_applications(log, props("axis=z"));
        check(az.size() == 1 && az[0].x == 90 && az[0].y == 0, "variants: axis=z rotation");
    }

    // variants: "" default matches any state.
    {
        const std::string stone = R"({"variants":{"":{"model":"minecraft:block/stone"}}})";
        auto r = select_model_applications(stone, props("anything=whatever"));
        check(r.size() == 1 && r[0].model == "minecraft:block/stone", "variants: empty key matches any");
    }

    // variants: most-specific matching key wins over a "" default.
    {
        const std::string mix = R"({"variants":{
            "":{"model":"minecraft:block/base"},
            "lit=true":{"model":"minecraft:block/lit"}}})";
        auto lit = select_model_applications(mix, props("lit=true"));
        check(lit.size() == 1 && lit[0].model == "minecraft:block/lit", "variants: specific key beats default");
        auto unlit = select_model_applications(mix, props("lit=false"));
        check(unlit.size() == 1 && unlit[0].model == "minecraft:block/base", "variants: default when specific misses");
    }

    // variants: weighted arrays preserve every alternative for the mesher's
    // deterministic per-cell choice instead of collapsing to the first entry.
    {
        const std::string grass = R"({"variants":{"":[
            {"model":"minecraft:block/grass_a"},
            {"model":"minecraft:block/grass_b","weight":3}]}})";
        auto r = select_model_applications(grass, {});
        check(r.size() == 2, "variants: weighted array preserves alternatives");
        check(r.size() == 2
                  && r[0].model == "minecraft:block/grass_a"
                  && r[1].model == "minecraft:block/grass_b",
              "variants: weighted array preserves model order");
        check(r.size() == 2
                  && r[0].choice_group != 0
                  && r[0].choice_group == r[1].choice_group
                  && r[0].choice_count == 2
                  && r[1].choice_count == 2
                  && r[0].weight == 1
                  && r[1].weight == 3,
              "variants: weighted array carries group/count/weight metadata");
    }

    // multipart: a fence-like post + conditional sides.
    const std::string fence = R"({"multipart":[
        {"apply":{"model":"minecraft:block/fence_post"}},
        {"when":{"north":"true"},"apply":{"model":"minecraft:block/fence_side","uvlock":true}},
        {"when":{"east":"true"},"apply":{"model":"minecraft:block/fence_side","y":90,"uvlock":true}}]})";
    {
        auto none = select_model_applications(fence, props("north=false,east=false"));
        check(none.size() == 1 && none[0].model == "minecraft:block/fence_post", "multipart: post always applies");

        auto north = select_model_applications(fence, props("north=true,east=false"));
        check(north.size() == 2, "multipart: post + north side");
        check(north.size() == 2 && north[1].uvlock, "multipart: side uvlock parsed");

        auto both = select_model_applications(fence, props("north=true,east=true"));
        check(both.size() == 3, "multipart: post + two sides");
        check(both.size() == 3 && both[2].y == 90, "multipart: east side y=90");
    }

    // multipart: OR condition and '|' value alternatives.
    {
        const std::string orpart = R"({"multipart":[
            {"when":{"OR":[{"north":"true"},{"south":"true"}]},"apply":{"model":"minecraft:block/z"}}]})";
        check(select_model_applications(orpart, props("north=true,south=false")).size() == 1, "multipart: OR north");
        check(select_model_applications(orpart, props("north=false,south=true")).size() == 1, "multipart: OR south");
        check(select_model_applications(orpart, props("north=false,south=false")).empty(), "multipart: OR neither");

        const std::string altpart = R"({"multipart":[
            {"when":{"facing":"north|south"},"apply":{"model":"minecraft:block/w"}}]})";
        check(select_model_applications(altpart, props("facing=south")).size() == 1, "multipart: | alternative match");
        check(select_model_applications(altpart, props("facing=east")).empty(), "multipart: | alternative miss");
    }

    // Neither variants nor multipart -> renders nothing (empty, no throw).
    {
        check(select_model_applications(R"({})", {}).empty(), "empty definition -> no applications");
    }

    // Repeated blockstate resolution reuses the compiled JSON definition, while changed
    // resource-pack content naturally misses because the cache key is the exact JSON text.
    {
        clear_block_state_definition_cache();
        const std::string cached = R"({"variants":{
            "axis=x":{"model":"minecraft:block/cache_x"},
            "axis=y":{"model":"minecraft:block/cache_y"}}})";
        const auto first = select_model_applications(cached, props("axis=x"));
        const BlockStateDefinitionCacheStats first_stats =
            block_state_definition_cache_stats();
        const auto second = select_model_applications(cached, props("axis=y"));
        const BlockStateDefinitionCacheStats second_stats =
            block_state_definition_cache_stats();
        const auto first_again = select_model_applications(cached, props("axis=x"));
        const BlockStateDefinitionCacheStats repeat_stats =
            block_state_definition_cache_stats();
        const std::string changed = R"({"variants":{
            "axis=x":{"model":"minecraft:block/cache_x_pack_override"}}})";
        const auto override = select_model_applications(changed, props("axis=x"));
        const BlockStateDefinitionCacheStats override_stats =
            block_state_definition_cache_stats();

        check(first.size() == 1 && first[0].model == "minecraft:block/cache_x",
              "cache: first compiled definition selection works");
        check(first_stats.parse_uncached_lookup_count == 1
                  && first_stats.parse_store_count == 1
                  && first_stats.parse_hit_count == 0
                  && first_stats.cached_definition_count == 1,
              "cache: first definition parse is stored");
        check(first_stats.selection_uncached_lookup_count == 1
                  && first_stats.selection_store_count == 1
                  && first_stats.selection_hit_count == 0
                  && first_stats.cached_selection_count == 1,
              "cache: first property selection is stored");
        check(second.size() == 1 && second[0].model == "minecraft:block/cache_y",
              "cache: second selection uses same definition with different props");
        check(second_stats.parse_uncached_lookup_count == 1
                  && second_stats.parse_store_count == 1
                  && second_stats.parse_hit_count == 1,
              "cache: repeated JSON text hits compiled definition");
        check(second_stats.selection_uncached_lookup_count == 2
                  && second_stats.selection_store_count == 2
                  && second_stats.selection_hit_count == 0
                  && second_stats.cached_selection_count == 2,
              "cache: different properties store a separate selection");
        check(first_again.size() == 1 && first_again[0].model == "minecraft:block/cache_x",
              "cache: repeated properties reuse stored selection");
        check(repeat_stats.selection_uncached_lookup_count == 2
                  && repeat_stats.selection_store_count == 2
                  && repeat_stats.selection_hit_count == 1
                  && repeat_stats.cached_selection_count == 2,
              "cache: repeated properties hit selection cache");
        check(override.size() == 1
                  && override[0].model == "minecraft:block/cache_x_pack_override",
              "cache: changed JSON text reflects pack override content");
        check(override_stats.parse_uncached_lookup_count == 2
                  && override_stats.parse_store_count == 2
                  && override_stats.cached_definition_count == 2,
              "cache: changed JSON text stores a separate definition");
    }

    // The production cache is bounded so a large pack sweep cannot grow it without limit.
    {
        clear_block_state_definition_cache();
        for (int i = 0; i < 270; ++i) {
            const std::string definition = R"({"variants":{"":{"model":"minecraft:block/m)"
                + std::to_string(i)
                + R"("}}})";
            const auto applications = select_model_applications(definition, {});
            check(applications.size() == 1, "cache: bounded sweep definition selects");
        }
        const BlockStateDefinitionCacheStats stats = block_state_definition_cache_stats();
        check(stats.cached_definition_count == 256, "cache: compiled definition cache is capped");
        check(stats.parse_evict_count == 14, "cache: eviction count reports over-cap entries");
    }

    // Per-definition property selections are bounded independently from the compiled
    // definition cache, so unusual state sweeps cannot pin unbounded selection maps.
    {
        clear_block_state_definition_cache();
        const std::string definition = R"({"variants":{"":{"model":"minecraft:block/default"}}})";
        for (int i = 0; i < 270; ++i) {
            const auto applications =
                select_model_applications(definition, props("shape=" + std::to_string(i)));
            check(applications.size() == 1, "cache: bounded selection sweep selects");
        }
        const BlockStateDefinitionCacheStats stats = block_state_definition_cache_stats();
        check(stats.cached_definition_count == 1,
              "cache: selection sweep reuses one compiled definition");
        check(stats.cached_selection_count == 256, "cache: selection cache is capped");
        check(stats.selection_uncached_lookup_count == 270
                  && stats.selection_store_count == 270
                  && stats.selection_evict_count == 14,
              "cache: selection eviction count reports over-cap entries");
    }

    // Same-definition concurrent callers single-flight the initial compile.
    {
        clear_block_state_definition_cache();
        constexpr int kThreadCount = 8;
        const std::string shared = R"({"multipart":[
            {"apply":{"model":"minecraft:block/post"}},
            {"when":{"north":"true"},"apply":{"model":"minecraft:block/north"}}]})";
        std::atomic<int> ready_count{0};
        std::atomic<bool> start{false};
        std::array<std::size_t, kThreadCount> sizes{};
        std::vector<std::thread> threads;
        threads.reserve(kThreadCount);
        for (int i = 0; i < kThreadCount; ++i) {
            threads.emplace_back([&, i]() {
                ready_count.fetch_add(1, std::memory_order_release);
                while (!start.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                sizes[static_cast<std::size_t>(i)] =
                    select_model_applications(shared, props("north=true")).size();
            });
        }
        while (ready_count.load(std::memory_order_acquire) != kThreadCount) {
            std::this_thread::yield();
        }
        start.store(true, std::memory_order_release);
        for (std::thread& thread : threads) {
            thread.join();
        }
        bool all_selected = true;
        for (std::size_t size : sizes) {
            all_selected = all_selected && size == 2;
        }
        const BlockStateDefinitionCacheStats stats = block_state_definition_cache_stats();
        check(all_selected, "cache: concurrent callers all select from shared definition");
        check(stats.parse_uncached_lookup_count == 1
                  && stats.parse_store_count == 1
                  && stats.parse_hit_count == kThreadCount - 1,
              "cache: concurrent same-definition selection is single-flight");
        check(stats.selection_uncached_lookup_count == 1
                  && stats.selection_store_count == 1
                  && stats.selection_hit_count == kThreadCount - 1,
              "cache: concurrent same-properties selection is single-flight");
    }

    if (g_failures == 0) {
        std::printf("native_asset_block_state_definition_tests: all passed\n");
        return 0;
    }
    std::printf("native_asset_block_state_definition_tests: %d failure(s)\n", g_failures);
    return 1;
}
