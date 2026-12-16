#include "asset/block_model.h"
#include "asset/model_resolution_wait_graph.h"

#include <atomic>
#include <barrier>
#include <thread>
#include <stdexcept>
#include <cstdio>
#include <exception>
#include <map>
#include <latch>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

using renderer::asset::CubeFace;
using renderer::asset::ModelSource;
using renderer::asset::BlockModelResolutionCacheStats;
using renderer::asset::ResolvedBlockModel;
using renderer::asset::block_model_resolution_cache_stats;
using renderer::asset::make_block_model_resolution_cache;
using renderer::asset::resolve_block_model;
using renderer::asset::resolve_block_model_cached;

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

#include "model_resolution_wait_cycle_tests.inl"

}  // namespace

int main() {
    test_cached_parent_wait_cycle();
    test_completed_model_wait_edge();
    // A faithful slice of the vanilla cube model chain:
    //   block/stone -> block/cube_all -> block/cube -> block/block
    // exercising parent merge, element inheritance, and #ref chains
    // (#down -> #all -> minecraft:block/stone).
    std::map<std::string, std::string> models;
    models["block/block"] = R"({})";
    models["block/cube"] = R"({
        "parent": "block/block",
        "textures": { "particle": "#down" },
        "elements": [{
            "from": [0, 0, 0], "to": [16, 16, 16],
            "faces": {
                "down":  {"texture": "#down",  "cullface": "down"},
                "up":    {"texture": "#up",    "cullface": "up"},
                "north": {"texture": "#north", "cullface": "north"},
                "south": {"texture": "#south", "cullface": "south"},
                "west":  {"texture": "#west",  "cullface": "west"},
                "east":  {"texture": "#east",  "cullface": "east"}
            }
        }]
    })";
    models["block/cube_all"] = R"({
        "parent": "block/cube",
        "textures": {
            "particle": "#all", "down": "#all", "up": "#all",
            "north": "#all", "south": "#all", "west": "#all", "east": "#all"
        }
    })";
    models["block/stone"] = R"({
        "parent": "block/cube_all",
        "textures": { "all": "minecraft:block/stone" }
    })";
    models["block/grass_tinted"] = R"({
        "parent": "block/cube_all",
        "textures": { "all": "minecraft:block/grass" },
        "elements": [{
            "from": [0, 0, 0], "to": [16, 16, 16],
            "faces": { "up": {"texture": "#all", "tintindex": 0, "uv": [0, 0, 16, 16]} }
        }]
    })";

    const ModelSource source = [&models](const std::string& id) -> std::optional<std::string> {
        const auto it = models.find(id);
        if (it == models.end()) return std::nullopt;
        return it->second;
    };

    // --- stone: inherited element + 3-hop #ref resolution ---
    const ResolvedBlockModel stone = resolve_block_model("block/stone", source);
    check(stone.elements.size() == 1, "stone: one element inherited from block/cube");
    if (stone.elements.size() == 1) {
        const auto& element = stone.elements[0];
        check(element.from == (std::array<float, 3>{0, 0, 0}), "stone: element from = 0,0,0");
        check(element.to == (std::array<float, 3>{16, 16, 16}), "stone: element to = 16,16,16");
        check(element.faces.size() == 6, "stone: six cube faces");
        bool all_resolved = true;
        bool cullfaces_set = true;
        bool untinted = true;
        for (const auto& [face, model_face] : element.faces) {
            if (model_face.texture != "minecraft:block/stone") all_resolved = false;
            if (!model_face.cullface.has_value()) cullfaces_set = false;
            if (model_face.tintindex != -1) untinted = false;
        }
        check(all_resolved, "stone: every face resolves #dir -> #all -> minecraft:block/stone");
        check(cullfaces_set, "stone: cullface parsed on every face");
        check(untinted, "stone: default tintindex -1");
    }

    // --- grass_tinted: child element overrides parent; tintindex + explicit uv ---
    const ResolvedBlockModel grass = resolve_block_model("block/grass_tinted", source);
    check(grass.elements.size() == 1, "grass: child element overrides inherited cube element");
    if (grass.elements.size() == 1) {
        const auto& faces = grass.elements[0].faces;
        check(faces.size() == 1, "grass: only the overriding up-face is present");
        const auto up = faces.find(CubeFace::Up);
        check(up != faces.end(), "grass: up face present");
        if (up != faces.end()) {
            check(up->second.texture == "minecraft:block/grass", "grass: up resolves #all -> grass");
            check(up->second.tintindex == 0, "grass: tintindex 0 parsed");
            check(up->second.uv_explicit && up->second.uv[2] == 16.0f, "grass: explicit uv parsed");
        }
    }

    // --- an element's own light emission (vanilla's cross_emissive) ---
    models["block/emissive_plane"] = R"({
        "elements": [
            { "from": [0, 0, 8], "to": [16, 16, 8], "faces": { "north": {"texture": "#cross"} } },
            { "from": [0, 0, 8], "to": [16, 16, 8], "light_emission": 15,
              "faces": { "north": {"texture": "#cross_emissive"} } }
        ]
    })";
    const ResolvedBlockModel emissive = resolve_block_model("block/emissive_plane", source);
    check(emissive.elements.size() == 2 && emissive.elements[0].light_emission == 0
              && emissive.elements[1].light_emission == 15,
          "emissive plane: element light_emission parsed");

    // --- cached parent chain: different child models share vanilla cube parents ---
    models["block/dirt"] = R"({
        "parent": "block/cube_all",
        "textures": { "all": "minecraft:block/dirt" }
    })";
    std::map<std::string, int> source_calls;
    const ModelSource counted_source =
        [&models, &source_calls](const std::string& id) -> std::optional<std::string> {
            ++source_calls[id];
            const auto it = models.find(id);
            if (it == models.end()) return std::nullopt;
            return it->second;
        };
    const auto resolution_cache = make_block_model_resolution_cache();
    const ResolvedBlockModel cached_stone =
        resolve_block_model_cached("block/stone", counted_source, resolution_cache);
    const ResolvedBlockModel cached_dirt =
        resolve_block_model_cached("block/dirt", counted_source, resolution_cache);
    const BlockModelResolutionCacheStats resolution_stats =
        block_model_resolution_cache_stats(resolution_cache);
    check(cached_stone.elements.size() == 1 && cached_dirt.elements.size() == 1,
          "cache: child models still resolve inherited cube geometry");
    if (cached_dirt.elements.size() == 1) {
        bool dirt_resolved = true;
        for (const auto& [face, model_face] : cached_dirt.elements[0].faces) {
            if (model_face.texture != "minecraft:block/dirt") dirt_resolved = false;
        }
        check(dirt_resolved, "cache: child texture override still resolves after parent hit");
    }
    check(source_calls["block/cube_all"] == 1
              && source_calls["block/cube"] == 1
              && source_calls["block/block"] == 1,
          "cache: shared parent chain is loaded once across child models");
    check(resolution_stats.merged_hit_count == 1
              && resolution_stats.merged_uncached_lookup_count == 5
              && resolution_stats.merged_store_count == 5,
          "cache: parent hit and child stores are reported");

    // 26.2 Material.CODEC object form, inherited through a reference chain.
    models["block/glass"] = R"({"parent":"block/cube_all","textures":{
        "all":{"sprite":"minecraft:block/glass","force_translucent":true}}})";
    for (const auto& glass : {resolve_block_model("block/glass", source),
            resolve_block_model_cached("block/glass", source, resolution_cache)}) {
        for (const auto& [face, material] : glass.elements.at(0).faces) {
            check(material.texture == "minecraft:block/glass",
                  "structured texture resolves through inherited aliases in both paths");
            check(material.force_translucent, "structured material flag follows alias chain");
        }
    }

    models["block/glass_override"] = R"({"parent":"block/glass",
        "textures":{"all":"minecraft:block/stone"}})";
    models["block/glass_default"] = R"({"parent":"block/glass",
        "textures":{"all":{"sprite":"minecraft:block/stone"}}})";
    for (const auto& id : {"block/glass_override", "block/glass_default"}) {
        for (const auto& model : {resolve_block_model(id, source),
                resolve_block_model_cached(id, source, resolution_cache)}) {
            for (const auto& [face, material] : model.elements.at(0).faces) {
                check(material.texture == "minecraft:block/stone" && !material.force_translucent,
                    "child slot replaces sprite and resets inherited translucent flag");
            }
        }
    }
    for (const auto& invalid : {R"({"sprite":"minecraft:block/glass","force_translucent":1})",
            R"({"force_translucent":true})", R"({"sprite":"#all"})", "42", "null"}) {
        models["block/invalid"] = std::string("{\"textures\":{\"all\":") + invalid + "}}";
        for (bool cached : {false, true}) {
            bool rejected = false;
            try {
                if (cached) resolve_block_model_cached("block/invalid", source,
                    make_block_model_resolution_cache());
                else resolve_block_model("block/invalid", source);
            } catch (const std::exception&) { rejected = true; }
            check(rejected, "malformed material fails instead of losing texture identity");
        }
    }

    // --- fail-closed on a missing model ---
    bool threw = false;
    try {
        resolve_block_model("block/does_not_exist", source);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "missing model throws");

    if (g_failures == 0) {
        std::printf("native_asset_block_model_tests: all passed\n");
        return 0;
    }
    std::printf("native_asset_block_model_tests: %d failure(s)\n", g_failures);
    return 1;
}
