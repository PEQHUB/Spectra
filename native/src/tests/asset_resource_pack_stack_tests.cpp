#include "asset/resource_pack_stack.h"
#include "asset/resource_pack_zip.h"
#include "asset/ctm_rules.h"
#include "texture_pack_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

using renderer::asset::ModelSource;
using renderer::asset::ResourcePackFilter;
using renderer::asset::ResourcePackLayer;
using renderer::asset::ResourcePackSource;
using renderer::asset::ResourcePackStack;
using renderer::asset::ResourceSourceKind;
using renderer::asset::canonical_resource_id;
using renderer::asset::resource_relative_path;

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

void write_file(const fs::path& path, const std::string& content) {
    fs::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary);
    stream.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void put_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 8u) & 0xFFu));
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 8u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 16u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 24u) & 0xFFu));
}

struct StoredZipEntry {
    std::string name;
    std::string content;
};

void write_stored_zip(const fs::path& path, const std::vector<StoredZipEntry>& entries) {
    fs::create_directories(path.parent_path());
    std::vector<std::uint8_t> out;
    std::vector<std::uint32_t> local_offsets;
    local_offsets.reserve(entries.size());

    for (const StoredZipEntry& entry : entries) {
        local_offsets.push_back(static_cast<std::uint32_t>(out.size()));
        put_u32(out, 0x04034b50u);
        put_u16(out, 20u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u32(out, 0u);
        put_u32(out, static_cast<std::uint32_t>(entry.content.size()));
        put_u32(out, static_cast<std::uint32_t>(entry.content.size()));
        put_u16(out, static_cast<std::uint16_t>(entry.name.size()));
        put_u16(out, 0u);
        out.insert(out.end(), entry.name.begin(), entry.name.end());
        out.insert(out.end(), entry.content.begin(), entry.content.end());
    }

    const std::uint32_t central_offset = static_cast<std::uint32_t>(out.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const StoredZipEntry& entry = entries[i];
        put_u32(out, 0x02014b50u);
        put_u16(out, 20u);
        put_u16(out, 20u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u32(out, 0u);
        put_u32(out, static_cast<std::uint32_t>(entry.content.size()));
        put_u32(out, static_cast<std::uint32_t>(entry.content.size()));
        put_u16(out, static_cast<std::uint16_t>(entry.name.size()));
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u16(out, 0u);
        put_u32(out, 0u);
        put_u32(out, local_offsets[i]);
        out.insert(out.end(), entry.name.begin(), entry.name.end());
    }

    const std::uint32_t central_size = static_cast<std::uint32_t>(out.size()) - central_offset;
    const bool zip64 = entries.size() > 0xFFFFu;
    if (zip64) {
        // APPNOTE 4.3.14 and 4.3.15: the ZIP64 end record, then its locator.
        const std::uint64_t record_offset = out.size();
        const auto put_u64 = [&](std::uint64_t value) {
            put_u32(out, static_cast<std::uint32_t>(value));
            put_u32(out, static_cast<std::uint32_t>(value >> 32u));
        };
        put_u32(out, 0x06064b50u);
        put_u64(44u);
        put_u16(out, 45u);
        put_u16(out, 45u);
        put_u32(out, 0u);
        put_u32(out, 0u);
        put_u64(entries.size());
        put_u64(entries.size());
        put_u64(central_size);
        put_u64(central_offset);
        put_u32(out, 0x07064b50u);
        put_u32(out, 0u);
        put_u64(record_offset);
        put_u32(out, 1u);
    }
    put_u32(out, 0x06054b50u);
    put_u16(out, 0u);
    put_u16(out, 0u);
    put_u16(out, zip64 ? 0xFFFFu : static_cast<std::uint16_t>(entries.size()));
    put_u16(out, zip64 ? 0xFFFFu : static_cast<std::uint16_t>(entries.size()));
    put_u32(out, central_size);
    put_u32(out, central_offset);
    put_u16(out, 0u);

    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

void write_stored_zip_single(const fs::path& path, const std::string& name, const std::string& content) {
    write_stored_zip(path, {{name, content}});
}

ResourcePackLayer directory_layer(const fs::path& root, const std::string& prefix = "", std::uint32_t flags = 0) {
    return ResourcePackLayer{ResourceSourceKind::Directory, root.string(), prefix, flags};
}

ResourcePackLayer zip_layer(const fs::path& root, const std::string& prefix = "", std::uint32_t flags = 0) {
    return ResourcePackLayer{ResourceSourceKind::Zip, root.string(), prefix, flags};
}

ResourcePackSource source(
    const std::string& id,
    std::uint32_t priority,
    std::vector<ResourcePackLayer> layers,
    std::vector<ResourcePackFilter> filters = {}) {

    ResourcePackSource out;
    out.pack_id = id;
    out.kind = ResourceSourceKind::Directory;
    out.priority_index = priority;
    out.layers = std::move(layers);
    out.filters = std::move(filters);
    return out;
}

#include "ctm_rules_tests.inl"

}  // namespace

int main() {
    // Pure path mapping (no filesystem).
    check(resource_relative_path("models", "minecraft:block/oak_log", "json") ==
              "assets/minecraft/models/block/oak_log.json",
          "path: namespaced model id");
    check(resource_relative_path("blockstates", "oak_log", "json") ==
              "assets/minecraft/blockstates/oak_log.json",
          "path: bare id assumes minecraft");
    check(resource_relative_path("textures", "mymod:block/x", "png") ==
              "assets/mymod/textures/block/x.png",
          "path: custom namespace");
    check(canonical_resource_id("oak_log") == "minecraft:oak_log",
          "identity: bare id uses minecraft namespace");
    check(canonical_resource_id("minecraft:block/oak_log") ==
              "minecraft:block/oak_log",
          "identity: namespaced id is stable");
    check(canonical_resource_id("mymod:block/x") == "mymod:block/x",
          "identity: custom namespace is stable");
    check(canonical_resource_id("").empty(),
          "identity: empty id remains absent");
    check(canonical_resource_id("#all").empty(),
          "identity: unresolved model reference remains absent");

    const fs::path base = fs::temp_directory_path() / "radser2_rps_test";
    std::error_code ec;
    fs::remove_all(base, ec);  // start clean

    const fs::path vanilla = base / "vanilla";
    const fs::path pack = base / "pack";
    const fs::path assets_root = base / "assets_root" / "assets";

    write_file(vanilla / "assets/minecraft/models/block/oak_log.json", R"({"parent":"VANILLA_LOG"})");
    write_file(vanilla / "assets/minecraft/models/block/only_vanilla.json", R"({"parent":"ONLY"})");
    write_file(vanilla / "assets/minecraft/models/block/blocked.json", R"({"parent":"BLOCKED_BASE"})");
    write_file(vanilla / "assets/minecraft/blockstates/oak_log.json",
               R"({"variants":{"axis=y":{"model":"minecraft:block/oak_log"}}})");
    // A later-pushed pack overrides only the oak_log model.
    write_file(pack / "assets/minecraft/models/block/oak_log.json", R"({"parent":"PACK_OVERRIDE"})");
    write_file(pack / "assets/minecraft/models/block/overlayed.json", R"({"parent":"PACK_BASE"})");
    write_file(pack / "overlays/lab/assets/minecraft/models/block/overlayed.json",
               R"({"parent":"PACK_OVERLAY"})");
    write_file(assets_root / "minecraft/models/block/from_assets_root.json", R"({"parent":"ASSETS_ROOT"})");
    // Raw texture bytes (a PNG signature prefix is enough to prove byte-exact reads).
    const std::string png_bytes("\x89PNG\r\n\x1a\n\x01\x02\x03", 11);
    write_file(vanilla / "assets/minecraft/textures/block/stone.png", png_bytes);

    ResourcePackStack stack;
    stack.set_sources({
        source("vanilla", 0, {directory_layer(vanilla)}),
        source("pack", 1, {directory_layer(pack), directory_layer(pack, "overlays/lab")}),
    });


    // Last-pushed pack overrides vanilla for the same id.
    const auto log_model = stack.load_model_json("minecraft:block/oak_log");
    check(log_model.has_value() && log_model->find("PACK_OVERRIDE") != std::string::npos,
          "load: later pack overrides oak_log model");

    // Vanilla-only id still resolves (falls through to the base root).
    const auto only = stack.load_model_json("block/only_vanilla");
    check(only.has_value() && only->find("ONLY") != std::string::npos,
          "load: vanilla-only model falls through");

    const auto overlay = stack.load_model_json("block/overlayed");
    check(overlay.has_value() && overlay->find("PACK_OVERLAY") != std::string::npos,
          "load: overlay layer wins inside its pack");

    const auto bs = stack.load_blockstates_json("minecraft:oak_log");
    check(bs.has_value() && bs->find("axis=y") != std::string::npos, "load: blockstates json");

    const auto tex = stack.load_texture_png("minecraft:block/stone");
    check(tex.has_value() && tex->size() == png_bytes.size(), "load: texture byte count");
    check(tex.has_value() && std::string(tex->begin(), tex->end()) == png_bytes,
          "load: texture bytes are exact");

    check(!stack.load_model_json("minecraft:block/missing").has_value(), "load: missing model -> nullopt");
    check(!stack.load_texture_png("minecraft:block/missing").has_value(), "load: missing texture -> nullopt");

    const fs::path cached_root = base / "cached_pack";
    write_file(cached_root / "assets/minecraft/models/block/cached.json", R"({"parent":"CACHE_A"})");
    ResourcePackStack cached_stack;
    cached_stack.set_sources({
        source("cached", 0, {directory_layer(cached_root)}),
    });
    const auto cached_first = cached_stack.load_model_json("minecraft:block/cached");
    write_file(cached_root / "assets/minecraft/models/block/cached.json", R"({"parent":"CACHE_B"})");
    const auto cached_second = cached_stack.load_model_json("minecraft:block/cached");
    check(cached_first.has_value() && cached_second == cached_first,
          "cache: repeated asset load reuses cached text");
    check(!cached_stack.load_model_json("minecraft:block/cache_missing").has_value(),
          "cache: missing test model remains absent");
    check(!cached_stack.load_model_json("minecraft:block/cache_missing").has_value(),
          "cache: repeated missing model remains absent");
    cached_stack.set_sources({
        source("cached", 0, {directory_layer(cached_root)}),
    });
    const auto cached_after_reset = cached_stack.load_model_json("minecraft:block/cached");
    check(cached_after_reset.has_value() && cached_after_reset->find("CACHE_B") != std::string::npos,
          "cache: set_sources resets cached bytes for pack reload");

    const fs::path text_singleflight_root = base / "text_singleflight_pack";
    write_file(
        text_singleflight_root / "assets/minecraft/blockstates/shared_text.json",
        R"({"variants":{"":{"model":"minecraft:block/stone"}}})");
    ResourcePackStack text_singleflight_stack;
    text_singleflight_stack.set_sources({
        source("text-singleflight", 0, {directory_layer(text_singleflight_root)}),
    });
    constexpr int kTextSingleFlightThreadCount = 8;
    std::atomic<int> text_ready_count{0};
    std::atomic<bool> text_start{false};
    std::array<std::size_t, kTextSingleFlightThreadCount> loaded_text_sizes{};
    std::vector<std::thread> text_threads;
    text_threads.reserve(kTextSingleFlightThreadCount);
    for (int i = 0; i < kTextSingleFlightThreadCount; ++i) {
        text_threads.emplace_back([&, i]() {
            text_ready_count.fetch_add(1, std::memory_order_release);
            while (!text_start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const auto loaded =
                text_singleflight_stack.load_blockstates_json("minecraft:shared_text");
            loaded_text_sizes[static_cast<std::size_t>(i)] =
                loaded.has_value() ? loaded->size() : 0u;
        });
    }
    while (text_ready_count.load(std::memory_order_acquire) != kTextSingleFlightThreadCount) {
        std::this_thread::yield();
    }
    text_start.store(true, std::memory_order_release);
    for (std::thread& thread : text_threads) {
        thread.join();
    }
    bool all_loaded_shared_text = true;
    for (std::size_t loaded_size : loaded_text_sizes) {
        all_loaded_shared_text = all_loaded_shared_text && loaded_size > 0;
    }
    const renderer::asset::ResourcePackCacheStats text_singleflight_stats =
        text_singleflight_stack.cache_stats();
    check(all_loaded_shared_text, "cache: concurrent same-text loads all receive JSON");
    check(
        text_singleflight_stats.text_uncached_lookup_count == 1
            && text_singleflight_stats.text_store_count == 1
            && text_singleflight_stats.text_hit_count == kTextSingleFlightThreadCount - 1,
        "cache: concurrent same-text load is single-flight without filling byte cache");

    const fs::path shared_cache_root = base / "shared_texture_cache_pack";
    const std::string shared_cached_texture(1024 * 1024, 'p');
    write_file(
        shared_cache_root / "assets/minecraft/textures/block/shared_cached.png",
        shared_cached_texture);
    ResourcePackStack shared_cache_stack;
    shared_cache_stack.set_sources({
        source("shared-cache", 0, {directory_layer(shared_cache_root)}),
    });
    const auto shared_first =
        shared_cache_stack.load_texture_png_shared("minecraft:block/shared_cached");
    const auto shared_second =
        shared_cache_stack.load_texture_png_shared("minecraft:block/shared_cached");
    check(
        shared_first && shared_second && shared_first.get() == shared_second.get(),
        "cache: shared texture loads reuse the same immutable byte buffer");
    check(
        shared_first && shared_first->size() == shared_cached_texture.size(),
        "cache: shared texture byte count");

    const fs::path singleflight_root = base / "singleflight_pack";
    const std::string shared_texture(2 * 1024 * 1024, 's');
    write_file(singleflight_root / "assets/minecraft/textures/block/shared.png", shared_texture);
    ResourcePackStack singleflight_stack;
    singleflight_stack.set_sources({
        source("singleflight", 0, {directory_layer(singleflight_root)}),
    });
    constexpr int kSingleFlightThreadCount = 8;
    std::atomic<int> ready_count{0};
    std::atomic<bool> start{false};
    std::array<std::size_t, kSingleFlightThreadCount> loaded_sizes{};
    std::vector<std::thread> threads;
    threads.reserve(kSingleFlightThreadCount);
    for (int i = 0; i < kSingleFlightThreadCount; ++i) {
        threads.emplace_back([&, i]() {
            ready_count.fetch_add(1, std::memory_order_release);
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const auto loaded = singleflight_stack.load_texture_png("minecraft:block/shared");
            loaded_sizes[static_cast<std::size_t>(i)] = loaded.has_value() ? loaded->size() : 0u;
        });
    }
    while (ready_count.load(std::memory_order_acquire) != kSingleFlightThreadCount) {
        std::this_thread::yield();
    }
    start.store(true, std::memory_order_release);
    for (std::thread& thread : threads) {
        thread.join();
    }
    bool all_loaded_shared_texture = true;
    for (std::size_t loaded_size : loaded_sizes) {
        all_loaded_shared_texture = all_loaded_shared_texture && loaded_size == shared_texture.size();
    }
    const renderer::asset::ResourcePackCacheStats singleflight_stats =
        singleflight_stack.cache_stats();
    check(all_loaded_shared_texture, "cache: concurrent same-resource loads all receive bytes");
    check(
        singleflight_stats.uncached_lookup_count == 1
            && singleflight_stats.byte_store_count == 1
            && singleflight_stats.byte_hit_count == kSingleFlightThreadCount - 1,
        "cache: concurrent same-resource load is single-flight");

    ResourcePackStack filtered;
    filtered.set_sources({
        source("vanilla", 0, {directory_layer(vanilla)}),
        source("filtering-pack", 1, {directory_layer(base / "empty_filter_pack")},
               {ResourcePackFilter{"minecraft", R"(models/block/blocked_.*\.json)", 0}}),
    });
    check(!filtered.load_model_json("minecraft:block/blocked_a").has_value(),
          "filter: higher pack stops descent without replacement");
    check(!filtered.load_model_json("minecraft:block/blocked_b").has_value(),
          "filter: repeated pattern match stops descent without replacement");

    ResourcePackStack duplicate_filter;
    duplicate_filter.set_sources({
        source("vanilla", 0, {directory_layer(vanilla)}),
        source("filtering-pack", 1, {directory_layer(base / "empty_filter_pack")},
               {ResourcePackFilter{"minecraft", R"(models/block/blocked\.json)", 0},
                ResourcePackFilter{"minecraft", R"(models/block/blocked\.json)", 0}}),
    });
    check(!duplicate_filter.load_model_json("minecraft:block/blocked").has_value(),
          "filter: duplicate compiled filters still stop descent");
    check(!duplicate_filter.load_model_json("minecraft:block/blocked").has_value(),
          "filter: repeated duplicate-filter load remains blocked");

    ResourcePackStack literal_filter;
    literal_filter.set_sources({
        source("vanilla", 0, {directory_layer(vanilla)}),
        source("filtering-pack", 1, {directory_layer(base / "empty_filter_pack")},
               {ResourcePackFilter{"minecraft", "models/block/literal[.json", 0}}),
    });
    check(!literal_filter.load_model_json("minecraft:block/literal[").has_value(),
          "filter: invalid Java regex still falls back to exact literal match");

    ResourcePackStack assets_root_stack;
    assets_root_stack.set_sources({
        source("vanilla-assets-root", 0, {directory_layer(assets_root, "", 1u)}),
    });
    const auto assets_root_model = assets_root_stack.load_model_json("minecraft:block/from_assets_root");
    check(assets_root_model.has_value() && assets_root_model->find("ASSETS_ROOT") != std::string::npos,
          "load: vanilla assets-root layer strips assets prefix");

    const fs::path vanilla_zip = base / "vanilla.zip";
    write_stored_zip_single(
        vanilla_zip,
        "assets/minecraft/blockstates/stone.json",
        R"({"variants":{"":{"model":"minecraft:block/stone"}}})");
    ResourcePackStack zip_stack;
    zip_stack.set_sources({
        source("vanilla-zip", 0, {zip_layer(vanilla_zip)}),
    });
    const auto zip_blockstates = zip_stack.load_blockstates_json("minecraft:stone");
    check(zip_blockstates.has_value() && zip_blockstates->find("block/stone") != std::string::npos,
          "load: zip-backed vanilla blockstates");

    constexpr int kZipSingleFlightThreadCount = 8;
    const fs::path multi_zip = base / "multi_texture.zip";
    std::vector<StoredZipEntry> multi_zip_entries;
    multi_zip_entries.reserve(kZipSingleFlightThreadCount);
    for (int i = 0; i < kZipSingleFlightThreadCount; ++i) {
        multi_zip_entries.push_back(StoredZipEntry{
            "assets/minecraft/textures/block/zip_shared_" + std::to_string(i) + ".png",
            std::string(512 * 1024, static_cast<char>('a' + i)),
        });
    }
    write_stored_zip(multi_zip, multi_zip_entries);
    ResourcePackStack zip_singleflight_stack;
    zip_singleflight_stack.set_sources({
        source("multi-texture-zip", 0, {zip_layer(multi_zip)}),
    });
    std::atomic<int> zip_ready_count{0};
    std::atomic<bool> zip_start{false};
    std::array<std::size_t, kZipSingleFlightThreadCount> zip_loaded_sizes{};
    std::vector<std::thread> zip_threads;
    zip_threads.reserve(kZipSingleFlightThreadCount);
    for (int i = 0; i < kZipSingleFlightThreadCount; ++i) {
        zip_threads.emplace_back([&, i]() {
            zip_ready_count.fetch_add(1, std::memory_order_release);
            while (!zip_start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const auto loaded =
                zip_singleflight_stack.load_texture_png(
                    "minecraft:block/zip_shared_" + std::to_string(i));
            zip_loaded_sizes[static_cast<std::size_t>(i)] =
                loaded.has_value() ? loaded->size() : 0u;
        });
    }
    while (zip_ready_count.load(std::memory_order_acquire) != kZipSingleFlightThreadCount) {
        std::this_thread::yield();
    }
    zip_start.store(true, std::memory_order_release);
    for (std::thread& thread : zip_threads) {
        thread.join();
    }
    bool all_loaded_zip_textures = true;
    for (std::size_t loaded_size : zip_loaded_sizes) {
        all_loaded_zip_textures = all_loaded_zip_textures && loaded_size == 512u * 1024u;
    }
    check(all_loaded_zip_textures, "zip: concurrent loads from one archive all receive bytes");

    // More entries than a 16-bit count holds (PKWARE APPNOTE 4.3.14): Patrix
    // ships 35,009 files, and packs grow.
    const fs::path big_zip = base / "zip64.zip";
    std::vector<StoredZipEntry> big_entries;
    big_entries.reserve(70000u);
    for (int i = 0; i < 70000; ++i) {
        big_entries.push_back(StoredZipEntry{
            "assets/minecraft/optifine/ctm/x/" + std::to_string(i) + ".properties", std::to_string(i)});
    }
    write_stored_zip(big_zip, big_entries);
    const auto big_archive = renderer::asset::detail::ZipArchive::open(big_zip);
    std::vector<std::string> big_listing;
    if (big_archive) {
        big_archive->list("assets/minecraft/optifine/ctm/", big_listing);
    }
    const auto last_entry = big_archive ? big_archive->read("assets/minecraft/optifine/ctm/x/69999.properties")
                                        : std::nullopt;
    check(big_listing.size() == 70000u && last_entry.has_value()
              && std::string(last_entry->begin(), last_entry->end()) == "69999",
          "zip64: every entry of a ZIP64 archive lists and reads");

    // FallbackResourceManager.listResources: a higher pack's filter hides a
    // lower pack's file unless the higher pack has that file itself.
    const fs::path low_zip = base / "list-low.zip";
    const fs::path high_dir = base / "list-high";
    write_stored_zip(low_zip, {
        {"assets/minecraft/optifine/ctm/a.properties", "low"},
        {"assets/minecraft/optifine/ctm/b.properties", "low"},
        {"assets/minecraft/optifine/ctm/c.properties", "low"},
        {"assets/minecraft/textures/block/stone.png", "low"},
    });
    write_file(high_dir / "assets/minecraft/optifine/ctm/b.properties", "high");
    ResourcePackStack listing_stack;
    listing_stack.set_sources({
        source("low", 0, {zip_layer(low_zip)}),
        source("high", 1, {directory_layer(high_dir)},
               {ResourcePackFilter{"minecraft", R"(optifine/ctm/[bc]\.properties)"}}),
    });
    const std::vector<std::string> listed = listing_stack.list_files("assets/minecraft/optifine/ctm/");
    const auto b_bytes = listing_stack.read_asset_shared("assets/minecraft/optifine/ctm/b.properties");
    check(listed == std::vector<std::string>{
              "assets/minecraft/optifine/ctm/a.properties", "assets/minecraft/optifine/ctm/b.properties"}
              && b_bytes && std::string(b_bytes->begin(), b_bytes->end()) == "high",
          "list: a higher pack's filter hides lower files it does not replace");


    // A pack made for 1.20 names short grass "grass" (renamed in 1.20.3) and
    // ships its normal map under that name; vanilla has only the new name.
    // The old pack still wins over vanilla, for the texture and its map.
    const fs::path legacy_vanilla = base / "legacy-vanilla";
    const fs::path legacy_pack = base / "legacy-pack";
    write_file(legacy_vanilla / "assets/minecraft/textures/block/short_grass.png", "vanilla");
    write_file(legacy_pack / "assets/minecraft/textures/block/grass.png", "pack");
    write_file(legacy_pack / "assets/minecraft/textures/block/grass_n.png", "pack normal");
    ResourcePackStack legacy_stack;
    legacy_stack.set_sources({
        source("vanilla", 0, {directory_layer(legacy_vanilla)}),
        source("pack-1.20", 1, {directory_layer(legacy_pack)}),
    });
    const auto legacy_albedo = legacy_stack.load_texture_png("minecraft:block/short_grass");
    const auto legacy_normal = legacy_stack.load_texture_png("minecraft:block/short_grass_n");
    check(legacy_albedo && std::string(legacy_albedo->begin(), legacy_albedo->end()) == "pack"
              && legacy_normal && std::string(legacy_normal->begin(), legacy_normal->end()) == "pack normal",
          "legacy: an older pack supplies a renamed texture and its map under their old names");

    test_ctm_random_seed();
    test_ctm_rules();
    test_ctm_full();
    test_ctm_compact();
    test_ctm_horizontal_vertical();
    test_ctm_top();
    test_ctm_overlay();
    test_ctm_overlay_connected();

    fs::remove_all(base, ec);  // cleanup

    if (g_failures == 0) {
        std::printf("native_asset_resource_pack_stack_tests: all passed\n");
        return 0;
    }
    std::printf("native_asset_resource_pack_stack_tests: %d failure(s)\n", g_failures);
    return 1;
}
