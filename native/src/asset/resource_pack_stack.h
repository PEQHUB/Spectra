#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "block_model.h"  // ModelSource
#include "resource_id.h"  // canonical_resource_id

// Native reads resource-pack assets directly (north_star pivot): models, blockstates,
// and textures resolved from Minecraft's selected source manifest. Packs are ordered
// by FallbackResourceManager push order; later packs win, and a matching filter on a
// higher-priority pack stops descent even when that pack has no replacement.
// Resource ids follow Minecraft's "namespace:path" form ("minecraft" assumed when
// the namespace is omitted).

namespace renderer::asset {

// Map a resource id + asset category to its pack-relative file path, e.g.
// ("models", "minecraft:block/oak_log", "json") -> "assets/minecraft/models/block/oak_log.json".
std::string resource_relative_path(const std::string& category, const std::string& resource_id,
                                   const std::string& extension);

enum class ResourceSourceKind : std::uint32_t {
    Directory = 1,
    Zip = 2,
    Forwarded = 3,
};

struct ResourcePackLayer {
    ResourceSourceKind kind = ResourceSourceKind::Forwarded;
    std::string root_path;
    std::string prefix;
    std::uint32_t flags = 0;
};

struct ResourcePackFilter {
    std::string namespace_pattern;  // Java regex; empty means wildcard.
    std::string path_pattern;       // Java regex over the PackType-relative path.
    std::uint32_t flags = 0;
};

struct ResourcePackSource {
    std::string pack_id;
    ResourceSourceKind kind = ResourceSourceKind::Forwarded;
    std::uint32_t priority_index = 0;
    std::uint32_t flags = 0;
    std::vector<ResourcePackLayer> layers;    // base first, overlays after.
    std::vector<ResourcePackFilter> filters;  // descent-stop filters.
};

// A file and the pack it came from.
struct LocatedAsset {
    // Null when no pack has the file.
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;
    // The pack's place among the selected packs, 0 the lowest (vanilla).
    std::uint32_t pack_rank = 0;
    // The pack is RADSER2's own material maps (R2_SOURCE_RADSER2_MATERIALS).
    bool radser2_materials = false;
};

struct ResourcePackCacheStats {
    std::uint64_t cached_byte_entry_count = 0;
    std::uint64_t cached_missing_entry_count = 0;
    std::uint64_t cached_text_entry_count = 0;
    std::uint64_t cached_byte_total = 0;
    std::uint64_t cached_text_total = 0;
    std::uint64_t byte_hit_count = 0;
    std::uint64_t missing_hit_count = 0;
    std::uint64_t text_hit_count = 0;
    std::uint64_t uncached_lookup_count = 0;
    std::uint64_t text_uncached_lookup_count = 0;
    std::uint64_t byte_store_count = 0;
    std::uint64_t missing_store_count = 0;
    std::uint64_t text_store_count = 0;
    std::uint64_t cached_filter_pattern_count = 0;
    // Layers list_files could not list, so their files are missing from it.
    std::uint64_t listing_failure_count = 0;
    std::uint64_t filter_pattern_compile_count = 0;
    std::uint64_t filter_pattern_plain_literal_count = 0;
    std::uint64_t filter_pattern_literal_fallback_count = 0;
};

class ResourcePackStack {
public:
    ResourcePackStack();

    void set_sources(std::vector<ResourcePackSource> sources);

    bool empty() const;
    std::size_t source_count() const;
    std::size_t layer_count() const;
    std::size_t filter_count() const;
    // Layers native cannot read: zip layers whose archive did not open, and
    // forwarded layers.
    std::size_t unreadable_layer_count() const;
    ResourcePackCacheStats cache_stats() const;

    // models/<path>.json by model id ("minecraft:block/oak_log" or bare "block/oak_log").
    std::optional<std::string> load_model_json(const std::string& model_id) const;
    // blockstates/<block>.json by block name ("minecraft:oak_log").
    std::optional<std::string> load_blockstates_json(const std::string& block_name) const;
    // textures/<path>.png RAW file bytes (decode with load_png_rgba_from_memory).
    std::optional<std::vector<std::uint8_t>> load_texture_png(const std::string& texture_id) const;
    // Shared immutable PNG bytes for hot meshing paths; cache hits return the cached
    // byte buffer without copying large texture payloads.
    std::shared_ptr<const std::vector<std::uint8_t>> load_texture_png_shared(
        const std::string& texture_id) const;
    // Any pack-relative file ("assets/minecraft/optifine/ctm/x.properties"),
    // from the highest pack that has it; cached like the loaders above.
    std::shared_ptr<const std::vector<std::uint8_t>> read_asset_shared(
        const std::string& relative) const;
    // The same, with the pack it came from.
    LocatedAsset locate_asset(const std::string& relative) const;
    // One pack's own file, whatever higher packs hold: per-pack settings
    // such as optifine/texture.properties. Uncached.
    std::optional<std::vector<std::uint8_t>> read_pack_asset(
        std::uint32_t pack_rank, const std::string& relative) const;
    std::uint32_t pack_count() const;
    // The pack is RADSER2's own material maps (R2_SOURCE_RADSER2_MATERIALS).
    bool pack_is_radser2_materials(std::uint32_t pack_rank) const;
    // Every file under `relative_directory` ("assets/minecraft/optifine/ctm/"),
    // resolved as Minecraft's FallbackResourceManager.listResources does: each
    // path once, without paths that a higher pack's filter hides and no higher
    // pack provides. Sorted.
    std::vector<std::string> list_files(std::string_view relative_directory) const;
    // One pack's files under assets/<namespace>/<namespace_directory> for
    // every namespace, its overlays merged and no filter applied, as
    // PackResources.listResources lists a single pack (Continuity reads
    // optifine/ctm so). Layers that could not be listed add to `failures`.
    // Sorted.
    std::vector<std::string> list_pack_files(
        std::uint32_t pack_rank, std::string_view namespace_directory, std::uint64_t* failures) const;
    // Whether the pack the texture loads from is RADSER2's own material maps
    // (R2_SOURCE_RADSER2_MATERIALS on its source).
    bool texture_from_radser2_materials(const std::string& texture_id) const;

    // Adapters for resolve_block_model / make_block_render_resolver. Both borrow this
    // stack by reference; keep the stack alive for the returned callables' lifetime.
    ModelSource model_source() const;
    ModelSource blockstates_source() const;  // same signature as mesh::BlockStatesSource

private:
    struct ResourceIdentifier {
        std::string name_space;
        std::string path;
    };
    struct Cache;
    struct Lookup;

    std::optional<std::vector<std::uint8_t>> read_bytes(const std::string& relative) const;
    std::shared_ptr<const std::vector<std::uint8_t>> read_bytes_shared(
        const std::string& relative) const;
    LocatedAsset read_bytes_uncached(const std::string& relative) const;
    LocatedAsset locate_cached(const std::string& relative) const;
    struct CompiledResourcePackLayer;
    struct CompiledResourcePackSource;
    std::optional<std::vector<std::uint8_t>> read_layer_bytes(
        const CompiledResourcePackLayer& layer,
        const std::string& relative) const;
    // False when the layer could not be listed (an unreadable archive or
    // directory, a failed forwarded call).
    static bool list_layer_files(
        const CompiledResourcePackLayer& layer,
        std::string_view relative_directory,
        std::vector<std::string>& out);
    std::optional<std::string> read_text(const std::string& relative) const;
    std::shared_ptr<const std::string> read_text_shared(const std::string& relative) const;
    bool filter_matches(const CompiledResourcePackSource& source, const ResourceIdentifier& id) const;
    static ResourceIdentifier identifier_for_relative(const std::string& relative);
    static CompiledResourcePackLayer compile_layer(const ResourcePackLayer& layer);
    static std::shared_ptr<const Lookup> compile_lookup(
        std::vector<ResourcePackSource> sources,
        ResourcePackCacheStats& initial_stats);

    std::shared_ptr<const Lookup> lookup_;
    std::shared_ptr<Cache> cache_;
};

}  // namespace renderer::asset
