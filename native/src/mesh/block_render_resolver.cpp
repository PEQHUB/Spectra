#include "block_render_resolver.h"
#include "seam/block_state_fluid_facts.h"

#include <condition_variable>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "asset/block_state_definition.h"
#include "asset/block_model.h"
#include "mesh/section_palette_mesh_entry.h"

namespace renderer::mesh {
namespace {

using ModelApplications = std::optional<std::vector<asset::ModelApplication>>;
constexpr std::size_t kMaxCachedPaletteMeshEntries = 512;

std::optional<std::string> load_blockstates_definition(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::string& block_name,
    const BlockStatesSource& blockstates_source);

struct CachedPaletteMeshEntries {
    std::vector<std::uint32_t> block_palette;
    std::shared_ptr<const std::vector<PaletteMeshEntry>> entries;
};

}  // namespace

struct BlockRenderResolverCache {
    BlockRenderResolverCache()
        : model_resolution_cache(asset::make_block_model_resolution_cache()) {}

    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    std::map<std::string, std::optional<std::string>> definitions_by_block;
    std::set<std::string> loading_definitions;
    std::map<std::uint32_t, ModelApplications> applications_by_state_id;
    std::set<std::uint32_t> loading_state_ids;
    std::map<std::uint32_t, std::shared_ptr<const std::vector<asset::BakedQuad>>> baked_quads_by_state_id;
    std::set<std::uint32_t> loading_baked_state_ids;
    std::map<std::string, std::shared_ptr<const std::vector<asset::BakedQuad>>> baked_quads_by_model_id;
    std::set<std::string> loading_baked_model_ids;
    std::list<CachedPaletteMeshEntries> palette_mesh_entry_lru;
    std::map<std::vector<std::uint32_t>, std::list<CachedPaletteMeshEntries>::iterator>
        palette_mesh_entries_by_key;
    std::set<std::vector<std::uint32_t>> loading_palette_mesh_entry_keys;
    std::shared_ptr<asset::BlockModelResolutionCache> model_resolution_cache;
    BlockRenderResolverCacheStats stats;
};

std::shared_ptr<BlockRenderResolverCache> make_block_render_resolver_cache() {
    return std::make_shared<BlockRenderResolverCache>();
}

BlockRenderResolverCacheStats block_render_resolver_cache_stats(
    const std::shared_ptr<BlockRenderResolverCache>& cache) {
    if (!cache) {
        return {};
    }
    std::shared_ptr<asset::BlockModelResolutionCache> model_resolution_cache;
    BlockRenderResolverCacheStats stats;
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        stats = cache->stats;
        model_resolution_cache = cache->model_resolution_cache;
    }
    const asset::BlockModelResolutionCacheStats model_stats =
        asset::block_model_resolution_cache_stats(model_resolution_cache);
    stats.model_resolution_hit_count = model_stats.merged_hit_count;
    stats.model_resolution_uncached_lookup_count =
        model_stats.merged_uncached_lookup_count;
    stats.model_resolution_store_count = model_stats.merged_store_count;
    return stats;
}

#include "block_render_resolver_applications.inl"

std::shared_ptr<const std::vector<asset::BakedQuad>> resolve_cached_baked_block_model(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::uint32_t block_state_id,
    const BakedBlockModelBuild& build) {

    if (!build) {
        return nullptr;
    }
    if (!cache) {
        return build();
    }

    {
        std::unique_lock<std::mutex> lock(cache->mutex);
        for (;;) {
            const auto cached = cache->baked_quads_by_state_id.find(block_state_id);
            if (cached != cache->baked_quads_by_state_id.end()) {
                ++cache->stats.baked_hit_count;
                return cached->second;
            }
            const auto [loading_it, inserted] =
                cache->loading_baked_state_ids.insert(block_state_id);
            if (inserted) {
                (void)loading_it;
                ++cache->stats.baked_uncached_lookup_count;
                break;
            }
            cache->changed.wait(lock);
        }
    }

    std::shared_ptr<const std::vector<asset::BakedQuad>> baked;
    try {
        baked = build();
    } catch (...) {
        baked = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        cache->baked_quads_by_state_id[block_state_id] = baked;
        cache->loading_baked_state_ids.erase(block_state_id);
        ++cache->stats.baked_store_count;
        cache->changed.notify_all();
    }
    return baked;
}

std::shared_ptr<const std::vector<asset::BakedQuad>> resolve_cached_baked_model(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::string& model_id,
    const BakedBlockModelBuild& build) {

    if (!build) {
        return nullptr;
    }
    if (!cache || model_id.empty()) {
        return build();
    }

    {
        std::unique_lock<std::mutex> lock(cache->mutex);
        for (;;) {
            const auto cached = cache->baked_quads_by_model_id.find(model_id);
            if (cached != cache->baked_quads_by_model_id.end()) {
                ++cache->stats.model_baked_hit_count;
                return cached->second;
            }
            const auto [loading_it, inserted] =
                cache->loading_baked_model_ids.insert(model_id);
            if (inserted) {
                (void)loading_it;
                ++cache->stats.model_baked_uncached_lookup_count;
                break;
            }
            cache->changed.wait(lock);
        }
    }

    std::shared_ptr<const std::vector<asset::BakedQuad>> baked;
    try {
        baked = build();
    } catch (...) {
        baked = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        cache->baked_quads_by_model_id[model_id] = baked;
        cache->loading_baked_model_ids.erase(model_id);
        ++cache->stats.model_baked_store_count;
        cache->changed.notify_all();
    }
    return baked;
}

asset::ResolvedBlockModel resolve_cached_resolved_block_model(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::string& model_id,
    const asset::ModelSource& source) {
    if (!cache) {
        return asset::resolve_block_model(model_id, source);
    }
    std::shared_ptr<asset::BlockModelResolutionCache> model_resolution_cache;
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        model_resolution_cache = cache->model_resolution_cache;
    }
    return asset::resolve_block_model_cached(model_id, source, model_resolution_cache);
}

std::shared_ptr<const std::vector<PaletteMeshEntry>> resolve_cached_palette_mesh_entries(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::vector<std::uint32_t>& block_palette,
    const PaletteMeshEntriesBuild& build) {

    if (!build) {
        return nullptr;
    }
    if (!cache) {
        return build();
    }

    {
        std::unique_lock<std::mutex> lock(cache->mutex);
        for (;;) {
            const auto cached = cache->palette_mesh_entries_by_key.find(block_palette);
            if (cached != cache->palette_mesh_entries_by_key.end()) {
                cache->palette_mesh_entry_lru.splice(
                    cache->palette_mesh_entry_lru.begin(),
                    cache->palette_mesh_entry_lru,
                    cached->second);
                return cached->second->entries;
            }
            const auto [loading_it, inserted] =
                cache->loading_palette_mesh_entry_keys.insert(block_palette);
            if (inserted) {
                (void)loading_it;
                break;
            }
            cache->changed.wait(lock);
        }
    }

    std::shared_ptr<const std::vector<PaletteMeshEntry>> entries;
    try {
        entries = build();
    } catch (...) {
        std::lock_guard<std::mutex> lock(cache->mutex);
        cache->loading_palette_mesh_entry_keys.erase(block_palette);
        cache->changed.notify_all();
        throw;
    }

    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        cache->palette_mesh_entry_lru.push_front(
            CachedPaletteMeshEntries{block_palette, entries});
        cache->palette_mesh_entries_by_key.emplace(
            cache->palette_mesh_entry_lru.front().block_palette,
            cache->palette_mesh_entry_lru.begin());
        while (cache->palette_mesh_entry_lru.size() > kMaxCachedPaletteMeshEntries) {
            cache->palette_mesh_entries_by_key.erase(
                cache->palette_mesh_entry_lru.back().block_palette);
            cache->palette_mesh_entry_lru.pop_back();
        }
        cache->loading_palette_mesh_entry_keys.erase(block_palette);
        cache->changed.notify_all();
    }
    return entries;
}

namespace {

std::optional<std::string> load_blockstates_definition(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::string& block_name,
    const BlockStatesSource& blockstates_source) {

    {
        std::unique_lock<std::mutex> lock(cache->mutex);
        for (;;) {
            const auto cached = cache->definitions_by_block.find(block_name);
            if (cached != cache->definitions_by_block.end()) {
                ++cache->stats.definition_hit_count;
                return cached->second;
            }
            const auto [loading_it, inserted] =
                cache->loading_definitions.insert(block_name);
            if (inserted) {
                (void)loading_it;
                ++cache->stats.definition_uncached_lookup_count;
                break;
            }
            cache->changed.wait(lock);
        }
    }

    std::optional<std::string> definition;
    try {
        definition = blockstates_source(block_name);
    } catch (...) {
        definition = std::nullopt;
    }
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        cache->definitions_by_block[block_name] = definition;
        cache->loading_definitions.erase(block_name);
        ++cache->stats.definition_store_count;
        cache->changed.notify_all();
    }
    return definition;
}

}  // namespace

FluidResolver make_fluid_resolver(const seam::DecodedBlockStateRegistry& registry) {
    return [&registry](std::uint32_t block_state_id) -> std::optional<FluidCell> {
        const seam::BlockStateEntry* entry = registry.lookup(block_state_id);
        if (entry == nullptr || entry->is_air()) {
            return std::nullopt;
        }
        if (!seam::valid_block_state_fluid_facts(entry->flags, entry->fluid_facts))
            throw std::runtime_error("block-state-fluid-intent-unimplemented");
        if (!entry->has_fluid()) return std::nullopt;
        const auto facts = entry->fluid_facts;
        const int amount = static_cast<int>((facts & R2_FLUID_AMOUNT_MASK) >> R2_FLUID_AMOUNT_SHIFT);
        const int level = (facts & R2_FLUID_SOURCE) ? 0
            : (facts & R2_FLUID_FALLING) ? 16 - amount : 8 - amount;
        return FluidCell{(facts & R2_FLUID_KIND_MASK) == R2_FLUID_KIND_WATER ? FluidKind::Water : FluidKind::Lava,
            level, (facts & R2_FLUID_REPLACE_MODEL) != 0};
    };
}


}  // namespace renderer::mesh
