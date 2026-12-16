#pragma once

#include <functional>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "mesh/section_mesher.h"            // BlockModelResolver
#include "mesh/section_palette_mesh_entry.h"
#include "seam/block_state_registry_decoder.h"

// The production BlockModelResolver: it closes the loop between the block-state
// registry seam (id -> block name + variant key) and the resource pack's blockstates
// definitions (variant/multipart -> model id), giving the mesher a real
// id -> model resolver entirely owned by native.

namespace renderer::mesh {

// Source of a block's blockstates/<block>.json by resource name ("minecraft:oak_log").
// Missing definitions for model-rendered states fail explicitly.
using BlockStatesSource = std::function<std::optional<std::string>(const std::string& block_name)>;

struct BlockRenderResolverCache;

struct BlockRenderResolverCacheStats {
    std::uint64_t definition_hit_count = 0;
    std::uint64_t definition_uncached_lookup_count = 0;
    std::uint64_t definition_store_count = 0;
    std::uint64_t application_hit_count = 0;
    std::uint64_t application_uncached_lookup_count = 0;
    std::uint64_t application_store_count = 0;
    std::uint64_t baked_hit_count = 0;
    std::uint64_t baked_uncached_lookup_count = 0;
    std::uint64_t baked_store_count = 0;
    std::uint64_t model_baked_hit_count = 0;
    std::uint64_t model_baked_uncached_lookup_count = 0;
    std::uint64_t model_baked_store_count = 0;
    std::uint64_t model_resolution_hit_count = 0;
    std::uint64_t model_resolution_uncached_lookup_count = 0;
    std::uint64_t model_resolution_store_count = 0;
};

std::shared_ptr<BlockRenderResolverCache> make_block_render_resolver_cache();
BlockRenderResolverCacheStats block_render_resolver_cache_stats(
    const std::shared_ptr<BlockRenderResolverCache>& cache);

// Build a BlockModelResolver from the decoded registry + the pack's blockstates
// source. The returned resolver borrows `registry` by reference; keep it alive for
// the resolver's lifetime (the admission path holds it per resource generation).
// It returns every selected application so variants keep x/y rotation and multipart
// blocks render as the union of all matching parts.
BlockModelResolver make_block_render_resolver(const seam::DecodedBlockStateRegistry& registry,
                                              BlockStatesSource blockstates_source);

BlockModelResolver make_block_render_resolver(
    const seam::DecodedBlockStateRegistry& registry,
    BlockStatesSource blockstates_source,
    std::shared_ptr<BlockRenderResolverCache> cache);

using BakedBlockModelBuild =
    std::function<std::shared_ptr<const std::vector<asset::BakedQuad>>()>;
using PaletteMeshEntriesBuild =
    std::function<std::shared_ptr<const std::vector<PaletteMeshEntry>>()>;

std::shared_ptr<const std::vector<asset::BakedQuad>> resolve_cached_baked_block_model(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    std::uint32_t block_state_id,
    const BakedBlockModelBuild& build);

std::shared_ptr<const std::vector<asset::BakedQuad>> resolve_cached_baked_model(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::string& model_id,
    const BakedBlockModelBuild& build);

asset::ResolvedBlockModel resolve_cached_resolved_block_model(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::string& model_id,
    const asset::ModelSource& source);

// Shared per-resource-generation palette cache for immutable model/occlusion entries.
// Callers should copy before adding section-local fluid facts.
std::shared_ptr<const std::vector<PaletteMeshEntry>> resolve_cached_palette_mesh_entries(
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const std::vector<std::uint32_t>& block_palette,
    const PaletteMeshEntriesBuild& build);

// Build a FluidResolver from the decoded registry: maps a block-state id to its fluid
// kind + level for pure fluid blocks (minecraft:water / minecraft:lava), maps
// waterlogged=true states to source-water that preserves the block model, or nullopt
// for dry non-fluid blocks. The returned resolver borrows `registry` by reference;
// keep it alive for the resolver's lifetime.
FluidResolver make_fluid_resolver(const seam::DecodedBlockStateRegistry& registry);

}  // namespace renderer::mesh
