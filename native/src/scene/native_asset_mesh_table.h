#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "asset/block_model.h"
#include "asset/ctm_rules.h"
#include "asset/block_state_definition.h"
#include "asset/model_geometry.h"
#include "asset/model_application_transform.h"
#include "material/black_body_emitters.h"
#include "mesh/section_model_occlusion.h"
#include "seam/block_state_registry_decoder.h"

namespace renderer::scene {

using NativeBlockStatesSource =
    std::function<std::optional<std::string>(const std::string& block_name)>;

struct NativePreparedWeightedAlternative {
    std::uint32_t weight = 1;
    std::shared_ptr<const std::vector<asset::BakedQuad>> baked_quads;
};

struct NativePreparedWeightedGroup {
    std::uint32_t choice_group = 0;
    std::vector<NativePreparedWeightedAlternative> alternatives;
};

struct NativePreparedBlockStateMesh {
    std::uint32_t block_state_id = 0;
    std::string block_name;
    std::string variant_key;
    std::shared_ptr<const std::vector<asset::BakedQuad>> baked_quads;
    std::vector<NativePreparedWeightedGroup> weighted_groups;
    std::uint8_t light_emission = 0;  // Minecraft getLightEmission()
    // The black-body group the light is given off in (material/black_body_emitters.h).
    std::int32_t emitter_group = 0;
    // An emitting state some of whose quads' textures have emission maps
    // (GOAL.md G2): it glows only where they mark (kWorldRtFlagEmissionMasked).
    bool emission_masked = false;
    // A full-cube model whose engine occlusion shape is a full block on
    // every side (seam::BlockStateEntry::not_occluding).
    bool occludes = false;
    // What an opaque model that does not occlude lies on of its cell's faces,
    // where water beside it draws no face; null for none.
    std::shared_ptr<const mesh::ModelFaceCover> face_cover;
    std::uint8_t skip_own_faces = 0;  // bit per CubeFace, against the same block
    bool solid = false;  // seam::BlockStateEntry::solid
    bool renderable = false;
    bool failed = false;
    std::string blocker;
    // The connected-texture rules its quads' textures meet; null for none.
    std::shared_ptr<const asset::CtmStateRules> ctm;
    // For a connected-texture rule on a neighbouring cell: a full-cube model,
    // the stand-in for BlockState.isCollisionShapeFullBlock, which the seam
    // does not carry; and the overlay rules that match the state as a block
    // (null for none).
    bool full_cube = false;
    std::shared_ptr<const asset::CtmNeighbourMatches> ctm_neighbour;
};

struct NativeAssetMeshTableStats {
    std::uint64_t requested_state_count = 0;
    std::uint64_t unique_state_count = 0;
    std::uint64_t shared_prepared_state_hit_count = 0;
    std::uint64_t prepared_state_store_count = 0;
    std::uint64_t blockstates_source_lookup_count = 0;
    std::uint64_t model_resolution_lookup_count = 0;
    std::uint64_t base_model_bake_count = 0;
    std::uint64_t shared_base_model_hit_count = 0;
    std::uint64_t application_quad_store_count = 0;
    std::uint64_t shared_application_quad_hit_count = 0;
    std::uint64_t weighted_group_count = 0;
    std::uint64_t renderable_state_count = 0;
    std::uint64_t failed_state_count = 0;
};

struct NativeAssetMeshTableCacheStats {
    std::uint64_t prepared_hit_count = 0;
    std::uint64_t prepared_uncached_lookup_count = 0;
    std::uint64_t prepared_store_count = 0;
    // Drawn emitting states without emission maps: they glow all over.
    std::uint64_t unmapped_emitter_state_count = 0;
};

struct NativeAssetMeshTableCache {
    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    // Shared, never copied: every section's table holds the same entries.
    std::unordered_map<std::uint32_t, std::shared_ptr<const NativePreparedBlockStateMesh>> prepared_by_state_id;
    std::unordered_set<std::uint32_t> loading_state_ids;
    NativeAssetMeshTableCacheStats stats;
    // The registry's blocks' property values, for connected-texture rules;
    // made once, when a table first needs them.
    std::shared_ptr<const asset::CtmBlockDomains> ctm_domains;
};

inline std::shared_ptr<NativeAssetMeshTableCache> make_native_asset_mesh_table_cache() {
    return std::make_shared<NativeAssetMeshTableCache>();
}

inline NativeAssetMeshTableCacheStats native_asset_mesh_table_cache_stats(
    const std::shared_ptr<NativeAssetMeshTableCache>& cache) {
    if (!cache) {
        return {};
    }
    std::lock_guard<std::mutex> lock(cache->mutex);
    return cache->stats;
}

struct NativeAssetMeshTableBuildInput {
    std::uint64_t registry_generation = 0;
    std::uint64_t resource_generation = 0;
    const seam::DecodedBlockStateRegistry* registry = nullptr;
    std::vector<std::uint32_t> block_state_ids;
    NativeBlockStatesSource blockstates_source;
    asset::ModelSource model_source;
    std::shared_ptr<NativeAssetMeshTableCache> cache;
    // Whether a texture's emission map says which of its texels glow; none
    // when unset.
    using TextureMarksEmission = std::function<bool(asset::TextureHandle texture)>;
    TextureMarksEmission texture_marks_emission;
    // The packs' connected-texture rules; none when null.
    std::shared_ptr<const asset::CtmRules> ctm_rules;
};

class NativeAssetMeshTable {
public:
    NativeAssetMeshTable() = default;

    NativeAssetMeshTable(
        std::uint64_t registry_generation,
        std::uint64_t resource_generation,
        std::vector<std::shared_ptr<const NativePreparedBlockStateMesh>> entries,
        NativeAssetMeshTableStats stats,
        std::shared_ptr<const asset::CtmRules> ctm_rules = nullptr)
        : registry_generation_(registry_generation),
          resource_generation_(resource_generation),
          entries_(std::move(entries)),
          stats_(stats),
          ctm_rules_(std::move(ctm_rules)) {

        std::sort(
            entries_.begin(),
            entries_.end(),
            [](const std::shared_ptr<const NativePreparedBlockStateMesh>& a,
               const std::shared_ptr<const NativePreparedBlockStateMesh>& b) {
                return a->block_state_id < b->block_state_id;
            });
    }

    std::uint64_t registry_generation() const { return registry_generation_; }
    std::uint64_t resource_generation() const { return resource_generation_; }
    const NativeAssetMeshTableStats& stats() const { return stats_; }
    // The rules entries' ctm index into; null without any.
    const asset::CtmRules* ctm_rules() const { return ctm_rules_.get(); }
    const NativePreparedBlockStateMesh* lookup(std::uint32_t block_state_id) const {
        const auto it =
            std::lower_bound(
                entries_.begin(),
                entries_.end(),
                block_state_id,
                [](const std::shared_ptr<const NativePreparedBlockStateMesh>& entry, std::uint32_t id) {
                    return entry->block_state_id < id;
                });
        if (it == entries_.end() || (*it)->block_state_id != block_state_id) {
            return nullptr;
        }
        return it->get();
    }

private:
    std::uint64_t registry_generation_ = 0;
    std::uint64_t resource_generation_ = 0;
    std::vector<std::shared_ptr<const NativePreparedBlockStateMesh>> entries_;
    NativeAssetMeshTableStats stats_{};
    std::shared_ptr<const asset::CtmRules> ctm_rules_;
};

#include "scene/native_asset_mesh_table_detail.inl"

namespace detail {

struct NativeAssetMeshBuildContext {
    NativeBlockStatesSource blockstates_source;
    asset::ModelSource model_source;
    NativeAssetMeshTableBuildInput::TextureMarksEmission texture_marks_emission;
    std::shared_ptr<NativeAssetMeshTableCache> prepared_cache;
    std::shared_ptr<asset::BlockModelResolutionCache> model_resolution_cache =
        asset::make_block_model_resolution_cache();
    std::unordered_map<std::string, std::optional<std::string>> blockstates_by_block;
    std::unordered_map<std::string, std::shared_ptr<const std::vector<asset::BakedQuad>>>
        base_quads_by_model;
    std::unordered_map<std::string, std::shared_ptr<const std::vector<asset::BakedQuad>>>
        application_quads_by_key;
    NativeAssetMeshTableStats stats;
    std::shared_ptr<const asset::CtmRules> ctm_rules;
    std::shared_ptr<const asset::CtmBlockDomains> ctm_domains;
};

inline std::optional<std::string> blockstates_for(
    NativeAssetMeshBuildContext& context,
    const std::string& block_name) {
    const auto cached = context.blockstates_by_block.find(block_name);
    if (cached != context.blockstates_by_block.end()) {
        return cached->second;
    }
    std::optional<std::string> value;
    if (context.blockstates_source) {
        value = context.blockstates_source(block_name);
    }
    context.blockstates_by_block.emplace(block_name, value);
    ++context.stats.blockstates_source_lookup_count;
    return value;
}

inline std::shared_ptr<const std::vector<asset::BakedQuad>> base_quads_for_model(
    NativeAssetMeshBuildContext& context,
    const std::string& model_id) {
    const auto cached = context.base_quads_by_model.find(model_id);
    if (cached != context.base_quads_by_model.end()) {
        ++context.stats.shared_base_model_hit_count;
        return cached->second;
    }
    ++context.stats.model_resolution_lookup_count;
    const asset::ResolvedBlockModel resolved =
        asset::resolve_block_model_cached(
            model_id,
            context.model_source,
            context.model_resolution_cache);
    auto quads = std::make_shared<const std::vector<asset::BakedQuad>>(
        asset::bake_block_model(resolved));
    context.base_quads_by_model.emplace(model_id, quads);
    ++context.stats.base_model_bake_count;
    return quads;
}

inline std::shared_ptr<const std::vector<asset::BakedQuad>> quads_for_application(
    NativeAssetMeshBuildContext& context,
    const asset::ModelApplication& application) {
    if (application.model.empty()) {
        return std::make_shared<const std::vector<asset::BakedQuad>>();
    }
    const std::string key = application_quad_key(application);
    const auto cached = context.application_quads_by_key.find(key);
    if (cached != context.application_quads_by_key.end()) {
        ++context.stats.shared_application_quad_hit_count;
        return cached->second;
    }

    const std::shared_ptr<const std::vector<asset::BakedQuad>> base_quads =
        base_quads_for_model(context, application.model);
    std::shared_ptr<const std::vector<asset::BakedQuad>> quads = base_quads;
    if (base_quads != nullptr
        && !base_quads->empty()
        && !is_unrotated_application(application)) {
        std::vector<asset::BakedQuad> rotated = *base_quads;
        asset::apply_model_application_transform(rotated, application);
        quads =
            std::make_shared<const std::vector<asset::BakedQuad>>(std::move(rotated));
    }
    context.application_quads_by_key.emplace(key, quads);
    ++context.stats.application_quad_store_count;
    return quads;
}

inline std::shared_ptr<const std::vector<asset::BakedQuad>> compose_applications(
    NativeAssetMeshBuildContext& context,
    const std::vector<asset::ModelApplication>& applications) {
    std::vector<asset::BakedQuad> out;
    std::shared_ptr<const std::vector<asset::BakedQuad>> direct_single;
    bool composing = false;
    const auto start_composing = [&]() {
        if (composing) {
            return;
        }
        if (direct_single != nullptr) {
            out.insert(out.end(), direct_single->begin(), direct_single->end());
            direct_single.reset();
        }
        composing = true;
    };

    for (const asset::ModelApplication& application : applications) {
        if (application_has_weighted_choice(application)) {
            continue;
        }
        const std::shared_ptr<const std::vector<asset::BakedQuad>> quads =
            quads_for_application(context, application);
        if (quads == nullptr || quads->empty()) {
            continue;
        }
        if (is_unrotated_application(application)
            && !composing
            && direct_single == nullptr) {
            direct_single = quads;
            continue;
        }
        start_composing();
        out.insert(out.end(), quads->begin(), quads->end());
    }
    if (!composing) {
        return direct_single;
    }
    if (out.empty()) {
        return nullptr;
    }
    return std::make_shared<const std::vector<asset::BakedQuad>>(std::move(out));
}

inline std::vector<NativePreparedWeightedGroup> prepare_weighted_groups(
    NativeAssetMeshBuildContext& context,
    const std::vector<asset::ModelApplication>& applications) {
    std::vector<NativePreparedWeightedGroup> groups;
    for (std::size_t i = 0; i < applications.size();) {
        const asset::ModelApplication& application = applications[i];
        const bool weighted = application_has_weighted_choice(application);
        const std::uint32_t choice_group = weighted ? application.choice_group : 0u;
        std::size_t next = i + 1u;
        if (weighted) {
            while (next < applications.size()
                   && applications[next].choice_group == choice_group) {
                ++next;
            }
        }

        NativePreparedWeightedGroup group{};
        group.choice_group = choice_group;
        group.alternatives.reserve(next - i);
        for (std::size_t j = i; j < next; ++j) {
            group.alternatives.push_back(
                NativePreparedWeightedAlternative{
                    std::max(1u, applications[j].weight),
                    quads_for_application(context, applications[j])});
        }
        groups.push_back(std::move(group));
        i = next;
    }
    context.stats.weighted_group_count += groups.size();
    return groups;
}

inline bool weighted_groups_guarantee_full_cube_occlusion(
    const std::vector<NativePreparedWeightedGroup>& groups) {
    return std::any_of(
        groups.begin(),
        groups.end(),
        [](const NativePreparedWeightedGroup& group) {
            return !group.alternatives.empty()
                && std::all_of(
                    group.alternatives.begin(),
                    group.alternatives.end(),
                    [](const NativePreparedWeightedAlternative& alternative) {
                        return alternative.baked_quads != nullptr
                            && mesh::section_exact_full_cube(*alternative.baked_quads);
                    });
        });
}

#include "scene/native_asset_mesh_table_prepare.inl"

}  // namespace detail

inline NativeAssetMeshTable build_native_asset_mesh_table(
    const NativeAssetMeshTableBuildInput& input) {
    if (input.registry == nullptr) {
        throw std::invalid_argument("native asset mesh table requires a registry");
    }
    if (!input.blockstates_source) {
        throw std::invalid_argument("native asset mesh table requires blockstates source");
    }
    if (!input.model_source) {
        throw std::invalid_argument("native asset mesh table requires model source");
    }

    std::vector<std::uint32_t> unique_ids = input.block_state_ids;
    std::sort(unique_ids.begin(), unique_ids.end());
    unique_ids.erase(
        std::unique(unique_ids.begin(), unique_ids.end()),
        unique_ids.end());

    NativeAssetMeshTableStats stats{};
    stats.requested_state_count = input.block_state_ids.size();
    stats.unique_state_count = unique_ids.size();
    std::shared_ptr<const asset::CtmRules> ctm_rules =
        input.ctm_rules != nullptr && !input.ctm_rules->empty() ? input.ctm_rules : nullptr;
    std::vector<std::shared_ptr<const NativePreparedBlockStateMesh>> entries;
    entries.reserve(unique_ids.size());
    // The states the shared cache holds (after the title screen's prewarm, a
    // section's every state), under one lock; the rest are prepared below.
    std::vector<std::uint32_t> missing;
    if (input.cache != nullptr) {
        std::lock_guard<std::mutex> lock(input.cache->mutex);
        for (const std::uint32_t block_state_id : unique_ids) {
            const auto cached = input.cache->prepared_by_state_id.find(block_state_id);
            if (cached == input.cache->prepared_by_state_id.end()) {
                missing.push_back(block_state_id);
                continue;
            }
            ++input.cache->stats.prepared_hit_count;
            ++stats.shared_prepared_state_hit_count;
            stats.renderable_state_count += cached->second->renderable ? 1u : 0u;
            stats.failed_state_count += cached->second->failed ? 1u : 0u;
            stats.weighted_group_count += cached->second->weighted_groups.size();
            entries.push_back(cached->second);
        }
    } else {
        missing = unique_ids;
    }
    if (!missing.empty()) {
        detail::NativeAssetMeshBuildContext context{};
        context.blockstates_source = input.blockstates_source;
        context.model_source = input.model_source;
        context.texture_marks_emission = input.texture_marks_emission;
        context.prepared_cache = input.cache;
        if (ctm_rules != nullptr) {
            context.ctm_rules = ctm_rules;
            context.ctm_domains = detail::ctm_block_domains(*input.registry, input.cache);
        }
        context.stats = stats;
        for (const std::uint32_t block_state_id : missing) {
            entries.push_back(
                detail::prepare_block_state_cached(
                    context,
                    *input.registry,
                    block_state_id));
        }
        stats = context.stats;
    }

    return NativeAssetMeshTable{
        input.registry_generation,
        input.resource_generation,
        std::move(entries),
        stats,
        std::move(ctm_rules)};
}

}  // namespace renderer::scene
