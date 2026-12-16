#include "palette_section_surface_preflight.h"
#include "asset/model_application_transform.h"
#include <algorithm>
#include "mesh/block_render_resolver.h"
#include "mesh/section_model_occlusion.h"
#include "scene/native_asset_mesh_table.h"

namespace renderer::mesh {
void append_unique_block_state_id(
    std::vector<std::uint32_t>& block_state_ids,
    std::uint32_t block_state_id) {
    if (std::find(block_state_ids.begin(), block_state_ids.end(), block_state_id) ==
        block_state_ids.end()) {
        block_state_ids.push_back(block_state_id);
    }
}

std::vector<std::uint32_t> collect_native_asset_mesh_table_block_state_ids(
    const seam::DecodedSection& section) {
    std::vector<std::uint32_t> block_state_ids;
    block_state_ids.reserve(
        section.block_palette.size() + section.neighbor_faces.size() * 256u);
    for (const std::uint32_t block_state_id : section.block_palette) {
        append_unique_block_state_id(block_state_ids, block_state_id);
    }
    const auto append_cells = [&block_state_ids](const seam::DecodedNeighborCells& cells) {
        if (!cells.present) {
            return;
        }
        for (std::size_t i = 0; i < cells.block_state_ids.size(); ++i) {
            if (i > 0 && cells.block_state_ids[i] == cells.block_state_ids[i - 1]) {
                continue;  // added with the cell before
            }
            append_unique_block_state_id(block_state_ids, cells.block_state_ids[i]);
        }
    };
    for (const seam::DecodedNeighborCells& face : section.neighbor_faces) {
        append_cells(face);
    }
    for (const seam::DecodedNeighborCells& edge : section.neighbor_edges) {
        append_cells(edge);
    }
    for (const seam::DecodedNeighborCells& corner : section.neighbor_corners) {
        append_cells(corner);
    }
    return block_state_ids;
}

SurfacePreflight preflight_section_surface(
    const seam::DecodedSection& section,
    const seam::DecodedBlockStateRegistry* registry) {
    if (registry == nullptr || section.block_indices.empty()) {
        return {};
    }

    SurfacePreflight section_preflight{};
    bool saw_non_air = false;
    bool saw_air = false;
    bool all_invisible = true;
    // The first cell of each palette entry decides for all its cells.
    std::vector<std::uint8_t> palette_seen(section.block_palette.size(), 0);
    for (const std::uint16_t palette_index : section.block_indices) {
        if (palette_index >= section.block_palette.size()) {
            return {};
        }
        if (palette_seen[palette_index] != 0) {
            continue;
        }
        palette_seen[palette_index] = 1;
        const seam::BlockStateEntry* entry =
            registry->lookup(section.block_palette[palette_index]);
        if (entry == nullptr) {
            return {};
        }
        if (entry->is_air()) {
            saw_air = true;
        } else {
            saw_non_air = true;
            all_invisible = all_invisible && entry->invisible()
                && !entry->has_fluid();
            append_unique_block_state_id(section_preflight.required_occluding_block_state_ids,
                                         section.block_palette[palette_index]);
        }
    }

    if (!saw_non_air) {
        return SurfacePreflight{SurfacePreflightKind::Empty};
    }
    if (all_invisible) return SurfacePreflight{SurfacePreflightKind::Invisible};
    if (saw_air) {
        return {};
    }

    // Only full non-air sections with complete non-air neighbor slices are candidates
    // for the sealed shortcut. The native mesher still verifies exact model occlusion
    // before we suppress admission, so leaves, fluids, panes, malformed slices, and
    // missing neighbor facts stay on the normal visible path.
    for (const seam::DecodedNeighborCells& face : section.neighbor_faces) {
        if (!face.present || face.block_state_ids.size() < 256u) {
            return {};
        }
        for (std::size_t i = 0; i < 256u; ++i) {
            const std::uint32_t block_state_id = face.block_state_ids[i];
            if (i > 0 && block_state_id == face.block_state_ids[i - 1]) {
                continue;  // decided by the cell before
            }
            const seam::BlockStateEntry* entry = registry->lookup(block_state_id);
            if (entry == nullptr || entry->is_air()) {
                return {};
            }
            append_unique_block_state_id(
                section_preflight.required_occluding_block_state_ids,
                block_state_id);
        }
    }

    section_preflight.kind = SurfacePreflightKind::CandidateSealedFullSection;
    return section_preflight;
}

bool admission_model_application_unrotated(
    const renderer::asset::ModelApplication& application) {
    return renderer::asset::model_application_is_identity(application);
}

std::shared_ptr<const std::vector<renderer::asset::BakedQuad>>
resolve_preflight_model_quads(
    const renderer::asset::ModelApplication& application,
    const renderer::asset::ModelSource& model_source,
    const std::shared_ptr<BlockRenderResolverCache>& block_render_cache) {
    if (application.model.empty()) {
        return nullptr;
    }
    return resolve_cached_baked_model(
        block_render_cache,
        application.model,
        [&application, &model_source, &block_render_cache] {
            const renderer::asset::ResolvedBlockModel resolved =
                resolve_cached_resolved_block_model(
                    block_render_cache,
                    application.model,
                    model_source);
            return std::make_shared<const std::vector<renderer::asset::BakedQuad>>(
                renderer::asset::bake_block_model(resolved));
        });
}

bool preflight_block_state_occludes_full_cube(
    std::uint32_t block_state_id,
    const BlockModelResolver& resolver,
    const renderer::asset::ModelSource& model_source,
    const std::shared_ptr<BlockRenderResolverCache>& block_render_cache) {
    try {
        const std::optional<std::vector<renderer::asset::ModelApplication>> applications =
            resolver(block_state_id);
        if (!applications.has_value() || applications->size() != 1u) {
            return false;
        }

        const renderer::asset::ModelApplication& application = applications->front();
        if (admission_model_application_unrotated(application)) {
            const std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> quads =
                resolve_cached_baked_block_model(
                    block_render_cache,
                    block_state_id,
                    [&application, &model_source, &block_render_cache] {
                        return resolve_preflight_model_quads(
                            application,
                            model_source,
                            block_render_cache);
                    });
            return quads != nullptr && section_exact_full_cube(*quads);
        }

        const std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> quads =
            resolve_preflight_model_quads(application, model_source, block_render_cache);
        return quads != nullptr && section_exact_full_cube(*quads);
    } catch (...) {
        return false;
    }
}

bool preflight_sealed_section_occlusion_verified(
    const SurfacePreflight& surface_preflight,
    const BlockModelResolver& resolver,
    const renderer::asset::ModelSource& model_source,
    const std::shared_ptr<BlockRenderResolverCache>& block_render_cache,
    const scene::NativeAssetMeshTable* native_asset_mesh_table) {
    if (surface_preflight.required_occluding_block_state_ids.empty()) {
        return false;
    }
    for (const std::uint32_t block_state_id :
         surface_preflight.required_occluding_block_state_ids) {
        if (native_asset_mesh_table != nullptr) {
            const scene::NativePreparedBlockStateMesh* prepared =
                native_asset_mesh_table->lookup(block_state_id);
            if (prepared == nullptr || !prepared->occludes) {
                return false;
            }
            continue;
        }
        if (!preflight_block_state_occludes_full_cube(
                block_state_id,
                resolver,
                model_source,
                block_render_cache)) {
            return false;
        }
    }
    return true;
}


}  // namespace renderer::mesh
