#pragma once

#include "mesh/section_mesher.h"
#include "seam/block_state_registry_decoder.h"

namespace renderer::mesh {
enum class SurfacePreflightKind { NeedsMeshing, Empty, Invisible, CandidateSealedFullSection };
struct SurfacePreflight {
    SurfacePreflightKind kind = SurfacePreflightKind::NeedsMeshing;
    std::vector<std::uint32_t> required_occluding_block_state_ids;
};
std::vector<std::uint32_t> collect_native_asset_mesh_table_block_state_ids(
    const seam::DecodedSection& section);
SurfacePreflight preflight_section_surface(const seam::DecodedSection& section,
    const seam::DecodedBlockStateRegistry* registry);
bool preflight_sealed_section_occlusion_verified(const SurfacePreflight& preflight,
    const BlockModelResolver& resolver, const asset::ModelSource& model_source,
    const std::shared_ptr<BlockRenderResolverCache>& cache,
    const scene::NativeAssetMeshTable* table);
}  // namespace renderer::mesh
