#pragma once

#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "asset/block_state_definition.h"  // ModelApplication
#include "asset/model_geometry.h"          // BakedQuad, ModelSource (via block_model.h)
#include "seam/decoded_section.h"  // DecodedSection

// Native mesher v0 (north_star.md §2.1): turn a decoded section's block-state grid
// into world quads, the join between the seam decoder and the asset pipeline
// (block_model -> model_geometry). Output feeds BLAS + hit-data; the path tracer
// samples real resource-pack albedo => the first real DLSS-D diffuse_albedo guide.

namespace renderer::mesh {

struct BlockRenderResolverCache;

}  // namespace renderer::mesh

namespace renderer::scene {

class NativeAssetMeshTable;

}  // namespace renderer::scene

namespace renderer::mesh {

// blockStateId -> blockstates-selected model applications, or nullopt for air/empty.
// Production: backed by the block-state registry + blockstates JSON. Tests: a stub.
using BlockModelResolver =
    std::function<std::optional<std::vector<renderer::asset::ModelApplication>>(
        std::uint32_t block_state_id)>;

// Fluid (water/lava) classification for a block-state id. Pure fluid blocks
// (minecraft:water / minecraft:lava) carry a `level` in their block-state but have
// NO block model, so the model mesher emits nothing for them; waterlogged blocks
// keep their block model while also emitting source-water surfaces.
// nullopt => no fluid contribution.
enum class FluidKind { Water, Lava };
struct FluidCell {
    FluidKind kind = FluidKind::Water;
    int level = 0;  // block-state `level`: 0 source, 1-7 flowing, >=8 falling
    bool replace_model = true;
};
using FluidResolver =
    std::function<std::optional<FluidCell>(std::uint32_t block_state_id)>;

// Static models and fluids belong to terrain. Actual block-entity bodies are
// independently compiled/posed; the full scene coverage gate joins both owners.
struct SectionMesh {
    // Positions are section-local block units [0,16] (one block = 1.0). The caller
    // offsets by the section origin when placing into the world.
    std::vector<renderer::asset::BakedQuad> quads;
};

struct SectionMeshStream {
    void* context = nullptr;
    void (*reserve_quads)(void* context, std::size_t total_quad_capacity) = nullptr;
    void (*append_quad)(void* context, renderer::asset::BakedQuad&& quad) = nullptr;
    // light_emission: the cell's block-state emission, 0..15; emitter_group:
    // its black-body group (asset::BakedQuad::emitter_group); emission_masked:
    // it glows only where emission maps mark.
    void (*append_quad_at_cell)(
        void* context,
        const renderer::asset::BakedQuad& quad,
        int cell_x,
        int cell_y,
        int cell_z,
        std::uint8_t light_emission,
        std::int32_t emitter_group,
        bool emission_masked) = nullptr;
};

struct SectionMeshStats {
    std::size_t emitted_quad_count = 0;
};

// Mesh one decoded section. Resolves each palette block-state to a model once,
// bakes its quads, emits them per occupied cell, and culls faces hidden by an
// exact six-face full-cube neighbor. Cross-section neighbor slices are used when
// present; missing slices leave boundary faces visible.
// When `fluid_resolver` is set, fluid cells emit a vanilla-style fluid surface
// (top + exposed sides/bottom) with corner heights derived from neighbor fluid
// levels. Pure fluids replace block-model geometry; waterlogged cells keep it.
SectionMesh mesh_section(const renderer::seam::DecodedSection& section,
                         const BlockModelResolver& resolver,
                         const renderer::asset::ModelSource& source,
                         const FluidResolver& fluid_resolver = FluidResolver{},
                         std::shared_ptr<BlockRenderResolverCache> block_render_cache = nullptr,
                         const renderer::scene::NativeAssetMeshTable* native_asset_mesh_table = nullptr);

SectionMeshStats stream_section_mesh(
    const renderer::seam::DecodedSection& section,
    const BlockModelResolver& resolver,
    const renderer::asset::ModelSource& source,
    const SectionMeshStream& stream,
    const FluidResolver& fluid_resolver = FluidResolver{},
    std::shared_ptr<BlockRenderResolverCache> block_render_cache = nullptr,
    const renderer::scene::NativeAssetMeshTable* native_asset_mesh_table = nullptr);

}  // namespace renderer::mesh
