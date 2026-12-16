#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "asset/block_model.h"               // ModelSource
#include "asset/resource_pack_stack.h"       // ResourcePackStack
#include "mesh/block_render_resolver.h"       // BlockModelResolver / BlockStatesSource
#include "scene/baked_section_geometry.h"     // TintColorSource
#include "scene/native_section_admission.h"   // NativeSectionAdmission
#include "seam/block_state_registry_decoder.h" // DecodedBlockStateRegistry
#include "seam/decoded_section.h"     // DecodedSection

// Bridge from a decoded palette section into native scene admission. Runs
// native's own mesher + asset resolution and packages the resulting geometry for
// make_native_section_proxy_slot (and the GPU/BLAS/trace machinery downstream).
//
// No globals: the registry-backed BlockModelResolver and the pack ModelSource are
// injected, so this is unit-testable. Section coordinates, dimension, and key are
// derived from the decoded section key. An all-air section yields an admission with
// available == false (the caller skips it rather than admitting empty geometry).

namespace renderer::mesh {

struct BlockRenderResolverCache;

}  // namespace renderer::mesh

namespace renderer::scene {

struct NativeAssetMeshTableCache;

}  // namespace renderer::scene

namespace renderer::texture {

class TextureStore;

}  // namespace renderer::texture

namespace renderer::mesh {

struct PaletteSectionAdmissionTimings {
    std::uint32_t omitted_cells = 0;
    std::string first_missing_model;
    std::uint64_t mesh_micros = 0;
    std::uint64_t geometry_micros = 0;
};

// Whether a texture's LabPBR specular map, as the texture store loaded it,
// marks which of its texels emit (scene::NativeAssetMeshTableBuildInput::
// texture_marks_emission): RADSER2's own always (one without a glowing texel
// says the texture does not glow), a pack's where any texel emits. Every
// mesh table build of a resource generation, the asset prewarm's too, must
// take the same answer, since their prepared states share one cache: they
// ask the generation's one store. None without a store.
std::function<bool(asset::TextureHandle texture)> texture_emission_marks(
    std::shared_ptr<texture::TextureStore> textures);

// With a texture store, quads name their textures by its slots; without one
// they show Minecraft's missing texture.
scene::NativeSectionAdmission build_palette_section_admission(
    const seam::DecodedSection& section,
    const BlockModelResolver& resolver,
    const asset::ModelSource& model_source,
    std::shared_ptr<texture::TextureStore> textures = nullptr,
    const scene::TintColorSource& tint_color_source = scene::TintColorSource{},
    const seam::DecodedBlockStateRegistry* block_state_registry = nullptr,
    std::shared_ptr<BlockRenderResolverCache> block_render_cache = nullptr,
    PaletteSectionAdmissionTimings* timings = nullptr,
    const BlockStatesSource& blockstates_source = BlockStatesSource{},
    std::shared_ptr<scene::NativeAssetMeshTableCache> native_asset_mesh_cache = nullptr,
    std::uint64_t resource_generation = 0);

}  // namespace renderer::mesh
