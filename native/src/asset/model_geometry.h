#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "block_model.h"
#include "resource_id.h"

// Asset pipeline (north_star.md §2.1): bake a resolved block model's elements into
// world-space quads - the FaceBakery-equivalent. Output feeds the native mesher,
// which emits these quads (with real resource-pack UVs) for the path tracer to
// sample => real albedo => the first real DLSS-D diffuse_albedo guide.
//
// Face corners, default/explicit UV attachment and quadrant rotation match the
// pinned Minecraft 26.2 pre-transform engine oracle (336 cases). Arbitrary element
// transforms, model-state UV lock and atlas sampling require separate evidence.

namespace renderer::asset {

struct BakedVertex {
    std::array<float, 3> position;   // model space 0..16 (caller scales to block units)
    std::array<float, 2> uv;         // normalized 0..1, v-down ([0,0] = texture top-left)
};

struct BakedQuad {
    std::array<BakedVertex, 4> vertices;   // CCW seen from outside; normal points outward
    std::array<float, 3> normal;
    CubeFace face;
    TextureHandle texture = kNoTexture;    // interned texture id; kNoTexture if unresolved
    bool force_translucent = false;
    // A connected-texture overlay in the cutout layer: its texture's
    // partial alpha is cut, as Minecraft's cutout pass cuts it, not blended.
    bool force_cutout = false;
    // The block state's light emission, 0..15, and the black-body group it
    // gives its light off in (material/black_body_emitters.h, 0 for none),
    // once the mesher has placed the quad in a cell; 0 in shared model quads.
    std::uint8_t light_emission = 0;
    // Its element's own light emission (BlockModelElement::light_emission),
    // which it glows at where that is the higher.
    std::uint8_t element_emission = 0;
    std::int32_t emitter_group = 0;
    // Its emitting state glows only where emission maps mark
    // (scene::kWorldRtFlagEmissionMasked).
    bool emission_masked = false;
    // The fluid whose surface the quad is (scene::kWorldRtFluid*), and a
    // water quad's corners' motion above it (scene/world_rt_material_layout.h);
    // 0 for a model quad.
    std::int32_t fluid_kind = 0;
    int tintindex = -1;
    // A tint the mesher has resolved for the quad (RGB), which the cell's own
    // tint source would not give: a connected-texture overlay's tintBlock.
    // -1 for none.
    std::int32_t tint_color = -1;
    std::optional<CubeFace> cullface;
    // The quad lies over the one just before it, which it covers corner for
    // corner a lift off its plane (bind_layers): grass_block's tinted side
    // overlay over its side, a connected texture's overlay, a pack's sheet
    // over a top. Minecraft draws it over that quad where its texels are
    // opaque, and the trace takes the two as one surface
    // (scene/baked_section_geometry.cpp, kWorldRtFlagLayer).
    bool layer = false;
};

// One quad per present face of each element. Uses the face's explicit uv when set,
// otherwise the element-extent default. Applies face rotation (90° steps).
std::vector<BakedQuad> bake_block_model(const ResolvedBlockModel& model);

// Quads of one cell (model units) where one lies over another within a model
// unit, corner over corner (or in its plane and drawn after it), as Minecraft
// draws an overlay over its face: each such layer moves to just after its
// quad, its corners turned to the quad's order and set on its plane a 1/2048
// block lift out (BakedQuad::layer). One layer a quad; a light's quads take
// none.
void bind_layers(std::vector<BakedQuad>& quads);

}  // namespace renderer::asset
