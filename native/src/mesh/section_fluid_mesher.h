#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "asset/model_geometry.h"   // BakedQuad
#include "mesh/section_mesher.h"     // FluidKind, FluidCell
#include "mesh/section_model_occlusion.h"  // ModelFaceCover

// Vanilla-style fluid (water/lava) surface meshing. Pure fluid blocks carry no block
// model, so the model mesher emits nothing for them; this module synthesizes the fluid
// surface from the block-state `level` and neighbor fluid levels, mirroring Minecraft's
// FluidRenderer corner-height averaging. Stage A: still sprites, no flow
// direction/animation, and corner heights that approximate at section boundaries where
// the diagonal neighbor is unavailable.

namespace renderer::mesh {

// Neighbor queries over section-local coords that may be one step outside [0,16); the
// caller resolves those through the section's halo and returns nullopt / false where a
// neighbor is unavailable.
using FluidAtFn = std::function<std::optional<FluidCell>(int x, int y, int z)>;
using SolidAtFn = std::function<bool(int x, int y, int z)>;
using FaceCoverAtFn = std::function<const ModelFaceCover*(int x, int y, int z)>;

// Visual own-height of a fluid `level` as a fraction of the cell [0,1]: source(0)=8/9,
// flowing(1..7)=(8-level)/9, falling(8..15)=(16-level)/9. Same-fluid-above, not
// the falling bit, makes the rendered height full.
float fluid_own_height(int level);

// Append the fluid surface quads (top + exposed sides/bottom) for the fluid cell at
// (x,y,z) to `out`. Quads are in per-cell model space [0,16]; the caller places them
// like model quads. Texture ids are "minecraft:block/water_still" / "lava_still", and
// "water_flow" / "lava_flow" on sloped tops and sides as FluidRenderer draws them; water
// carries a tintindex (biome water color applies downstream), lava is emissive via its
// texture id. `occludes_at` hides a face (a full occluding block); `solid_at` is
// BlockState.isSolid, which leaves a cell out of the corner heights. Water draws no
// face either where `face_cover_at`'s neighbour lies against it (null: nothing does).
void append_fluid_cell_quads(int x, int y, int z,
                             const FluidCell& cell,
                             const FluidAtFn& fluid_at,
                             const SolidAtFn& occludes_at,
                             const SolidAtFn& solid_at,
                             const FaceCoverAtFn& face_cover_at,
                             std::vector<renderer::asset::BakedQuad>& out);

}  // namespace renderer::mesh
