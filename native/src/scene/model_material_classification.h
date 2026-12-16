#pragma once
#include "world_rt_material_layout.h"
namespace renderer::scene {
struct ModelMaterialClassification {
    std::int32_t flags;
    std::int32_t layer;
    std::int32_t alpha_cutoff;
};
inline ModelMaterialClassification classify_model_material(
    bool sampled, bool alpha_cutout, bool alpha_translucent, bool force_translucent) {
    ModelMaterialClassification result{
        sampled ? kWorldRtFlagTextureSampled : kWorldRtFlagTextureFallback,
        kWorldRtLayerSolid, 0};
    const bool translucent = force_translucent || (sampled && alpha_translucent);
    if (sampled && alpha_cutout) {
        result.flags |= kWorldRtFlagCutout;
        result.layer = kWorldRtLayerCutout;
        // Translucent material preserves fractional alpha coverage;
        // only fully transparent texels are rejected by the existing any-hit.
        result.alpha_cutoff = translucent ? 1 : kWorldRtAlphaCutoff;
    }
    if (translucent) {
        result.flags |= kWorldRtFlagTranslucent;
        result.layer = kWorldRtLayerTranslucent;
    }
    return result;
}
} // namespace renderer::scene
