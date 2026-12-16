// The surface a path ray found, as world_rt.rchit fetches it for world_rt.rgen
// to shade: eleven words, so the path loop's payload stays small. The
// including shader declares the payload variable at location 0.

// The LabPBR maps the selected packs carry, fixed when the pipeline is built
// (frame/world_rt_pipeline_cache.h, kWorldRtMaterialNormalMaps): the code for
// maps no pack has compiles out. Code a ray tracing pipeline holds costs
// every ray, run or not, so vanilla pays nothing for relief it cannot show.
layout(constant_id = 16) const uint kMaterialFeatures = 0xFFFFFFFFu;
const uint kMaterialSpecularMaps = 2u;

struct WorldRtSurfacePayload {
    // The hit's distance along the ray, or kSurfaceMissed, kSurfaceUnread.
    float hitDistance;
    // Unit normals, octahedral snorm16x2: the triangle's, facing the ray, and
    // the shading normal.
    uint geometricNormal;
    uint shadingNormal;
    // f16x2 pairs. Base colour: the visible albedo, 0 for a metal; alpha: GGX
    // alpha (pbrRoughness); emission: the light the texel gives off (cd/m^2)
    // over 16, which keeps a level-15 black body inside f16's range.
    uint baseColourRg;
    uint baseColourBAlpha;
    uint emissionRg;
    uint emissionBF0r;
    uint f0Gb;
    // The instance's custom index (24 bits), kSurfaceEmitsFlag where the
    // quad emits (its exposure meter population, even where the texel is
    // black), kSurfaceSampledLightFlag where the ray found the front of a
    // quad of the frame's light buffer, and the dielectric flags above.
    uint customIndexFlags;
    int quadIndex;
    // Set by the ray's tracer, read by the hit: f16x2, the ray's cone
    // (Akenine-Moller, Crassin, Boksansky, Belcour, Panteleev & Wright 2021,
    // "Improved Shader and Texture Level of Detail Using Ray Cones", JCGT
    // 10(1)): its width where the ray leaves (m) and its spread angle (rad).
    // The hit, done with it, leaves the surface's LabPBR material facts here
    // (kSurfaceMaterialSpecularShift).
    uint cone;
};

