// The surfaces a shadow ray meets (GOAL.md G6), as its ray query reports
// them (shadowTransmittance, world_rt_common.glsl). An alpha-cut texel lets
// the ray pass; a translucent one multiplies its transmittance by what the
// surface transmits and lets it go on; anything else stops it. A
// translucent triangle is reported once (its geometry carries
// VK_GEOMETRY_NO_DUPLICATE_ANY_HIT), so each surface that lets light through
// counts once, and a cut-out's test gives the same answer however often it
// runs; nothing here depends on the order surfaces are met in. Glass is
// evaluated only with evaluateGlass, in the shadow callable's second
// traversal (world_rt_shadow_glass.rcall), which defines shadowGlassFace;
// the first notes it and goes past, so that a surface behind it that stops
// the ray ends the segment without that second one. The including shader
// declares shadowPayload and includes world_rt_hit_data.glsl,
// world_rt_material.glsl and world_rt_dielectric.glsl before it.

const int kSpriteFlagAlphaCutout = 2;
const int kTerrainAlphaCutoff = 128;
const uint kMaterialFlagTranslucent = 2u;
// GpuPackedMaterial.fluidKind's low two bits (world_rt.rchit).
const int kMaterialFluidWater = 1;
const int kMaterialFluidLava = 2;
const int kMaterialFluidKindMask = 3;

// The quad's texel under the hit at level 0 in linear RGB, as world_rt.rahit
// tests it, and the alpha byte below which the material cuts it out: 0 where
// it never does. A quad without an albedo image shows Minecraft's missing
// texture (world_rt.rchit), opaque, which stops the ray.
vec4 exactTexel(GpuPackedMaterial material, vec2 uv, out int cutoffByte) {
    const int packedAlphaCutoff = int((material.flagsLayerAlpha >> 24u) & 255u);
    cutoffByte = 0;
    if (hitTexturesInStore()) {
        GpuTextureRecord record;
        if (!hitTextureRecord(material.spriteIndex, record) || !textureImagePresent(record.albedo)) {
            return vec4(missingTextureAlbedo(uv), 1.0);
        }
        cutoffByte = packedAlphaCutoff > 0
            ? packedAlphaCutoff
            : ((record.flags & kTextureFlagCutout) != 0u ? kTerrainAlphaCutoff : 0);
        return sampleTextureExact(textureFrame(record.albedo, hitEntry.textureAnimations, textureTicks()), uv);
    }
    GpuSpriteRecord sprite;
    if (!hitSpriteRecord(material.spriteIndex, sprite)) {
        return vec4(missingTextureAlbedo(uv), 1.0);
    }
    cutoffByte = packedAlphaCutoff > 0
        ? packedAlphaCutoff
        : ((sprite.flags & kSpriteFlagAlphaCutout) != 0 ? kTerrainAlphaCutoff : 0);
    const vec4 texel = sampleSpriteNearest(material.spriteIndex, uv);
    return vec4(srgbToLinear(texel.rgb), texel.a);
}

// The cosine between the triangle's winding normal and the ray: negative
// where the ray meets its front; 1 where the triangle gives no normal.
float shadowFaceCosine(int primitive, vec3 direction, mat3 worldToObject) {
    vec3 objectNormal;
    if (!hitTriangleNormal(primitive, objectNormal)) {
        return 1.0;
    }
    return dot(normalize(objectNormal * worldToObject), direction);
}

// What the glass face at the triangle `primitive` of the instance whose
// custom index is row transmits, met at t and barycentrics: its texel's
// pass through the material's tint, by its Fresnel at its normal there.
vec3 shadowGlassFaceTransmittance(int row, int primitive, vec2 barycentrics, float t, vec3 origin, vec3 direction,
        mat3 worldToObject, mat3 objectToWorld, uint rayOrdinal, GpuPackedMaterial material, vec4 texel) {
    float cosine;
    float ior;
    shadowGlassFace(row, primitive, barycentrics, t, origin, direction, worldToObject, objectToWorld, rayOrdinal,
        cosine, ior);
    return glassFaceTransmittance(cosine, ior, translucentPass(texel.rgb * materialTint(material), texel.a));
}

vec3 shadowNotedGlassTransmittance(int face, vec3 origin, vec3 direction, uint rayOrdinal) {
    const int row = shadowGlassFaceIds[face].x;
    const int primitive = shadowGlassFaceIds[face].y;
    const vec2 barycentrics = shadowGlassFaceHits[face].xy;
    const float t = shadowGlassFaceHits[face].z;
    const int quadIndex = primitive / 2;
    if (!loadHitEntry(row) || quadIndex >= hitEntry.quadCount) {
        return vec3(0.0);
    }
    const GpuPackedMaterial material = hitMaterial(quadIndex);
    int cutoffByte;
    const vec4 texel = exactTexel(material, hitUv(quadIndex, primitive & 1, barycentrics), cutoffByte);
    // The face's instance is not turned (noteShadowGlassFace).
    return shadowGlassFaceTransmittance(row, primitive, barycentrics, t, origin, direction, mat3(1.0), mat3(1.0),
        rayOrdinal, material, texel);
}

// Whether the shadow ray along direction goes on past the triangle
// `primitive` of the instance whose custom index is row, met at t and
// barycentrics: false where the triangle stops it. What the surface lets
// through goes into shadowPayload.
bool shadowSurfacePasses(int row, int primitive, vec2 barycentrics, float t, vec3 origin, vec3 direction,
        mat3 worldToObject, mat3 objectToWorld, uint rayOrdinal, bool evaluateGlass) {
    // The Ultra water surface mesh replaces terrain water top faces for RTXPT
    // only and carries no material table; shadow rays pass through it and
    // keep the terrain water faces.
    if (row == kWaterSurfaceCustomIndex) {
        return true;
    }
    const int quadIndex = primitive / 2;
    const int primitiveInQuad = primitive & 1;
    if (!loadHitEntry(row) || quadIndex >= hitEntry.quadCount) {
        return false;
    }
    const GpuPackedMaterial material = hitMaterial(quadIndex);
    // Water by its identity, whatever its texture's alpha.
    if ((material.fluidKind & kMaterialFluidKindMask) == kMaterialFluidWater) {
        const float cosine = shadowFaceCosine(primitive, direction, worldToObject);
        // A fluid quad winds outward: the ray enters the water where it meets
        // the quad's front (a negative cosine to the winding), and keeps
        // 1 - F of the light there, as where it leaves.
        const bool entering = cosine < 0.0;
        shadowPayload.waterDistance += entering ? -t : t;
        shadowPayload.waterCrossings += entering ? 1 : -1;
        shadowPayload.farthestWater = max(shadowPayload.farthestWater, t);
        shadowPayload.transmittance *= 1.0 - fresnelDielectric(-cosine, kWaterIor);
    } else {
        const vec2 uv = hitUv(quadIndex, primitiveInQuad, barycentrics);
        int cutoffByte;
        const vec4 texel = exactTexel(material, uv, cutoffByte);
        const bool translucent = (material.flagsLayerAlpha & kMaterialFlagTranslucent) != 0u;
        if (particleRow(row)) {
            // A particle (GOAL.md G6): a glowing sheet is light, not matter;
            // a sheet lets through what its texel does not cover; debris,
            // glowing or not, is a cutout.
            const float coverage = texel.a * alphaFromPackedArgb(int(material.color));
            if (coverage < 26.0 / 255.0 || (row == kParticleSheetCustomIndex && material.lightEmission > 0)) {
                return true;
            }
            if (row != kParticleSheetCustomIndex) {
                return false;
            }
            shadowPayload.transmittance *= 1.0 - coverage;
        } else if (!translucent) {
            // world_rt.rahit's alpha test: a cut-out texel is no surface.
            return cutoffByte > 0 && texel.a < float(cutoffByte) / 255.0;
        } else {
            if ((material.fluidKind & kMaterialFluidKindMask) == kMaterialFluidLava
                || (texel.a >= 254.5 / 255.0 && material.lightEmission <= 0)) {
                // Lava, and an opaque texel of a translucent material, its paint.
                return false;
            }
            if (material.lightEmission > 0) {
                // A glowing translucent sheet (a nether portal) lets through
                // what its texel does not cover.
                shadowPayload.transmittance *= 1.0 - texel.a;
            } else {
                if (!evaluateGlass) {
                    shadowPayload.glass = true;
                    noteShadowGlassFace(row, primitive, barycentrics, t, objectToWorld);
                    return true;
                }
                shadowPayload.transmittance *= shadowGlassFaceTransmittance(row, primitive, barycentrics, t, origin,
                    direction, worldToObject, objectToWorld, rayOrdinal, material, texel);
            }
        }
    }
    return !(max(shadowPayload.transmittance.r, max(shadowPayload.transmittance.g, shadowPayload.transmittance.b))
        < kShadowTransmittanceFloor);
}
