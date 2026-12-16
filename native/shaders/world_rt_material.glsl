// The surface a ray hit: its UV, its texture's albedo and LabPBR texels,
// tint, normals, and the light an emitting texel gives off. The including
// shader includes world_rt_hit_data.glsl, world_rt_camera_history.glsl and
// world_rt_emission.glsl before it. A raygen that reads hits itself
// (WORLD_RT_INLINE_HITS) has none of a hit shader's built-ins, nor what
// needs them.

vec4 argbFromPacked(int packed) {
    return vec4(
        float((packed >> 16) & 255),
        float((packed >> 8) & 255),
        float(packed & 255),
        float((packed >> 24) & 255)) / 255.0;
}

vec3 srgbToLinear(vec3 srgb) {
    const vec3 cutoff = vec3(0.04045);
    const vec3 low = srgb / 12.92;
    const vec3 high = pow((srgb + vec3(0.055)) / 1.055, vec3(2.4));
    return mix(high, low, lessThanEqual(srgb, cutoff));
}

float alphaFromPackedArgb(int packed) {
    return float((packed >> 24) & 255) / 255.0;
}

vec2 quadUv(int quadIndex, int corner) {
    return hitQuadCornerUv(quadIndex, corner);
}

vec2 hitUv(int quadIndex, int primitiveInQuad, vec2 barycentrics) {
    const vec3 bary = vec3(1.0 - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
    const vec2 uv0 = quadUv(quadIndex, 0);
    const vec2 uv1 = quadUv(quadIndex, 1);
    const vec2 uv2 = quadUv(quadIndex, 2);
    const vec2 uv3 = quadUv(quadIndex, 3);
    if (primitiveInQuad == 0) {
        return uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    }
    return uv0 * bary.x + uv2 * bary.y + uv3 * bary.z;
}

// A frame row's pool: sprite texels are packed ARGB in its hit records.
vec4 loadSpriteTexel(GpuSpriteRecord sprite, int x, int y) {
    return argbFromPacked(hitSpritePixel(sprite.pixelOffset + y * sprite.width + x));
}

vec4 sampleSpriteNearest(GpuSpriteRecord sprite, vec2 uv) {
    const vec2 wrapped = clamp(uv, vec2(0.0), vec2(0.999999));
    const int x = clamp(int(floor(wrapped.x * float(sprite.width))), 0, sprite.width - 1);
    const int y = clamp(int(floor(wrapped.y * float(sprite.height))), 0, sprite.height - 1);
    return loadSpriteTexel(sprite, x, y);
}

vec4 sampleSpriteNearest(int spriteIndex, vec2 uv) {
    GpuSpriteRecord sprite;
    return hitSpriteRecord(spriteIndex, sprite) ? sampleSpriteNearest(sprite, uv) : vec4(0.0);
}

vec4 loadPbrTexel(int mapIndex, int x, int y) {
    GpuPbrMapRecord map;
    if (!hitPbrRecord(mapIndex, map)) {
        return vec4(0.0);
    }
    if ((map.flags & 1) == 0
        || map.width <= 0
        || map.height <= 0
        || map.sourceWidth <= 0
        || map.sourceHeight <= 0
        || map.frameCount <= 0
        || x < 0
        || y < 0
        || x >= map.width
        || y >= map.height
        || x >= map.sourceWidth) {
        return vec4(0.0);
    }
    const uint frameIndex = uint(max(cameraHistory.presentTiming.y, 0.0));
    const int frame = int(frameIndex % uint(map.frameCount));
    const int sourceY = frame * map.height + y;
    if (sourceY >= map.sourceHeight) {
        return vec4(0.0);
    }
    // Map pixels hold the whole source image (all animation frames) as packed
    // ARGB, so this is the texel the former image sample read at its center.
    return argbFromPacked(hitPbrPixel(map.pixelOffset + sourceY * map.sourceWidth + x));
}

vec4 samplePbrMapNearest(int mapIndex, vec2 uv) {
    GpuPbrMapRecord map;
    if (!hitPbrRecord(mapIndex, map) || map.width <= 0 || map.height <= 0) {
        return vec4(0.0);
    }
    const vec2 wrapped = clamp(uv, vec2(0.0), vec2(0.999999));
    const int x = clamp(int(floor(wrapped.x * float(map.width))), 0, map.width - 1);
    const int y = clamp(int(floor(wrapped.y * float(map.height))), 0, map.height - 1);
    return loadPbrTexel(mapIndex, x, y);
}

// Whether the map is RADSER2's own (kWorldRtPbrMapFlagRadser2Materials),
// whose emission only marks which texels of an emitting block glow.
bool pbrMapIsRadser2Materials(int mapIndex) {
    GpuPbrMapRecord map;
    return mapIndex >= 0 && hitPbrRecord(mapIndex, map) && (map.flags & 2) != 0;
}

// What a hit shows of its quad's texture: the albedo in linear RGB with its
// alpha, and its LabPBR maps' texels where it has them, as stored.
struct HitTexels {
    vec4 albedo;
    // The quad's texture has an albedo image.
    bool albedoPresent;
    bool hasNormal;
    vec4 normal;
    bool hasSpecular;
    vec4 specular;
    // The specular map is RADSER2's own, whose emission only marks.
    bool radser2Specular;
};

HitTexels noHitTexels() {
    HitTexels texels;
    texels.albedo = vec4(0.0);
    texels.albedoPresent = false;
    texels.hasNormal = false;
    texels.normal = vec4(0.0);
    texels.hasSpecular = false;
    texels.specular = vec4(0.0);
    texels.radser2Specular = false;
    return texels;
}

// MissingTextureAtlasSprite.generateMissingImage, what Minecraft draws for a
// texture it does not have: magenta (0xF800F8) and black quarters, in linear
// RGB, opaque. A hit whose texture has no albedo image shows it, its UV
// clamped to the edge as the store's samplers clamp it.
vec3 missingTextureAlbedo(vec2 uv) {
    const vec2 at = clamp(uv, vec2(0.0), vec2(1.0));
    return (at.x < 0.5) != (at.y < 0.5) ? srgbToLinear(vec3(248.0, 0.0, 248.0) / 255.0) : vec3(0.0);
}

// A frame row's pool: the nearest texel of each map.
HitTexels poolHitTexels(GpuPackedMaterial material, vec2 uv) {
    HitTexels texels = noHitTexels();
    GpuSpriteRecord spriteRecord;
    if (hitSpriteRecord(material.spriteIndex, spriteRecord)) {
        const vec4 sprite = sampleSpriteNearest(spriteRecord, uv);
        texels.albedo = vec4(srgbToLinear(sprite.rgb), sprite.a);
        texels.albedoPresent = true;
    }
    texels.normal = samplePbrMapNearest(material.normalMapIndex, uv);
    GpuPbrMapRecord normalMap;
    // LabPBR A is relief height, including zero; residency is the record's
    // flag, never a texel channel (LabPBR Material Standard).
    texels.hasNormal = material.normalMapIndex >= 0
        && hitPbrRecord(material.normalMapIndex, normalMap)
        && (normalMap.flags & 1) != 0
        && normalMap.width > 0 && normalMap.height > 0
        && normalMap.sourceWidth >= normalMap.width
        && normalMap.sourceHeight >= normalMap.height
        && normalMap.frameCount > 0;
    texels.hasSpecular =
        material.specularMapIndex >= 0 && material.specularMapIndex < hitEntry.pbrRecordCount;
    if (texels.hasSpecular) {
        texels.specular = samplePbrMapNearest(material.specularMapIndex, uv);
        texels.radser2Specular = pbrMapIsRadser2Materials(material.specularMapIndex);
    }
    return texels;
}

#ifndef WORLD_RT_INLINE_HITS
#endif

// A row in a texture store: the albedo and normals as Minecraft samples
// blocks over the footprint (sampleTextureSharp), the specular map's codes
// at the footprint's level (sampleTextureCodes).
HitTexels storeHitTexels(GpuPackedMaterial material, vec2 uv, vec2 du, vec2 dv) {
    HitTexels texels = noHitTexels();
    GpuTextureRecord record;
    if (!hitTextureRecord(material.spriteIndex, record)) {
        return texels;
    }
    const uvec2 animations = hitEntry.textureAnimations;
    if (textureImagePresent(record.albedo)) {
        texels.albedo = sampleTextureSharp(textureFrame(record.albedo, animations, textureTicks()), uv, du, dv);
        texels.albedoPresent = true;
    }
    if (textureImagePresent(record.normal)) {
        texels.hasNormal = true;
        texels.normal = sampleTextureSharp(textureFrame(record.normal, animations, textureTicks()), uv, du, dv);
    }
    if (textureImagePresent(record.specular)) {
        texels.hasSpecular = true;
        texels.specular = sampleTextureCodes(textureFrame(record.specular, animations, textureTicks()), uv, du, dv);
        texels.radser2Specular = (record.flags & kTextureFlagRadser2Specular) != 0u;
    }
    return texels;
}

// The texture's directions on the hit triangle, in world space: +u (right
// along the image) and +v (down it), from its edges and their UVs; false
// where its UVs span no area. Mirrored UVs give a left-handed pair. The
// edges are carried from object space by the instance's linear part, as in
// hitTextureFootprint.
bool hitTextureAxes(int primitive, int quadIndex, int primitiveInQuad, mat3 toWorld,
        out vec3 uAxis, out vec3 vAxis) {
    uAxis = vec3(0.0);
    vAxis = vec3(0.0);
    vec3 p0;
    vec3 p1;
    vec3 p2;
    if (!hitTrianglePositions(primitive, p0, p1, p2)) {
        return false;
    }
    // The BLAS's triangles of a quad are its corners 0, 1, 2 and 0, 2, 3.
    const vec2 t0 = quadUv(quadIndex, 0);
    const vec2 d1 = quadUv(quadIndex, primitiveInQuad == 0 ? 1 : 2) - t0;
    const vec2 d2 = quadUv(quadIndex, primitiveInQuad == 0 ? 2 : 3) - t0;
    const float determinant = d1.x * d2.y - d2.x * d1.y;
    if (!(abs(determinant) > 1.0e-12)) {
        return false;
    }
    const vec3 e1 = toWorld * (p1 - p0);
    const vec3 e2 = toWorld * (p2 - p0);
    uAxis = (e1 * d2.y - e2 * d1.y) / determinant;
    vAxis = (e2 * d1.x - e1 * d2.x) / determinant;
    return dot(uAxis, uAxis) > 0.0 && dot(vAxis, vAxis) > 0.0;
}

#ifndef WORLD_RT_INLINE_HITS
bool hitTextureAxes(int primitive, int quadIndex, int primitiveInQuad, out vec3 uAxis, out vec3 vAxis) {
    return hitTextureAxes(primitive, quadIndex, primitiveInQuad, mat3(gl_ObjectToWorldEXT), uAxis, vAxis);
}
#endif

// LabPBR's normal map in DirectX orientation: red runs from left (0) to
// right (255) and green from up (0) to down (255) in the image, along the
// texture's +u and +v; z = sqrt(1 - x^2 - y^2) (LabPBR Material Standard).
// `normal` faces the ray; the tangent frame is the texture's axes made
// orthonormal about it, keeping their handedness, so a face mirrored in
// its UVs mirrors its bumps. Without axes the frame is any one about the
// normal.
vec3 applyPbrNormal(vec3 normal, bool haveAxes, vec3 uAxis, vec3 vAxis, HitTexels texels) {
    if (!texels.hasNormal) {
        return normal;
    }
    vec2 xy = clamp(texels.normal.rg * 2.0 - vec2(1.0), vec2(-1.0), vec2(1.0));
    if (dot(xy, xy) > 1.0) {
        xy = normalize(xy);
    }
    const float z = sqrt(max(1.0 - dot(xy, xy), 0.0));
    vec3 tangent = haveAxes ? uAxis - normal * dot(normal, uAxis) : vec3(0.0);
    if (!(dot(tangent, tangent) > 1.0e-20)) {
        tangent = abs(normal.y) < 0.999
            ? cross(normal, vec3(0.0, 1.0, 0.0))
            : cross(normal, vec3(1.0, 0.0, 0.0));
    }
    tangent = normalize(tangent);
    vec3 bitangent = cross(normal, tangent);
    if (haveAxes && dot(bitangent, vAxis) < 0.0) {
        bitangent = -bitangent;
    }
    return normalize(tangent * xy.x + bitangent * xy.y + normal * z);
}

// GGX's alpha. LabPBR stores perceptual smoothness s and takes the roughness
// (1 - s)^2 from it (LabPBR Material Standard), which is alpha as Burley
// relates alpha to perceptual roughness 1 - s ("Physically-Based Shading at
// Disney", 2012, section 5.4: alpha = roughness^2). The denoiser guide gets
// the same value. The BSDF handles the smooth limit as a delta reflection
// (pbrt-v4 ConductorBxDF), so polished texels retain their authored value.
float pbrRoughness(HitTexels texels) {
    if (!texels.hasSpecular) {
        return 1.0;
    }
    const float perceptualSmoothness = clamp(texels.specular.r, 0.0, 1.0);
    return pow(1.0 - perceptualSmoothness, 2.0);
}

int pbrSpecularGreenCode(HitTexels texels) {
    if (!texels.hasSpecular) {
        return -1;
    }
    return int(floor(clamp(texels.specular.g, 0.0, 1.0) * 255.0 + 0.5));
}

bool pbrIsMetal(HitTexels texels) {
    return pbrSpecularGreenCode(texels) >= 230;
}

vec3 pbrMetalF0(int greenCode, vec3 albedo) {
    // 255 is the LabPBR custom-metal encoding. The fixed values below are
    // normal-incidence reflectance derived from the standard N/K presets.
    if (greenCode >= 255) {
        return clamp(albedo, vec3(0.0), vec3(1.0));
    }
    if (greenCode == 230) return vec3(0.531, 0.512, 0.496); // iron
    if (greenCode == 231) return vec3(0.944, 0.776, 0.373); // gold
    if (greenCode == 232) return vec3(0.912, 0.914, 0.807); // aluminum
    if (greenCode == 233) return vec3(0.556, 0.554, 0.555); // chrome
    if (greenCode == 234) return vec3(0.926, 0.721, 0.504); // copper
    if (greenCode == 235) return vec3(0.632, 0.626, 0.642); // lead
    if (greenCode == 236) return vec3(0.679, 0.642, 0.588); // platinum
    if (greenCode == 237) return vec3(0.962, 0.949, 0.922); // silver
    return clamp(albedo, vec3(0.0), vec3(1.0));
}

vec3 pbrSpecularF0(HitTexels texels, vec3 albedo) {
    const int greenCode = pbrSpecularGreenCode(texels);
    if (greenCode < 0) {
        return vec3(0.04);
    }
    if (greenCode >= 230) {
        return pbrMetalF0(greenCode, albedo);
    }
    // A dielectric's F0 of 0 is an index of refraction of 1, which no
    // material has (water's F0 is 0.02, most others' about 0.04). Packs leave
    // the channel at 0 where they give no reflectance, as Patrix does on
    // every non-metal: 0 reads as unspecified, the 0.04 of a texture without
    // a map.
    if (greenCode == 0) {
        return vec3(0.04);
    }
    return vec3(float(greenCode) / 255.0);
}

// The normal reflectance of a smooth dielectric texel (glass, ice: GOAL.md
// G6), for its index of refraction (world_rt_dielectric.glsl): its LabPBR
// F0, but 0.04 for a metal's code, which a dielectric cannot carry, and at
// most 0.81. The path's hits and the shadow rays both take it.
float glassSpecularF0(HitTexels texels) {
    return pbrIsMetal(texels) ? 0.04 : clamp(pbrSpecularF0(texels, vec3(0.04)).g, 0.0, 0.81);
}

int materialTintIndex(GpuPackedMaterial material) {
    return int(material.faceDirectionTint) >> 16;
}

int materialSourceFace(GpuPackedMaterial material) {
    return int(material.faceDirectionTint & 255u);
}

int materialQuadDirection(GpuPackedMaterial material) {
    return int((material.faceDirectionTint >> 8u) & 255u);
}

// The tint as Minecraft gives it (BlockColors, the biome's blend), encoded in
// sRGB as its texels are: water's picks its optical class by the colours
// vanilla's biomes give (world_rt_water.glsl).
vec3 materialTintEncoded(GpuPackedMaterial material) {
    if (materialTintIndex(material) >= 0 || material.tintColor != 0xFFFFFFu) {
        return rgbFromPacked(int(material.tintColor));
    }
    return vec3(1.0);
}

// The tint in linear RGB, which multiplies the texels' linear colour.
// Minecraft multiplies the sRGB-encoded texel by the sRGB-encoded tint, whose
// product in linear light is the product of their linear values: a tint of
// 0.5 darkens by 0.21, not by half.
vec3 materialTint(GpuPackedMaterial material) {
    return srgbToLinear(materialTintEncoded(material));
}

vec3 normalFromDirectionCode(int code) {
    if (code == 1) {
        return vec3(0.0, -1.0, 0.0);
    }
    if (code == 2) {
        return vec3(0.0, 1.0, 0.0);
    }
    if (code == 3) {
        return vec3(0.0, 0.0, -1.0);
    }
    if (code == 4) {
        return vec3(0.0, 0.0, 1.0);
    }
    if (code == 5) {
        return vec3(-1.0, 0.0, 0.0);
    }
    if (code == 6) {
        return vec3(1.0, 0.0, 0.0);
    }
    return vec3(0.0, 1.0, 0.0);
}

#ifndef WORLD_RT_INLINE_HITS
#endif
