// A Minecraft surface's material as RTXPT's surface bridge reads it: its
// texture's albedo and LabPBR texels, tint, normals and the light an emitting
// texel gives off. The HLSL twin of world_rt_material.glsl,
// world_rt_textures.glsl and the dielectric helpers of
// world_rt_dielectric.glsl; the light a texel gives off is
// minecraft_emission.hlsli's. The including file includes
// minecraft_bindings.hlsli before it.

#ifndef MINECRAFT_MATERIAL_HLSLI
#define MINECRAFT_MATERIAL_HLSLI

#include "minecraft_emission.hlsli"

// The share of the relief distance within which the march holds its full
// depth; it fades out to nothing at the distance itself (ReliefMarch).
#define RELIEF_FULL_DEPTH_SHARE 0.65

float3 SrgbToLinear(float3 srgb)
{
    const float3 low = srgb / 12.92;
    const float3 high = pow((srgb + 0.055) / 1.055, 2.4);
    return select(srgb <= 0.04045, low, high);
}

float3 LinearToSrgb(float3 linearColour)
{
    const float3 low = linearColour * 12.92;
    const float3 high = 1.055 * pow(linearColour, 1.0 / 2.4) - 0.055;
    return select(linearColour <= 0.0031308, low, high);
}

float2 TexturePageSize(uint page)
{
    uint width;
    uint height;
    uint layers;
    uint levels;
    t_TexturePages[NonUniformResourceIndex(page)].GetDimensions(0, width, height, layers, levels);
    return float2(width, height);
}

// Minecraft 26.4's sampleNearest (shaders/include/texture_sampling.glsl):
// texels stay sharp up close, the UV pulled toward its texel's centre by how
// many screen pixels a texel covers, and the sample still filters and picks
// its level from the footprint, so texel edges are antialiased and distant
// texels average. du and dv are the UV footprint of one pixel
// (TextureFootprint); an interpolated animation blends its two frames.
float4 SampleTextureSharp(TextureFrame frame, float2 uv, float2 du, float2 dv, bool repeatSampler = false)
{
    const float2 pixelSize = 1.0 / TexturePageSize(frame.page);
    const float2 texelScreenSize = max(sqrt(du * du + dv * dv), 1.0e-12);
    const float2 uvTexelCoords = uv / pixelSize;
    const float2 texelCenter = round(uvTexelCoords) - 0.5;
    float2 texelOffset = uvTexelCoords - texelCenter;
    texelOffset = saturate((texelOffset - 0.5) * pixelSize / texelScreenSize + 0.5);
    const float2 sharp = (texelCenter + texelOffset) * pixelSize;
    Texture2DArray<float4> page = t_TexturePages[NonUniformResourceIndex(frame.page)];
    SamplerState samplerState = s_TextureSamplers[repeatSampler ? kTextureSamplerRepeat : kTextureSamplerFiltered];
    const float4 shown = page.SampleGrad(samplerState, float3(sharp, frame.layer), du, dv);
    if (frame.blend <= 0.0)
        return shown;
    const float4 next = page.SampleGrad(samplerState, float3(sharp, frame.nextLayer), du, dv);
    return lerp(shown, next, frame.blend);
}

// A map whose bytes are codes (LabPBR specular): the nearest texel of the
// frame shown, at the level the albedo and normals beside it are filtered
// from; codes never blend. The level is the anisotropic sampler's (Vulkan
// specification, "Texel Anisotropic Filtering": lambda = log2(rho_max / N),
// N = min(ceil(rho_max / rho_min), maxAnisotropy)), the nearest one
// ceil(lambda + 0.5) - 1 ("Mipmapping", mipmapMode NEAREST).
static const float kTextureMaxAnisotropy = 16.0;

float4 SampleTextureCodes(TextureFrame frame, float2 uv, float2 du, float2 dv)
{
    const float2 size = TexturePageSize(frame.page);
    const float axis0 = length(du * size);
    const float axis1 = length(dv * size);
    const float major = max(axis0, axis1);
    const float minor = max(min(axis0, axis1), 1.0e-12);
    const float samples = clamp(ceil(major / minor), 1.0, kTextureMaxAnisotropy);
    const float lod = max(log2(max(major / samples, 1.0e-12)), 0.0);
    return t_TexturePages[NonUniformResourceIndex(frame.page)].SampleLevel(
        s_TextureSamplers[kTextureSamplerNearest], float3(uv, frame.layer), ceil(lod + 0.5) - 1.0);
}

// The texel itself, at level 0: alpha cut-outs decide geometry exactly. An
// interpolated animation blends its two frames' texels, as Minecraft's
// animate_sprite_interpolate does before the cut-out tests the result.
float4 SampleTextureExact(TextureFrame frame, float2 uv)
{
    Texture2DArray<float4> page = t_TexturePages[NonUniformResourceIndex(frame.page)];
    const float4 shown = page.SampleLevel(s_TextureSamplers[kTextureSamplerNearest], float3(uv, frame.layer), 0.0);
    if (frame.blend <= 0.0)
        return shown;
    const float4 next = page.SampleLevel(s_TextureSamplers[kTextureSamplerNearest], float3(uv, frame.nextLayer), 0.0);
    return lerp(shown, next, frame.blend);
}

// The UV footprint of a ray cone of width `coneWidth` where it meets a
// triangle (Falcor's computeAnisotropicEllipseAxes, after Akenine-Moller et
// al. 2021, "Improved Shader and Texture Level of Detail Using Ray Cones",
// JCGT 10(1)): the cone's cross-section, its full width as a pixel's
// footprint is, projected onto the triangle's plane as an ellipse, whose
// axes map to UV through the triangle's barycentrics. Positions are in one
// space, with the hit point, normal and direction.
void TextureFootprint(float3 hitPoint, float3 faceNormal, float3 rayDirection, float coneWidth,
    float3 p0, float3 p1, float3 p2, float2 t0, float2 t1, float2 t2, float2 hitUv,
    out float2 du, out float2 dv)
{
    du = 0.0;
    dv = 0.0;
    float3 axis0 = rayDirection - dot(faceNormal, rayDirection) * faceNormal;
    if (dot(axis0, axis0) < 1.0e-12)
        axis0 = abs(faceNormal.y) < 0.99 ? cross(faceNormal, float3(0.0, 1.0, 0.0)) : cross(faceNormal, float3(1.0, 0.0, 0.0));
    const float3 projection0 = axis0 - dot(rayDirection, axis0) * rayDirection;
    axis0 *= coneWidth / max(1.0e-4, length(projection0));
    float3 axis1 = cross(faceNormal, axis0);
    const float3 projection1 = axis1 - dot(rayDirection, axis1) * rayDirection;
    axis1 *= coneWidth / max(1.0e-4, length(projection1));

    const float3 edge01 = p1 - p0;
    const float3 edge02 = p2 - p0;
    const float area = dot(faceNormal, cross(edge01, edge02));
    if (abs(area) < 1.0e-12)
        return;
    const float inverseArea = 1.0 / area;
    const float3 d = hitPoint - p0;
    float3 edge = d + axis0;
    float u = dot(faceNormal, cross(edge, edge02)) * inverseArea;
    float v = dot(faceNormal, cross(edge01, edge)) * inverseArea;
    du = (1.0 - u - v) * t0 + u * t1 + v * t2 - hitUv;
    edge = d + axis1;
    u = dot(faceNormal, cross(edge, edge02)) * inverseArea;
    v = dot(faceNormal, cross(edge01, edge)) * inverseArea;
    dv = (1.0 - u - v) * t0 + u * t1 + v * t2 - hitUv;
}

// What a hit shows of its quad's texture: the albedo in linear RGB with its
// alpha, and its LabPBR maps' texels where it has them, as stored.
struct HitTexels
{
    float4 albedo;
    // The quad's texture has an albedo image.
    bool albedoPresent;
    bool hasNormal;
    float4 normal;
    bool hasSpecular;
    float4 specular;
    // The specular map is RADSER2's own, whose emission only marks.
    bool radser2Specular;
};

HitTexels NoHitTexels()
{
    HitTexels texels;
    texels.albedo = 0.0;
    texels.albedoPresent = false;
    texels.hasNormal = false;
    texels.normal = 0.0;
    texels.hasSpecular = false;
    texels.specular = 0.0;
    texels.radser2Specular = false;
    return texels;
}

// MissingTextureAtlasSprite.generateMissingImage, what Minecraft draws for a
// texture it does not have: magenta (0xF800F8) and black quarters, in linear
// RGB, opaque, its UV clamped to the edge as the store's samplers clamp it.
float3 MissingTextureAlbedo(float2 uv)
{
    const float2 at = saturate(uv);
    return (at.x < 0.5) != (at.y < 0.5) ? SrgbToLinear(float3(248.0, 0.0, 248.0) / 255.0) : float3(0.0, 0.0, 0.0);
}

// A frame row's pool (entities, particles): the nearest texel of its sprite,
// and of its specular map where a texture store's would be read: RADSER2's
// own, which marks a glowing block's glowing texels (a torch's flame, in the
// camera's hand too), and a pack's with its maps on. Its normal maps are
// not read.
HitTexels PoolHitTexels(SectionHitEntry row, PackedMaterial material, float2 uv)
{
    HitTexels texels = NoHitTexels();
    GpuSpriteRecord sprite;
    if (LoadSpriteRecord(row, material.spriteIndex, sprite))
    {
        const float4 texel = SampleSpriteNearest(row, sprite, uv);
        texels.albedo = float4(SrgbToLinear(texel.rgb), texel.a);
        texels.albedoPresent = true;
    }
    GpuPbrMapRecord map;
    if (LoadPbrMapRecord(row, material.specularMapIndex, map))
    {
        const bool radser2Specular = (map.flags & kPbrMapFlagRadser2Materials) != 0;
        if (radser2Specular || (g_Minecraft.materialFeatures & MINECRAFT_FEATURE_SPECULAR_MAPS) != 0u)
        {
            texels.hasSpecular = true;
            texels.specular = SamplePbrMapNearest(row, map, uv);
            texels.radser2Specular = radser2Specular;
        }
    }
    return texels;
}

// A row in a texture store: the albedo and normals as Minecraft samples
// blocks over the footprint (SampleTextureSharp), the specular map's codes
// at the footprint's level (SampleTextureCodes). RADSER2's own specular maps
// mark the texels that glow (a torch's flame), so they are read where no
// pack carries specular maps too, as the GLSL trace reads them.
HitTexels StoreHitTexels(SectionHitEntry row, PackedMaterial material, float2 uv, float2 du, float2 dv,
    bool repeatSampler = false, bool exactTexel = false)
{
    HitTexels texels = NoHitTexels();
    TextureRecord record;
    if (!LoadTextureRecord(row, material.spriteIndex, record))
        return texels;
    const uint ticks = g_Minecraft.textureTicks;
    if (TextureImagePresent(record.albedo))
    {
        const TextureFrame f = MakeTextureFrame(record.albedo, row.textureAnimations, ticks);
        texels.albedo = exactTexel ? SampleTextureExact(f, uv) : SampleTextureSharp(f, uv, du, dv, repeatSampler);
        texels.albedoPresent = true;
    }
    if (TextureImagePresent(record.normal) && (g_Minecraft.materialFeatures & MINECRAFT_FEATURE_NORMAL_MAPS) != 0u)
    {
        const TextureFrame f = MakeTextureFrame(record.normal, row.textureAnimations, ticks);
        texels.hasNormal = true;
        texels.normal = exactTexel ? SampleTextureExact(f, uv) : SampleTextureSharp(f, uv, du, dv, repeatSampler);
    }
    const bool radser2Specular = (record.flags & kTextureFlagRadser2Specular) != 0u;
    if (TextureImagePresent(record.specular)
        && (radser2Specular || (g_Minecraft.materialFeatures & MINECRAFT_FEATURE_SPECULAR_MAPS) != 0u))
    {
        texels.hasSpecular = true;
        texels.specular = SampleTextureCodes(MakeTextureFrame(record.specular, row.textureAnimations, ticks), uv, du, dv);
        texels.radser2Specular = radser2Specular;
    }
    return texels;
}

// The texture's directions on the hit triangle, in world space: +u (right
// along the image) and +v (down it), from its edges and their UVs; false
// where its UVs span no area. Mirrored UVs give a left-handed pair. The
// edges are carried from object space by the instance's linear part.
bool TextureAxes(float3 p0, float3 p1, float3 p2, float2 t0, float2 t1, float2 t2, float3x3 toWorld,
    out float3 uAxis, out float3 vAxis)
{
    uAxis = 0.0;
    vAxis = 0.0;
    const float2 d1 = t1 - t0;
    const float2 d2 = t2 - t0;
    const float determinant = d1.x * d2.y - d2.x * d1.y;
    if (!(abs(determinant) > 1.0e-12))
        return false;
    const float3 e1 = mul(toWorld, p1 - p0);
    const float3 e2 = mul(toWorld, p2 - p0);
    uAxis = (e1 * d2.y - e2 * d1.y) / determinant;
    vAxis = (e2 * d1.x - e1 * d2.x) / determinant;
    return dot(uAxis, uAxis) > 0.0 && dot(vAxis, vAxis) > 0.0;
}

// Per-texel stepped micro-voxel displacement (LabPBR height in normal map
// alpha: 255 flush with the block face, 0 at `relief.x` metres below it).
// Each texel is an extruded flat-topped column with crisp vertical side walls.
// A ray marches texel-by-texel with an exact 2D DDA: hitting a texel top uses
// the texel's PBR normal, while crossing into a taller texel strikes its
// vertical side wall with the exact geometric wall normal and pure texel color.
// Self-tiling textures wrap seamlessly; CTM/non-tiling tiles clamp cleanly at
// the quad border so neighboring blocks never show wrap seams.
struct Relief
{
    // Displaced UV on the texture (inside the struck texel).
    float2 uv;
    // Exact center UV of the struck texel (used on vertical side walls so
    // SampleTextureExact picks pure, unbled wall color/roughness/metal).
    float2 wallTexelUv;
    // How far along the incoming ray it ran under the flat face plane (m).
    float distance;
    // Depth below the flat face plane (m) where the micro-voxel was hit.
    float depth;
    // Effective relief range (m) after world-space distance fade.
    float range;
    // True when the ray struck a vertical side wall between texels.
    bool hitWall;
    // Height jump (m) of the vertical step crossed when hitWall is true.
    float stepHeight;
    // Outward world-space normal of the vertical side wall (valid if hitWall).
    float3 wallNormal;
    // True when the surface has active displacement (for self-shadowing).
    bool active;
    // True when the texture wraps across [0, 1].
    bool tiles;
    uint mip;
    // Exact continuous UV in the open cavity right beside the hit (for outgoing
    // shadow and bounce rays without self-intersection).
    float2 cavityStartUv;
};

Relief NoRelief(float2 uv)
{
    Relief relief;
    relief.uv = uv;
    relief.wallTexelUv = uv;
    relief.distance = 0.0;
    relief.depth = 0.0;
    relief.range = 0.0;
    relief.hitWall = false;
    relief.stepHeight = 0.0;
    relief.wallNormal = float3(0.0, 0.0, 0.0);
    relief.active = false;
    relief.tiles = false;
    relief.mip = 0u;
    relief.cavityStartUv = uv;
    return relief;
}

// Per-invocation thread-local relief context populated by Bridge::loadSurface
// and consumed within the same ClosestHit invocation by NEE self-shadowing.
struct ReliefHitContext
{
    bool active;
    bool tiles;
    bool hitWall;
    uint mip;
    uint normalPage;
    uint normalLayer;
    uint normalNextLayer;
    float normalBlend;
    float depth;
    // How far along the ray the march ran under the face's plane (m).
    float distance;
    float range;
    float2 startUv;
    float2 planeUv;
    float2 uvLow;
    float2 uvHigh;
    float3 planePosW;
    float3 macroFaceNormal;
    float3 wallNormal;
    float3 uAxis;
    float3 vAxis;
};

ReliefHitContext EmptyReliefHitContext()
{
    ReliefHitContext ctx;
    ctx.active = false;
    ctx.tiles = false;
    ctx.hitWall = false;
    ctx.mip = 0u;
    ctx.normalPage = 0u;
    ctx.normalLayer = 0u;
    ctx.normalNextLayer = 0u;
    ctx.normalBlend = 0.0;
    ctx.depth = 0.0;
    ctx.distance = 0.0;
    ctx.range = 0.0;
    ctx.startUv = 0.0;
    ctx.planeUv = 0.0;
    ctx.uvLow = 0.0;
    ctx.uvHigh = 1.0;
    ctx.planePosW = 0.0;
    ctx.macroFaceNormal = float3(0.0, 1.0, 0.0);
    ctx.wallNormal = float3(0.0, 1.0, 0.0);
    ctx.uAxis = float3(1.0, 0.0, 0.0);
    ctx.vAxis = float3(0.0, 0.0, 1.0);
    return ctx;
}

static ReliefHitContext g_HitRelief;

static const uint kReliefMaxSteps = 48u;
static const uint kReliefShadowMaxSteps = 64u;

// How far below its face a texel's surface lies (m) at a given mip level,
// `range` for the lowest height; an interpolated animation blends its two
// frames' heights as the albedo's texels are blended.
float ReliefTexelDepth(Texture2DArray<float4> page, TextureFrame frame, int2 texel, uint mip, float range)
{
    float height = page.Load(int4(texel, int(frame.layer), int(mip))).a;
    if (frame.blend > 0.0)
        height = lerp(height, page.Load(int4(texel, int(frame.nextLayer), int(mip))).a, frame.blend);
    return (1.0 - height) * range;
}

// The texel an index into the texture stands for: wrapped where it tiles, held
// at the quad's edge where it does not.
int2 ReliefTexel(int2 index, int2 texels, int2 cellLow, int2 cellHigh, bool tiles)
{
    return tiles ? ((index % texels) + texels) % texels : clamp(index, cellLow, cellHigh);
}

// Spectra's "Displacement filtering", g_Minecraft.relief.z
// (minecraft_relief_surface.h, RELIEF_MODE_*). Per pixel and columns read
// each texel as one column of its own height with crisp walls between
// columns, as the texture is drawn. Smooth cuts each texel into
// kReliefSmoothCells x kReliefSmoothCells columns whose heights are blended
// between the texel centres, so a slope is a slope and a wall shrinks to a
// fraction of the step it was. Automatic reads smooth a texture of
// RELIEF_AUTO_SMOOTH_TEXELS or more across the face (`texelsAcross`).
static const uint kReliefSmoothCells = 4u;

uint ReliefColumnsPerTexel(float texelsAcross)
{
    const uint filter = uint(g_Minecraft.relief.z + 0.5);
    const bool smooth = filter == RELIEF_MODE_SMOOTH
        || (filter == RELIEF_FILTER_AUTO && texelsAcross >= float(RELIEF_AUTO_SMOOTH_TEXELS) - 0.5);
    return smooth ? kReliefSmoothCells : 1u;
}

// How far below its face a column's surface lies (m): the texel's own, or the
// heights of the four texels about the column's centre blended by how near it
// lies to each.
float ReliefColumnDepth(Texture2DArray<float4> page, TextureFrame frame, int2 column, uint columnsPerTexel,
    int2 texels, int2 texelLow, int2 texelHigh, bool tiles, uint mip, float range)
{
    if (columnsPerTexel <= 1u)
        return ReliefTexelDepth(page, frame, ReliefTexel(column, texels, texelLow, texelHigh, tiles), mip, range);
    const float2 centre = (float2(column) + 0.5) / float(columnsPerTexel) - 0.5;
    const int2 base = int2(floor(centre));
    const float2 along = centre - float2(base);
    const float d00 = ReliefTexelDepth(page, frame, ReliefTexel(base, texels, texelLow, texelHigh, tiles), mip, range);
    const float d10 = ReliefTexelDepth(page, frame, ReliefTexel(base + int2(1, 0), texels, texelLow, texelHigh, tiles), mip, range);
    const float d01 = ReliefTexelDepth(page, frame, ReliefTexel(base + int2(0, 1), texels, texelLow, texelHigh, tiles), mip, range);
    const float d11 = ReliefTexelDepth(page, frame, ReliefTexel(base + int2(1, 1), texels, texelLow, texelHigh, tiles), mip, range);
    return lerp(lerp(d00, d10, along.x), lerp(d01, d11, along.x), along.y);
}

// Projects a world-space vector onto the texture's (u, v) basis via the axes'
// Gram inverse; false when the UV basis is degenerate.
bool ReliefProjectUv(float3 vecW, float3 uAxis, float3 vAxis, out float2 outUv)
{
    outUv = 0.0;
    const float gUU = dot(uAxis, uAxis);
    const float gUV = dot(uAxis, vAxis);
    const float gVV = dot(vAxis, vAxis);
    const float determinant = gUU * gVV - gUV * gUV;
    if (!(determinant > 1.0e-6 * gUU * gVV))
        return false;
    const float2 projected = float2(dot(vecW, uAxis), dot(vecW, vAxis));
    outUv = float2(gVV * projected.x - gUV * projected.y, gUU * projected.y - gUV * projected.x) / determinant;
    return true;
}

// Exact world-space normal of an extruded texel vertical side wall pointing
// along `alongU ? -dirX * uAxis : -dirY * vAxis`, made orthogonal to the macro
// block face and oriented toward `towardW`.
float3 ReliefSideWallNormal(bool alongU, int dirSign, float3 faceNormal, float3 uAxis, float3 vAxis, float3 towardW)
{
    const float3 rawAxis = alongU
        ? (uAxis - faceNormal * dot(faceNormal, uAxis))
        : (vAxis - faceNormal * dot(faceNormal, vAxis));
    const float lenSq = dot(rawAxis, rawAxis);
    if (!(lenSq > 1.0e-12))
        return faceNormal;
    float3 wn = rawAxis * rsqrt(lenSq) * (-float(dirSign));
    if (dot(wn, towardW) < 0.0)
        wn = -wn;
    return wn;
}

// Per-texel stepped micro-voxel DDA into the block's heightfield.
// World-space distance fade keeps full depth right at the player's feet and
// out to 65% of `g_Minecraft.relief.w`, fading smoothly to flat by `.w` (never
// angle-culled). Non-tiling / CTM tiles clamp strictly to `[uvLow, uvHigh]`.
Relief ReliefMarch(SectionHitEntry row, TextureRecord record, float3 posW, float2 uv, float3 normal,
    float3 rayDir, float3 uAxis, float3 vAxis, float2 uvLow, float2 uvHigh)
{
    Relief relief = NoRelief(uv);
    const float cosine = -dot(rayDir, normal);
    if (record.reliefDepth == 0u || !TextureImagePresent(record.normal) || !(cosine > 0.02))
        return relief;
    // Opaque faces only: a cut-out's any-hit shader has already decided the
    // flat hit's texel, and translucent glass/ice has no opaque relief.
    if ((record.flags & (kTextureFlagCutout | kTextureFlagTranslucent)) != 0u)
        return relief;
    // Heights worked out from the normals, where the pack gives none, only
    // at High / Ultra (relief.y > 0).
    if ((record.flags & kTextureFlagDerivedRelief) != 0u && !(g_Minecraft.relief.y > 0.0))
        return relief;

    // World-space distance fade (independent of viewing angle or texture res).
    const float fadeEnd = g_Minecraft.relief.w > 0.0 ? g_Minecraft.relief.w : 48.0;
    const float fadeStart = fadeEnd * RELIEF_FULL_DEPTH_SHARE;
    const float cameraDist = length(posW - g_Const.ptConsts.camera.PosW);
    const float strength = 1.0 - smoothstep(fadeStart, fadeEnd, cameraDist);
    if (!(strength > 0.0))
        return relief;

    // The ray in texture UV per metre of depth below the face's plane.
    const float3 along = (rayDir + normal * cosine) / cosine;
    float2 uvPerMetre;
    if (!ReliefProjectUv(along, uAxis, vAxis, uvPerMetre))
        return relief;

    const float range = g_Minecraft.relief.x * strength;
    const float deepest = range * float(record.reliefDepth) / 255.0;
    if (!(deepest > 1.0e-5))
        return relief;

    const TextureFrame frame = MakeTextureFrame(record.normal, row.textureAnimations, g_Minecraft.textureTicks);
    Texture2DArray<float4> page = t_TexturePages[NonUniformResourceIndex(frame.page)];
    uint baseW;
    uint baseH;
    uint layers;
    uint levels;
    page.GetDimensions(0, baseW, baseH, layers, levels);
    const float2 baseSize = float2(baseW, baseH);
    const float2 across = (uvHigh - uvLow) * baseSize;
    const uint columnsPerTexel = ReliefColumnsPerTexel(max(across.x, across.y));
    const float2 rate0 = uvPerMetre * baseSize * float(columnsPerTexel);
    const float totalCrossings0 = deepest * (abs(rate0.x) + abs(rate0.y));
    const uint maxSteps = kReliefMaxSteps;
    // Stay at mip 0 (exact 1:1 per-texel) whenever crossings fit inside maxSteps;
    // only step up a mip on extreme grazing HD 256x/512x rays.
    const float travelLod = max(ceil(log2(max(totalCrossings0 / float(maxSteps - 4u), 1.0))), 0.0);
    const uint mip = min(uint(travelLod), max(levels, 1u) - 1u);

    const int2 texelGrid = max(int2(baseW >> mip, baseH >> mip), int2(1, 1));
    const int2 texelLow = int2(floor(uvLow * float2(texelGrid) + 1.0e-3));
    const int2 texelHigh = max(int2(ceil(uvHigh * float2(texelGrid) - 1.0e-3)) - 1, texelLow);
    // The columns the march steps across: the texels, or each cut into cells.
    const int2 texels = texelGrid * int(columnsPerTexel);
    const float2 size = float2(texels);
    const float2 rate = uvPerMetre * size;
    const float2 start = uv * size;

    const bool wrapSheet = (record.flags & kTextureFlagWrapSheet) != 0u;
    const bool tiles = wrapSheet
        || ((record.flags & kTextureFlagNonTiling) == 0u
            && all(uvLow <= 1.0e-3) && all(uvHigh >= 1.0 - 1.0e-3));
    const int2 cellLow = texelLow * int(columnsPerTexel);
    const int2 cellHigh = (texelHigh + 1) * int(columnsPerTexel) - 1;
    const int2 direction = int2(rate.x >= 0.0 ? 1 : -1, rate.y >= 0.0 ? 1 : -1);
    const bool moveX = abs(rate.x) > 1.0e-7;
    const bool moveY = abs(rate.y) > 1.0e-7;
    const float2 reciprocal = float2(moveX ? 1.0 / abs(rate.x) : 1.0e30, moveY ? 1.0 / abs(rate.y) : 1.0e30);

    int2 cell = int2(floor(start));
    if (!tiles)
        cell = clamp(cell, cellLow, cellHigh);
    float2 next = float2(
        moveX ? abs(float(cell.x + (direction.x > 0 ? 1 : 0)) - start.x) * reciprocal.x : 1.0e30,
        moveY ? abs(float(cell.y + (direction.y > 0 ? 1 : 0)) - start.y) * reciprocal.y : 1.0e30);
    float reach = deepest;
    if (!tiles)
    {
        const float2 bound = float2(direction.x > 0 ? float(cellHigh.x + 1) : float(cellLow.x),
            direction.y > 0 ? float(cellHigh.y + 1) : float(cellLow.y));
        const float toEdgeX = moveX ? max(abs(bound.x - start.x) * reciprocal.x, 0.0) : 1.0e30;
        const float toEdgeY = moveY ? max(abs(bound.y - start.y) * reciprocal.y, 0.0) : 1.0e30;
        reach = min(reach, min(toEdgeX, toEdgeY));
    }

    float depth = 0.0;
    float d = ReliefColumnDepth(page, frame, cell, columnsPerTexel, texelGrid, texelLow, texelHigh, tiles, mip, range);
    bool hitWall = false;
    bool wallAlongU = false;
    float stepHeight = 0.0;
    [loop]
    for (uint step = 0u; step < maxSteps; ++step)
    {
        const float zExit = min(min(next.x, next.y), reach);
        // Hit the flat top of the current texel before leaving it.
        if (d <= zExit + 1.0e-6)
        {
            depth = max(depth, d);
            break;
        }
        if (zExit >= reach)
        {
            depth = reach;
            break;
        }
        // Step across the texel grid line into the adjacent texel.
        const float prevD = d;
        const bool alongU = next.x <= next.y;
        depth = zExit;
        if (alongU)
        {
            cell.x += direction.x;
            next.x += reciprocal.x;
        }
        else
        {
            cell.y += direction.y;
            next.y += reciprocal.y;
        }
        if (!tiles && (cell.x < cellLow.x || cell.x > cellHigh.x || cell.y < cellLow.y || cell.y > cellHigh.y))
        {
            cell = clamp(cell, cellLow, cellHigh);
            break;
        }
        d = ReliefColumnDepth(page, frame, cell, columnsPerTexel, texelGrid, texelLow, texelHigh, tiles, mip, range);
        // Entered a taller texel whose top sits above the ray: hit its crisp vertical side wall.
        if (d <= depth)
        {
            hitWall = true;
            wallAlongU = alongU;
            stepHeight = max(prevD - d, 0.0);
            break;
        }
    }

    const float2 rawHitUv = uv + uvPerMetre * depth;
    const int2 wrappedCell = ReliefTexel(cell, texels, cellLow, cellHigh, tiles);
    float2 hitUv = rawHitUv;
    if (tiles)
        hitUv = frac(hitUv);
    else
        hitUv = clamp(hitUv, uvLow + 1.0e-4, uvHigh - 1.0e-4);

    // Outgoing cavity ray origin: pull back slightly along the incoming ray
    // when hitting a vertical side wall so shadow/bounce rays start inside the
    // open groove right outside the wall rather than inside the solid texel.
    float2 cavityStartUv = rawHitUv;
    if (hitWall)
    {
        const float2 stepBack = wallAlongU
            ? float2(-float(direction.x) * 2.0e-3 / size.x, 0.0)
            : float2(0.0, -float(direction.y) * 2.0e-3 / size.y);
        cavityStartUv += stepBack;
        relief.wallNormal = ReliefSideWallNormal(wallAlongU, wallAlongU ? direction.x : direction.y,
            normal, uAxis, vAxis, -rayDir);
    }

    relief.uv = hitUv;
    relief.wallTexelUv = (float2(wrappedCell) + 0.5) / size;
    relief.distance = depth / cosine;
    relief.depth = depth;
    relief.range = range;
    // Smooth has no walls to show: the cells' small steps shade as the surface.
    relief.hitWall = hitWall && columnsPerTexel == 1u;
    relief.stepHeight = stepHeight;
    relief.active = true;
    relief.tiles = tiles;
    relief.mip = mip;
    relief.cavityStartUv = cavityStartUv;
    return relief;
}

// The point of the face's plane at `uv`, held on the face itself: where a ray
// below the plane comes out beyond the face's edge, it ran under a neighbour,
// whose block this face's heights do not describe, and whose sides a solid
// neighbour's culled faces leave without geometry; a ray from there would pass
// through walls and floors unseen. From the face's edge it meets them.
float3 ReliefPlanePoint(ReliefHitContext ctx, float2 uv)
{
    const float2 inset = 1.0e-3 * max(ctx.uvHigh - ctx.uvLow, 1.0e-3);
    const float2 held = clamp(uv, ctx.uvLow + inset, ctx.uvHigh - inset);
    const float2 dUv = held - ctx.planeUv;
    return ctx.planePosW + dUv.x * ctx.uAxis + dUv.y * ctx.vAxis;
}

// Traces an outgoing ray from `(originUv, originDepth)` along `outDir` through
// the block's per-texel heightfield (the self-shadow rays of NEE).
// `hitBias` suppresses 1-LSB 8-bit quantization steps on smooth slopes from
// casting false black contour rings while keeping sharp shadows on real steps.
bool ReliefTraceMicroRay(ReliefHitContext ctx, float2 originUv, float originDepth, float3 outDir, uint maxSteps,
    float hitBias, out bool hitWall, out float3 hitNormal, out float2 hitTexelCenterUv, out float2 nextCavityUv,
    out float hitDepth, out float3 exitPosW)
{
    hitWall = false;
    hitNormal = ctx.macroFaceNormal;
    hitTexelCenterUv = originUv;
    nextCavityUv = originUv;
    hitDepth = originDepth;
    exitPosW = ctx.planePosW;

    TextureFrame normalFrame;
    normalFrame.page = ctx.normalPage;
    normalFrame.layer = ctx.normalLayer;
    normalFrame.nextLayer = ctx.normalNextLayer;
    normalFrame.blend = ctx.normalBlend;

    Texture2DArray<float4> page = t_TexturePages[NonUniformResourceIndex(ctx.normalPage)];
    uint baseW, baseH, layers, levels;
    page.GetDimensions(0, baseW, baseH, layers, levels);
    const float2 across = (ctx.uvHigh - ctx.uvLow) * float2(baseW, baseH);
    const uint columnsPerTexel = ReliefColumnsPerTexel(max(across.x, across.y));
    const int2 texelGrid = max(int2(baseW >> ctx.mip, baseH >> ctx.mip), int2(1, 1));
    const int2 texelLow = int2(floor(ctx.uvLow * float2(texelGrid) + 1.0e-3));
    const int2 texelHigh = max(int2(ceil(ctx.uvHigh * float2(texelGrid) - 1.0e-3)) - 1, texelLow);
    const int2 texels = texelGrid * int(columnsPerTexel);
    const float2 size = float2(texels);
    const int2 cellLow = texelLow * int(columnsPerTexel);
    const int2 cellHigh = (texelHigh + 1) * int(columnsPerTexel) - 1;

    const float cosOut = dot(outDir, ctx.macroFaceNormal);
    const float3 tangentW = outDir - ctx.macroFaceNormal * cosOut;
    float2 uvPerUnit;
    if (!ReliefProjectUv(tangentW, ctx.uAxis, ctx.vAxis, uvPerUnit))
    {
        // Degenerate basis: escape upward if moving up, else hit floor.
        if (cosOut > 0.0)
            return false;
        hitDepth = ctx.range;
        return true;
    }

    // Parameterize along ray length `s` (metres):
    //   posUv(s) = originUv + uvPerUnit * s
    //   z(s)     = originDepth - cosOut * s   (z = 0 is block face plane, z > 0 is deeper)
    const float2 rate = uvPerUnit * size; // texels per metre of ray length s
    const float2 start = originUv * size;
    const int2 direction = int2(rate.x >= 0.0 ? 1 : -1, rate.y >= 0.0 ? 1 : -1);
    const bool moveX = abs(rate.x) > 1.0e-6;
    const bool moveY = abs(rate.y) > 1.0e-6;
    const float2 invRate = float2(moveX ? 1.0 / abs(rate.x) : 1.0e30, moveY ? 1.0 / abs(rate.y) : 1.0e30);

    // Maximum ray length s before escaping z = 0 (upward) or reaching floor z = range (downward).
    float maxS = 1.0e20;
    if (cosOut > 1.0e-5)
        maxS = originDepth / cosOut;
    else if (cosOut < -1.0e-5)
        maxS = max(ctx.range - originDepth, 0.0) / (-cosOut);
    else
        maxS = 2.0 * ctx.range;

    int2 cell = int2(floor(start));
    if (!ctx.tiles)
        cell = clamp(cell, cellLow, cellHigh);
    float2 next = float2(
        moveX ? abs(float(cell.x + (direction.x > 0 ? 1 : 0)) - start.x) * invRate.x : 1.0e30,
        moveY ? abs(float(cell.y + (direction.y > 0 ? 1 : 0)) - start.y) * invRate.y : 1.0e30);

    float s = 0.0;
    // Current texel floor depth (checked for downward rays hitting the floor).
    float dCur = ReliefColumnDepth(page, normalFrame, cell, columnsPerTexel, texelGrid, texelLow, texelHigh, ctx.tiles, ctx.mip, ctx.range);
    [loop]
    for (uint step = 0u; step < maxSteps; ++step)
    {
        const float sExit = min(min(next.x, next.y), maxS);
        const float zEnd = originDepth - cosOut * sExit;
        // Downward ray hits the top of the current texel before leaving it.
        if (cosOut < -1.0e-5 && dCur <= zEnd + 1.0e-6)
        {
            const float sHit = max(s, (originDepth - dCur) / cosOut);
            const float2 hitUv = originUv + uvPerUnit * sHit;
            const int2 wCell = ReliefTexel(cell, texels, cellLow, cellHigh, ctx.tiles);
            hitWall = false;
            hitNormal = ctx.macroFaceNormal;
            hitTexelCenterUv = (float2(wCell) + 0.5) / size;
            nextCavityUv = hitUv;
            hitDepth = max(dCur - 1.0e-3 * ctx.range, 0.0);
            return true;
        }
        if (sExit >= maxS)
        {
            if (cosOut > 1.0e-5)
            {
                const float2 exitUv = originUv + uvPerUnit * maxS;
                exitPosW = ReliefPlanePoint(ctx, exitUv);
                return false;
            }
            // Downward/horizontal hit the bottom of the relief range.
            const float2 hitUv = originUv + uvPerUnit * maxS;
            const int2 wCell = ReliefTexel(cell, texels, cellLow, cellHigh, ctx.tiles);
            hitWall = false;
            hitNormal = ctx.macroFaceNormal;
            hitTexelCenterUv = (float2(wCell) + 0.5) / size;
            nextCavityUv = hitUv;
            hitDepth = max(ctx.range - 1.0e-3 * ctx.range, 0.0);
            return true;
        }
        const bool alongU = next.x <= next.y;
        s = sExit;
        const float zCross = originDepth - cosOut * s;
        if (alongU)
        {
            cell.x += direction.x;
            next.x += invRate.x;
        }
        else
        {
            cell.y += direction.y;
            next.y += invRate.y;
        }
        // For non-tiling tiles, reaching the quad boundary escapes cleanly to the macro scene.
        if (!ctx.tiles && (cell.x < cellLow.x || cell.x > cellHigh.x || cell.y < cellLow.y || cell.y > cellHigh.y))
        {
            const float2 exitUv = originUv + uvPerUnit * s;
            exitPosW = ReliefPlanePoint(ctx, exitUv);
            return false;
        }
        dCur = ReliefColumnDepth(page, normalFrame, cell, columnsPerTexel, texelGrid, texelLow, texelHigh, ctx.tiles, ctx.mip, ctx.range);
        // Crossed into a taller texel whose top rises above `zCross` past `hitBias`: hit its vertical side wall.
        if (dCur < zCross - hitBias)
        {
            const float2 hitUv = originUv + uvPerUnit * s;
            const int2 wCell = ReliefTexel(cell, texels, cellLow, cellHigh, ctx.tiles);
            const float2 stepBack = alongU
                ? float2(-float(direction.x) * 2.0e-3 / size.x, 0.0)
                : float2(0.0, -float(direction.y) * 2.0e-3 / size.y);
            // Smooth's small steps are the surface, not walls.
            hitWall = columnsPerTexel == 1u;
            hitNormal = hitWall ? ReliefSideWallNormal(alongU, alongU ? direction.x : direction.y,
                ctx.macroFaceNormal, ctx.uAxis, ctx.vAxis, -outDir) : ctx.macroFaceNormal;
            hitTexelCenterUv = (float2(wCell) + 0.5) / size;
            nextCavityUv = hitUv + stepBack;
            hitDepth = zCross;
            return true;
        }
    }
    // Steps exhausted while still under the plane, past every texel the ray
    // could cross at a grazing light: it found no way out.
    return true;
}

// Tests whether an outgoing shadow ray along `toLight` from the current hit's
// displaced surface is occluded by the block's own extruded micro-voxels.
// Returns true if occluded; if visible, sets `exitPosW` to the exact world
// point where the shadow ray exits the macro block face plane.
bool ReliefShadowOccluded(ReliefHitContext ctx, float3 toLight, out float3 exitPosW)
{
    exitPosW = ctx.planePosW;
    if (!ctx.active)
        return false;
    if (dot(toLight, ctx.macroFaceNormal) <= 1.0e-4)
        return true;
    const float shadowBias = max(2.5 / 255.0 * ctx.range, 5.0e-3 * ctx.range);
    if (!(ctx.depth > shadowBias))
        return false;
    const float z0 = max(ctx.depth - (ctx.hitWall ? 0.5 * shadowBias : shadowBias), 0.0);
    bool dummyWall;
    float3 dummyN;
    float2 dummyCenterUv, dummyNextUv;
    float dummyDepth;
    return ReliefTraceMicroRay(ctx, ctx.startUv, z0, toLight, kReliefShadowMaxSteps, shadowBias,
        dummyWall, dummyN, dummyCenterUv, dummyNextUv, dummyDepth, exitPosW);
}

// LabPBR's normal map in DirectX orientation: red runs from left (0) to
// right (255) and green from up (0) to down (255) in the image, along the
// texture's +u and +v; z = sqrt(1 - x^2 - y^2) (LabPBR Material Standard).
// `normal` faces the ray; the tangent frame is the texture's axes made
// orthonormal about it, keeping their handedness, so a face mirrored in its
// UVs mirrors its bumps. Without axes the frame is any one about the normal.
float3 ApplyPbrNormal(float3 normal, bool haveAxes, float3 uAxis, float3 vAxis, HitTexels texels)
{
    if (!texels.hasNormal)
        return normal;
    float2 xy = clamp(texels.normal.rg * 2.0 - 1.0, -1.0, 1.0);
    if (dot(xy, xy) > 1.0)
        xy = normalize(xy);
    const float z = sqrt(max(1.0 - dot(xy, xy), 0.0));
    float3 tangent = haveAxes ? uAxis - normal * dot(normal, uAxis) : float3(0.0, 0.0, 0.0);
    if (!(dot(tangent, tangent) > 1.0e-20))
        tangent = abs(normal.y) < 0.999 ? cross(normal, float3(0.0, 1.0, 0.0)) : cross(normal, float3(1.0, 0.0, 0.0));
    tangent = normalize(tangent);
    float3 bitangent = cross(normal, tangent);
    if (haveAxes && dot(bitangent, vAxis) < 0.0)
        bitangent = -bitangent;
    return normalize(tangent * xy.x + bitangent * xy.y + normal * z);
}

// RTXPT's roughness is perceptual, its GGX alpha the square (StandardBSDF,
// after Burley's "Physically-Based Shading at Disney", 2012, section 5.4).
// LabPBR stores perceptual smoothness s, whose roughness is 1 - s (LabPBR
// Material Standard: alpha = (1 - s)^2). Authored maps always win,
// including a rough face with zero smoothness.
float PbrPerceptualRoughness(HitTexels texels, uint flags)
{
    if (texels.hasSpecular)
        return 1.0 - saturate(texels.specular.r);

    // Estimated perceptual roughness for polished or glazed surfaces,
    // leaves, and wood or grass. Unclassified surfaces stay fully rough.
    const uint finish = (flags >> kMaterialRoughnessShift) & 3u;
    return finish == 3u ? 0.48 : finish == 2u ? 0.68 : finish == 1u ? 0.86 : 1.0;
}

int PbrSpecularGreenCode(HitTexels texels)
{
    if (!texels.hasSpecular)
        return -1;
    return int(floor(saturate(texels.specular.g) * 255.0 + 0.5));
}

bool PbrIsMetal(HitTexels texels)
{
    return PbrSpecularGreenCode(texels) >= 230;
}

float3 PbrMetalF0(int greenCode, float3 albedo)
{
    // 255 is the LabPBR custom-metal encoding. The fixed values below are
    // normal-incidence reflectance derived from the standard N/K presets.
    if (greenCode >= 255)
        return saturate(albedo);
    if (greenCode == 230) return float3(0.531, 0.512, 0.496); // iron
    if (greenCode == 231) return float3(0.944, 0.776, 0.373); // gold
    if (greenCode == 232) return float3(0.912, 0.914, 0.807); // aluminum
    if (greenCode == 233) return float3(0.556, 0.554, 0.555); // chrome
    if (greenCode == 234) return float3(0.926, 0.721, 0.504); // copper
    if (greenCode == 235) return float3(0.632, 0.626, 0.642); // lead
    if (greenCode == 236) return float3(0.679, 0.642, 0.588); // platinum
    if (greenCode == 237) return float3(0.962, 0.949, 0.922); // silver
    return saturate(albedo);
}

// A dielectric's F0 of 0 is an index of refraction of 1, which no material
// has: packs leave the channel at 0 where they give no reflectance, so 0
// reads as unspecified, the 0.04 of a texture without a map.
float3 PbrSpecularF0(HitTexels texels, float3 albedo)
{
    const int greenCode = PbrSpecularGreenCode(texels);
    if (greenCode <= 0)
        return 0.04;
    if (greenCode >= 230)
        return PbrMetalF0(greenCode, albedo);
    return float(greenCode) / 255.0;
}

// The normal reflectance of a smooth dielectric texel (glass, ice): its
// LabPBR F0, but 0.04 for a metal's code, which a dielectric cannot carry,
// and at most 0.81.
float GlassSpecularF0(HitTexels texels)
{
    return PbrIsMetal(texels) ? 0.04 : clamp(PbrSpecularF0(texels, 0.04).g, 0.0, 0.81);
}

// LabPBR Material Standard (shaderLABS wiki): the specular map's alpha emits
// 0% at 0 to 100% at 254; 255 is ignored, since an image without alpha reads
// 255.
float PbrEmission(HitTexels texels)
{
    if (!texels.hasSpecular)
        return 0.0;
    const int alphaCode = int(floor(saturate(texels.specular.a) * 255.0 + 0.5));
    return alphaCode >= 255 ? 0.0 : float(alphaCode) / 254.0;
}

int MaterialTintIndex(PackedMaterial material)
{
    return int(material.faceDirectionTint) >> 16;
}

int MaterialSourceFace(PackedMaterial material)
{
    return int(material.faceDirectionTint & 255u);
}

int MaterialQuadDirection(PackedMaterial material)
{
    return int((material.faceDirectionTint >> 8u) & 255u);
}

// The tint in linear RGB, which multiplies the texels' linear colour.
// Minecraft multiplies the sRGB-encoded texel by the sRGB-encoded tint
// (BlockColors, the biome's blend), whose product in linear light is the
// product of their linear values.
float3 MaterialTint(PackedMaterial material)
{
    if (MaterialTintIndex(material) >= 0 || material.tintColor != 0xFFFFFFu)
        return SrgbToLinear(RgbFromPacked(material.tintColor));
    return 1.0;
}

// Vanilla's overlay on an entity's texel, a hurt mob's red or primed TNT's white
// (OverlayTexture, native world_rt_entities.cpp): entity.fsh mixes it into the
// sRGB colour before light, keeping the texel by its alpha. Lit like the texel.
float3 EntityOverlay(float3 linearColour, uint overlay)
{
    const float keep = float(overlay >> 24u) / 255.0;
    if (keep >= 1.0)
        return linearColour;
    return SrgbToLinear(lerp(RgbFromPacked(overlay), LinearToSrgb(saturate(linearColour)), keep));
}

float3 NormalFromDirectionCode(int code)
{
    if (code == 1) return float3(0.0, -1.0, 0.0);
    if (code == 2) return float3(0.0, 1.0, 0.0);
    if (code == 3) return float3(0.0, 0.0, -1.0);
    if (code == 4) return float3(0.0, 0.0, 1.0);
    if (code == 5) return float3(-1.0, 0.0, 0.0);
    if (code == 6) return float3(1.0, 0.0, 0.0);
    return float3(0.0, 1.0, 0.0);
}

// The index of refraction (relative to air) of a dielectric whose normal
// reflectance is f0: f0 = ((n - 1) / (n + 1))^2, so n = (1 + sqrt f0) /
// (1 - sqrt f0). 0.04 is n 1.5, ordinary glass.
float DielectricIor(float f0)
{
    const float root = sqrt(clamp(f0, 0.0, 0.81));
    return (1.0 + root) / (1.0 - root);
}

// What a translucent texel lets through a slab of it. Vanilla blends the
// texel over what lies behind it, showing alpha c + (1 - alpha) b, so against
// a white background b = 1 a pass keeps 1 - alpha (1 - c) of the light. The
// light the blend adds back, alpha c, is the texel scattering light of its
// own, which a clear slab has none of; the filter keeps its hue. RTXPT lets
// the square root through each of the slab's two faces (FalcorBSDF::setup).
float3 TranslucentPass(float3 linearColour, float alpha)
{
    return 1.0 - saturate(alpha) * (1.0 - saturate(linearColour));
}

#endif // MINECRAFT_MATERIAL_HLSLI
