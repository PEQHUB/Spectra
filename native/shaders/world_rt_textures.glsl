// The texture store (native/src/texture/texture_store.h): each texture's
// record names a page of descriptor set 1 and a first layer for its albedo,
// LabPBR normal and specular maps and emissive layer; animated images step
// through a tick table. The including shader enables GL_EXT_buffer_reference.
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 1, binding = 0) uniform sampler textureSamplers[3];
layout(set = 1, binding = 1) uniform texture2DArray texturePages[];

// textureSamplers: linear with mip maps and anisotropy, as Minecraft samples
// blocks; and the nearest texel of the nearest level, for code-valued maps.
const int kSamplerFiltered = 0;
const int kSamplerNearest = 1;

struct GpuTextureImage {
    // Page slot in bits 0-11 and first layer in bits 12-23, or kNoPageLayer.
    uint pageLayer;
    // Word offset of the image's tick table, or kNoAnimation.
    uint animation;
};

struct GpuTextureRecord {
    GpuTextureImage albedo;
    GpuTextureImage normal;
    GpuTextureImage specular;
    GpuTextureImage emissive;
    uint flags;
    // The normal map's deepest relief, 0-255 of LabPBR's full depth
    // (texture/texture_loader.h, LoadedTexture::relief_depth).
    uint reliefDepth;
    // The normal map's relief bounds' page and layer, or kNoPageLayer
    // (LoadedTexture::relief_bounds); read by RTXPT's Ultra relief alone.
    uint reliefBounds;
    uint reserved;
};

const uint kNoPageLayer = 0xFFFFFFFFu;
const uint kNoAnimation = 0xFFFFFFFFu;
// A store's slots (kMaxStoreTextures).
const int kMaxStoreTextures = 65536;
// The steps Minecraft's animated block textures have taken since the block
// atlas last loaded (TextureAtlas.cycleAnimationFrames), in the push
// constants' info.w, which the including shader declares: the index into
// every tick table, so each frame shows what vanilla's atlas shows. Its low
// 32 bits: an animation whose period does not divide 2^32 jumps phase once
// after 2^32 steps, some 6.8 years of play without a resource reload.
uint textureTicks() {
    return uint(pc.info.w);
}
const uint kTextureFlagCutout = 2u;
const uint kTextureFlagRadser2Specular = 8u;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer TextureRecords {
    GpuTextureRecord v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TextureAnimations {
    uint v[];
};

// An image as it shows at the frame's tick: its page, the layer of the frame
// shown and of the next one, and how far towards it an interpolated
// animation has blended (SpriteContents.AnimationState: subFrame / time).
struct TextureFrame {
    uint page;
    float layer;
    float nextLayer;
    float blend;
};

bool textureImagePresent(GpuTextureImage image) {
    return image.pageLayer != kNoPageLayer;
}

TextureFrame textureFrame(GpuTextureImage image, uvec2 animations, uint ticks) {
    TextureFrame frame;
    frame.page = image.pageLayer & 0xFFFu;
    const uint first = (image.pageLayer >> 12u) & 0xFFFu;
    frame.layer = float(first);
    frame.nextLayer = frame.layer;
    frame.blend = 0.0;
    if (image.animation != kNoAnimation && (animations.x | animations.y) != 0u) {
        TextureAnimations table = TextureAnimations(animations);
        const uint period = max(table.v[image.animation], 1u);
        const uint entry = table.v[image.animation + 1u + ticks % period];
        frame.layer = float(first + (entry & 0x7FFu));
        frame.nextLayer = float(first + ((entry >> 11u) & 0x7FFu));
        frame.blend = float(entry >> 22u) / 1000.0;
    }
    return frame;
}

vec2 texturePageSize(uint page) {
    return vec2(textureSize(sampler2DArray(texturePages[nonuniformEXT(page)], textureSamplers[kSamplerFiltered]), 0).xy);
}

// Minecraft 26.4's sampleNearest (shaders/include/texture_sampling.glsl):
// texels stay sharp up close, the UV pulled toward its texel's centre by how
// many screen pixels a texel covers, and the sample still filters and picks
// its level from the footprint, so texel edges are antialiased and distant
// texels average. du and dv are the UV footprint of one pixel (ray cones,
// textureFootprint); an interpolated animation blends its two frames.
vec4 sampleTextureSharp(TextureFrame frame, vec2 uv, vec2 du, vec2 dv) {
    const vec2 pixelSize = 1.0 / texturePageSize(frame.page);
    const vec2 texelScreenSize = max(sqrt(du * du + dv * dv), vec2(1.0e-12));
    const vec2 uvTexelCoords = uv / pixelSize;
    const vec2 texelCenter = round(uvTexelCoords) - 0.5;
    vec2 texelOffset = uvTexelCoords - texelCenter;
    texelOffset = clamp((texelOffset - 0.5) * pixelSize / texelScreenSize + 0.5, 0.0, 1.0);
    const vec2 sharp = (texelCenter + texelOffset) * pixelSize;
    const vec4 shown = textureGrad(
        sampler2DArray(texturePages[nonuniformEXT(frame.page)], textureSamplers[kSamplerFiltered]),
        vec3(sharp, frame.layer), du, dv);
    if (frame.blend <= 0.0) {
        return shown;
    }
    const vec4 next = textureGrad(
        sampler2DArray(texturePages[nonuniformEXT(frame.page)], textureSamplers[kSamplerFiltered]),
        vec3(sharp, frame.nextLayer), du, dv);
    return mix(shown, next, frame.blend);
}

// A map whose bytes are codes (LabPBR specular): the nearest texel of the
// frame shown, at the level the albedo and normals beside it are filtered
// from, so its roughness keeps their detail (the level's roughness holds
// what the normals of that level lost, texture/texture_mips.cpp); codes
// never blend. Their sampler is anisotropic, 16 samples on the RTX cards
// the renderer runs on (create_texture_uploads), and takes the level from
// the footprint's long axis over its samples (Vulkan specification,
// "Texel Anisotropic Filtering": lambda = log2(rho_max / N), N =
// min(ceil(rho_max / rho_min), maxAnisotropy)); the nearest level is
// ceil(lambda + 0.5) - 1 ("Mipmapping", mipmapMode NEAREST). A grazing
// view's long axis alone picked a level up to four coarser, and its
// roughness, which made reflections seen at a slant dull.
const float kTextureMaxAnisotropy = 16.0;

vec4 sampleTextureCodes(TextureFrame frame, vec2 uv, vec2 du, vec2 dv) {
    const vec2 size = texturePageSize(frame.page);
    const float axis0 = length(du * size);
    const float axis1 = length(dv * size);
    const float major = max(axis0, axis1);
    const float minor = max(min(axis0, axis1), 1.0e-12);
    const float samples = clamp(ceil(major / minor), 1.0, kTextureMaxAnisotropy);
    const float lod = max(log2(max(major / samples, 1.0e-12)), 0.0);
    return textureLod(
        sampler2DArray(texturePages[nonuniformEXT(frame.page)], textureSamplers[kSamplerNearest]),
        vec3(uv, frame.layer), ceil(lod + 0.5) - 1.0);
}

// The texel itself, at level 0: alpha cut-outs decide geometry exactly. An
// interpolated animation blends its two frames' texels, as Minecraft's
// animate_sprite_interpolate does before the cut-out tests the result.
vec4 sampleTextureExact(TextureFrame frame, vec2 uv) {
    const vec4 shown = textureLod(
        sampler2DArray(texturePages[nonuniformEXT(frame.page)], textureSamplers[kSamplerNearest]),
        vec3(uv, frame.layer), 0.0);
    if (frame.blend <= 0.0) {
        return shown;
    }
    const vec4 next = textureLod(
        sampler2DArray(texturePages[nonuniformEXT(frame.page)], textureSamplers[kSamplerNearest]),
        vec3(uv, frame.nextLayer), 0.0);
    return mix(shown, next, frame.blend);
}

