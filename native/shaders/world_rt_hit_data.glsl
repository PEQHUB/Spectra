// Per-instance hit records reached through the section table. Each TLAS
// instance's custom index selects one row; the row holds device addresses of
// that section's packed records, uploaded once with its BLAS
// (native/src/scene/section_hit_blob.h). Every read is bounded by the row's
// counts, so an all-zero row behaves as an empty section.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

struct GpuPackedMaterial {
    uint color;
    int spriteIndex;
    int spriteHash;
    uint tintColor;
    int lightEmission;
    // kMaterialFluidWater, kMaterialFluidLava or 0 (world_rt_material_layout.h).
    int fluidKind;
    // 0, or the black-body group the quad gives off its light in
    // (cameraHistory.emitterGroups).
    int emitterGroup;
    uint flagsLayerAlpha;
    uint faceDirectionTint;
    uint lightLevels;
    int normalMapIndex;
    int specularMapIndex;
};

struct GpuPackedQuadUv {
    uint uv[4];
};

struct GpuSpriteRecord {
    int pixelOffset;
    int width;
    int height;
    int flags;
};

struct GpuPbrMapRecord {
    int pixelOffset;
    int width;
    int height;
    int sourceWidth;
    int sourceHeight;
    int frameCount;
    int flags;
    int reserved;
};

#include "world_rt_section_table.glsl"

// The frame's push constants as the hit stages see them
// (frame/world_rt_frame_constants.h, WorldRtPushConstants); world_rt.rgen
// declares the same block with the raygen stage's tail.
// The hit shaders' push constants; a raygen that reads hits itself
// (WORLD_RT_INLINE_HITS) declares its own.
#ifndef WORLD_RT_INLINE_HITS
layout(push_constant) uniform WorldRtPushConstants {
    vec4 minBounds;
    vec4 maxBounds;
    vec4 cameraOrigin;
    vec4 cameraRight;
    vec4 cameraUp;
    vec4 cameraForward;
    ivec4 info;
} pc;
#endif

#include "world_rt_textures.glsl"

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer HitPositions {
    float v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer HitMaterials {
    GpuPackedMaterial v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer HitQuadUvs {
    GpuPackedQuadUv v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer HitSpriteRecords {
    GpuSpriteRecord v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer HitPbrRecords {
    GpuPbrMapRecord v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer HitPixels {
    int v[];
};

// A carved section's shells (rtxpt/minecraft_relief_surface.h): two words of
// four each (RELIEF_SHELL_BYTES), the block's world position first, then
// their boxes. Its boxes BLAS holds each shell, a face of a full block, as a
// procedural primitive whose carving the path tracer's rays march; the
// queries here take the shell's block for its cube.
const int kCarvedShellWords = 2;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer CarvedShells {
    ivec4 v[];
};

// Where a ray (world space, which a section's object space is) from outside
// a carved block's cube enters it within [tMin, tMax]; -1 where it does not,
// or starts inside it (a surface's ray in the carving's air), or the
// candidate is no shell.
float carvedBlockEntry(int customIndex, int primitive, vec3 origin, vec3 direction, float tMin, float tMax) {
    if (customIndex < 0 || customIndex >= sectionEntries.length() || primitive < 0) {
        return -1.0;
    }
    const SectionHitEntry row = sectionEntries[customIndex];
    if (primitive >= row.spriteRecordCount || (row.spriteRecords.x | row.spriteRecords.y) == 0u
        || (row.textureRecords.x | row.textureRecords.y) == 0u) {
        return -1.0;
    }
    const vec3 low = vec3(CarvedShells(row.spriteRecords).v[primitive * kCarvedShellWords].xyz);
    const vec3 d = mix(direction, vec3(1.0e-20), lessThan(abs(direction), vec3(1.0e-20)));
    const vec3 a = (low - origin) / d;
    const vec3 b = (low + 1.0 - origin) / d;
    const vec3 near = min(a, b);
    const vec3 far = max(a, b);
    const float enter = max(near.x, max(near.y, near.z));
    const float leave = min(far.x, min(far.y, far.z));
    return enter >= tMin && enter <= min(leave, tMax) ? enter : -1.0;
}


// The row of the instance being shaded, set by loadHitEntry: the section
// table's row of the instance's custom index.
SectionHitEntry hitEntry;

bool loadHitEntry(int row) {
    if (row < 0 || row >= sectionEntries.length()) {
        return false;
    }
    hitEntry = sectionEntries[row];
    return hitEntry.quadCount > 0 && (hitEntry.materials.x | hitEntry.materials.y) != 0u;
}

GpuPackedMaterial hitMaterial(int quad) {
    return HitMaterials(hitEntry.materials).v[quad];
}

// The corners of a triangle of the row's BLAS in object space, in their
// winding order; false when the row has no positions.
bool hitTrianglePositions(int primitive, out vec3 p0, out vec3 p1, out vec3 p2) {
    p0 = vec3(0.0);
    p1 = vec3(0.0);
    p2 = vec3(0.0);
    if (hitEntry.positionsOffset == 0u || primitive < 0) {
        return false;
    }
    uint borrow;
    const uint low = usubBorrow(hitEntry.materials.x, hitEntry.positionsOffset, borrow);
    HitPositions positions = HitPositions(uvec2(low, hitEntry.materials.y - borrow));
    const int first = primitive * 9;
    p0 = vec3(positions.v[first], positions.v[first + 1], positions.v[first + 2]);
    p1 = vec3(positions.v[first + 3], positions.v[first + 4], positions.v[first + 5]);
    p2 = vec3(positions.v[first + 6], positions.v[first + 7], positions.v[first + 8]);
    return true;
}

// The normal of a triangle of the row's BLAS in object space, as its
// vertices wind; false when the row has no positions or the triangle no area.
bool hitTriangleNormal(int primitive, out vec3 normal) {
    vec3 p0;
    vec3 p1;
    vec3 p2;
    normal = vec3(0.0);
    if (!hitTrianglePositions(primitive, p0, p1, p2)) {
        return false;
    }
    normal = cross(p1 - p0, p2 - p0);
    return dot(normal, normal) > 0.0;
}

// Whether the row's textures are in a texture store (sections, block
// entities) rather than a pool of its own (a frame's entities).
bool hitTexturesInStore() {
    return (hitEntry.textureRecords.x | hitEntry.textureRecords.y) != 0u;
}

// The store's record of the texture in `slot`; false outside the store.
bool hitTextureRecord(int slot, out GpuTextureRecord record) {
    if (slot < 0 || slot >= kMaxStoreTextures || !hitTexturesInStore()) {
        return false;
    }
    record = TextureRecords(hitEntry.textureRecords).v[slot];
    return true;
}

vec2 hitQuadCornerUv(int quad, int corner) {
    return unpackUnorm2x16(HitQuadUvs(hitEntry.uvs).v[quad].uv[corner]);
}

bool hitSpriteRecord(int index, out GpuSpriteRecord record) {
    if (index < 0 || index >= hitEntry.spriteRecordCount) {
        return false;
    }
    record = HitSpriteRecords(hitEntry.spriteRecords).v[index];
    return record.width > 0 && record.height > 0;
}

// Packed ARGB texel; 0 (transparent black) outside the section's pixels.
int hitSpritePixel(int index) {
    if (index < 0 || index >= hitEntry.spritePixelCount) {
        return 0;
    }
    return HitPixels(hitEntry.spritePixels).v[index];
}

bool hitPbrRecord(int index, out GpuPbrMapRecord record) {
    if (index < 0 || index >= hitEntry.pbrRecordCount) {
        return false;
    }
    record = HitPbrRecords(hitEntry.pbrRecords).v[index];
    return true;
}

int hitPbrPixel(int index) {
    if (index < 0 || index >= hitEntry.pbrPixelCount) {
        return 0;
    }
    return HitPixels(hitEntry.pbrPixels).v[index];
}
