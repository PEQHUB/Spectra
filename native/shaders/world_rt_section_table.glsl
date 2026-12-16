// The section table: one row per TLAS instance custom index, holding the
// device addresses of that section's records, uploaded once with its BLAS
// (native/src/scene/section_hit_blob.h). The hit shaders read the row of the
// instance they hit; next-event estimation reads the rows of the sections
// that hold lights (world_rt_emitters.glsl).

#ifndef WORLD_RT_SECTION_TABLE_GLSL
#define WORLD_RT_SECTION_TABLE_GLSL

// std430 mirror of GpuSectionHitEntry (96 bytes).
struct SectionHitEntry {
    uvec2 materials;
    uvec2 uvs;
    // A frame row's own texture pool (entities, particles); zero in rows
    // whose textures are in a texture store.
    uvec2 spriteRecords;
    uvec2 spritePixels;
    uvec2 pbrRecords;
    uvec2 pbrPixels;
    // The texture store the row's texture slots index (world_rt_textures.glsl):
    // its records and tick tables; zero in a frame row with a pool of its own.
    uvec2 textureRecords;
    uvec2 textureAnimations;
    int quadCount;
    int spriteRecordCount;
    int spritePixelCount;
    int pbrRecordCount;
    int pbrPixelCount;
    // The section's lights (GpuSectionEmitter[emitterCount]), in bytes from
    // materials, and right after them its light tree's nodes. A particle or
    // entity row holds none: there it is its quads' records
    // (world_rt_particles.glsl, world_rt_integrator.glsl).
    uint emittersOffset;
    int emitterCount;
    // The BLAS positions (three float3 per triangle, no index buffer), in
    // bytes before materials; 0 for none.
    uint positionsOffset;
};

const int kParticleFrameCustomIndex = 131073;
const int kParticleSheetCustomIndex = 131074;
// The water's surface about the camera (rtxpt/water_surface.h).
const int kWaterSurfaceCustomIndex = 131076;

bool particleRow(int customIndex) {
    return customIndex == kParticleFrameCustomIndex || customIndex == kParticleSheetCustomIndex;
}

layout(set = 0, binding = 6, std430) readonly buffer SectionTable {
    SectionHitEntry sectionEntries[];
};

#endif
