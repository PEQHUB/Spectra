// The frame's cameras: WorldRtCameraHistoryGpuData
// (native/src/frame/world_rt_frame_constants.h), including the sky and
// camera-attached light sources.
#include "world_rt_sky_data.glsl"
#include "world_rt_visuals_data.glsl"

layout(set = 0, binding = 12, std430) readonly buffer WorldRtCameraHistory {
    vec4 currentOrigin;
    vec4 currentRight;
    vec4 currentUp;
    vec4 currentForward;
    vec4 previousOrigin;
    vec4 previousRight;
    vec4 previousUp;
    vec4 previousForward;
    vec4 currentJitter;
    vec4 previousJitter;
    vec4 presentTiming;
    // Motion history available, material images, albedo images, and the
    // textures' level of detail bias in sixteenths of a level
    // (world_rt.rchit).
    ivec4 flags;
    ivec4 sceneLimits;
    // Per black-body emitter group (WorldRtEmitterGroupsGpuData): rgb its
    // colour at unit luminance; w its brightness, negated while it keeps its
    // texture's colour.
    vec4 emitterGroups[8];
    WorldRtSkyGpuData sky;
    vec4 heldTorchIntensity;
    vec4 flashlightIntensity;
    vec4 flashlightDirection;
    vec4 flashlightPosition;
    // Once the GLSL trace's radiance cache's: zero (frame/world_rt_frame_constants.h).
    vec4 radianceCacheGrid;
    // Dev builds only (RADSER2_GPU_COST, world_rt_gpu_cost.glsl): the cells
    // a pixel's work adds its cycles to; zero otherwise.
    uvec4 gpuCost;
    // The radiance cache's too: zero.
    uvec4 radianceCacheTuning;
    // What the paths leave the passes after them (world_rt_path_records.glsl):
    // xy the records' device address, 0 for none; z unused; w the frame's
    // stamp.
    uvec4 pathRecords;
    WorldRtVisualsGpuData visuals;
} cameraHistory;

// A black-body emitter group's colour (native/src/material/black_body_emitters.h)
// at unit luminance in rgb and its brightness in w, negated while the group
// keeps its texture's colour; 0 for no group.
vec4 emitterGroupColour(int emitterGroup) {
    return emitterGroup > 0 && emitterGroup < 8 ? cameraHistory.emitterGroups[emitterGroup] : vec4(0.0);
}

