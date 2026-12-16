#ifndef WORLD_RT_SHADOW_GLASS_GLSL
#define WORLD_RT_SHADOW_GLASS_GLSL

// A shadow ray's whole segment, handed to world_rt_shadow_glass.rcall
// (callable record 0, data at location 1), which traces it. The glass
// face's normal map and, on a rough pane, a facet drawn as the path's glass
// events draw one take long to evaluate and are rarely reached. Inlined
// into the shadow rays' traversal loops, which every light sample runs,
// they doubled the state the paths carry across their traces and made them
// five times slower (cavern, 2026-10-06); called inside the loop, the live
// query's state still went with the call. So the callable traces the
// segment without them first, and again with them only where it met glass
// and nothing stopped it; no query is live across the call.
const int kShadowSegmentTransmittance = 0;
const int kShadowSegmentWaterExit = 1;

struct ShadowSegmentCall {
    // In: the segment, the shadow query's ordinal (world_rt_common.glsl),
    // what to measure, and for the transmittance whether the ray starts in
    // water and that water's extinction.
    vec3 origin;
    float maximumDistance;
    vec3 direction;
    uint rayOrdinal;
    vec3 extinction;
    int mode;
    int inWater;
    // Out: the light the segment lets through and the farthest water face it
    // crossed (shadowPayload.farthestWater, which the raygen's callers read
    // after the light); or the farthest water face before its nearest stop
    // (shadowWaterExit).
    float exit;
    vec3 transmittance;
};

#endif
