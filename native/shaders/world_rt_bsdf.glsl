// A GGX visible normal (world_rt_microfacet.glsl) drawn with the next two of
// a seed's random numbers. Uses nextRandom (world_rt_common.glsl).

#include "world_rt_microfacet.glsl"

vec3 sampleGgxVisibleNormal(vec3 normal, vec3 viewDirection, float alpha, inout uint seed) {
    const float radiusSample = nextRandom(seed);
    const float angleSample = nextRandom(seed);
    return sampleGgxVisibleNormal(normal, viewDirection, alpha, vec2(radiusSample, angleSample));
}
