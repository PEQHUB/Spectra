#ifndef WORLD_RT_MICROFACET_GLSL
#define WORLD_RT_MICROFACET_GLSL

// pbrt-v4 TrowbridgeReitzDistribution::EffectivelySmooth (section 9.6.1):
// the delta limit is sampled by reflection, never evaluated as finite D.
bool pbrEffectivelySmooth(float alpha) {
    return alpha < 1.0e-3;
}

mat3 ggxNormalFrame(vec3 normal) {
    const vec3 tangent = normalize(abs(normal.y) < 0.999
        ? cross(normal, vec3(0.0, 1.0, 0.0)) : cross(normal, vec3(1.0, 0.0, 0.0)));
    return mat3(tangent, cross(normal, tangent), normal);
}

// pbrt-v4 section 9.6, TrowbridgeReitzDistribution::Sample_wm, after
// Heitz 2018, "Sampling the GGX Distribution of Visible Normals", JCGT 7(4):
// https://www.pbr-book.org/4ed/Reflection_Models/Roughness_Using_Microfacet_Theory
// The view is above the shading normal. Stretch it to the unit hemisphere,
// draw the projected visible hemisphere, then unstretch its normal. Its
// solid-angle density is D(m) G1(v) |v.m| / |n.v|, not D(m) |n.m|.
mat3 ggxVisibleNormalBasis(vec3 localView, float alpha) {
    const vec3 stretchedView = normalize(vec3(alpha * localView.xy, localView.z));
    const vec3 t1 = stretchedView.z < 0.99999
        ? normalize(cross(vec3(0.0, 0.0, 1.0), stretchedView)) : vec3(1.0, 0.0, 0.0);
    return mat3(t1, cross(stretchedView, t1), stretchedView);
}

vec3 sampleGgxVisibleNormal(mat3 visibleBasis, float alpha, vec2 samplePoint) {
    const float radius = sqrt(samplePoint.x);
    const float phi = 6.28318530718 * samplePoint.y;
    vec2 p = radius * vec2(cos(phi), sin(phi));
    p.y = mix(sqrt(max(1.0 - p.x * p.x, 0.0)), p.y, 0.5 * (1.0 + visibleBasis[2].z));
    const float z = sqrt(max(1.0 - dot(p, p), 0.0));
    const vec3 hemisphereNormal = visibleBasis * vec3(p, z);
    return normalize(vec3(alpha * hemisphereNormal.xy, max(hemisphereNormal.z, 1.0e-6)));
}

vec3 sampleGgxVisibleNormal(vec3 normal, vec3 viewDirection, float alpha, vec2 samplePoint) {
    const mat3 frame = ggxNormalFrame(normal);
    return normalize(frame * sampleGgxVisibleNormal(
        ggxVisibleNormalBasis(transpose(frame) * viewDirection, alpha), alpha, samplePoint));
}

#endif
