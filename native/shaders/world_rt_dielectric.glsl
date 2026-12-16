// Smooth dielectric interfaces: the Fresnel reflectance of one interface and
// the transmittance of a thin slab between two parallel ones (GOAL.md G6:
// glass, ice, a fluid's surface). Shared by the closest-hit and any-hit
// shaders and the glass a shadow ray crosses.

#include "world_rt_microfacet.glsl"

// pbrt-v4 FrDielectric (src/pbrt/util/scattering.h; Pharr, Jakob & Humphreys,
// "Physically Based Rendering", 4th ed., section 9.3.6): the unpolarized
// reflectance of light arriving at cosine cosThetaI to the normal of an
// interface with relative index eta = n_t / n_i, both media lossless. A
// negative cosine is light from the other side, eta inverted. 1 under total
// internal reflection.
float fresnelDielectric(float cosThetaI, float eta) {
    cosThetaI = clamp(cosThetaI, -1.0, 1.0);
    if (cosThetaI < 0.0) {
        eta = 1.0 / eta;
        cosThetaI = -cosThetaI;
    }
    const float sin2ThetaI = 1.0 - cosThetaI * cosThetaI;
    const float sin2ThetaT = sin2ThetaI / (eta * eta);
    if (sin2ThetaT >= 1.0) {
        return 1.0;
    }
    const float cosThetaT = sqrt(max(1.0 - sin2ThetaT, 0.0));
    const float parallel = (eta * cosThetaI - cosThetaT) / (eta * cosThetaI + cosThetaT);
    const float perpendicular = (cosThetaI - eta * cosThetaT) / (cosThetaI + eta * cosThetaT);
    return 0.5 * (parallel * parallel + perpendicular * perpendicular);
}

// The index of refraction (relative to air) of a dielectric whose normal
// reflectance is f0: f0 = ((n - 1) / (n + 1))^2, so n = (1 + sqrt f0) /
// (1 - sqrt f0). LabPBR's green channel stores f0 linearly (LabPBR Material
// Standard); 0.04 is n 1.5, ordinary glass.
float dielectricIor(float f0) {
    const float root = sqrt(clamp(f0, 0.0, 0.81));
    return (1.0 + root) / (1.0 - root);
}

// The index of refraction of water in the visible, without dispersion:
// IAPWS R9-97 gives 1.333 to 1.335 for 20 C water across 450-650 nm.
const float kWaterIor = 1.333;

// A face of a translucent block or pane (glass, ice, honey, slime) as one
// interface of a parallel-sided slab: a ray crossing a pane or a block meets
// two faces, the slab's two interfaces, so each face reflects Fresnel's F and
// lets through 1 - F of the light times half the slab's absorption, the
// square root of what a pass keeps (translucentPass). Two faces then give
// (1 - F)^2 A, pbrt-v4's ThinDielectricBxDF (section 9.5.1) without its
// interreflections, (1 - R^2 A^2)^-1, under 0.2% at R 0.04. The faces are
// parallel, so the light leaves in its own direction.
vec3 glassFaceTransmittance(float cosTheta, float ior, vec3 pass) {
    const float r = fresnelDielectric(abs(cosTheta), ior);
    return (1.0 - r) * sqrt(clamp(pass, vec3(0.0), vec3(1.0)));
}

// What a translucent texel lets through on one pass (GOAL.md G6). Vanilla
// blends the texel over what lies behind it, showing alpha c + (1 - alpha) b,
// so against a white background b = 1 a pass keeps 1 - alpha (1 - c) of the
// light. The light the blend adds back, alpha c, is the texel scattering
// light of its own, which a clear slab has none of; the filter keeps its hue.
vec3 translucentPass(vec3 linearColour, float alpha) {
    return vec3(1.0) - clamp(alpha, 0.0, 1.0) * (vec3(1.0) - clamp(linearColour, vec3(0.0), vec3(1.0)));
}
