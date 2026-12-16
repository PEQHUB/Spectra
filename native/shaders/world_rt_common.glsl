// Random numbers and the shadow rays of the path tracer (world_rt.rgen)
// and of the glass callable (world_rt_shadow_glass.rcall). The including
// shader declares topLevelAS, shadowPayload (world_rt_shadow_payload.glsl)
// and the push constants pc before it, and includes
// world_rt_shadow_hits.glsl after it; the raygen also declares
// shadowSegment, the callable's data (world_rt_shadow_glass.glsl).
const float kRayOriginOffset = 0.002;

#include "world_rt_random.glsl"

// 1 in the shadow callable, which traces every shadow segment; 0 in the
// raygens, which hand their segments to it.
#ifndef WORLD_RT_SHADOW_GLASS
#define WORLD_RT_SHADOW_GLASS 0
#endif

#if WORLD_RT_SHADOW_GLASS
bool shadowSurfacePasses(int row, int primitive, vec2 barycentrics, float t, vec3 origin, vec3 direction,
    mat3 worldToObject, mat3 objectToWorld, uint rayOrdinal, bool evaluateGlass);

// With less than this left the ray is as good as stopped.
const float kShadowTransmittanceFloor = 1.0e-4;

// The glass faces a traversal that left glass unevaluated went past, each
// reported once (VK_GEOMETRY_NO_DUPLICATE_ANY_HIT): its row and triangle,
// and its barycentrics and t. -1 once one could not be kept, a face of a
// turned instance or more than the list holds: then a second traversal
// evaluates the glass.
const int kShadowGlassFaces = 16;
int shadowGlassFaceCount = 0;
ivec2 shadowGlassFaceIds[kShadowGlassFaces];
vec3 shadowGlassFaceHits[kShadowGlassFaces];

void noteShadowGlassFace(int row, int primitive, vec2 barycentrics, float t, mat3 objectToWorld) {
    if (shadowGlassFaceCount < 0) {
        return;
    }
    const bool turned = objectToWorld[0] != vec3(1.0, 0.0, 0.0) || objectToWorld[1] != vec3(0.0, 1.0, 0.0)
        || objectToWorld[2] != vec3(0.0, 0.0, 1.0);
    if (turned || shadowGlassFaceCount == kShadowGlassFaces) {
        shadowGlassFaceCount = -1;
        return;
    }
    shadowGlassFaceIds[shadowGlassFaceCount] = ivec2(row, primitive);
    shadowGlassFaceHits[shadowGlassFaceCount] = vec3(barycentrics, t);
    ++shadowGlassFaceCount;
}

// What a noted glass face transmits (world_rt_shadow_hits.glsl).
vec3 shadowNotedGlassTransmittance(int face, vec3 origin, vec3 direction, uint rayOrdinal);

// The light a shadow ray from origin along direction lets through over
// maximumDistance: the product of what each translucent surface it crosses
// transmits (world_rt_shadow_hits.glsl), 0 where a surface stops it, and
// exp(-sigma_t d) over each stretch d it travels in water (GOAL.md G6).
// inWater: the ray starts in water of extinction `extinction`. The ray is
// traced inline, by a ray query, which leaves the shader only for the
// traversal: it confirms the first surface that stops it, which ends it,
// and goes past the rest. Without evaluateGlass it goes past glass too,
// setting shadowPayload.glass for a second traversal that evaluates it,
// unless a surface stops the ray: then nothing is left to measure. Where it
// went past glass and nothing stopped it, the glass faces it noted are
// evaluated after it, as a second traversal would find them: the product
// of what each transmits keeps no order, and each face's facet comes only
// from its ray and its hit.
vec3 shadowSegmentTransmittance(
    vec3 origin,
    vec3 direction,
    float maximumDistance,
    bool inWater,
    vec3 extinction,
    uint rayOrdinal, bool evaluateGlass) {
    shadowPayload.glass = false;
    // The ray runs from kRayOriginOffset past its origin to kRayOriginOffset
    // short of its end: a segment with no room between lets nothing
    // through, as one of no length does.
    if (!(maximumDistance > 2.0 * kRayOriginOffset)) {
        return vec3(0.0);
    }
    const float rayMaximum = maximumDistance - kRayOriginOffset;
    shadowPayload.transmittance = vec3(1.0);
    shadowPayload.waterDistance = 0.0;
    shadowPayload.farthestWater = -1.0;
    shadowPayload.waterCrossings = 0;
    shadowGlassFaceCount = 0;
    rayQueryEXT query;
    // Every instance but the camera's hands (kWorldRtViewModelMask).
    rayQueryInitializeEXT(
        query, topLevelAS, gl_RayFlagsTerminateOnFirstHitEXT, 0xFBu, origin, kRayOriginOffset, direction, rayMaximum);
    while (rayQueryProceedEXT(query)) {
        if (rayQueryGetIntersectionTypeEXT(query, false) == gl_RayQueryCandidateIntersectionAABBEXT) {
            // A carved block's box (carvedBlockEntry): its cube stops the ray.
            const float t = carvedBlockEntry(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false),
                rayQueryGetIntersectionPrimitiveIndexEXT(query, false), origin, direction, kRayOriginOffset, rayMaximum);
            if (t >= 0.0) {
                rayQueryGenerateIntersectionEXT(query, t);
            }
        } else if (!shadowSurfacePasses(
                rayQueryGetIntersectionInstanceCustomIndexEXT(query, false),
                rayQueryGetIntersectionPrimitiveIndexEXT(query, false),
                rayQueryGetIntersectionBarycentricsEXT(query, false),
                rayQueryGetIntersectionTEXT(query, false),
                origin, direction,
                mat3(rayQueryGetIntersectionWorldToObjectEXT(query, false)),
                mat3(rayQueryGetIntersectionObjectToWorldEXT(query, false)), rayOrdinal, evaluateGlass)) {
            rayQueryConfirmIntersectionEXT(query);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
        // Stopped, whatever glass it went through: nothing to replay.
        shadowPayload.glass = false;
        return vec3(0.0);
    }
    if (shadowPayload.glass && !evaluateGlass && shadowGlassFaceCount >= 0) {
        for (int face = 0; face < shadowGlassFaceCount; ++face) {
            shadowPayload.transmittance *= shadowNotedGlassTransmittance(face, origin, direction, rayOrdinal);
            if (max(shadowPayload.transmittance.r, max(shadowPayload.transmittance.g, shadowPayload.transmittance.b))
                < kShadowTransmittanceFloor) {
                // As good as stopped, as the face would have stopped it.
                shadowPayload.glass = false;
                return vec3(0.0);
            }
        }
        shadowPayload.glass = false;
    }
    if (shadowPayload.glass) {
        return vec3(0.0);
    }
    float distance = shadowPayload.waterDistance;
    if ((inWater ? 1 : 0) + shadowPayload.waterCrossings > 0) {
        // The ray ends in water: from the farthest face, which it entered
        // there, or from its start, to its end.
        distance += rayMaximum;
    }
    // The water's extinction is the water's the ray starts in: a ray from the
    // air through water keeps the 1 - F of its faces alone.
    return shadowPayload.transmittance * exp(-extinction * max(distance, 0.0));
}

// The farthest water face a ray crosses before the nearest surface that
// stops it, -1 for none. shadowSegmentTransmittance ends at the first stop
// it confirms, and a traversal's candidates come in no order (Vulkan,
// "Ray Traversal"), so a water face beyond that stop may have been met
// first and one before it never: this query does not end at a stop, keeps
// each water face's distance (the nearest kWaterFaces of them), and after
// the traversal, which has left the nearest stop committed, the farthest
// nearer than it. Without evaluateGlass, glass ends it, with
// shadowPayload.glass set for a traversal that evaluates it.
const int kWaterFaces = 8;

float shadowSegmentWaterExit(vec3 origin, vec3 direction, float maximumDistance, uint rayOrdinal,
        bool evaluateGlass) {
    shadowPayload.glass = false;
    if (!(maximumDistance > 2.0 * kRayOriginOffset)) {
        return -1.0;
    }
    shadowPayload.transmittance = vec3(1.0);
    shadowPayload.waterDistance = 0.0;
    shadowPayload.farthestWater = -1.0;
    shadowPayload.waterCrossings = 0;
    float faces[kWaterFaces];
    int count = 0;
    rayQueryEXT query;
    // Every instance but the camera's hands (kWorldRtViewModelMask).
    rayQueryInitializeEXT(
        query, topLevelAS, gl_RayFlagsNoneEXT, 0xFBu, origin, kRayOriginOffset, direction,
        maximumDistance - kRayOriginOffset);
    while (rayQueryProceedEXT(query)) {
        if (rayQueryGetIntersectionTypeEXT(query, false) == gl_RayQueryCandidateIntersectionAABBEXT) {
            const float reach = rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT
                ? rayQueryGetIntersectionTEXT(query, true) : maximumDistance - kRayOriginOffset;
            const float t = carvedBlockEntry(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false),
                rayQueryGetIntersectionPrimitiveIndexEXT(query, false), origin, direction, kRayOriginOffset, reach);
            if (t >= 0.0) {
                rayQueryGenerateIntersectionEXT(query, t);
            }
            continue;
        }
        const int crossings = shadowPayload.waterCrossings;
        const float t = rayQueryGetIntersectionTEXT(query, false);
        if (!shadowSurfacePasses(
                rayQueryGetIntersectionInstanceCustomIndexEXT(query, false),
                rayQueryGetIntersectionPrimitiveIndexEXT(query, false),
                rayQueryGetIntersectionBarycentricsEXT(query, false),
                t,
                origin, direction,
                mat3(rayQueryGetIntersectionWorldToObjectEXT(query, false)),
                mat3(rayQueryGetIntersectionObjectToWorldEXT(query, false)), rayOrdinal, evaluateGlass)) {
            rayQueryConfirmIntersectionEXT(query);
        } else if (shadowPayload.glass) {
            rayQueryTerminateEXT(query);
        } else if (shadowPayload.waterCrossings != crossings) {
            if (count < kWaterFaces) {
                faces[count++] = t;
            } else {
                int farthest = 0;
                for (int i = 1; i < kWaterFaces; ++i) {
                    farthest = faces[i] > faces[farthest] ? i : farthest;
                }
                faces[farthest] = min(faces[farthest], t);
            }
        }
    }
    if (shadowPayload.glass) {
        return -1.0;
    }
    const float stop = rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT
        ? rayQueryGetIntersectionTEXT(query, true)
        : maximumDistance;
    float exit = -1.0;
    for (int i = 0; i < count; ++i) {
        exit = faces[i] < stop ? max(exit, faces[i]) : exit;
    }
    return exit;
}

#else
// Each shadow query's ordinal, never a candidate's: independent shadow rays
// in one pixel and frame get independent latent rough-glass facets
// (world_rt_shadow_glass.rcall), and traversal order changes none of them.
uint shadowRayOrdinal = 0u;

// The segment's light (shadowSegmentTransmittance), measured in the shadow
// callable. Inlined, each shadow query of the paths' raygen was a copy of
// the traversal and its surface tests, and each copy cost the paths time
// whether it ran or not: the camera's lights' one, which a frame without
// them never runs, 0.73 ms of the glass mall's 13.3.
vec3 shadowTransmittance(
    vec3 origin,
    vec3 direction,
    float maximumDistance,
    bool inWater,
    vec3 extinction) {
    if (!(maximumDistance > 2.0 * kRayOriginOffset)) {
        return vec3(0.0);
    }
    const uint rayOrdinal = ++shadowRayOrdinal;
    shadowSegment.origin = origin;
    shadowSegment.maximumDistance = maximumDistance;
    shadowSegment.direction = direction;
    shadowSegment.rayOrdinal = rayOrdinal;
    shadowSegment.extinction = extinction;
    shadowSegment.mode = kShadowSegmentTransmittance;
    shadowSegment.inWater = inWater ? 1 : 0;
    executeCallableEXT(0, 1);
    // The water the segment crossed, as the query would have left it.
    shadowPayload.farthestWater = shadowSegment.exit;
    return shadowSegment.transmittance;
}

vec3 shadowTransmittance(vec3 origin, vec3 direction, float maximumDistance) {
    return shadowTransmittance(origin, direction, maximumDistance, false, vec3(0.0));
}

#endif

float sceneRayMaximum(vec3 origin) {
    const vec3 sceneExtent = max(pc.maxBounds.xyz - pc.minBounds.xyz, vec3(1.0));
    const vec3 sceneCenter = (pc.minBounds.xyz + pc.maxBounds.xyz) * 0.5;
    const float sceneRadius = max(length(sceneExtent), 2.0);
    return max(length(sceneCenter - origin) + sceneRadius * 3.0, sceneRadius * 4.0);
}
