/*
* Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
*
* NVIDIA CORPORATION and its licensors retain all intellectual property
* and proprietary rights in and to this software, related documentation
* and any modifications thereto.  Any use, reproduction, disclosure or
* distribution of this software and related documentation without an express
* license agreement from NVIDIA CORPORATION is strictly prohibited.
*
* This software contains source code provided by NVIDIA Corporation.
* Modified for RADSER2: the Minecraft bridge.
*/

// Minecraft's implementation of RTXPT's bridge (PathTracerBridge.hlsli), the
// part that needs no surface: samples, camera rays, media, alpha tests,
// visibility rays, the environment and light samplers, the working context
// and the guides the real-time build exports. RTXPT's Donut bridge
// (PathTracerBridgeDonut.hlsli, DonutBridgeCommon.hlsli) is its model.

#ifndef PATH_TRACER_BRIDGE_MINECRAFT_HLSLI
#define PATH_TRACER_BRIDGE_MINECRAFT_HLSLI

#include "PathTracerBridge.hlsli"
#include "minecraft_bindings.hlsli"
#include "minecraft_camera.hlsli"
#include "minecraft_material.hlsli"
#include "minecraft_water.hlsli"

uint Bridge::getSampleIndex()
{
    return g_Const.ptConsts.sampleBaseIndex + g_MiniConst.params.x;
}

float Bridge::getNoisyRadianceAttenuation()
{
    return g_Const.ptConsts.invSubSampleCount;
}

uint Bridge::getMaxBounceLimit()
{
    return g_Const.ptConsts.bounceCount;
}

uint Bridge::getMaxDiffuseBounceLimit()
{
    return g_Const.ptConsts.diffuseBounceCount;
}

// The camera's ray through a pixel: a jittered point of it, through RTXPT's
// pinhole (minecraft_camera.hlsli).
Ray Bridge::computeCameraRay(const uint2 pixelPos)
{
    SampleGenerator sampleGenerator = SampleGenerator::make(SampleGeneratorVertexBase::make(pixelPos, 0, Bridge::getSampleIndex()));
    const float2 subPixelOffset = g_Const.ptConsts.camera.Jitter + (sampleNext2D(sampleGenerator) - 0.5.xx) * g_Const.ptConsts.perPixelJitterAAScale;
    return MinecraftCameraRay(g_Const.ptConsts.camera, pixelPos, subPixelOffset);
}

// RTXPT's, in world coordinates. Its result reaches only the exports below,
// which take the motion in the camera's frame instead.
float3 Bridge::computeMotionVector(float3 posW, float3 prevPosW)
{
    return ComputeMotionVector(g_Const.view, g_Const.previousView, posW, prevPosW);
}

// The media's indices of refraction (minecraft_constants.h). A glass face
// sets its own from its texel (Bridge::loadSurface); this is glass as the
// medium beyond a surface met inside it.
lpfloat Bridge::loadIoR(const uint materialID)
{
    if (materialID == MINECRAFT_MATERIAL_WATER)
        return lpfloat(kWaterIor);
    if (materialID == MINECRAFT_MATERIAL_ICE)
        return lpfloat(MINECRAFT_ICE_IOR);
    if (materialID == MINECRAFT_MATERIAL_GLASS)
        return lpfloat(1.5);
    return lpfloat(1.0);
}

// Whether a ray along objectRayDir meets the triangle from behind: from the
// side its corners wind clockwise from (Bridge::loadSurface's windingNormal).
static bool BackFacing(SectionHitEntry row, int triangleIndex, float3 objectRayDir)
{
    float3 p0;
    float3 p1;
    float3 p2;
    return TrianglePositions(row, triangleIndex, p0, p1, p2) && dot(cross(p1 - p0, p2 - p0), objectRayDir) >= 0.0;
}

// The pass an any-hit test runs in, for its census (MINECRAFT_COUNTER_ANY_HITS):
// the build, the fill, SHaRC's training, reference mode, or none of the path
// tracer's, the water's compute passes.
#if defined(RTXPT_SHARC_TRAIN) && RTXPT_SHARC_TRAIN
#define MINECRAFT_ANY_HIT_PASS 2u
#elif defined(PATH_TRACER_MODE) && PATH_TRACER_MODE == PT_DENOISING_LAYERS_BUILD
#define MINECRAFT_ANY_HIT_PASS 0u
#elif defined(PATH_TRACER_MODE) && PATH_TRACER_MODE == PT_DENOISING_LAYERS_FILL
#define MINECRAFT_ANY_HIT_PASS 1u
#elif defined(PATH_TRACER_MODE)
#define MINECRAFT_ANY_HIT_PASS 3u
#else
#define MINECRAFT_ANY_HIT_PASS 4u
#endif

// Counts an any-hit test of `kind` while the census runs: 0 a translucent
// section quad, which every test accepts at once; 1 an emitter's card,
// tested for its back; 2 a cut-out, tested at its texel; 3 an entity's or a
// particle's layer.
static void MinecraftCountAnyHit(const uint kind)
{
    if (g_Minecraft.diagnostics.x != 0u)
        u_MinecraftCounters.InterlockedAdd(
            MINECRAFT_COUNTER_ANY_HITS + 4u * (MINECRAFT_ANY_HIT_PASS * MINECRAFT_ANY_HIT_KINDS + kind), 1u);
}

// Whether a candidate hit on a non-opaque triangle is a surface
// (world_rt.rahit): a cut-out's texel decides it at level 0; a translucent
// material's every texel is a surface the path refracts at; a particle's
// vertex alpha fades its texel, and a translucent sheet stops a ray as often
// as it covers what lies behind it. Minecraft draws a quad from its front
// alone, and an emitter's card (a fire's, a lantern's) is no surface from
// behind: a ray along objectRayDir passes its back, as it passes the glowing
// gas a flame is, so a fire's far cards light what lies past its near ones.
// A fluid keeps its back, which paths refract through, and so does a
// particle, which always faces the camera. An entity's blended layer (a
// slime's skin, a banner's gradient) is paint: it stops a ray as a sheet does,
// as often as it covers what lies behind it. pixel seeds the coverage.
// Where the water's surface about the camera stands (minecraft_water.hlsli),
// its mesh meets the rays over open, still water, at worldHit, and the top
// faces it covers there do not; the map's own survey (surveying) sees the
// faces and never the mesh.
static bool MinecraftAlphaTest(uint customIndex, uint triangleIndex, float2 barycentrics, float3 objectRayDir, uint2 pixel,
    float3 worldHit, bool surveying)
{
    if (int(customIndex) == kWaterSurfaceCustomIndex)
        return !surveying && WaterSurfaceHitKept(worldHit);
    SectionHitEntry row;
    const int quad = int(triangleIndex) / 2;
    const int triangleInQuad = int(triangleIndex) & 1;
    if (!LoadSectionRow(t_SectionTable, int(customIndex), row) || quad >= row.quadCount)
        return true;
    const PackedMaterial material = LoadMaterial(row, quad);
    // A layer and the opaque quad under it are one opaque surface; its own
    // texture's cut-out is no hole.
    if ((material.flagsLayerAlpha & kMaterialFlagLayer) != 0u)
        return true;
    const bool translucent = (material.flagsLayerAlpha & kMaterialFlagTranslucent) != 0u;
    const bool card = material.lightEmission > 0 && (material.fluidKind & kMaterialFluidKindMask) == 0
        && !ParticleRow(int(customIndex));
    MinecraftCountAnyHit(EntityRow(int(customIndex)) || ParticleRow(int(customIndex)) ? 3u
        : translucent ? 0u : card ? 1u : 2u);
    if (translucent && !EntityRow(int(customIndex)))
    {
        if (!surveying && (material.fluidKind & (kMaterialFluidKindMask | kMaterialFluidFlowing)) == kMaterialFluidWater
            && WaterSurfaceCovers(worldHit))
        {
            float3 p0;
            float3 p1;
            float3 p2;
            if (TrianglePositions(row, int(triangleIndex), p0, p1, p2))
            {
                const float3 normal = cross(p1 - p0, p2 - p0);
                if (normal.y > 0.5 * length(normal))
                    return false;
            }
        }
        return true;
    }
    if (card && BackFacing(row, int(triangleIndex), objectRayDir))
        return false;
    const int packedAlphaCutoff = int((material.flagsLayerAlpha >> 24u) & 255u);
    float alpha = 1.0;
    int cutoffByte = 0;
    if (TexturesInStore(row))
    {
        TextureRecord record;
        if (!LoadTextureRecord(row, material.spriteIndex, record) || !TextureImagePresent(record.albedo))
            return true;
        cutoffByte = packedAlphaCutoff > 0 ? packedAlphaCutoff : ((record.flags & kTextureFlagCutout) != 0u ? kTerrainAlphaCutoff : 0);
        if (cutoffByte <= 0)
            return true;
        alpha = SampleTextureExact(MakeTextureFrame(record.albedo, row.textureAnimations, g_Minecraft.textureTicks),
            HitUv(row, quad, triangleInQuad, barycentrics)).a;
    }
    else
    {
        GpuSpriteRecord sprite;
        if (!LoadSpriteRecord(row, material.spriteIndex, sprite))
            return true;
        cutoffByte = packedAlphaCutoff > 0 ? packedAlphaCutoff : ((sprite.flags & kSpriteFlagAlphaCutout) != 0 ? kTerrainAlphaCutoff : 0);
        if (cutoffByte <= 0)
            return true;
        alpha = SampleSpriteNearest(row, sprite, HitUv(row, quad, triangleInQuad, barycentrics)).a;
    }
    if (ParticleRow(int(customIndex)))
        alpha *= float(material.color >> 24) / 255.0;
    if (alpha < saturate(float(cutoffByte) / 255.0))
        return false;
    if (int(customIndex) == kParticleSheetCustomIndex || translucent)
    {
        uint hash = triangleIndex * 0x9e3779b9u ^ pixel.x * 0x85ebca6bu ^ pixel.y * 0xc2b2ae35u
            ^ Bridge::getSampleIndex() * 0x27d4eb2fu ^ asuint(barycentrics.x);
        hash ^= hash >> 16u;
        hash *= 0x7feb352du;
        hash ^= hash >> 15u;
        if (float(hash & 0x00ffffffu) / 16777216.0 >= alpha)
            return false;
    }
    return true;
}

// Whether a candidate hit at worldHit is a section's water surface inside a
// boat's water mask (R2EntityWaterMask): vanilla draws a boat's water patch
// into the depth its water is tested against, so no water's surface shows
// inside the hull, and the hull holds air. Paths and their shadow rays pass
// the surface there as they pass air, so a path that meets it inside the
// hull is in the air on both sides of it. The boxes are tested only inside
// the bounds about them all, and only after the hit passed its own test.
static bool MinecraftWaterMasked(uint customIndex, uint triangleIndex, float3 worldHit)
{
    const uint masks = g_Minecraft.waterMaskCount.x;
    if (masks == 0u || int(customIndex) >= kEntityFrameCustomIndex
        || any(worldHit < g_Minecraft.waterMaskBounds[0].xyz) || any(worldHit > g_Minecraft.waterMaskBounds[1].xyz))
        return false;
    bool inside = false;
    for (uint box = 0u; box < masks && !inside; ++box)
    {
        const float4 edge0 = g_Minecraft.waterMasks[3u * box];
        const float4 edge1 = g_Minecraft.waterMasks[3u * box + 1u];
        const float4 edge2 = g_Minecraft.waterMasks[3u * box + 2u];
        const float3 offset = worldHit - float3(edge0.w, edge1.w, edge2.w);
        const float3 along = float3(dot(offset, edge0.xyz), dot(offset, edge1.xyz), dot(offset, edge2.xyz));
        inside = all(along >= 0.0) && all(along <= 1.0);
    }
    if (!inside)
        return false;
    SectionHitEntry row;
    const int quad = int(triangleIndex) / 2;
    return LoadSectionRow(t_SectionTable, int(customIndex), row) && quad < row.quadCount
        && (LoadMaterial(row, quad).fluidKind & kMaterialFluidKindMask) == kMaterialFluidWater;
}

// The any-hit shader's test (rtxpt_minecraft.hlsl), along its ray.
bool Bridge::AlphaTest(uint instanceID, uint instanceIndex, uint geometryIndex, uint triangleIndex, float2 rayBarycentrics)
{
    const float3 worldHit = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    return MinecraftAlphaTest(instanceID, triangleIndex, rayBarycentrics, ObjectRayDirection(), DispatchRaysIndex().xy, worldHit, false)
        && !MinecraftWaterMasked(instanceID, triangleIndex, worldHit);
}

// Whether a face a ray met is the water's surface seen from below: the
// mesh about the camera (rays from below meet only its underside) or a
// water face turned up, a top face.
static bool MinecraftWaterSurfaceFace(uint customIndex, uint primitive)
{
    if (int(customIndex) == kWaterSurfaceCustomIndex)
        return true;
    SectionHitEntry row;
    float3 p0;
    float3 p1;
    float3 p2;
    if (!LoadSectionRow(t_SectionTable, int(customIndex), row) || int(primitive) / 2 >= row.quadCount
        || (LoadMaterial(row, int(primitive) / 2).fluidKind & kMaterialFluidKindMask) != kMaterialFluidWater
        || !TrianglePositions(row, int(primitive), p0, p1, p2))
        return false;
    const float3 normal = cross(p1 - p0, p2 - p0);
    return normal.y > 0.5 * length(normal);
}

// Secondary visibility / water-surface ray payload (rtxpt_minecraft.hlsl):
// traces through the pipeline's dedicated visibility/water hit groups instead
// of inlining the relief march at every RayQuery call site.
static const uint kShadowModeVisibility = 0u;
static const uint kShadowModeAirVisible = 1u;
static const uint kShadowModeWaterSurface = 2u;
static const float kWaterSkyBlocked = -1.0;
static const float kWaterSkyNoSurface = -2.0;

#if !defined(NON_PATH_TRACING_PASS) || !NON_PATH_TRACING_PASS
struct PAYLOAD_QUALIFIER ShadowPayload
{
    uint flags PAYLOAD_FIELD_RW_ALL;
    float result PAYLOAD_FIELD_RW_ALL;
    uint2 pixelPos PAYLOAD_FIELD_RW_ALL;
};
#endif

// Shadow rays meet what paths meet: water and glass stop them, and light
// reaches past a dielectric along the paths that refract through it; inside
// a boat's water mask the water's surface stops none.
bool Bridge::traceVisibilityRay(RayDesc ray, const RayCone rayCone, const int pathVertexIndex, const uint2 pixelPos, DebugContext debug)
{
#if !defined(NON_PATH_TRACING_PASS) || !NON_PATH_TRACING_PASS
    ShadowPayload payload;
    payload.flags = kShadowModeVisibility;
    payload.result = 0.0;
    payload.pixelPos = DispatchRaysIndex().xy;
    // The cone of the path the ray leaves, for the carving's level
    // (minecraft_relief_trace.hlsli, ReliefConeTMin).
    if (ray.TMin == 0.0)
        ray.TMin = ReliefConeTMin(rayCone.getWidth(), rayCone.getSpreadAngle());
    TraceRay(SceneBVH, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
        kInstanceMaskAll, 2, 0, 1, ray, payload);
    return payload.result > 0.5;
#else
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rayQuery;
    rayQuery.TraceRayInline(SceneBVH, RAY_FLAG_NONE, kInstanceMaskAll, ray);
    while (rayQuery.Proceed())
    {
        if (rayQuery.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            float carved;
            if (ReliefVisibilityCandidateHit(rayQuery.CandidateInstanceID(), rayQuery.CandidatePrimitiveIndex(),
                    rayQuery.CandidateObjectRayOrigin(), rayQuery.CandidateObjectRayDirection(), rayQuery.RayTMin(),
                    rayQuery.CommittedStatus() != COMMITTED_NOTHING ? rayQuery.CommittedRayT() : ray.TMax, carved))
                rayQuery.CommitProceduralPrimitiveHit(carved);
        }
        else if (rayQuery.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE
            && MinecraftAlphaTest(rayQuery.CandidateInstanceID(), rayQuery.CandidatePrimitiveIndex(),
                rayQuery.CandidateTriangleBarycentrics(), rayQuery.CandidateObjectRayDirection(), pixelPos,
                rayQuery.WorldRayOrigin() + rayQuery.WorldRayDirection() * rayQuery.CandidateTriangleRayT(), false)
            && !MinecraftWaterMasked(rayQuery.CandidateInstanceID(), rayQuery.CandidatePrimitiveIndex(),
                rayQuery.WorldRayOrigin() + rayQuery.WorldRayDirection() * rayQuery.CandidateTriangleRayT()))
            rayQuery.CommitNonOpaqueTriangleHit();
    }
    return rayQuery.CommittedStatus() == COMMITTED_NOTHING;
#endif
}

#if !defined(NON_PATH_TRACING_PASS) || !NON_PATH_TRACING_PASS
// Bridge::traceVisibilityRay's answer, traced inline: next-event estimation
// casts such a ray at nearly every vertex of every path, and a TraceRay from
// the closest hit saves all the path holds across it to the ray tracing stack
// and loads it back after. Each candidate is taken as that ray's hit groups
// take it (shader table groups 5 and 6, or 5 and 10 under the columns and
// pixelated filters; rtxpt_frame.cpp): a triangle as ShadowAnyHit does in
// kShadowModeVisibility (rtxpt_minecraft.hlsl), its coverage seeded by the
// same pixel; a shell as ReliefVisibilityIntersection does
// (minecraft_relief_intersection.hlsl), its cone read from the same tMin and
// its hit kept only within ReportHit's [RayTMin(), RayTCurrent()], which is
// [tMin, tMax] until a hit ends the search. Under the columns or pixelated
// filter the shells hold no smooth face (relief_surface.cpp bakes them with
// the filter), and on any other face this march, which allows smooth ones,
// takes the columns module's every step. So the ray is visible exactly when
// the traced one is.
static bool MinecraftTraceVisibilityInline(RayDesc ray, const RayCone rayCone)
{
    if (ray.TMin == 0.0)
        ray.TMin = ReliefConeTMin(rayCone.getWidth(), rayCone.getSpreadAngle());
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rayQuery;
    rayQuery.TraceRayInline(SceneBVH, RAY_FLAG_NONE, kInstanceMaskAll, ray);
    while (rayQuery.Proceed())
    {
        if (rayQuery.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            SectionHitEntry row;
            float hitT;
            ReliefView view = MinecraftReliefView();
            float tMin = ray.TMin;
            ReliefConeFromTMin(view, tMin);
            if (LoadSectionRow(t_SectionTable, int(rayQuery.CandidateInstanceID()), row) && DisplacedRow(row)
                && ReliefVisibilityIntersect(row, rayQuery.CandidatePrimitiveIndex(), rayQuery.CandidateObjectRayOrigin(),
                    rayQuery.CandidateObjectRayDirection(), tMin, ray.TMax, view, hitT)
                && hitT >= ray.TMin && hitT <= ray.TMax)
                rayQuery.CommitProceduralPrimitiveHit(hitT);
        }
        else
        {
            const float3 worldHit = ray.Origin + ray.Direction * rayQuery.CandidateTriangleRayT();
            if (MinecraftAlphaTest(rayQuery.CandidateInstanceID(), rayQuery.CandidatePrimitiveIndex(),
                    rayQuery.CandidateTriangleBarycentrics(), rayQuery.CandidateObjectRayDirection(),
                    DispatchRaysIndex().xy, worldHit, false)
                && !MinecraftWaterMasked(rayQuery.CandidateInstanceID(), rayQuery.CandidatePrimitiveIndex(), worldHit))
                rayQuery.CommitNonOpaqueTriangleHit();
        }
    }
    return rayQuery.CommittedStatus() == COMMITTED_NOTHING;
}
#endif

bool Bridge::HasEnvMap()
{
    return g_Const.envMapSceneParams.Enabled;
}

EnvMap Bridge::CreateEnvMap()
{
    return EnvMap::make(t_EnvironmentMap, s_EnvironmentMapSampler, g_Const.envMapSceneParams);
}

EnvMapSampler Bridge::CreateEnvMapImportanceSampler()
{
    return EnvMapSampler::make(s_EnvironmentMapImportanceSampler, t_EnvironmentMapImportanceMap, g_Const.envMapImportanceSamplingParams,
        t_EnvironmentMap, s_EnvironmentMapSampler, g_Const.envMapSceneParams);
}

LightSampler Bridge::CreateLightSampler(const uint2 pixelPos, float rayConeWidth, float totalPathLength)
{
    const bool isScreenSpaceCoherent = LightSampler::IsScreenSpaceCoherentHeuristic(t_LightsCB, rayConeWidth, totalPathLength);
    return Bridge::CreateLightSampler(pixelPos, isScreenSpaceCoherent);
}

LightSampler Bridge::CreateLightSampler(const uint2 pixelPos, bool isScreenSpaceCoherent)
{
    return LightSampler::make(t_LightsCB, t_Lights, t_LightsEx, t_LightProxyCounters, t_LightProxyIndices, t_LightLocalSamplingBuffer,
        t_LightWeightsBoost, t_EnvLookupMap, u_LightFeedbackTotalWeight, u_LightFeedbackCandidates, pixelPos, isScreenSpaceCoherent);
}

float Bridge::DiffuseEnvironmentMapMIPOffset()
{
    return g_Const.ptConsts.EnvironmentMapDiffuseSampleMIPLevel;
}

// The build exports a pixel's depth and motion where its dominant layer ends
// (PathTracer::DenoisingLayersHandleHit, DenoisingLayersHandleMiss), as the
// Donut bridge does, but for the depth, which DLSS-RR takes along the
// camera's forward axis, 65504 for the sky (ngx/dlss_rr.h). Where neither
// export comes (PathTracerBridgeDonut.hlsli), the pixel keeps a depth of 0
// and no motion. It clears the specular hit distance the fill measures, and
// the diffuse albedo, where ExportSurface leaves the pattern of an emitter's
// light and whether the surface there emits. The other modes export none of
// them.
static const float kSkyDepth = 65504.0;

void Bridge::ExportSurfaceInit(uint2 pixelPos)
{
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
    u_Depth[pixelPos] = 0.0;
    u_MotionVectors[pixelPos] = 0.0.xx;
    u_SpecularHitT[pixelPos] = 0.0;
    u_RRDiffuseAlbedo[pixelPos] = 0.0.xxxx;
#endif
}

// The sky, but where a surface whose curvature breaks the motion vectors
// stopped them first: then that surface's depth, and its motion as a point
// that stands still, the length RTXPT stopped at along the camera's ray
// (virtualWorldPos, the same point in world coordinates). The sky moves as
// a direction does.
void Bridge::ExportNonSurface(const PathState path, float3 virtualWorldPos, float3 motionVectors)
{
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
    const uint2 pixelPos = path.GetPixelPos();
    const float3 rayDir = Bridge::computeCameraRay(pixelPos).dir;
    const float stoppedLength = path.GetMotionVectorSceneLength();
    const bool sky = stoppedLength == 0;
    u_MotionVectors[pixelPos] = MinecraftMotionVector(sky ? rayDir : rayDir * stoppedLength, 0.0.xxx, sky);
    u_Depth[pixelPos] = sky ? kSkyDepth : stoppedLength * dot(rayDir, g_Const.ptConsts.camera.DirectionW);
#endif
}

// The fill measures the specular hit distance as the Donut bridge does
// (PathTracer::GenerateScatterRay, HandleMiss): where the path leaves its
// dominant layer by a lobe neither diffuse nor rough, the scene length
// there, held negative; then the length from there to the next surface
// with a lobe that is not delta, or to the sky. A pixel measured already
// keeps its distance.
void Bridge::ExportSpecHitTStart(const PathState path)
{
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
    u_SpecularHitT[path.GetPixelPos()] = -path.GetSceneLength();
#endif
}

void Bridge::ExportSpecHitTStop(const PathState path)
{
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
    const uint2 pixelPos = path.GetPixelPos();
    const float start = u_SpecularHitT[pixelPos];
    if (start < 0.0)
        u_SpecularHitT[pixelPos] = max(0.0, path.GetSceneLength() + start);
#endif
}

PathTracer::WorkingContext Bridge::GetWorkingContext()
{
    PathTracer::WorkingContext context;
    context.PtConsts = g_Const.ptConsts;
    context.Debug.Init(g_Const.debug, u_FeedbackBuffer, u_DebugLinesBuffer, u_DebugDeltaPathTree, u_DeltaPathSearchStack);
    context.DenoisingLayers = DenoisingLayersContext::make(u_DenoisingLayersHeader, u_DenoisingLayersBuffer, u_StableRadiance, g_Const.ptConsts);
    context.OutputColor = u_OutputColor;
    return context;
}

#endif // PATH_TRACER_BRIDGE_MINECRAFT_HLSLI
