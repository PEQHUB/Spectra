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

// RTXPT's path tracer over Minecraft's scene (GOAL.md, "Order" steps 3 and
// 4): its ray generation, miss, closest-hit and any-hit shaders, one hit
// group for every instance, reading the scene through the Minecraft bridge,
// compiled once per mode (PATH_TRACER_MODE) as RTXPT's PathTracerSample.hlsl
// is. The raygen traces each bounce with TraceRay, as PathTracerSample.hlsl
// did before it had shader execution reordering; the real-time passes that
// trace scattered rays (the fill and SHaRC's training) trace a hit object and
// reorder it instead where RTXPT_REORDER_HITS (minecraft_reorder.hlsli).
// - Reference mode keeps the running mean of the samples since the view
//   last changed, in cd/m^2, and the frame shows it
//   (RTXPT_SKIP_STANDARD_OUTPUTS: RTXPT's own write of the bare sample is
//   left out).
// - Real time takes two passes a frame. The build traces the delta paths
//   from the camera, splits them into denoising layers where a surface has
//   more than one, and keeps every emitter they meet as the stable radiance;
//   the fill traces a noisy path on from the first layer of some of the
//   pixels, as RTXPT's sub-sampling picks them, and leaves what it gathers
//   on the layers it crosses. The DLSS-RR guides pass sums the two
//   (minecraft_denoising_guides.hlsl).
// - SHaRC, RTXPT's radiance cache, in real time: between the two a third
//   library, reference mode with RTXPT_SHARC_TRAIN, traces a path from a
//   random pixel of every 4x4 block and leaves the light it meets in the
//   cache (minecraft_sharc_resolve.hlsl resolves it); the fill, with
//   RTXPT_SHARC_CONSUME, takes the cache's light where its path's cone has
//   grown wider than the cache's voxels, and ends there.

// Compiled with MINECRAFT_DYNAMIC_LIGHTS=0 only for the slim fill library
// (MinecraftPathTracerFillSlim.spv), selected when no hand light, flashlight
// or lightning bolt is active. Every other library keeps dynamic lights on.
#ifndef MINECRAFT_DYNAMIC_LIGHTS
#define MINECRAFT_DYNAMIC_LIGHTS 1
#endif

#include "PathTracer/Config.h"
#if RTXPT_SHARC_TRAIN || RTXPT_SHARC_CONSUME
#include "minecraft_sharc_bindings.hlsli"
#endif
#include "PathTracer/PathTracerTypes.hlsli"

#include "path_tracer_bridge_minecraft.hlsli"
#include "path_tracer_surface_bridge_minecraft.hlsli"
#include "minecraft_sharc_path.hlsli"
// RTXPT's low-discrepancy sampler for the BSDF, compiled in
// (RTXPT_ENABLE_LOW_DISCREPANCY_SAMPLER_FOR_BSDF), takes a path's samples up
// to the diffuse bounce SampleGenerators.hlsli names, its first; the frame's
// constants name it instead, 0 to leave the sampler off (Spectra's RTXPT
// page). The hit handling's scatter (minecraft_handle_hit.hlsli, RTXPT's
// PathTracerHandleHit.hlsli but for the light through the water's surface)
// branches on it already.
#undef DisableLowDiscrepancySamplingAfterDiffuseBounceCount
#define DisableLowDiscrepancySamplingAfterDiffuseBounceCount (g_Minecraft.lowDiscrepancyBounces)
#include "PathTracer/PathTracer.hlsli"
#include "minecraft_handle_hit.hlsli"
// Its miss handling but for the clouds the paths see past the camera's own
// rays (minecraft_handle_miss.hlsli).
#include "minecraft_handle_miss.hlsli"
#if RTXPT_REORDER_HITS
#include "minecraft_reorder.hlsli"
#endif
#include "minecraft_gpu_cost.hlsli"

// Seed the same medium an entering ray would push. In particular, the
// first back face an embedded camera sees is a real exit interface.
void EnterCameraMedium(inout PathState path)
{
    const uint medium = g_Minecraft.cameraMedium;
    if (medium == MINECRAFT_MATERIAL_WATER || medium == MINECRAFT_MATERIAL_ICE)
    {
        path.interiorList.handleIntersection(medium, 1, true);
        path.setInsideDielectricVolume(true);
    }
}

#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
// A layer's guides place what it ends on along the camera's ray, as far as
// its path's length (PathTracer::DenoisingLayersHandleHit). Past a
// refraction the camera sees it at its apparent depth: each length in a
// medium scaled by the camera's medium's index over the medium's own
// (paraxial; Hecht, Optics, 5.2.3), as the GLSL trace's guides walked it.
// HandleHit adds the segment's own length after this adds the difference;
// the interior list still names the medium the segment crossed. The first
// layer never refracts and the fill starts from it alone, so only the
// layers past a refraction move: their depth and motion are all this
// length places.
void AddApparentLength(inout PathState path, const float rayTCurrent)
{
    const uint medium = path.interiorList.isEmpty() ? MINECRAFT_MATERIAL_OPAQUE : path.interiorList.getTopMaterialID();
    const float scale = float(Bridge::loadIoR(g_Minecraft.cameraMedium)) / float(Bridge::loadIoR(medium));
    path.SetSceneLength(path.GetSceneLength() + rayTCurrent * (scale - 1.0));
}
#endif

// The TLAS's instance masks (minecraft_scene.hlsli). In real time the
// camera's own rays, the build's delta paths and the fill's first segment
// that meets the build's hit again, leave the sheets out: the sheets pass
// draws them into DLSS-RR's transparency layer
// (minecraft_particle_sheets.hlsl), so the guides keep the surface behind a
// sheet and RR keeps no sheet in its history. Every ray past them, and
// reference mode's, meets the sheets as often as each covers. The camera's
// hands are met by the camera's ray alone: each mode's first segment, but
// SHaRC's training paths', which learn what the world's surfaces send.

// The path's next segment, between tMinMax, against the instances `mask`
// meets. An instance's hit record is its own, no geometry multiplier into
// the shader table: the triangles' group's, and a carved section's boxes'
// instance the relief group's (rtxpt/relief_surface.h,
// frame/world_rt_scene_selection.h's kBoxesHitRecord). A segment past the
// camera's starts at 0 and carries the path's cone there for the carving's
// level (minecraft_relief_trace.hlsli, ReliefConeTMin); the camera's own is
// marched by its pixel.
void NextHit(inout PathState path, const float2 tMinMax, const uint mask)
{
    RayDesc ray = path.getScatterRay().toRayDesc();
    ray.TMin = tMinMax.x;
    ray.TMax = tMinMax.y;
    if (path.getVertexIndex() > 0 && ray.TMin == 0.0)
        ray.TMin = ReliefConeTMin(path.rayCone.getWidth(), path.rayCone.getSpreadAngle());
#if RTXPT_REORDER_HITS
    Reorder::TraceSegment(path, ray, mask);
#else
    PathPayload payload = PathPayload::pack(path);
    TraceRay(SceneBVH, RAY_FLAG_NONE, mask, 0, 0, 0, ray, payload);
    path = PathPayload::unpack(payload);
#endif
}

#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL || RTXPT_SUB_SAMPLING_SCALE_X > 1 || RTXPT_SUB_SAMPLING_SCALE_Y > 1
// RTXPT's compacted list of the pixels a sub-sampled pass traces, which
// SubSampling.h names for its compacted pattern; the patterns these passes
// are compiled with read none of it, so it binds nothing.
RWByteAddressBuffer                                 u_SubSamplingPixelList  : register(u76);
#include "Misc/SubSampling.h"
#endif

#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
// RTXPT's FirstHitFromVBuffer (PathTracerSample.hlsl): the path at the last
// segment the build traced to a layer's surface, whose hit the fill meets
// again within 1% of its length. The surface's emission is the build's.
// The path reaches its first layer from the camera without refracting (a
// layer's path goes on only through a lone mirror: PathTracer::
// DenoisingLayersHandleHit, allowPSR), so it is still in the camera's
// medium, whose absorption along that segment the build's throughput holds
// and the hit applies again (PathTracer::HandleHit): it is taken out here.
// The fill traces a pixel at the rate the frame's constants give, fillRateNum
// over fillScaleX times fillScaleY (RTXPT's RealtimeSubSamplingMode), and
// weighs its path by the inverse; a pixel it leaves keeps the noise the
// build zeroed on its layers.
// Where the layer lies past a mirror the build went on through (vertex 2 or
// later: the water's underside past its critical angle), the fill does not
// trace the camera's own segment again, the first hit's length from the
// camera. The camera's lights' glow the water scatters toward it
// (CameraLightInScatter), which every segment the fill traces gathers
// (PathTracer::GatherWaterInScatter), is gathered here at the camera's
// throughput; its sun's and sky's are the build's.
float2 FirstHitFromVBuffer(inout PathState path, const uint basePlaneIndex, const PathTracer::WorkingContext workingContext)
{
    const uint2 pixelPos = path.GetPixelPos();

    float2 tMinMax = float2(0, kMaxRayTravel);

    DenoisingLayer sp = workingContext.DenoisingLayers.LoadDenoisingLayer(pixelPos, basePlaneIndex);
    uint stableBranchID = workingContext.DenoisingLayers.GetBranchID(pixelPos, basePlaneIndex);
    float sceneLength = sp.SceneLength;
    float lastRayTCurrent = sp.LastRayTCurrent;
    uint vertexIndex = sp.VertexIndexAndRoughness>>16;
    float3 thp, dummy;
    UnpackTwoFp32ToFp16(sp.PackedThpAndMVs, thp, dummy);

    bool isMiss = false;
    if (!isfinite(sceneLength))
    {
        sceneLength = kMaxRayTravel;
        isMiss = true;
    }
    else
    {
        tMinMax.x = lastRayTCurrent * 0.99;
        tMinMax.y = lastRayTCurrent * 1.01;
        sceneLength -= lastRayTCurrent;
        if (PathTracer::PathInWater(path))
        {
            // As the build's hit took it: water before any diffuse bounce gathers the light it scatters, and loses
            // the scattering's share with it, in the segment's medium (PathTracer::HandleHit, WaterSegmentMedium).
            const float3 transmittance = HomogeneousVolumeSampler::evalTransmittance(
                WaterGatheringExtinction(WaterSegmentMedium(sp.RayOrigin, sp.RayDir, lastRayTCurrent)), lastRayTCurrent);
            thp = select(transmittance > 0.0, thp / transmittance, 0.0.xxx);
        }
    }

    path.setVertexIndex(vertexIndex-1);

    path.SetDir( sp.RayDir );
    path.SetOrigin( sp.RayOrigin );
    path.setFlag(PathFlags::denoisingLayerOnPlane , true);
    path.setFlag(PathFlags::denoisingLayerOnBranch, true);
    path.setDenoisingLayerIndex(basePlaneIndex);
    path.stableBranchID = stableBranchID;
    const float fillWeight = float(g_Minecraft.fillScaleX * g_Minecraft.fillScaleY) / float(g_Minecraft.fillRateNum);
    path.SetThp( thp * fillWeight );

    path.SetL( float4(0,0,0,0) );
#if PT_NEE_ENABLED && MINECRAFT_DYNAMIC_LIGHTS
    if (vertexIndex > 1 && PathTracer::PathInWater(path))
    {
        const Ray camera = Bridge::computeCameraRay(pixelPos);
        const float span = workingContext.DenoisingLayers.LoadFirstHitRayLength(pixelPos);
        const float3 inScatter = fillWeight * PathTracer::CameraLightInScatter(path, camera.origin, camera.dir, span,
            WaterSegmentMedium(camera.origin, camera.dir, span), workingContext);
        if (any(inScatter > 0.0))
            PathTracer::AccumulatePathRadiance(workingContext, path, inScatter, Average(inScatter), false,
                PathTracer::ShouldCollectGISecondaryRadiance(path));
    }
#endif
    const uint dominantSPIndex = workingContext.DenoisingLayers.LoadDominantIndex(pixelPos);
    path.setFlag(PathFlags::denoisingLayerOnDominantBranch, dominantSPIndex == basePlaneIndex );
    path.setCounter(PackedCounters::BouncesFromDenoisingLayer, 0);
    if (PathTracer::HasFinishedSurfaceBounces(path.getVertexIndex()+1, path.getCounter(PackedCounters::DiffuseBounces)))
        path.setTerminateAtNextBounce();

    PathTracer::UpdatePathTravelledLengthOnly(path, sceneLength);

    if (isMiss)
        PathTracer::HandleMinecraftMiss(path, path.GetOrigin(), path.GetDir(), sceneLength, workingContext);

    return tMinMax;
}
#endif

[shader("raygeneration")]
void RayGen()
{
    uint2 pixelPos = DispatchRaysIndex().xy;
    // A sub-sampled pass maps its threads onto the pixels they trace
    // (PathTracerSample.hlsl, RAYGEN_ENTRY; SubSampling.h has the thread
    // grids). The fill traces the pixels its pattern
    // (RTXPT_SUB_SAMPLING_PATTERN) picks at the frame's rate, or every pixel,
    // a thread each, at a scale of 1 by 1. SHaRC's training is a thread for
    // every block of RTXPT_SUB_SAMPLING_SCALE_X by _Y pixels, each tracing a
    // random pixel of its block (the block jitter). A thread whose pixel is
    // past the image's edge traces none.
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
    const uint2 fillScale = uint2(g_Minecraft.fillScaleX, g_Minecraft.fillScaleY);
    if (fillScale.x * fillScale.y > 1
        && !SubSampling_ThreadToPixel(DispatchRaysIndex().xy, fillScale, g_Minecraft.fillRateNum,
            RTXPT_SUB_SAMPLING_PATTERN, RTXPT_SUB_SAMPLING_BLOCK_SIZE, SubSampling_FrameSeed(),
            g_Const.ptConsts.camera.ViewportSize, pixelPos))
        return;
#elif RTXPT_SUB_SAMPLING_SCALE_X > 1 || RTXPT_SUB_SAMPLING_SCALE_Y > 1
    if (!SubSampling_ThreadToPixel(DispatchRaysIndex().xy, uint2(RTXPT_SUB_SAMPLING_SCALE_X, RTXPT_SUB_SAMPLING_SCALE_Y),
            RTXPT_SUB_SAMPLING_RATE_NUM, RTXPT_SUB_SAMPLING_PATTERN_BLOCK_JITTER, 0, SubSampling_FrameSeed(),
            g_Const.ptConsts.camera.ViewportSize, pixelPos))
        return;
#endif
#if RADSER2_GPU_COST
    const uint64_t gpuCostStart = MinecraftGpuCostClock();
#endif
    PathState path = PathTracer::EmptyPathInitialize(pixelPos, g_Const.ptConsts.camera.PixelConeSpreadAngle);
    PathTracer::SetupPathPrimaryRay(path, Bridge::computeCameraRay(pixelPos));
    EnterCameraMedium(path);

    const PathTracer::WorkingContext workingContext = Bridge::GetWorkingContext();
    PathTracer::StartPixel(path, workingContext);
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
    float2 tMinMax = FirstHitFromVBuffer(path, 0, workingContext);
#else
    float2 tMinMax = float2(0, kMaxRayTravel);
#endif
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD || PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
    uint mask = kInstanceMaskScene | kInstanceMaskViewModel;
#elif RTXPT_SHARC_TRAIN
    uint mask = kInstanceMaskAll;
#else
    uint mask = kInstanceMaskAll | kInstanceMaskViewModel;
#endif
    while (path.isActive())
    {
        NextHit(path, tMinMax, mask);
        tMinMax = float2(0, kMaxRayTravel);
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
        mask = kInstanceMaskScene;
#else
        mask = kInstanceMaskAll;
#endif
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
        // A delta path split off at an earlier surface goes on once this
        // one ends (PathTracerSample.hlsl, postProcessHit).
        int nextPlaneToExplore;
        if (!path.isActive()
            && (nextPlaneToExplore = workingContext.DenoisingLayers.FindNextToExplore(pixelPos, path.getDenoisingLayerIndex() + 1)) != -1)
        {
            PathPayload payload;
            workingContext.DenoisingLayers.ExplorationStart(pixelPos, nextPlaneToExplore, payload.packed);
            path = PathPayload::unpack(payload);
        }
#endif
    }
    PathTracer::CommitPixel(path, workingContext);

#if PATH_TRACER_MODE==PT_REFERENCE && !RTXPT_SHARC_TRAIN
    // The sample in cd/m^2, traced pre-exposed: the exposure may change
    // while the mean holds. One that is not finite would hold the pixel's
    // mean for good: it counts as none, and is counted.
    float3 radiance = path.GetL().rgb / g_Minecraft.preExposure;
    if (any(!isfinite(radiance)))
    {
        radiance = 0.0;
        u_MinecraftCounters.InterlockedAdd(MINECRAFT_COUNTER_NON_FINITE_SAMPLES, 1u);
    }
    const uint samples = g_Minecraft.accumulatedSamples;
    const float3 mean = samples == 0u
        ? radiance
        : lerp(u_Accumulation[pixelPos].rgb, radiance, 1.0 / float(samples + 1u));
    u_Accumulation[pixelPos] = float4(mean, 1.0);
    u_OutputColor[pixelPos] = float4(mean, 1.0);
#endif
#if RADSER2_GPU_COST
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
    MinecraftGpuCostAdd(pixelPos, MINECRAFT_GPU_COST_BUILD, gpuCostStart);
#elif RTXPT_SHARC_TRAIN
    MinecraftGpuCostAdd(pixelPos, MINECRAFT_GPU_COST_SHARC, gpuCostStart);
#else
    MinecraftGpuCostAdd(pixelPos, MINECRAFT_GPU_COST_FILL, gpuCostStart);
#endif
#endif
}

[shader("miss")]
void Miss(inout PathPayload payload : SV_RayPayload)
{
    PathState path = PathPayload::unpack(payload);
    PathTracer::HandleMinecraftMiss(path, WorldRayOrigin(), WorldRayDirection(), RayTCurrent(), Bridge::GetWorkingContext());
    payload = PathPayload::pack(path);
}

[shader("closesthit")]
void ClosestHit(inout PathPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
    PathState path = PathPayload::unpack(payload);
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
    AddApparentLength(path, RayTCurrent());
#endif
    PathTracer::HandleHit(path, WorldRayOrigin(), WorldRayDirection(), RayTCurrent(), attrib.barycentrics, Bridge::GetWorkingContext());
    payload = PathPayload::pack(path);
}

[shader("anyhit")]
void AnyHit(inout PathPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
    if (!Bridge::AlphaTest(InstanceID(), InstanceIndex(), GeometryIndex(), PrimitiveIndex(), attrib.barycentrics))
        IgnoreHit();
}

// A carved face's box is opaque, so these never run: every hit group in the
// pipeline has non-null any-hit and closest-hit shaders. The intersection
// shaders live in minecraft_relief_intersection.hlsl so they can read
// RayTCurrent() cleanly.
[shader("anyhit")]
void ReliefAnyHit(inout PathPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
}

[shader("miss")]
void ShadowMiss(inout ShadowPayload payload : SV_RayPayload)
{
    payload.result = payload.flags == kShadowModeWaterSurface ? kWaterSkyNoSurface : 1.0;
}

[shader("anyhit")]
void ShadowAnyHit(inout ShadowPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
    if (payload.flags == kShadowModeAirVisible && MinecraftWaterSurfaceFace(InstanceID(), PrimitiveIndex()))
    {
        IgnoreHit();
        return;
    }
    const float3 worldHit = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    if (!MinecraftAlphaTest(InstanceID(), PrimitiveIndex(), attrib.barycentrics, ObjectRayDirection(),
            payload.pixelPos, worldHit, false))
    {
        IgnoreHit();
        return;
    }
    if (payload.flags == kShadowModeVisibility && MinecraftWaterMasked(InstanceID(), PrimitiveIndex(), worldHit))
        IgnoreHit();
}

[shader("closesthit")]
void ShadowClosestHit(inout ShadowPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
}

[shader("anyhit")]
void ShadowReliefAnyHit(inout ShadowPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
}

[shader("closesthit")]
void WaterSurfaceClosestHit(inout ShadowPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
    payload.result = MinecraftWaterSurfaceFace(InstanceID(), PrimitiveIndex()) ? RayTCurrent() : kWaterSkyBlocked;
}

[shader("closesthit")]
void WaterBlockedClosestHit(inout ShadowPayload payload : SV_RayPayload, in BuiltInTriangleIntersectionAttributes attrib)
{
    payload.result = kWaterSkyBlocked;
}
