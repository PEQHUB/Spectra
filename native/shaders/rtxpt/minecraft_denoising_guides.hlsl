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

// RTXPT's DLSS-RR guides pass (ProcessingPasses/DenoisingGuidesBaker.hlsl,
// PrepareDLSSRRGuides) after the real-time passes (rtxpt_minecraft.hlsl),
// over the path tracer's own bindings (minecraft_bindings.hlsli).
// - The radiance DLSS-RR denoises: the build's stable radiance and the noise
//   the fill left on the pixel's surface layers, in cd/m^2. RTXPT's sample
//   clamps it at DLSSRRBrightnessClampK times its mid-grey; nothing here
//   caps it. A sum that is not finite is shown black and counted. Minecraft's
//   fog goes in here, by the camera ray's own length, so Ray Reconstruction
//   resolves it with what it covers, and the albedos fade with what it hides. Its alpha
//   is the camera ray's first hit for the clouds the GLSL trace's overlay
//   lays over it (frame/world_rt_frame_graph.h, record_world_rt_overlay).
// - Its guides: the surface layers' albedo estimates, normals and roughness
//   blended by RTXPT's weights, and the stable light lent to the diffuse
//   albedo where it is the pixel's light. The diffuse albedo's alpha keeps
//   the build's mark of an emitting surface, which the exposure meter reads.
// - The reflections' motion, where the first layer is smooth and its
//   specular lobe met a surface: the motion of that surface's image behind
//   the layer's plane, from the specular hit distances the fill measured,
//   which RTXPT's DenoiseSpecHitT filters first; elsewhere the pixel's own.
//   Where the build split the first layer's mirror reflection off as a
//   layer of its own, as at water and glass, from that layer's length
//   instead: the fill's distance runs along whichever lobe it sampled,
//   there mostly the refraction.

#include "PathTracer/Config.h"
#include "minecraft_bindings.hlsli"
#include "minecraft_camera.hlsli"
#include "minecraft_fog.hlsli"
#include "minecraft_water.hlsli"
#include "PathTracer/Lighting/EnvMap.hlsli"

// DLSS-RR's own floor under the albedos, which keeps them from both being 0.
#define DLSSRR_MIN_ALBEDO 0.0001
// The guide roughness under which a layer reflects sharply enough for its
// reflections' own motion (PathTracer::kSpecularRoughnessThreshold,
// PathTracer.hlsli).
static const float kSpecularRoughnessThreshold = 0.25;
// A surface's delta reflection, the second of its delta lobes
// (FalcorBSDF::evalDeltaLobes, BxDF.hlsli), whose layer's branch is the
// surface's advanced by it (DenoisingLayersAdvanceBranchID).
static const uint kDeltaReflectionLobe = 1;
// The GLSL trace's sky distance (shaders/world_rt.rgen, kSkyDistance).
static const float kGlslSkyDistance = 65504.0;

// How far the image a water hit mirrors moved since the frame before. A
// mirror's image of what it reflects lies along the view ray, the specular
// hit distance past the hit; on a still mirror it moves only with the
// camera, but a wave's turns it: the point seen now, reflected about the
// waves' normal this frame, was mirrored the frame before about that
// frame's normal at the hit (the waves' slopes then, WaterWaveSlope from the
// field's layers the frame before made, both normals the reader's but for a
// river's current). Ray Reconstruction told the wavy mirror stood still held and
// smeared its reflections (GOAL.md, 10-28: "delayed"); this moves them as
// the waves move them. Every point is taken from the hit, never in the
// world's coordinates, whose float step reaches 1/1024 of a block from
// x = 8192 on (minecraft_camera.hlsli). The hit is water where the map
// holds open water at its height and the view looks down on it; else the
// image did not move.
float3 WaterImageMove(float3 hit, float3 rayDir, float sceneLength, float specHitT)
{
    if (!(rayDir.y < 0.0) || g_Minecraft.waterField.z < 0.5)
        return 0.0.xxx;
    const float open = WaterOpenShare(hit, false);
    if (!(open > 0.0))
        return 0.0.xxx;
    const float footprint = WaterBlurredFootprint(hit, g_Const.ptConsts.camera.PixelConeSpreadAngle * sceneLength
        * g_Minecraft.waveFootprint.x * rsqrt(max(-rayDir.y, 0.04)));
    float unresolvedNow;
    float unresolvedBefore;
    const float3 toViewer = -rayDir;
    const float2 laid = WaterLevelPoint(hit, rayDir).xz;
    const float2 now = open * WaterWaveSlope(laid, footprint, toViewer, false, false, unresolvedNow);
    const float2 before = open * WaterWaveSlope(laid, footprint, toViewer, true, false, unresolvedBefore);
    const float3 normalNow = WaterMirrorNormal(now, open * open * unresolvedNow, toViewer);
    const float3 normalBefore = WaterMirrorNormal(before, open * open * unresolvedBefore, toViewer);
    const float3 seen = reflect(rayDir, normalNow) * specHitT;
    return seen - 2.0 * dot(seen, normalBefore) * normalBefore - rayDir * specHitT;
}

// RTXPT's SpecHitTNeighbourhood (DenoisingGuidesBaker.hlsl): a pixel's
// specular hit distance as the mean of its own and those of its neighbours
// within two pixels at its depth, within 2.5% of the two depths' sum, and
// no more than half as long again as its own and half a metre; a pixel
// without one takes its neighbours'. RTXPT tests clip space's depth, the
// near plane over ours (perspProjD3DStyleReverse), which keeps the test.
float SpecHitTNeighbourhood(RWTexture2D<float> texSrc, int2 pixelPos)
{
    const float centerD = u_Depth[pixelPos];
    float prevHitT = max(0, texSrc[pixelPos]);

    const float minSpecHitT = 5e-2f;
    if (prevHitT < minSpecHitT)
        prevHitT = 0;

    const int neigS = 2;
    uint width, height;
    texSrc.GetDimensions(width, height);

    float vAvg = prevHitT;
    float sumW = prevHitT > 0;
    for (int x = -neigS; x <= +neigS; x++)
        for (int y = -neigS; y <= +neigS; y++)
        {
            if (x == 0 && y == 0)
                continue;
            const int2 npixelPos = pixelPos + int2(x, y);
            if (npixelPos.x >= 0 && npixelPos.y >= 0 && npixelPos.x < int(width) && npixelPos.y < int(height))
            {
                const float v = min(texSrc[npixelPos], HLF_MAX);
                const float d = max(0, u_Depth[npixelPos]);

                const float depthThreshold = 0.025;

                float weight = v > 0;
                weight *= abs(d - centerD) <= (d + centerD + 1e-5f) * depthThreshold;

                if (weight > 0)
                {
                    vAvg += v * weight;
                    sumW += weight;
                }
            }
        }

    if (sumW == 0)
        return prevHitT;

    vAvg /= sumW;

    return (prevHitT <= 0) ? (vAvg) : (min(prevHitT * 1.5 + 0.5, vAvg));
}

// RTXPT's DenoiseSpecHitT: from the fill's distances into the scratch when
// the push constants' params1.y says ping, back again when it does not.
[numthreads(8, 8, 1)]
void DenoiseSpecHitT(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (any(dispatchThreadID.xy >= uint2(g_Const.ptConsts.imageWidth, g_Const.ptConsts.imageHeight)))
        return;
    const int2 pixelPos = int2(dispatchThreadID.xy);
    if (g_MiniConst.params1.y != 0)
        u_ScratchFloat1[pixelPos] = SpecHitTNeighbourhood(u_SpecularHitT, pixelPos);
    else
        u_SpecularHitT[pixelPos] = SpecHitTNeighbourhood(u_ScratchFloat1, pixelPos);
}

[numthreads(8, 8, 1)]
void PrepareDLSSRRGuides(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 pixelPos = dispatchThreadID.xy;
    if (any(pixelPos >= uint2(g_Const.ptConsts.imageWidth, g_Const.ptConsts.imageHeight)))
        return;

    DenoisingLayersContext denoisingLayers = DenoisingLayersContext::make(u_DenoisingLayersHeader, u_DenoisingLayersBuffer, u_StableRadiance, g_Const.ptConsts);
    const uint dominantDenoisingLayerIndex = denoisingLayers.LoadDominantIndex(pixelPos);

    // The stable light, from emitters and the sky, guides too: RTXPT lends
    // it to the diffuse albedo, pre-exposed as its heuristic takes it. Where
    // the surface emits, the pattern of its own light the build exported
    // (Bridge::ExportSurface) stands in: a lava or a flame far over white,
    // pre-exposed, maps to one colour there, and Ray Reconstruction, the
    // guide then blind to the emitter's texture, smears it as the view moves.
    float3 combinedRadiance = denoisingLayers.LoadStableRadiance(pixelPos);
    const float4 exported = u_RRDiffuseAlbedo[pixelPos];
    const float3 stableAlbedo = exported.a > 0.0 ? exported.rgb : sqrt(ReinhardMax(combinedRadiance));
    const float stableAlbedoAvg = Average(stableAlbedo);

    float3 guideNormals = float3(0, 0, 1e-6);
    float3 diffAlbedo = float3(0.0, 0.0, 0.0);
    float3 specAlbedo = float3(0.0, 0.0, 0.0);
    float roughness = 0.0;

    // Each layer's weight: what its throughput takes of the first layer's,
    // a little for every layer, and more for the dominant one.
    float3 spWeights = float3(0, 0, 0);
    {
        const float kTW = 0.2;  // throughput weight
        const float kNW = 0.01; // equalization weight
        const float kDW = 0.05; // dominant layer weight

        float3 spAvailable = float3(1, 0, 0);
        float3 thpWeights = float3(1, 0, 0);
        for (uint denoisingLayerIndex = 1; denoisingLayerIndex < g_Const.ptConsts.GetActiveDenoisingLayerCount(); denoisingLayerIndex++)
        {
            if (denoisingLayers.GetBranchID(pixelPos, denoisingLayerIndex) != cDenoisingLayerInvalidBranchID)
            {
                uint spAddress = GenericTSPixelToAddress(pixelPos, denoisingLayerIndex, g_Const.ptConsts.genericTSLineStride, g_Const.ptConsts.genericTSPlaneStride);
                float3 throughput; float3 motionVectors;
                UnpackTwoFp32ToFp16(u_DenoisingLayersBuffer[spAddress].PackedThpAndMVs, throughput, motionVectors);

                float weight = saturate(Average(throughput));
                thpWeights[denoisingLayerIndex] = weight;
                thpWeights[0] = saturate(thpWeights[0] - weight);
                spAvailable[denoisingLayerIndex] = 1;
            }
        }
        spWeights += thpWeights * kTW;
        spWeights += float3(1, 1, 1) * kNW;
        spWeights[dominantDenoisingLayerIndex] += kDW;
        spWeights *= spAvailable;
        spWeights /= spWeights.x + spWeights.y + spWeights.z;
    }

    const uint transmissionBranchID = DenoisingLayersAdvanceBranchID(denoisingLayers.GetBranchID(pixelPos, 0), 0);
    bool movedThroughSurface = false;
    float movedSceneLength = 0.0;
    float3 movedWorldMotion = 0.0;

    for (uint denoisingLayerIndex = 0; denoisingLayerIndex < g_Const.ptConsts.GetActiveDenoisingLayerCount(); denoisingLayerIndex++)
    {
        const uint branchID = denoisingLayers.GetBranchID(pixelPos, denoisingLayerIndex);
        if (branchID == cDenoisingLayerInvalidBranchID)
            continue;
        DenoisingLayer sp = denoisingLayers.LoadDenoisingLayer(pixelPos, denoisingLayerIndex);
        // A layer that ends in the sky holds no noise and no surface: the
        // build took its light whole.
        if (!isfinite(sp.SceneLength))
            continue;
        combinedRadiance += sp.GetNoisyRadiance();

        // A moving object (bubble, fish, mob) refracted behind a surface-dominant
        // interface such as horizontal water: follow its apparent depth and motion
        // so Ray Reconstruction does not smear it against the still surface.
        if (dominantDenoisingLayerIndex == 0 && denoisingLayerIndex > 0
            && DenoisingLayerIsOnStablePath(branchID, transmissionBranchID))
        {
            float3 layerThp;
            float3 layerMotion;
            sp.GetThpAndWorldMotionVector(layerThp, layerMotion);
            if (Average(layerThp) > 0.1 && dot(layerMotion, layerMotion) > 1.0e-8)
            {
                movedThroughSurface = true;
                movedSceneLength = sp.SceneLength;
                movedWorldMotion = layerMotion;
            }
        }

        const float weight = spWeights[denoisingLayerIndex];
        if (weight > 1e-6)
        {
            float3 diffBSDFEstimate, specBSDFEstimate;
            UnpackTwoFp32ToFp16(sp.DenoiserPackedBSDFEstimate, diffBSDFEstimate, specBSDFEstimate);
            guideNormals += weight * sp.GetNormal();
            roughness += weight * sp.GetRoughness();
            diffAlbedo += weight * diffBSDFEstimate;
            specAlbedo += weight * specBSDFEstimate;
        }
    }

    const float3 stableAlbedoGreyMix = lerp(stableAlbedo, 0.5.xxx, 0.2); // never 0
    diffAlbedo = lerp(diffAlbedo, stableAlbedoGreyMix, stableAlbedoAvg / (Average(diffAlbedo) + sqrt(stableAlbedoAvg) + 1e-7));

    const float guideNormalsLength = length(guideNormals);
    if (guideNormalsLength < 1e-5)
        guideNormals = float3(0, 0, 1);
    else
        guideNormals /= guideNormalsLength;

    // How much of what the camera's ray met Minecraft's fog hides, as its core shaders
    // take the distances (fog_spherical_distance, fog_cylindrical_distance): the ray's
    // length, the larger of its reach and its height. The chunks' edge fades into the sky
    // behind it, as far as the camera's own ray sees that (minecraft_handle_miss.hlsli).
    const float firstHit = denoisingLayers.LoadFirstHitRayLength(pixelPos);
    const float3 rayDir = MinecraftCameraRay(g_Const.ptConsts.camera, pixelPos, g_Const.ptConsts.camera.Jitter).dir;
    const float skyFog = SkyDiscFog(rayDir, g_Minecraft.fogSkyFade.x);
    float fogAir = g_Minecraft.fogSky != 0u ? 1.0 : skyFog;
    float fogEdge = 0.0;
    if (firstHit < kGlslSkyDistance)
    {
        const float3 view = rayDir * firstHit;
        fogAir = LinearFogValue(firstHit, g_Minecraft.fogDistances.x, g_Minecraft.fogDistances.y);
        fogEdge = WorldEdgeFog(view);
    }
    fogAir *= g_Minecraft.fogColour.a;
    diffAlbedo *= (1.0 - fogAir) * (1.0 - fogEdge);
    specAlbedo *= (1.0 - fogAir) * (1.0 - fogEdge);

    // The layers keep their estimates unfloored (DenoisingLayers.hlsli).
    diffAlbedo = max(diffAlbedo, 0);
    specAlbedo = max(specAlbedo, 0);
    if (Average(diffAlbedo + specAlbedo) < DLSSRR_MIN_ALBEDO)
        diffAlbedo += DLSSRR_MIN_ALBEDO;

    float3 radiance = combinedRadiance / g_Minecraft.preExposure;
    if (any(!isfinite(radiance)))
    {
        radiance = 0.0;
        u_MinecraftCounters.InterlockedAdd(MINECRAFT_COUNTER_NON_FINITE_SAMPLES, 1u);
    }
    if (fogEdge > 0.0)
    {
        EnvMap envMap = EnvMap::make(t_EnvironmentMap, s_EnvironmentMapSampler, g_Const.envMapSceneParams);
        radiance = lerp(radiance,
            lerp(envMap.Eval(rayDir) / g_Minecraft.preExposure, g_Minecraft.fogColour.rgb, skyFog * g_Minecraft.fogColour.a),
            fogEdge);
    }
    radiance = lerp(radiance, g_Minecraft.fogColour.rgb, fogAir);
    // The alpha holds how far the camera's ray went to its first hit, as the
    // GLSL trace leaves it for the clouds the overlay lays over the view
    // (shaders/world_rt.rgen, cameraFirstHit): the distance where it met a
    // surface, -kGlslSkyDistance - 1 where it met none; 0 where fog covers the sky,
    // and so the clouds.
    u_OutputColor[pixelPos] = float4(radiance, g_Minecraft.fogSky != 0u ? 0.0 : firstHit < kGlslSkyDistance ? firstHit : -kGlslSkyDistance - 1.0);
    // The alpha is the build's (Bridge::ExportSurface): 1 where the surface
    // the pixel's dominant layer ends on emits, else 0, the sky's too, as no
    // cloud hides it in this frame (shaders/world_rt_exposure_meter.comp).
    u_RRDiffuseAlbedo[pixelPos] = float4(diffAlbedo, exported.a);
    u_RRSpecAlbedo[pixelPos] = float4(specAlbedo, 1);
    u_RRNormalsAndRoughness[pixelPos] = float4(guideNormals, roughness);

    // RTXPT's ComputeSpecularMotionVector mirrors the point the specular
    // lobe met behind the plane of the first layer's hit. That image lies
    // along the hit's ray, the specular hit distance past the hit, and moves
    // with the camera and the hit (SampleConstantBuffer.h,
    // ComputeMotionVector), here from its offset from the camera
    // (minecraft_camera.hlsli): the layer's ray starts at the camera, or at
    // a mirror near it; and on water also with its waves (WaterImageMove). A
    // first layer in the sky has no hit. One seen through a mirror is
    // placed, as RTXPT places it, along its own last segment, not where the
    // camera sees it.
    if (movedThroughSurface)
    {
        u_MotionVectors[pixelPos] = MinecraftMotionVector(rayDir * movedSceneLength, movedWorldMotion, false);
        u_Depth[pixelPos] = movedSceneLength * dot(rayDir, g_Const.ptConsts.camera.DirectionW);
    }

    float2 specMotionVector = u_MotionVectors[pixelPos];
    {
        DenoisingLayer sp = denoisingLayers.LoadDenoisingLayer(pixelPos, 0);
        float specHitT = u_SpecularHitT[pixelPos];
        // The build's reflection layer of the first, the sky's at RTXPT's
        // distance of the environment map.
        const uint reflectionBranchID = DenoisingLayersAdvanceBranchID(denoisingLayers.GetBranchID(pixelPos, 0), kDeltaReflectionLobe);
        for (uint denoisingLayerIndex = 1; denoisingLayerIndex < g_Const.ptConsts.GetActiveDenoisingLayerCount(); denoisingLayerIndex++)
        {
            if (denoisingLayers.GetBranchID(pixelPos, denoisingLayerIndex) == reflectionBranchID)
            {
                const float reflectionLength = denoisingLayers.LoadDenoisingLayer(pixelPos, denoisingLayerIndex).SceneLength;
                specHitT = isfinite(reflectionLength) ? reflectionLength - sp.SceneLength : kEnvironmentMapSceneDistance;
            }
        }
        if (specHitT > 1e-3 && roughness < kSpecularRoughnessThreshold && isfinite(sp.SceneLength))
        {
            const float3 toImage = (sp.RayOrigin - g_Const.ptConsts.camera.PosW) + sp.RayDir * (sp.SceneLength + specHitT);
            const float3 waveMove =
                WaterImageMove(sp.RayOrigin + sp.RayDir * sp.SceneLength, sp.RayDir, sp.SceneLength, specHitT);
            specMotionVector = MinecraftMotionVector(toImage, waveMove + sp.GetWorldMotionVector(), false);
        }
    }
    u_RRSpecMotionVectors[pixelPos] = specMotionVector;
}
