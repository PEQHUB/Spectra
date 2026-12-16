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

// RTXPT's miss handling (PathTracer::HandleMiss, PathTracer/PathTracer.hlsli)
// but for the clouds: a ray past the camera's own that leaves the scene sees
// the sky through the clouds the sky's map holds, and within the disc of the
// body that lights them through the clouds' shadow over the ray's origin
// (minecraft_clouds.hlsli, CloudedSky). The camera's own ray sees the sky as
// the cube holds it, and the overlay the GLSL trace lays over the radiance
// lays its clouds over that (shaders/world_rt.rgen, OVERLAY).
// rtxpt_minecraft.hlsl calls it where RTXPT's sample calls HandleMiss.

#ifndef MINECRAFT_HANDLE_MISS_HLSLI
#define MINECRAFT_HANDLE_MISS_HLSLI

#include "minecraft_clouds.hlsli"

namespace PathTracer
{
    inline void HandleMinecraftMiss(inout PathState path, const float3 rayOrigin, const float3 rayDir, const float rayTCurrent, const WorkingContext workingContext)
    {
        const float travelled = path.GetSceneLength();
        UpdatePathTravelled(path, rayOrigin, rayDir, rayTCurrent, workingContext);

#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
        if (path.hasFlag(PathFlags::exportSpecHitTQueued)) // this is the end of the trip, so if exporting SpecHitT - do it now!
        {
            Bridge::ExportSpecHitTStop( path );
            path.setFlag( PathFlags::exportSpecHitTQueued, false );
        }
#endif

#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD && ENABLE_DEBUG_DELTA_TREE_VIZUALISATION
        if (path.hasFlag(PathFlags::deltaTreeExplorer))
        {
            DeltaTreeVizHandleMiss(path, rayOrigin, rayDir, rayTCurrent, workingContext);
            return;
        }
#endif

#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL && PT_USE_RESTIR_GI
        if (path.hasFlag(PathFlags::restirGICollectSecondarySurface))
        {
            const float3 worldPos = rayOrigin + rayDir * kMaxSceneDistance;
            const float3 normal = -rayDir;

            ReSTIRGI_StoreSecondarySurfacePositionAndNormal(path.GetPixelPos(), worldPos, normal);
            // path.setFlag(PathFlags::restirGICollectSecondarySurface, false); // unnecessary, miss, path is ending
        }
#endif

        lpfloat3 environmentEmission = 0.f;

        // A ray that leaves the scene level or down through a lake or sea goes on in that water past the loaded
        // world (WaterGoesOnPastScene): the water takes all of the sky's light along it, and the segment, unbounded,
        // gathers the light the water scatters toward it to its end. The sky's colour below its horizon, never
        // dimmed, had filled a band under the horizon of the camera's view under water (owner, 11-06: "DLSSD is
        // breaking with whatever it is being fed").
        const bool goesOn = PathInWater(path) && WaterGoesOnPastScene(rayOrigin, rayDir);
        if (goesOn)
            GatherWaterInScatter(path, rayOrigin, rayDir, kWaterUnboundedSpan,
                WaterSegmentMedium(rayOrigin, rayDir, kWaterUnboundedSpan), workingContext);

        NEEBSDFMISInfo misInfo = NEEBSDFMISInfo::Unpack16bit(path.GetPackedMISInfo());
        if ( !goesOn && !(misInfo.GetSkipEmissiveBRDF() && !path.wasScatterTransmission()) )
        {
            // raw source for our environment map
            EnvMap envMap = Bridge::CreateEnvMap(); 

            // sample lower MIP after second diffuse bounce; mip0 gets too costly for high res environment maps
            float mipLevel = (path.getCounter(PackedCounters::DiffuseBounces)>1)?(Bridge::DiffuseEnvironmentMapMIPOffset()):(0); 

            // convert to environment map's local dir (as it supports its own rotation matrix)
            float3 localDir = envMap.ToLocal(rayDir);     
            float3 Le = envMap.EvalLocal(localDir, mipLevel);
            // Past the camera's own ray the clouds stand before the sky; the
            // camera's own ray takes them from the overlay.
            if (path.getVertexIndex() > 1)
                Le = CloudedSky(rayOrigin, rayDir, Le);

            // figure out MIS vs our lighting technique, if any
            float misWeight = 1.0f;
#if NEEAT_ENABLE_ENVMAP_PROCESSING && PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD   // NO MIS in PT_DENOISING_LAYERS_BUILD
            lpfloat bsdfScatterPdf = path.GetBsdfScatterPdf();
            if( misInfo.LightSamplingEnabled && bsdfScatterPdf != 0 )
            {
                // this is the NEE light sampler configured same as it was at previous vertex (previous vertex's "next event estimation" matches this light "event")
                LightSampler lightSampler = Bridge::CreateLightSampler( path.GetPixelPos(), misInfo.LightSamplingIsSSC );

#if RTXPT_USE_APPROXIMATE_MIS
                misWeight = lightSampler.ComputeLightVsBSDF_MIS_ForBSDF_Approx(bsdfScatterPdf, misInfo.CandidateSamples, misInfo.FullSamples);
#else
                uint environmentQuadLightIndex = lightSampler.LookupEnvLightByDirection( localDir ); //< figure out light index from the direction! it's guaranteed to be valid
                misWeight = lightSampler.ComputeBSDFMISForEnvironmentQuad(environmentQuadLightIndex, bsdfScatterPdf, misInfo.CandidateSamples, misInfo.FullSamples);
#endif

#if RTXPT_LIGHTING_ENABLE_BSDF_FEEDBACK
#if RTXPT_USE_APPROXIMATE_MIS
                uint environmentQuadLightIndex = lightSampler.LookupEnvLightByDirection( localDir );
#endif
                float simpleRandom = Hash32ToFloat( Hash32Combine( Hash32Combine(Hash32(path.getVertexIndex() + 0x0366FE2F), path.GetId()), Bridge::getSampleIndex() ) );   // note: using unique prime number salt for vertex index
                lightSampler.InsertFeedbackFromBSDF(environmentQuadLightIndex, Luminance(path.GetThp()*Le), misWeight, simpleRandom );
#endif
            }
#endif // #if NEEAT_ENABLE_ENVMAP_PROCESSING && PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD

            environmentEmission = ToLpRadiance(misWeight * Le);
        }

#if RTXPT_FIREFLY_FILTER && PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD
            float baseFFThreshold = workingContext.PtConsts.fireflyFilterThreshold;
            if( baseFFThreshold != 0 )
                environmentEmission = (lpfloat3)FireflyFilter( environmentEmission, baseFFThreshold, path.GetFireflyFilterK() );
#endif

#if PATH_TRACER_MODE!=PT_REFERENCE
        DenoisingLayersHandleMiss(path, environmentEmission, rayOrigin, rayDir, rayTCurrent, workingContext);
#else
        // in case of reference path tracer, dump guide buffers just in case ever needed; these are dumped every frame and are not accumulated so they'll jitter
        Bridge::ExportNonSurface(path, rayOrigin+rayDir*rayTCurrent, float3(0,0,0) );
#endif

        if (any(environmentEmission>0))
        {
            environmentEmission = clamp( environmentEmission, (lpfloat3)0, (lpfloat3)HLF_MAX );


            float3 radiance = path.GetThp() * environmentEmission;
#if RTXPT_DISCARD_NON_NEE_LIGHTING
            // Scales the accumulated radiance, NOT environmentEmission - SharcHandleMiss below needs the real value.
            radiance *= 0.0000000596;   // not 0, so the compiler doesn't compile everything out
#endif
            float specRadianceAvg = path.hasFlag(PathFlags::denoisingLayerBaseScatterDiff)?(0.0):(Average(radiance));
            AccumulatePathRadiance( workingContext, path, radiance, specRadianceAvg, path.hasFlag(PathFlags::denoisingLayerOnBranch), ShouldCollectGISecondaryRadiance(path) );
        }

#if !RTXPT_SHARC_TRAIN && MINECRAFT_DYNAMIC_LIGHTS
        // A bolt in the sky, seen off a mirror or through a pane; the cache,
        // which keeps none of it, never sees it.
        if (LightningMirrored(path, rayDir))
        {
            const float3 radiance = path.GetThp()
                * LightningAlongRay(rayOrigin, rayDir, travelled, kMaxRayTravel, path.rayCone.getSpreadAngle());
            if (any(radiance > 0.0))
                AccumulatePathRadiance(workingContext, path, radiance,
                    path.hasFlag(PathFlags::denoisingLayerBaseScatterDiff) ? 0.0 : Average(radiance),
                    path.hasFlag(PathFlags::denoisingLayerOnBranch), ShouldCollectGISecondaryRadiance(path));
        }
#endif

        SharcHandleMiss(environmentEmission);

        path.clearHit();
        path.terminate();
    }
};

#endif // MINECRAFT_HANDLE_MISS_HLSLI
