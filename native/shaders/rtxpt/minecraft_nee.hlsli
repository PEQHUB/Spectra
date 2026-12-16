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

// RTXPT's next event estimation (PathTracer/PathTracerNEE.hlsli) but for
// the clouds: the environment's light samples are the sky's as seen from
// the vertex taking them, through the clouds before it and, within the disc
// of the body that lights the clouds, through the clouds' shadow there
// (minecraft_clouds.hlsli, CloudedSkyAtVertex). It stands in for RTXPT's
// header, whose guard it takes; minecraft_handle_hit.hlsli includes it in
// its place.

#ifndef __PATH_TRACER_NEE_HLSLI__ // using instead of "#pragma once" due to https://github.com/microsoft/DirectXShaderCompiler/issues/3943
#define __PATH_TRACER_NEE_HLSLI__

#include "PathTracer/PathTracerTypes.hlsli"
#include "minecraft_clouds.hlsli"

// These are needed to link PolymorphicLight::EnvironmentQuadLight, which can do importance sampling for the direction, to actual environment map for sampling
float3 EnvironmentQuadLight::ToWorld(float3 localDir)  // Transform direction from local to world space.
{
    EnvMap envMap = Bridge::CreateEnvMap();
    return envMap.ToWorld(localDir);
}
//
float3 EnvironmentQuadLight::ToLocal(float3 worldDir)  // Transform direction from world to local space.
{
    EnvMap envMap = Bridge::CreateEnvMap();
    return envMap.ToLocal(worldDir);
}
//
float3 EnvironmentQuadLight::SampleLocalSpace(float3 localDir)
{
    EnvMap envMap = Bridge::CreateEnvMap();
    const float3 sky = envMap.EvalLocal(localDir, Bridge::DiffuseEnvironmentMapMIPOffset());
    return CloudedSkyAtVertex(envMap.ToWorld(localDir), sky);
}
//

// The cells of a masked emitter's triangle light (MINECRAFT_MASKED_EMITTER_LIGHT)
// from its extended record (minecraft_emitters.hlsl).
EmitterCells MaskedEmitterCells(PolymorphicLightInfoEx extended)
{
    const uint64_t block = (uint64_t(extended.PrimaryAxis) << 32) | uint64_t(extended.IesProfileIndex);
    return LoadEmitterCells(block, extended.CosConeAngleAndSoftness & MINECRAFT_MASKED_SECOND_TRIANGLE);
}

// A masked emitter's triangle light drawn where its cells glow, as
// TriangleLight::CalcSample draws a whole one: a cell by its area, then a
// point of it uniformly, at a density of 1 over the area the cells cover;
// the point gives off its cell's light, as minecraft_emitters.hlsl gives a
// triangle light its emitter's.
PolymorphicLightSample SampleMaskedEmitter(const PolymorphicLightInfoFull lightInfo, const PolymorphicLightInfoEx extended,
    const float2 random, const float3 viewerPosition)
{
    PolymorphicLightSample result = (PolymorphicLightSample)0;
    const TriangleLight light = TriangleLight::Create(lightInfo);
    const EmitterCells cells = MaskedEmitterCells(extended);
    if (cells.count == 0u || !(cells.covered > 0.0))
        return result;
    uint low = 0u;
    uint high = cells.count - 1u;
    while (low < high)
    {
        const uint middle = (low + high) / 2u;
        if (EmitterCellCumulative(cells, middle) <= random.x)
            low = middle + 1u;
        else
            high = middle;
    }
    const uint64_t cell = cells.first + uint64_t(low) * kEmitterCellBytes;
    const float before = low > 0u ? EmitterCellCumulative(cells, low - 1u) : 0.0;
    const float after = EmitterCellCumulative(cells, low);
    const float within = saturate((random.x - before) / max(after - before, 1.0e-12));
    float2 c0, c1, c2;
    EmitterCellCorners(cell, c0, c1, c2);
    const float3 weights = SampleTriangleUniform(float2(within, random.y));
    const float2 b = c0 * weights.x + c1 * weights.y + c2 * weights.z;
    // The light's edges run to the triangle's second and third corners, or
    // to its third and second where they turned its front.
    const bool swapped = (extended.CosConeAngleAndSoftness & MINECRAFT_MASKED_EDGES_SWAPPED) != 0u;
    result.Position = light.base + light.edge1 * (swapped ? b.y : b.x) + light.edge2 * (swapped ? b.x : b.y);
    result.Position = ComputeRayOrigin(result.Position, light.normal);
    result.Normal = light.normal;

    const float3 toLight = result.Position - viewerPosition;
    const float distSqr = max(FLT_EPSILON_MINI, dot(toLight, toLight));
    const float distance = sqrt(distSqr);
    const float3 dir = toLight / distance;
    const float cosTheta = dot(light.normal, -dir);
    if (cosTheta <= 0.f)
        return result;
    const float areaPdf = max(FLT_EPSILON_MINI, 1.0 / (cells.covered * light.surfaceArea));
    result.SolidAnglePdf = min(MAX_SOLID_ANGLE_PDF, pdfAtoW(areaPdf, distance, cosTheta));
    const int colour = vk::RawBufferLoad<int>(cell + 16u, 4);
    const float luminance = vk::RawBufferLoad<float>(cell + 20u, 4);
    result.Radiance = max(0.0, EmitterLightColour(colour) * (EmitterBrightness() * luminance * g_Minecraft.preExposure));
    result.LightSampleableByBSDF = true;
    return result;
}

// The flashlight's beam along a way leaving it: its soft edge from the
// frame's full-precision cosines. RTXPT holds a spot's cone in half floats,
// which have no cosine between 0.99951 and 1, so a beam narrower than 3.6
// degrees lit nothing and narrow ones moved in steps (owner, 11-06: at its
// narrowest the beam "isn't really visible"); NEE-AT holds the beam in a cone
// at least as wide, full over the whole beam (rtxpt/lights_baker.cpp), and
// this gives it its edge.
float FlashlightBeam(float3 leaving)
{
    return smoothstep(g_Minecraft.flashlightIntensity.w, g_Minecraft.flashlightPosition.w,
        dot(normalize(g_Minecraft.flashlightDirection.xyz), normalize(leaving)));
}

// LightSampler::ComputeBSDFMISForEmissiveTriangle, a masked emitter's light
// at the density SampleMaskedEmitter draws it by.
float MinecraftBSDFMISForEmissiveTriangle(const LightSampler lightSampler, const uint lightIndex, lpfloat bsdfPdf,
    const float3 viewerPosition, const float3 lightSamplePosition, const uint candidateSampleCount, const uint fullSamples)
{
    if (bsdfPdf == 0 || lightIndex == NEEAT_INVALID_LIGHT_INDEX)
        return 1;
    const PolymorphicLightInfoFull lightInfo = lightSampler.LoadLight(lightIndex);
    const TriangleLight triangleLight = TriangleLight::Create(lightInfo);
    if (all(triangleLight.radiance == 0))
        return 1;
    float covered = 1.0;
    if ((lightInfo.Base.ColorTypeAndFlags & MINECRAFT_MASKED_EMITTER_LIGHT) != 0u)
        covered = MaskedEmitterCells(lightSampler.LightsExBuffer[lightIndex]).covered;
    if (!(covered > 0.0))
        return 1;
    const float3 toLight = lightSamplePosition - viewerPosition;
    const float distSqr = max(FLT_EPSILON_MINI, dot(toLight, toLight));
    const float distance = sqrt(distSqr);
    const float cosTheta = dot(triangleLight.normal, -toLight / distance);
    float solidAnglePdf = 0.0;
    if (cosTheta > 0.f)
    {
        const float areaPdf = max(FLT_EPSILON_MINI, 1.0 / (covered * triangleLight.surfaceArea));
        solidAnglePdf = min(MAX_SOLID_ANGLE_PDF, pdfAtoW(areaPdf, distance, cosTheta));
    }
    return lightSampler.ComputeLightVsBSDF_MIS_ForBSDF(lightIndex, bsdfPdf, solidAnglePdf, candidateSampleCount, fullSamples);
}

namespace PathTracer
{
    // switch this off to compile out entire NEE codepath!
#if (PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD && PT_NEE_ENABLED) || defined(__INTELLISENSE__)

    inline float EvalSampleWeight( const LightSample lightSample, const ShadingData shadingData, const ActiveBSDF bsdf )
    {
    #if 0 // more costly version, does full BSDF - not really worth it unless special case colourful materials with colourful lights
        float3 bsdfThp = bsdf.eval(shadingData, lightSample.Direction, bsdfThpDiff, bsdfThpSpec);
        float weight = max3(bsdfThp*lightSample.Li); // used to be luminance
    #else // ignores colour but cheaper; allows us to use 8 instead of 6 candidate samples and still be a tiny bit faster
        float weight = max3(lightSample.Li) * bsdf.evalPdf(shadingData, lightSample.Direction, kUseBSDFSampling);
    #endif
        return weight;
    }
    
    // Weighted Reservoir Sampling
    // See https://pbr-book.org/4ed/Sampling_Algorithms/Reservoir_Sampling for code & basics and https://agraphicsguynotes.com/posts/understanding_the_math_behind_restir_di/ for a bit more.
    struct NEEWeightedReservoirSampler
    {
        LightSample     Candidate;        // a.k.a. 'reservoir'
        float           WeightSum;
        float           CandidateWeight;  // a.k.a. 'reservoirWeight'

        static NEEWeightedReservoirSampler make()
        {
            NEEWeightedReservoirSampler ret;
            ret.Candidate.Li    = float3(0,0,0); // this makes ret.Candidate.Valid()==false
            ret.WeightSum       = 0;
            ret.CandidateWeight = 0;
            return ret;
        }

        void Add( float randomValue, LightSample candidateSample, float candidateWeight )
        {
            // Perform Weighted Reservoir Sampling
            WeightSum += candidateWeight;
            float wrsThreshold = saturate(candidateWeight / WeightSum);
            if( randomValue < wrsThreshold )
            {
                Candidate = candidateSample;  // TODO: pack here.
                CandidateWeight = candidateWeight;
            }
        }

        float CandidateProbability()    // a.k.a. sampleProbability()
        {
            return CandidateWeight / WeightSum;
        }
    };

    // Generates a light sample from all the available lights.
    inline LightSample GenerateLightSample(const WorkingContext workingContext, const ShadingData shadingData, const ActiveBSDF bsdf, const uint candidateSampleCount, uint localCount, uint globalCount, inout UniformSampleSequenceGenerator sampleGenerator, const LightSampler lightSampler)
    {
        NEEWeightedReservoirSampler wrs = NEEWeightedReservoirSampler::make();
        
        for (uint i = 0; i < candidateSampleCount; i++ )
        {
            const bool sampleIsLocal = i >= globalCount;
            uint lightIndex = 0; float selectionPdf = 0;

            float rnd = sampleNext1D(sampleGenerator);
            if( sampleIsLocal )
                lightIndex = lightSampler.SampleLocal( rnd, selectionPdf );
            else
                lightIndex = lightSampler.SampleGlobal( rnd, selectionPdf );

            const float2 interiorSampleRnd = sampleNext2D(sampleGenerator);

#if POLYLIGHT_LIGHT_CLUSTER
#if RTXPT_SHADER_DEBUG
            const uint clusterLightIndex = lightIndex;
            // The samplers must never hand out a light inside an active cluster, nor an inactive cluster (see ComputeProxyCounts, FillTile)
            if( !LightCluster::IsDirectlySampleable(lightSampler.LightsBuffer[lightIndex]) )
                BREAKPOINT();
#endif
            LightCluster::MaybeUnwrap(lightSampler.LightsBuffer, lightIndex, selectionPdf, sampleNext1D(sampleGenerator));
#if RTXPT_SHADER_DEBUG
            if( lightIndex != clusterLightIndex && PolymorphicLight::DecodeType(lightSampler.LightsBuffer[lightIndex]) == PolymorphicLightType::kLightCluster )
                BREAKPOINT();   // clusters don't nest
#endif
#endif
            const PolymorphicLightInfoFull packedLightInfo = lightSampler.LoadLight(lightIndex);

            PolymorphicLightSample lightSample;
            if ((packedLightInfo.Base.ColorTypeAndFlags & MINECRAFT_MASKED_EMITTER_LIGHT) != 0u
                && PolymorphicLight::DecodeType(packedLightInfo) == PolymorphicLightType::kTriangle)
                lightSample = SampleMaskedEmitter( packedLightInfo, lightSampler.LightsExBuffer[lightIndex], interiorSampleRnd, shadingData.posW );
            else
                lightSample = PolymorphicLight::CalcSample( packedLightInfo, interiorSampleRnd, shadingData.posW );
#if MINECRAFT_DYNAMIC_LIGHTS
            // The frame's only shaped light is the flashlight.
            if (packedLightInfo.Base.HasLightShaping())
                lightSample.Radiance *= FlashlightBeam(shadingData.posW - lightSample.Position);
#endif

			// an example on printf-debugging specific light type
            // if( PolymorphicLight::DecodeType(packedLightInfo) == PolymorphicLightType::kEnvironmentQuad )
            // {
            //     EnvironmentQuadLight envLight = EnvironmentQuadLight::Create(packedLightInfo);
            //     DebugPrint("", envLight.NodeDim, envLight.NodeX, envLight.NodeY );
            //     DebugPrint("", lightSample.Position, lightSample.Radiance, lightSample.SolidAnglePdf);
            // }
       
            // Setup generic path light sample.
            LightSample candidateSample;
            /*candidateSample.Pdf =*/ const float pdf = lightSample.SolidAnglePdf * selectionPdf;
            candidateSample.Li = pdf > 0.f ? (lightSample.Radiance / pdf) : float3(0,0,0);
            candidateSample.SolidAnglePdf = lightSample.SolidAnglePdf;
            float3 surfToLight = lightSample.Position-shadingData.posW;
            candidateSample.Distance = length(surfToLight);
            candidateSample.Direction = surfToLight / max( candidateSample.Distance, 1e-7 );
            candidateSample.LightIndex = lightIndex;
            candidateSample.SelectionPdf = selectionPdf;
            candidateSample.LightSampleableByBSDF = lightSample.LightSampleableByBSDF;
            candidateSample.FromLocalDistribution = sampleIsLocal;
            // if( workingContext.Debug.IsDebugPixel() )
            //     workingContext.Debug.DrawLine(shadingData.posW, lightSample.Position, float3(1,0,0), float3(0,1,0) );

            // Perform Weighted Reservoir Sampling
            float wrsWeight = EvalSampleWeight( candidateSample, shadingData, bsdf );
            wrs.Add( sampleNext1D(sampleGenerator), candidateSample, wrsWeight );

            sampleGenerator.AdvanceSampleIndex(); // only needed for LD sampling, resets the dimension; NO-OP for uniform random 
        }

        LightSample pickedSample = wrs.Candidate;

#define LATE_WRS_MIS 1  // functionally identical, just faster if done after shadow test
#if !LATE_WRS_MIS
        float thisPdf, otherPdf;
        lightSampler.ComputeLightSelectionPdfs(pickedSample, localCount, globalCount, thisPdf, otherPdf);
        float wrsMIS = EvalMIS(RTXPT_NEE_MIS_HEURISTIC, 1, thisPdf, 1, otherPdf);   // these should use thisCount and otherCount which are localCount and globalCount in order matching wrs candidate source
        float thisCount = (float)(pickedSample.FromLocalDistribution)?(localCount):(globalCount);
        wrsMIS = wrsMIS / float(thisCount); // * float(candidateSampleCount); cancels with the wrs selection above
#else
        float wrsMIS = 1.0;
#endif

        pickedSample.Li *= wrsMIS / wrs.CandidateProbability(); // * candidateSampleCount; <- we'll include this in later if sample is visible

        return pickedSample;
    }

    // Computes shading surface visibility ray starting position with an offset to avoid self intersection at source, and a
    // shortening offset to avoid self-intersection at the light source end. 
    // Optimal selfIntersectionShorteningK default found empirically.
    RayDesc ComputeVisibilityRay(LightSample lightSample, const ShadingData shadingData, const float selfIntersectionShorteningK = 0.9985)
    {
        float3 surfaceShadingNormal = shadingData.N;

        // We must use **shading** normal to correctly figure out whether we're solving for BRDF or BTDF lobe (whether we want to cast the ray above or under the triangle).
        float faceSide = dot(surfaceShadingNormal, lightSample.Direction) >= 0 ? 1 : -1;

        float3 surfaceFaceNormal = shadingData.faceNCorrected * faceSide;
        float3 surfaceWorldPos = ComputeRayOrigin(shadingData.posW, surfaceFaceNormal, shadingData.PosErrorScale());

        RayDesc ret; 
        ret.Origin = surfaceWorldPos; 
        ret.Direction = lightSample.Direction; 
        ret.TMin = 0.0; 
        ret.TMax = lightSample.Distance*selfIntersectionShorteningK;
        return ret;
    }

    // A relief's visibility ray, from `exitPosW`, where its shadow ray left the
    // face's plane (ReliefShadowOccluded), to a light `distance` along
    // `direction` from the shading point at `shadingPosW`: a light in the scene
    // is aimed at from there, the sky's keeps its direction.
    RayDesc ReliefVisibilityRay(float3 exitPosW, float3 faceNormal, float posErrorScale, float3 shadingPosW,
        float3 direction, float distance, const float selfIntersectionShorteningK = 0.9985)
    {
        RayDesc ray;
        ray.Origin = ComputeRayOrigin(exitPosW, faceNormal, posErrorScale);
        ray.TMin = 0.0;
        ray.Direction = direction;
        ray.TMax = distance * selfIntersectionShorteningK;
        if (distance < kMaxSceneDistance)
        {
            const float3 along = shadingPosW + direction * distance - ray.Origin;
            const float length = sqrt(dot(along, along));
            if (length > 1.0e-6)
            {
                ray.Direction = along / length;
                ray.TMax = length * selfIntersectionShorteningK;
            }
        }
        return ray;
    }

    // This will ray cast and, if light visible, accumulate radiance properly, including doing weighted sum for 
    void ProcessLightSample(inout NEEResult accum, LightSample lightSample, uint candidateSampleCount, uint fullSamples, uint localCount, uint globalCount,
                                const ShadingData shadingData, const ActiveBSDF bsdf, const PathState preScatterPath, LightSampler lightSampler,
                                inout UniformSampleSequenceGenerator sampleGenerator, const WorkingContext workingContext)
    {
#if RTXPT_SHARC_TRAIN
        // SHaRC's cache keeps none of the camera's lights, the frame's only
        // analytic ones (rtxpt_frame.cpp): a sample of them brings nothing to
        // it, which leaves the samples an unbiased sum of the other lights. A
        // path reading the cache takes theirs live (CameraLightAtCacheVertex).
        if (!lightSample.LightSampleableByBSDF)
            return;
#endif
        bool visible = false;

        /*[branch]*/ if (lightSample.Valid())   // if sample's bad, skip; we tried casting the ray anyway but ignoring the results - didn't yield better perf
        {
            float3 reliefExitPosW;
            if (g_HitRelief.active && ReliefShadowOccluded(g_HitRelief, lightSample.Direction, reliefExitPosW))
            {
                visible = false;
            }
            else
            {
                RayDesc ray = ComputeVisibilityRay(lightSample, shadingData);
                if (g_HitRelief.active)
                    ray = ReliefVisibilityRay(reliefExitPosW, g_HitRelief.macroFaceNormal, shadingData.PosErrorScale(),
                        shadingData.posW, lightSample.Direction, lightSample.Distance);
                visible = MinecraftTraceVisibilityInline(ray, preScatterPath.rayCone);
            }
        }

        // if( workingContext.Debug.IsDebugPixel() )
        //     DebugLine( shadingData.posW, shadingData.posW+lightSample.Direction*lightSample.Distance, float4(!visible,visible,0,1.0) );

#if 0 && SER_USE_SORTING
        SER_REORDER( visible?(1):(0), 1 );
#endif

        /*[branch]*/ if (visible)
        {
            // add compute grazing angle fadeout
            float fadeOut = 1.0;
            [branch] if( shadingData.ShadowTerminatorK()>0 )
                fadeOut = ComputeLowGrazingAngleFalloff( lightSample.Direction, shadingData.GeometryNormal(), shadingData.ShadowTerminatorK(), 2.0 * shadingData.ShadowTerminatorK() );

            // Inner (WRS) MIS is essential for mixing samples from two pdf-s, one of which (Local) is mostly 0 except for the most important light sources contained by it
#if !LATE_WRS_MIS
            float wrsMIS = 1.0;
#else
            float thisPdf, otherPdf, thisCount, otherCount;
            lightSampler.ComputeLightSelectionPdfs(lightSample, localCount, globalCount, thisPdf, otherPdf, thisCount, otherCount);
            float wrsMIS = EvalMIS(RTXPT_NEE_MIS_HEURISTIC, 1, thisPdf, 1, otherPdf);   // these would normally use thisCount and otherCount which are localCount and globalCount in order matching wrs candidate source, but we've cancelled out few terms
            wrsMIS = wrsMIS / float(thisCount); // * float(candidateSampleCount); cancels with the wrs selection above
#endif

            // Outer, light sampling vs path scatter (BSDF) multiple importance sampling is also important but can be approximated which is an user setting
            float scatterPdfForDir = bsdf.evalPdf(shadingData, lightSample.Direction, kUseBSDFSampling);

#if RTXPT_USE_APPROXIMATE_MIS
            float pathMIS = lightSampler.ComputeLightVsBSDF_MIS_ForLight_Approx(lightSample, candidateSampleCount, fullSamples, scatterPdfForDir);
#else
            float pathMIS = lightSampler.ComputeLightVsBSDF_MIS_ForLight(shadingData.posW, lightSample, thisPdf, otherPdf, thisCount, otherCount, candidateSampleCount, fullSamples, scatterPdfForDir);
#endif

            // apply MIS and other multipliers to light here - reduces register pressure and computation later
            lightSample.Li *= fadeOut * wrsMIS * pathMIS / (float)fullSamples;

            // compute BSDF throughput!
            float4 bsdfThp = bsdf.eval(shadingData, lightSample.Direction);

            // compute radiance with MIS and other modifiers
            float3 radiance = bsdfThp.rgb * lightSample.Li;
            float radianceAvg = Average(radiance);
            float luminance = Luminance(radiance);
            float specAvg = bsdfThp.w * Average(lightSample.Li);

#if RTXPT_FIREFLY_FILTER && PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD  // firefly filter has cost - only enable if denoiser REALLY requires it
            if( workingContext.PtConsts.fireflyFilterThreshold != 0 )
            {
                const float pdf = lightSample.SelectionPdf * lightSample.SolidAnglePdf;
                float neeFireflyFilterK = ComputeNewScatterFireflyFilterK(preScatterPath.GetFireflyFilterK(), pdf, 1.0);
                const float ffDampening = FireflyFilterShort(radianceAvg, workingContext.PtConsts.fireflyFilterThreshold, neeFireflyFilterK);
                radiance *= ffDampening;
                // specAvg *= ffDampening; // KNOWN ERROR, intentionally not fixed: without it filtered NEE samples skew the diffuse/specular
                //                         // split toward specular, but specAvg will be removed in the future
                // luminance *= ffDampening; // luminance used for NEE feedback weight later - testing suggests it's same or better if not firefly-filtered
            }
#endif

            // apply path throughput here
            float3 preScatterThp = preScatterPath.GetThp();
            float preScatterPathThpAvg = Average(preScatterThp);
            radiance *= preScatterThp;
            specAvg *= preScatterPathThpAvg;
            luminance *= preScatterPathThpAvg;

            // accumulate radiances
            accum.AccumulateRadiance( radiance, specAvg );
            
            // sample feedback for NEE-AT if needed!
            if( lightSample.LightIndex != NEEAT_INVALID_LIGHT_INDEX && lightSampler.IsTemporalFeedbackRequired() )
            {
                // compute light weigh as in "how much we want this light" - so include path throughput, BSDF and light; 
                float feedbackWeight = luminance;

                // The sampled light even if drawn through a cluster: its pdf (cluster's / count) and boost keep its feedback on par with
                // unclustered lights; ProcessFeedbackHistoryP0 diverts it to its cluster if that is still active next frame.
                const float globalPdf = lightSample.FromLocalDistribution ? otherPdf : thisPdf;    // == SampleGlobalPDF(lightSample.LightIndex)
                lightSampler.InsertFeedbackFromNEE(lightSample.LightIndex, globalPdf, feedbackWeight, sampleNext1D(sampleGenerator));
            }
        }
    }
    
    inline NEEResult HandleNEE_MultipleSamples(const PathState preScatterPath, const ShadingData shadingData, const ActiveBSDF bsdf, 
                                            const LightSampler lightSampler, const uint fullSamples, inout UniformSampleSequenceGenerator sampleGenerator, const WorkingContext workingContext)
    {
        #ifdef RTXPT_NEE_TOTAL_CANDIDATE_SAMPLE_COUNT
        const uint candidateSampleCount = RTXPT_NEE_TOTAL_CANDIDATE_SAMPLE_COUNT;
        #else
        const uint candidateSampleCount = workingContext.PtConsts.NEECandidateSamples;
        #endif

        uint localCount, globalCount;
        lightSampler.GetCandidateSampleCounts(candidateSampleCount, localCount, globalCount);

        NEEResult result = NEEResult::empty();
        result.BSDFMISInfo.LightSamplingEnabled = true;
        result.BSDFMISInfo.LightSamplingIsSSC   = lightSampler.IsScreenSpaceCoherent;
        result.BSDFMISInfo.CandidateSamples     = candidateSampleCount;
        result.BSDFMISInfo.FullSamples          = fullSamples;

        [unroll] for (uint sampleIndex = 0; sampleIndex < fullSamples; sampleIndex++)
        {
            LightSample lightSample = GenerateLightSample(workingContext, shadingData, bsdf, candidateSampleCount, localCount, globalCount, sampleGenerator, lightSampler);

            // this computes the BSDF throughput and (if throughput>0) then casts shadow ray and handles radiance summing up & weighted averaging for 'sample distance' used by denoiser
            ProcessLightSample(result, lightSample, candidateSampleCount, fullSamples, localCount, globalCount, shadingData, bsdf, preScatterPath, lightSampler, sampleGenerator, workingContext);
        }
        
        return result;
    }
    
    inline NEEResult HandleNEE(const PathState preScatterPath,
                                    const ShadingData shadingData, const ActiveBSDF bsdf, inout UniformSampleSequenceGenerator sampleGenerator, const WorkingContext workingContext)
    {
        LightSampler lightSampler = Bridge::CreateLightSampler( preScatterPath.GetPixelPos(), preScatterPath.rayCone.getWidth(), preScatterPath.GetSceneLength() );
        SetCloudVertex(shadingData.posW);

        // There's a cost to having these as a dynamic constant so an option for production code is to hard code
        #ifdef RTXPT_NEE_FULL_SAMPLE_COUNT
        const uint fullSamples = RTXPT_NEE_FULL_SAMPLE_COUNT;
        #else
        const uint fullSamples = min(RTXPT_LIGHTING_MAX_SAMPLE_COUNT, workingContext.PtConsts.NEEFullSamples);
        #endif

        // Determine if BSDF has non-delta lobes.
        const uint lobes = bsdf.getLobes(shadingData);
        const bool hasNonDeltaLobes = ((lobes & (uint) LobeType::NonDelta) != 0);

        const bool onDominantBranch = preScatterPath.hasFlag(PathFlags::denoisingLayerOnDominantBranch);
        const bool onDenoisingLayer = preScatterPath.hasFlag(PathFlags::denoisingLayerOnPlane);

        // Check if we should apply NEE.
        bool applyNEE = hasNonDeltaLobes;
        applyNEE &= !lightSampler.IsEmpty() && fullSamples > 0;

        if (!applyNEE)
            return NEEResult::empty();

        // Check if sample from RTXDI should be applied instead of NEE.
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL && PT_USE_RESTIR_DI
        // When ReSTIR DI is handling lighting, we skip NEE; at the moment RTXDI handles only reflection; in the case of first bounce transmission we still don't attemp to use
        // NEE due to complexity, and also the future where ReSTIR DI might handle transmission.
        if (hasNonDeltaLobes && onDominantBranch && onDenoisingLayer)
        {
            NEEResult result = NEEResult::empty();
            result.BSDFMISInfo.SkipEmissiveBRDF = true;
            return result;
        }
#endif

        // in theory, using quasi-random sampling should help with picking light candidates; in practice it doesn't seem to help enough to justify the cost - even when we need to include picking sample on the light as well (see GenerateLightSample)
        // this code used to work for LD sampling in the past, leaving as a reference - you probably want to use the same stream for global and local samples this time, will make it easier
        // sampleGeneratorLightSampler = SampleGenerator::make( sgBase, SampleGeneratorEffectSeed::NextEventEstimationLightSamplerG, useLowDiscrepancyGen, globalNEESamples * workingContext.PtConsts.NEECandidateSamples );

        return HandleNEE_MultipleSamples(preScatterPath, shadingData, bsdf, lightSampler, fullSamples, sampleGenerator, workingContext);
    }
    
#else // disabled NEE!

inline NEEResult HandleNEE(const PathState preScatterPath, 
                                const ShadingData shadingData, const ActiveBSDF bsdf, const SampleGeneratorVertexBase sgBase, const WorkingContext workingContext)
{
    return NEEResult::empty();
}
#endif
 
}


#endif // __PATH_TRACER_NEE_HLSLI__
