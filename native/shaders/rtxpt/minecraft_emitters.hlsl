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
* Modified for RADSER2: Minecraft's emitters.
*/

// NEE-AT's triangle lights of Minecraft's emitters: RTXPT's
// BakeEmissiveTriangles (Libraries/LightsBaker/LightsBaker.hlsl) over the
// renderer's own lists of emitters in place of Donut's emissive geometry.
// An emitter (scene/section_hit_blob.h GpuSectionEmitter) is a quad of a
// section, and makes the two triangles the quad is traced as. Its radiance
// is the mean of what the bridge's hits on it give off
// (minecraft_emission.hlsli), pre-exposed as they are; a masked emitter's
// lights are drawn by its cells, each giving off its own
// (minecraft_nee.hlsli, SampleMaskedEmitter). The light
// index of each row's first emitter goes to u_EmitterLightBases, by which a
// hit names the light it found (path_tracer_surface_bridge_minecraft.hlsli).

#include "Libraries/LightsBaker/LightsBaker.hlsl"

#include "minecraft_constants.h"
#include "minecraft_lights.h"
#include "minecraft_scene.hlsli"

ConstantBuffer<MinecraftConstants>  g_Minecraft         : register(b2);
RWBuffer<uint>                      u_EmitterLightBases : register(u22);

#include "minecraft_emission.hlsli"

// One group per task, looping over the task's triangles.
[numthreads(LLB_BAKE_EMISSIVE_GROUP_SIZE, 1, 1)]
void BakeMinecraftEmitters(uint taskIndex : SV_GroupID, uint groupThreadID : SV_GroupThreadID)
{
    if (taskIndex >= g_bakerConsts.TriangleLightTaskCount) // group-uniform
        return;

    const MinecraftEmitterTask task = u_scratchBuffer.Load<MinecraftEmitterTask>(taskIndex * sizeof(MinecraftEmitterTask));
    if (task.TriangleIndexFrom == 0 && groupThreadID == 0)
        u_EmitterLightBases[task.Row & ~MINECRAFT_EMITTER_TASK_MERGED] = task.DestinationBufferOffset
            | ((task.Row & MINECRAFT_EMITTER_TASK_MERGED) != 0u ? MINECRAFT_EMITTER_LIGHTS_MERGED : 0u);

    const uint64_t emitters = (uint64_t(task.Emitters.y) << 32) | uint64_t(task.Emitters.x);
    for (uint triangleIdx = task.TriangleIndexFrom + groupThreadID; triangleIdx < task.TriangleIndexTo; triangleIdx += LLB_BAKE_EMISSIVE_GROUP_SIZE)
    {
        const uint subIndex = triangleIdx - task.TriangleIndexFrom;
        const SectionEmitter emitter = LoadSectionEmitter(emitters, triangleIdx / 2);

        // Corners 0, 1, 2 or 0, 2, 3, as the quad is traced.
        const uint second = triangleIdx & 1;
        const float3 p0 = emitter.centerArea.xyz + emitter.corners[0].xyz;
        const float3 p1 = emitter.centerArea.xyz + emitter.corners[1 + second].xyz;
        const float3 p2 = emitter.centerArea.xyz + emitter.corners[2 + second].xyz;

        // A triangle light shines to the side its edges' cross product
        // points to (TriangleLight::Create): the emitter's front.
        TriangleLight triLight;
        triLight.base = p0;
        triLight.edge1 = p1 - p0;
        triLight.edge2 = p2 - p0;
        const bool swapped = dot(cross(triLight.edge1, triLight.edge2), emitter.normalPower.xyz) < 0.0;
        if (swapped)
        {
            triLight.edge1 = p2 - p0;
            triLight.edge2 = p1 - p0;
        }
        // Its colour at unit luminance times its intensity over its area,
        // the mean luminance of its texels as they glow.
        const float luminance = emitter.centerArea.w > 0.0 ? emitter.normalPower.w / emitter.centerArea.w : 0.0;
        triLight.radiance = max(0.0, EmitterLightColour(emitter.material.y) * (EmitterBrightness() * luminance * g_Minecraft.preExposure));

        // From here as BakeEmissiveTriangles stores a light.
        uint lightIndex = task.DestinationBufferOffset+subIndex;
        const bool hasCluster = task.ClusterBufferOffset != NEEAT_INVALID_LIGHT_INDEX;    // small geometries get none, see LLB_CLUSTER_SKIP_TRIANGLE_COUNT
        const uint clusterIndex = hasCluster ? (task.ClusterBufferOffset + subIndex / LLB_MAX_CLUSTER_SIZE) : NEEAT_INVALID_LIGHT_INDEX;

        PolymorphicLightInfoFull lightFull = triLight.Store();
        // A masked emitter's light is drawn where its cells glow.
        if ((uint(emitter.material.x) & kMaterialFlagEmissionMasked) != 0u)
        {
            const uint64_t cells = emitters + uint64_t(uint(emitter.merge.z));
            lightFull.Base.ColorTypeAndFlags |= MINECRAFT_MASKED_EMITTER_LIGHT;
            lightFull.Extended.IesProfileIndex = uint(cells);
            lightFull.Extended.PrimaryAxis = uint(cells >> 32);
            lightFull.Extended.CosConeAngleAndSoftness = (second != 0u ? MINECRAFT_MASKED_SECOND_TRIANGLE : 0u)
                | (swapped ? MINECRAFT_MASKED_EDGES_SWAPPED : 0u);
        }
        // Untrimmed light count: ProcessClusters sets the in-cluster flag and stores the final count for the lights it flags
        const uint clusterLightCount = min( (uint)LLB_MAX_CLUSTER_SIZE, task.TriangleIndexTo - (triangleIdx - subIndex % LLB_MAX_CLUSTER_SIZE) );
        lightFull.Extended.ClusterIndexAndCount = hasCluster ? PolymorphicLightInfoEx::PackClusterIndexAndCount( clusterIndex, clusterLightCount ) : RTXPT_INVALID_LIGHT_INDEX;
        u_lightsBuffer[lightIndex] = lightFull.Base;
        u_lightsExBuffer[lightIndex] = lightFull.Extended;

        uint historicIndex = NEEAT_INVALID_LIGHT_INDEX;
        if( task.HistoricBufferOffset != NEEAT_INVALID_LIGHT_INDEX )
        {
            historicIndex = task.HistoricBufferOffset+subIndex;
            u_historyRemapPastToCurrent[historicIndex] = lightIndex;
        }

        u_historyRemapCurrentToPast[lightIndex] = historicIndex;

        // The lane with a cluster's first triangle initializes it (tasks start on cluster boundaries); ProcessClusters does the rest
        if( hasCluster && (subIndex % LLB_MAX_CLUSTER_SIZE) == 0 )
        {
            PolymorphicLightInfoFull clusterFull = (PolymorphicLightInfoFull)0;
#if POLYLIGHT_LIGHT_CLUSTER
            LightCluster cluster = (LightCluster)0;
            cluster.IndexFrom   = lightIndex;
            cluster.IndexCount  = min( (uint)LLB_MAX_CLUSTER_SIZE, task.TriangleIndexTo - triangleIdx );
            clusterFull = cluster.Store();
#else       // placeholder that keeps the light layout: never active, zero weight (see ComputeWeight), not drawn
            clusterFull.Base.ColorTypeAndFlags = uint(PolymorphicLightType::kLightCluster) << kPolymorphicLightTypeShift;
            clusterFull.Extended = PolymorphicLightInfoEx::empty();
#endif
            u_lightsBuffer[clusterIndex] = clusterFull.Base;
            u_lightsExBuffer[clusterIndex] = clusterFull.Extended;

            uint historicClusterIndex = NEEAT_INVALID_LIGHT_INDEX;
            if( task.HistoricClusterBufferOffset != NEEAT_INVALID_LIGHT_INDEX )
            {
                historicClusterIndex = task.HistoricClusterBufferOffset + (clusterIndex - task.ClusterBufferOffset);
                u_historyRemapPastToCurrent[historicClusterIndex] = clusterIndex;
            }
            u_historyRemapCurrentToPast[clusterIndex] = historicClusterIndex;
        }
    }
}
