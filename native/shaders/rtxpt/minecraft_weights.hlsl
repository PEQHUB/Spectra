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
* Modified for RADSER2: the lights' weights a light a thread, summed once.
*/

// NEE-AT's light weights: RTXPT's ComputeWeights (Libraries/LightsBaker/
// LightsBaker.hlsl) with each thread on MINECRAFT_WEIGHTS_PER_THREAD lights a
// group apart instead of LLB_LOCAL_BLOCK_SIZE in a row, and the weights' sum
// added to WeightsSum once. Each light's weight, boost and stores are the
// original's. Its groups each add their sum to WeightsSum by a compare and
// swap loop on the one address, which the groups finishing together queue
// on; here each group stores its sum, and the last group to finish adds them
// all, in the groups' order, so the sum is also the same every time.

#include "Libraries/LightsBaker/LightsBaker.hlsl"

#define MINECRAFT_WEIGHTS_THREADS 256
#define MINECRAFT_WEIGHTS_PER_THREAD 4
#define MINECRAFT_WEIGHTS_LIGHTS_PER_GROUP (MINECRAFT_WEIGHTS_THREADS * MINECRAFT_WEIGHTS_PER_THREAD)
#define MINECRAFT_WEIGHTS_MAX_GROUPS ((NEEAT_MAX_LIGHTS + MINECRAFT_WEIGHTS_LIGHTS_PER_GROUP - 1) / MINECRAFT_WEIGHTS_LIGHTS_PER_GROUP)

// Each group's sum (float bits), then how many groups have stored theirs,
// which the upload sets to 0 every frame (src/rtxpt/lights_baker.cpp).
RWBuffer<uint> u_weightPartials : register(u23);

groupshared float g_weightSums[MINECRAFT_WEIGHTS_THREADS];
groupshared bool g_weightsLastGroup;

// The group's g_weightSums summed into g_weightSums[0].
void SumGroupWeights(uint thread)
{
    GroupMemoryBarrierWithGroupSync();
    for (uint half = MINECRAFT_WEIGHTS_THREADS / 2; half > 0; half >>= 1)
    {
        if (thread < half)
            g_weightSums[thread] += g_weightSums[thread + half];
        GroupMemoryBarrierWithGroupSync();
    }
}

[numthreads(MINECRAFT_WEIGHTS_THREADS, 1, 1)]
void ComputeWeightsWide(uint group : SV_GroupID, uint thread : SV_GroupThreadID)
{
    const uint lightCount = g_controlInfo.TotalLightCount;
    const uint groupCount = (lightCount + MINECRAFT_WEIGHTS_LIGHTS_PER_GROUP - 1) / MINECRAFT_WEIGHTS_LIGHTS_PER_GROUP;
    const uint first = group * MINECRAFT_WEIGHTS_LIGHTS_PER_GROUP + thread;

    float sum = 0.0;
    for (uint k = 0; k < MINECRAFT_WEIGHTS_PER_THREAD; ++k)
    {
        const uint lightIndex = first + k * MINECRAFT_WEIGHTS_THREADS;
        if (lightIndex < lightCount)
        {
            PolymorphicLightInfoFull packedLightInfo = LoadLight(lightIndex);
            const float weight = ComputeWeight(packedLightInfo);
            float boostedWeight = 0;
            if (weight > 0)
                boostedWeight = ImportanceBooster(packedLightInfo, lightIndex, weight);
            u_lightWeightsBoost[lightIndex] = (weight > 0.0) ? max(1.0, boostedWeight / weight) : 1.0;
            u_lightWeights[g_bakerConsts.CurrentWeightsBufferOffset + lightIndex] = boostedWeight;
            sum += boostedWeight;
        }
    }
    g_weightSums[thread] = sum;
    SumGroupWeights(thread);

    // The group's sum, seen at the device's coherence point before its count.
    if (thread == 0)
    {
        uint previous;
        InterlockedExchange(u_weightPartials[group], asuint(g_weightSums[0]), previous);
        DeviceMemoryBarrier();
        uint stored;
        InterlockedAdd(u_weightPartials[MINECRAFT_WEIGHTS_MAX_GROUPS], 1u, stored);
        g_weightsLastGroup = stored + 1u == groupCount;
    }
    GroupMemoryBarrierWithGroupSync();
    if (!g_weightsLastGroup)
        return;

    // The last group: every group's sum, read where the others stored them.
    DeviceMemoryBarrier();
    float total = 0.0;
    for (uint g = thread; g < groupCount; g += MINECRAFT_WEIGHTS_THREADS)
    {
        uint bits;
        InterlockedAdd(u_weightPartials[g], 0u, bits);
        total += asfloat(bits);
    }
    g_weightSums[thread] = total;
    SumGroupWeights(thread);
    if (thread == 0)
        u_controlBuffer[0].WeightsSumUINT = asuint(asfloat(u_controlBuffer[0].WeightsSumUINT) + g_weightSums[0]);
}
