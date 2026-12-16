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
* Modified for RADSER2: the feedback's counts, one atomic a light a wave.
*/

// NEE-AT's feedback history pass P0: RTXPT's ProcessFeedbackHistoryP0
// (Libraries/LightsBaker/LightsBaker.hlsl) without its debug views, its
// counts added as its D3D12 path adds them. Its Vulkan path adds 1 a pixel to
// the light's counter, and every pixel without feedback to the one counter
// past the lights, so the atomics queue on few addresses. Here the lanes of a
// wave holding the same light count it once: the first of them adds how many
// they are, which WaveMatch finds on D3D12 and this loop with the standard
// wave operations. Integers, so every counter ends as the original's.

#include "Libraries/LightsBaker/LightsBaker.hlsl"

[numthreads(LLB_NUM_COMPUTE_THREADS_2D, LLB_NUM_COMPUTE_THREADS_2D, 1)]
void ProcessFeedbackHistoryP0Matched(uint2 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 pixelPos = dispatchThreadID.xy;

    uint lightIndex = NEEAT_INVALID_LIGHT_INDEX;
    if (pixelPos.x < g_bakerConsts.FeedbackResolution.x && pixelPos.y < g_bakerConsts.FeedbackResolution.y)
    {
        NEEAT::FeedbackReservoir historicReservoir = NEEAT::FeedbackReservoir::make(pixelPos, u_feedbackTotalWeight, u_feedbackCandidates);
        NEEAT::MicroRng sampleGenerator = NEEAT::MicroRng::make(pixelPos, g_bakerConsts.UpdateCounter, 1);

        // Last frame's index as this frame's (or none), written back.
        uint candidateIndexHistoric = NEEAT_INVALID_LIGHT_INDEX;
        uint candidateIndex = NEEAT_INVALID_LIGHT_INDEX;
        bool candidateIsScreenSpaceCoherent = false;
        if (!historicReservoir.IsEmpty())
        {
            historicReservoir.GetCandidate(candidateIndexHistoric, candidateIsScreenSpaceCoherent);
            candidateIndex = RemapPastToCurrent(candidateIndexHistoric);
#if POLYLIGHT_LIGHT_CLUSTER
            candidateIndex = DivertToDirectlySampleable(candidateIndex, sampleGenerator);   // clusters' activity may have changed since
#endif
            historicReservoir.SetCandidate(candidateIndex, candidateIsScreenSpaceCoherent);
        }
        lightIndex = candidateIndex;
    }

    // The counter past the lights takes the pixels without feedback.
    const uint counter = min(lightIndex, g_controlInfo.TotalLightCount);
    for (;;)
    {
        const uint first = WaveReadLaneFirst(counter);
        if (first == counter)
        {
            const uint count = WaveActiveCountBits(true);
            if (WaveIsFirstLane())
                InterlockedAdd(u_perLightProxyCounters[first], count);
            break;
        }
    }
}
