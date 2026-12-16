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
* Modified for RADSER2: the proxies' baseline offsets over a wide group.
*/

// NEE-AT's proxies' baseline offsets: RTXPT's ComputeProxyBaselineOffsets
// (Libraries/LightsBaker/LightsBaker.hlsl) over one group of
// MINECRAFT_SCAN_THREADS threads instead of 32. The same sum, in place: each
// block of LLB_NUM_COMPUTE_THREADS lights that ComputeProxyCounts counted
// (its proxies stored one block on, so block 0's slot counts as 0) takes the
// sum of every block's up to its own. Integers, so the offsets are the
// original's exactly. Each thread sums a run of blocks, the group scans the
// runs' totals, and each thread then writes its run's.

#include "Libraries/LightsBaker/LightsBaker.hlsl"

#define MINECRAFT_SCAN_THREADS 1024

groupshared uint g_scanRunTotals[MINECRAFT_SCAN_THREADS];

[numthreads(MINECRAFT_SCAN_THREADS, 1, 1)]
void ScanProxyBaselineOffsets(uint thread : SV_GroupThreadID)
{
    // The original's blocks: every b with b * LLB_NUM_COMPUTE_THREADS below
    // lightCount + LLB_NUM_COMPUTE_THREADS - 1.
    const uint lightCount = g_controlInfo.TotalLightCount;
    const uint blockCount = (lightCount + 2u * LLB_NUM_COMPUTE_THREADS - 2u) / LLB_NUM_COMPUTE_THREADS;
    const uint runLength = (blockCount + MINECRAFT_SCAN_THREADS - 1u) / MINECRAFT_SCAN_THREADS;
    const uint first = thread * runLength;
    const uint last = min(first + runLength, blockCount);

    uint runTotal = 0;
    for (uint block = first; block < last; ++block)
        runTotal += (block == 0u) ? 0u : u_lightSamplingProxies[block];
    g_scanRunTotals[thread] = runTotal;
    GroupMemoryBarrierWithGroupSync();

    // The runs' totals, summed up to each (Hillis-Steele).
    for (uint offset = 1u; offset < MINECRAFT_SCAN_THREADS; offset <<= 1u)
    {
        const uint earlier = (thread >= offset) ? g_scanRunTotals[thread - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        g_scanRunTotals[thread] += earlier;
        GroupMemoryBarrierWithGroupSync();
    }

    uint running = (thread > 0u) ? g_scanRunTotals[thread - 1u] : 0u;
    for (uint block = first; block < last; ++block)
    {
        running += (block == 0u) ? 0u : u_lightSamplingProxies[block];
        u_lightSamplingProxies[block] = running;
    }
}
