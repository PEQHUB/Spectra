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

// RTXPT's resolve of SHaRC's cache (Libraries/SHaRC/SharcResolve.hlsl)
// over the bridge's bindings: a thread an entry folds what the frame's
// training gathered into the cache's radiance and clears it for the next.
// SHaRC's constants are in the sample's (g_Const.ptConsts.sharc).
// And the cache's rescale, when the pre-exposure it holds radiance times
// moves.

#include <donut/shaders/binding_helpers.hlsli>

#include "SampleConstantBuffer.h"
#include "minecraft_sharc_bindings.hlsli"

ConstantBuffer<SampleConstants>                     g_Const                 : register(b0);
VK_PUSH_CONSTANT ConstantBuffer<SampleMiniConstants> g_MiniConst            : register(b1);

#define LINEAR_BLOCK_SIZE   256

// Each entry's radiance times the float in params1.x, its samples and frames
// kept: the ratio of the frame's pre-exposure to the one the cache holds,
// both powers of two (rtxpt/rtxpt_frame.cpp), before anything reads the
// cache. A power of two scales the half floats exactly but at either end of
// their range.
[numthreads(LINEAR_BLOCK_SIZE, 1, 1)]
void SharcRescale(in uint2 did : SV_DispatchThreadID)
{
    SharcVoxelData voxel = SharcUnpackVoxelData(u_SharcResolved[did.x]);
    const float scale = asfloat(g_MiniConst.params1.x);
#if SHARC_ENABLE_SH_ENCODING
    voxel.accumulatedRadiance.luminanceSH *= scale;
    voxel.accumulatedRadiance.chromaL0 *= scale;
#else
    voxel.accumulatedRadiance.radiance *= scale;
#endif
    u_SharcResolved[did.x] = SharcPackVoxelData(voxel.accumulatedRadiance, voxel.accumulatedSampleNum,
        voxel.accumulatedFrameNum, voxel.staleFrameNum, voxel.sampleDataExt);
}

[numthreads(LINEAR_BLOCK_SIZE, 1, 1)]
void SharcResolve(in uint2 did : SV_DispatchThreadID)
{
    SharcParameters sharcParameters = GetSharcParameters(g_Const.ptConsts.sharc);

    SharcResolveParameters resolveParameters = (SharcResolveParameters)0;
    resolveParameters.accumulationFrameNum = g_Const.ptConsts.sharc.AccumulationFrameNum;
    resolveParameters.staleFrameNumMax = g_Const.ptConsts.sharc.StaleFrameNum;
    resolveParameters.cameraPositionPrev = g_Const.ptConsts.sharc.CameraPositionPrev.xyz;

    SharcResolveEntry(did.x, sharcParameters, resolveParameters);
}
