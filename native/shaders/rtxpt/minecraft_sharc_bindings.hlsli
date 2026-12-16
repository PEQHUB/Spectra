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

// RTXPT's SHaRC bindings (Bindings/SharcBindings.hlsli) at registers of
// their own, where RTXPT fetches the cache's buffers from its descriptor
// heap: the hash entries, the accumulation and the resolved radiance, and
// the training pass's path state (native/src/rtxpt/rtxpt_frame.cpp). It
// stands in for RTXPT's header, whose guard it takes, so it is included
// before PathState.hlsli, which includes that header in a library that
// trains or reads the cache. SHaRC's own options are RTXPT's.

#ifndef __SHARC_BINDINGS_HLSLI__
#define __SHARC_BINDINGS_HLSLI__

#define SHARC_MATERIAL_DEMODULATION 1
#define SHARC_SEPARATE_EMISSIVE     1
// Training resamples explicitly in SharcDepositHit, after checking the
// transfer to every prior voxel. Never resample twice inside SharcUpdateHit.
#define SHARC_ENABLE_CACHE_RESAMPLING 0
#define SHARC_RESAMPLING_DEPTH_MIN  2
#define SHARC_PROPAGATION_DEPTH     3
#define HASH_GRID_USE_NORMALS       1

#if RTXPT_SHARC_TRAIN
#define SHARC_UPDATE 1
#endif

#include "SHARC/include/SharcCommon.h"

#if RTXPT_SHARC_TRAIN
#undef SHARC_UPDATE
#endif

#if !HASH_GRID_ENABLE_64_BIT_ATOMICS
#error "SHaRC requires 64-bit atomics (shader model 6.6+); the lock buffer fallback path is not wired up."
#endif

#include "Libraries/SHaRC/SharcConstants.h"

#if RTXPT_SHARC_PATH_STATE_STRIDE != (16 * (1 + SHARC_PROPAGATION_DEPTH))
#error "RTXPT_SHARC_PATH_STATE_STRIDE (SharcConstants.h) is out of step with SHARC_PROPAGATION_DEPTH - update both."
#endif

RWStructuredBuffer<uint64_t>                        u_SharcHashEntries      : register(u90);
RWStructuredBuffer<SharcAccumulationData>           u_SharcAccumulation     : register(u91);
RWStructuredBuffer<SharcPackedData>                 u_SharcResolved         : register(u92);
// Per training thread, the propagation state its path carries from hit to
// hit (PathTracer/PathTracerSHaRC.hlsli).
RWByteAddressBuffer                                 u_SharcPathState        : register(u93);

RWByteAddressBuffer GetSharcPathStateBuffer(SharcConstants sharcConst)
{
    return u_SharcPathState;
}

SharcParameters GetSharcParameters(SharcConstants sharcConst)
{
    SharcParameters sharcParameters;

    sharcParameters.hashGridParameters.cameraPosition = sharcConst.CameraPosition.xyz;
    sharcParameters.hashGridParameters.sceneScale = sharcConst.SceneScale;
    sharcParameters.hashGridParameters.logarithmBase = SHARC_GRID_LOGARITHM_BASE;
    sharcParameters.hashGridParameters.levelBias = SHARC_GRID_LEVEL_BIAS;

    sharcParameters.hashGridData.capacity = sharcConst.EntriesNum;
    sharcParameters.hashGridData.hashEntriesBuffer = u_SharcHashEntries;

    sharcParameters.radianceScale = 1.0e3f;

    sharcParameters.accumulationBuffer = u_SharcAccumulation;
    sharcParameters.resolvedBuffer     = u_SharcResolved;

    return sharcParameters;
}

#endif // __SHARC_BINDINGS_HLSLI__
