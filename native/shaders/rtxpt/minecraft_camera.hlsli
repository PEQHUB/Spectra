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

// The camera's rays and the motion DLSS-RR takes, kept in the camera's own
// frame. The world is in absolute blocks (each section's instance sits at
// its origin), where a float's step is 1/1024 of a block from x = 8192 on.
// RTXPT's ComputeRayThinlens forms a ray's direction as (PosW + dir) - PosW,
// and its ComputeMotionVector (SampleConstantBuffer.h) projects PosW + dir *
// length through matrices that carry the camera's translation: both round
// at that step, so at x = 10000 a ray strays from its jitter by a fifth of a
// render pixel on average and up to half of one, and the motion of a
// surface a block away is off by most of a pixel. Here neither passes
// through the world's coordinates: a ray leaves the pinhole along its
// direction, and a point is projected from its offset from the camera.

#ifndef MINECRAFT_CAMERA_HLSLI
#define MINECRAFT_CAMERA_HLSLI

#include "PathTracer/PathTracerHelpers.hlsli"
#include "minecraft_bindings.hlsli"

// The camera's ray through a point of a pixel, `jitter` from its centre as
// RTXPT's pinhole places it (ComputeNonNormalizedRayDirPinhole):
// ComputeRayThinlens at the aperture and near plane of 0 the bridge's camera
// has (native/src/rtxpt/rtxpt_frame.cpp, camera), its direction normalized as
// the pinhole gives it.
Ray MinecraftCameraRay(const PathTracerCameraData camera, const uint2 pixel, const float2 jitter)
{
    Ray ray;
    ray.origin = camera.PosW;
    ray.dir = normalize(ComputeNonNormalizedRayDirPinhole(camera, pixel, jitter));
    ray.tMin = 0.0;
    ray.tMax = camera.FarZ / dot(normalize(camera.CameraW), ray.dir);
    return ray;
}

// PG §3.6.1: where a point the camera sees was in the previous frame, in
// render pixels, less where it is now (current + motion = previous), both
// unjittered, as RTXPT's ComputeMotionVector gives it, but from the point's
// offset from the camera, `toPoint`, and its own move since the previous
// frame, `toPrevious` (ShadingData::toPrevPosW). Each view's linear part (a
// w of 0) leaves its translation out, and the previous camera's place comes
// in as the camera's own move (MinecraftConstants::cameraMoved), so no
// operand is larger than the scene in view. A point at infinity, the sky's,
// moves with the camera's turn alone.
float2 MinecraftMotionVector(const float3 toPoint, const float3 toPrevious, const bool atInfinity)
{
    const float4 now = mul(float4(toPoint, 0.0), g_Const.view.matWorldToClipNoOffset);
    const float3 fromPrevious = atInfinity ? toPoint : toPoint + toPrevious + g_Minecraft.cameraMoved.xyz;
    const float4 previous = mul(float4(fromPrevious, 0.0), g_Const.previousView.matWorldToClipNoOffset);
    if (now.w <= 0.0 || previous.w <= 0.0)
        return float2(0.0, 0.0);
    return (previous.xy / previous.w - now.xy / now.w) * g_Const.view.clipToWindowScale;
}

#endif // MINECRAFT_CAMERA_HLSLI
