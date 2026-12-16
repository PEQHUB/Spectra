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

// The water's surface about the camera as rays meet it (rtxpt/water_surface.h),
// made each frame before the TLAS is built, over push constants and device
// addresses alone (WaterSurfacePush, minecraft_water_surface.h):
// - WaterSurfaceColumns surveys each map column (minecraft_water.hlsl) under
//   the mesh: open, still water and its height; flowing water; or the top of
//   what is not water, which is the shore's wall where it stands above the
//   water, and how much open water lies within two columns.
// - WaterSurfaceVertices raises each vertex of a grid about the camera to its
//   columns' water and moves it with the heights of the field's longest
//   cascade, its waves from 3 m (frame/water_waves.h,
//   rtxpt/water_wave_field.h), which its half-metre steps resolve. The
//   waves go on to a wall of the shore, where they climb and fall against it,
//   not above its top; they fade to none toward flowing water and any column
//   that holds no open water, where the water's own faces take over, level
//   (minecraft_water.hlsli, WaterSurfaceHitKept); and they are the less the
//   smaller the water, a pond of a block or two lying still, and toward the
//   mesh's edge, where the water's own faces take over. And where each
//   vertex's world point was the frame before, for the surface's motion.

#include "minecraft_water_surface.h"

[[vk::push_constant]] WaterSurfacePush g_Push;

#define WATER_SURFACE_GROUP_SIZE 64

// How far (m) over the water a shore's wall may stand for the waves to climb
// it; a surface higher than that is a roof or a cliff the water may run
// under, and its water takes the waves as it does at any column that holds
// none open.
static const float kWallReach = 1.5;
// The surface height a water map column holds where the first surface the
// sky meets there is not water (minecraft_water.hlsl).
static const float kMapNoWater = -1.0e30;

uint64_t Address(uint2 words)
{
    return (uint64_t(words.y) << 32) | uint64_t(words.x);
}

// What a column about the mesh is, with its height: 0 nothing the mesh may
// stand over (no water, or the map holds none there), 1 open, still water, 2
// flowing water, 3 the top of what is not water (the height). The share of
// the 5 by 5 columns about it that are open, still water.
struct Column
{
    uint code;
    float height;
    float open;
};

// A map column's survey.
Column SurveyColumn(int2 column)
{
    Column result;
    result.code = 0u;
    result.height = 0.0;
    result.open = 0.0;
    const uint64_t map = Address(g_Push.map.xy);
    const uint n = g_Push.shape.y;
    const int2 local = column - g_Push.meshWindow.zw;
    if (map == 0u || any(local < 0) || any(local >= int(n)))
        return result;
    const int2 slot = column & int(n - 1u);
    const uint4 cell = vk::RawBufferLoad<uint4>(map + uint64_t(uint(slot.y) * n + uint(slot.x)) * 16u, 16);
    if (int(cell.x) != column.x || int(cell.y) != column.y)
        return result;
    if (asfloat(cell.z) > 0.5 * kMapNoWater)
    {
        result.code = asfloat(cell.w) >= 0.0 ? 1u : 2u;
        result.height = asfloat(cell.z);
    }
    else
    {
        result.code = 3u;
        result.height = asfloat(cell.w);
    }
    return result;
}

[numthreads(WATER_SURFACE_GROUP_SIZE, 1, 1)]
void WaterSurfaceColumns(uint3 id : SV_DispatchThreadID)
{
    const uint side = g_Push.shape.w;
    if (id.x >= side * side)
        return;
    const int2 column = g_Push.columnWindow.xy + int2(id.x % side, id.x / side);
    Column own = SurveyColumn(column);
    float open = 0.0;
    [loop]
    for (int dz = -2; dz <= 2; ++dz)
    {
        [loop]
        for (int dx = -2; dx <= 2; ++dx)
            open += SurveyColumn(column + int2(dx, dz)).code == 1u ? 1.0 : 0.0;
    }
    vk::RawBufferStore<float4>(Address(g_Push.buffers.xy) + uint64_t(id.x) * 16u,
        float4(float(own.code), own.height, open, 0.0), 16);
}

Column LoadColumn(int2 column)
{
    const uint side = g_Push.shape.w;
    const int2 local = column - g_Push.columnWindow.xy;
    Column result;
    result.code = 0u;
    result.height = 0.0;
    result.open = 0.0;
    if (any(local < 0) || any(local >= int(side)))
        return result;
    const float4 stored = vk::RawBufferLoad<float4>(Address(g_Push.buffers.xy)
        + uint64_t(uint(local.y) * side + uint(local.x)) * 16u, 16);
    result.code = uint(stored.x + 0.5);
    result.height = stored.y;
    result.open = stored.z;
    return result;
}

// The longest cascade's height at a texel of its tile, wrapping.
float HeightTexel(uint64_t heights, int2 texel)
{
    const uint n = g_Push.shape.z;
    const int2 wrapped = texel & int(n - 1u);
    return vk::RawBufferLoad<float>(heights + uint64_t(uint(wrapped.y) * n + uint(wrapped.x)) * 4u, 4);
}

// The mesh's height over xz (local to the mesh's first vertex) now and the
// frame before: the longest cascade's, bilinear between the points of its
// tile its heights are given at, this frame's and the frame before's.
float2 WaveHeights(float2 local)
{
    const float2 texel = (local + g_Push.field.xy) * (g_Push.params.z * float(g_Push.shape.z));
    const int2 corner = int2(floor(texel));
    const float2 f = texel - float2(corner);
    float2 result = 0.0;
    [unroll]
    for (uint pick = 0u; pick < 2u; ++pick)
    {
        const uint64_t heights = Address(pick == 0u ? g_Push.buffers.zw : g_Push.map.zw);
        result[pick] = lerp(lerp(HeightTexel(heights, corner), HeightTexel(heights, corner + int2(1, 0)), f.x),
            lerp(HeightTexel(heights, corner + int2(0, 1)), HeightTexel(heights, corner + int2(1, 1)), f.x), f.y);
    }
    return result;
}

[numthreads(WATER_SURFACE_GROUP_SIZE, 1, 1)]
void WaterSurfaceVertices(uint3 id : SV_DispatchThreadID)
{
    const uint quads = g_Push.shape.x;
    const uint side = quads + 1u;
    if (id.x >= side * side)
        return;
    const int2 vertex = int2(id.x % side, id.x / side);
    const float step = g_Push.params.x;
    const int2 grid = g_Push.meshWindow.xy + vertex;
    const float2 xz = float2(grid) * step;
    const float2 local = float2(vertex) * step;

    // The columns the vertex touches: the one it lies in, or the two or four
    // that meet where it lies on their boundary.
    const bool edgeX = xz.x - floor(xz.x) < 0.25 * step + 1.0e-4;
    const bool edgeZ = xz.y - floor(xz.y) < 0.25 * step + 1.0e-4;
    const int2 corner = int2(floor(xz)) - int2(edgeX ? 1 : 0, edgeZ ? 1 : 0);
    float level = 0.0;
    float open = 0.0;
    float wall = 1.0e30;
    float body = 0.0;
    [unroll]
    for (int k = 0; k < 4; ++k)
    {
        const int2 offset = int2(k & 1, k >> 1);
        if ((offset.x != 0 && !edgeX) || (offset.y != 0 && !edgeZ))
            continue;
        const Column column = LoadColumn(corner + offset);
        if (column.code == 1u)
        {
            level += column.height;
            open += 1.0;
            body += column.open;
        }
        else if (column.code == 3u)
            wall = min(wall, column.height);
    }
    // NaN where no water lies beside the vertex: its triangles are inactive
    // (Vulkan, "Acceleration Structure Build"), so the mesh is only over
    // water, and no sheet runs from the water to a floor.
    const float nothing = asfloat(0x7fc00000u);
    float3 position = nothing.xxx;
    float3 earlier = position;
    if (open > 0.0)
    {
        level /= open;
        body /= open;
        // The water's own faces take over level where the columns about the
        // vertex hold flowing water, no open water or a surface that lies no
        // higher than this water or over 1.5 m above it (a roof, or a cliff
        // the water may run under): the waves fade over the ramp toward each.
        // A wall of the shore, within that, they climb: no fade, but the
        // surface stays under its top.
        float nearest = g_Push.params.y;
        [loop]
        for (int dz = -1; dz <= 1; ++dz)
        {
            [loop]
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int2 other = int2(floor(xz)) + int2(dx, dz);
                const Column c = LoadColumn(other);
                const bool stays = c.code == 1u || (c.code == 3u && c.height > level + 0.05 && c.height < level + kWallReach);
                if (stays)
                    continue;
                const float2 outside = max(max(float2(other) - xz, xz - float2(other + 1)), 0.0);
                nearest = min(nearest, length(outside));
            }
        }
        const float span = float(quads) * step;
        const float edge = min(min(local.x, local.y), min(span - local.x, span - local.y)) - step;
        const float fade = saturate(nearest / g_Push.params.y) * saturate(edge / g_Push.params.w);
        // A pond of a block or two lies still; the fuller the 5 by 5 columns
        // about the vertex of open water, the more it moves.
        const float size = saturate((body - 2.0) / 6.0);
        const float2 rise = WaveHeights(local) * (fade * size);
        const float cap = wall < level + kWallReach ? max(wall - level - 0.02, 0.0) : 1.0e30;
        position = float3(local.x, level + min(rise.x, cap), local.y);
        earlier = float3(local.x, level + min(rise.y, cap), local.y);
    }
    vk::RawBufferStore<float3>(Address(g_Push.mesh.xy) + uint64_t(id.x) * 12u, position, 4);
    vk::RawBufferStore<float3>(Address(g_Push.mesh.zw) + uint64_t(id.x) * 12u, earlier, 4);
}
