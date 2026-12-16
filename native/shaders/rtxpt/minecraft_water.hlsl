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

// The map of the water around the camera (minecraft_water.hlsli), which the
// frame's passes make before its rays read it (rtxpt/rtxpt_frame.cpp), over
// the path tracer's bindings:
// - SurveyWaterMap: a thread a column of the window, of g_Minecraft.
//   waterMap.z columns along a side about the camera, kept in the slot of
//   its world column modulo the side, so a column the window keeps as the
//   camera moves keeps its survey. A column new to its slot is surveyed at
//   once, and every column again each 64 frames, for the blocks that
//   changed. A ray down from above the build limit finds the first surface
//   there, mobs and particles aside: a water surface's top makes the column
//   open water at its height, and a second ray its depth to the first solid
//   face below, up to 64 m, and its biome water colour, the surface's tint;
//   any other surface's top is what stands there.
// - BuildWaterMediaAlongX, then BuildWaterMediaAlongZ: the water's media
//   over the window each frame, from the colours of its columns' water.
// - MeasureWaterPastWindow: each frame, the medium of the water across the
//   window's whole edge, which the water past the window goes on as.

#include "PathTracer/Config.h"
#include "minecraft_bindings.hlsli"
#include "minecraft_material.hlsli"
#include "path_tracer_bridge_minecraft.hlsli"
#include "minecraft_water.hlsli"

#define WATER_MAP_GROUP_SIZE 64

// Minecraft's build limit and floor (m).
static const float kSkyTop = 321.0;
static const float kWorldBottom = -64.0;
static const float kWaterMapDepthLimit = 64.0;

// The address of a column's water colour, at its slot.
uint64_t WaterColourAddress(uint64_t map, uint n, int2 column)
{
    return map + WaterMapColourOffset(n) + WaterMapSlotOffset(n, column) / 4u;
}

// The column's survey and its water's colour, stored at its slot.
uint4 SurveyColumn(uint64_t map, uint n, uint64_t cellAddress, int2 column)
{
    RayDesc ray;
    ray.Origin = float3(float(column.x) + 0.5, kSkyTop, float(column.y) + 0.5);
    ray.Direction = float3(0.0, -1.0, 0.0);
    ray.TMin = 0.0;
    ray.TMax = kSkyTop - kWorldBottom;
    // Every face a candidate, so a mob's or a particle's opaque one can be
    // passed; a cut-out's texel decides as for any ray. A cut-out block's
    // (leaves, plants, a lily pad) stops no wind and covers no water: the ray
    // goes on through it to the water or the solid face under it, and its
    // nearest texel is the column's top only where no water lies below,
    // which the lee is measured by. Overhanging shore trees had left mirror
    // strips under them.
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> sky;
    sky.TraceRayInline(SceneBVH, RAY_FLAG_NONE, 0x01, ray);
    float canopy = ray.TMax;
    while (sky.Proceed())
    {
        const int customIndex = int(sky.CandidateInstanceID());
        // A carved block (rtxpt/relief_surface.h) is a solid block: the ray
        // stops where it enters its solid.
        if (sky.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            float carved;
            if (ReliefCandidateHit(sky.CandidateInstanceID(), sky.CandidatePrimitiveIndex(), sky.CandidateObjectRayOrigin(),
                    sky.CandidateObjectRayDirection(), sky.RayTMin(),
                    sky.CommittedStatus() != COMMITTED_NOTHING ? sky.CommittedRayT() : ray.TMax, carved))
                sky.CommitProceduralPrimitiveHit(carved);
            continue;
        }
        if (customIndex < kEntityFrameCustomIndex
            && MinecraftAlphaTest(uint(customIndex), sky.CandidatePrimitiveIndex(), sky.CandidateTriangleBarycentrics(),
                sky.CandidateObjectRayDirection(), uint2(0u, 0u),
                sky.WorldRayOrigin() + sky.WorldRayDirection() * sky.CandidateTriangleRayT(), true))
        {
            SectionHitEntry candidateRow;
            const int quad = int(sky.CandidatePrimitiveIndex()) / 2;
            if (LoadSectionRow(t_SectionTable, customIndex, candidateRow) && quad < candidateRow.quadCount
                && (LoadMaterial(candidateRow, quad).flagsLayerAlpha & kMaterialFlagCutout) != 0u)
                canopy = min(canopy, sky.CandidateTriangleRayT());
            else
                sky.CommitNonOpaqueTriangleHit();
        }
    }

    float height = kWaterMapNoWater;
    float depth = kWorldBottom;
    uint colour = 0u;
    if (sky.CommittedStatus() != COMMITTED_NOTHING)
    {
        SectionHitEntry row;
        const int primitive = int(sky.CommittedPrimitiveIndex());
        float3 p0;
        float3 p1;
        float3 p2;
        // A section's faces wind counter-clockwise from their outside, a
        // water surface's from the air above it; sections only move. A
        // flowing surface keeps its depth negative: its waves are carried
        // along it. Anything else keeps the height of its top in place of a
        // depth, which the lee of a shore is measured by.
        int fluidKind = 0;
        depth = ray.Origin.y - min(sky.CommittedRayT(), canopy);
        const bool displacedFace = sky.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT;
        if (!displacedFace && LoadSectionRow(t_SectionTable, int(sky.CommittedInstanceID()), row) && primitive / 2 < row.quadCount
            && ((fluidKind = LoadMaterial(row, primitive / 2).fluidKind) & kMaterialFluidKindMask) == kMaterialFluidWater
            && TrianglePositions(row, primitive, p0, p1, p2) && cross(p1 - p0, p2 - p0).y > 0.0)
        {
            height = ray.Origin.y - sky.CommittedRayT();
            // The mesher tints water by its biome's water colour, white where
            // the section came without its biomes' colours.
            const uint tint = LoadMaterial(row, primitive / 2).tintColor & 0xffffffu;
            colour = tint != 0xffffffu ? tint | 0x1000000u : 0u;
            RayDesc down;
            down.Origin = float3(ray.Origin.x, height - 1.0e-3, ray.Origin.z);
            down.Direction = float3(0.0, -1.0, 0.0);
            down.TMin = 0.0;
            down.TMax = kWaterMapDepthLimit;
            // The bottom: the first solid face, past the water's own faces
            // and the plants, glass and mobs in it. Every face a candidate:
            // culling the non-opaque would no longer pass a plant, whose
            // micromap (scene/section_opacity_micromap.h) makes its solid
            // texels opaque hits, so kelp and seagrass had read as a
            // shallower floor.
            RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> bottom;
            bottom.TraceRayInline(SceneBVH, RAY_FLAG_NONE, 0x01, down);
            while (bottom.Proceed())
            {
                const int customIndex = int(bottom.CandidateInstanceID());
                if (bottom.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
                {
                    float carved;
                    if (ReliefCandidateHit(bottom.CandidateInstanceID(), bottom.CandidatePrimitiveIndex(),
                            bottom.CandidateObjectRayOrigin(), bottom.CandidateObjectRayDirection(), bottom.RayTMin(),
                            bottom.CommittedStatus() != COMMITTED_NOTHING ? bottom.CommittedRayT() : down.TMax, carved))
                        bottom.CommitProceduralPrimitiveHit(carved);
                    continue;
                }
                SectionHitEntry candidateRow;
                const int quad = int(bottom.CandidatePrimitiveIndex()) / 2;
                if (customIndex < kEntityFrameCustomIndex && LoadSectionRow(t_SectionTable, customIndex, candidateRow)
                    && quad < candidateRow.quadCount)
                {
                    const PackedMaterial material = LoadMaterial(candidateRow, quad);
                    if ((material.flagsLayerAlpha & (kMaterialFlagCutout | kMaterialFlagTranslucent)) == 0u
                        && (material.fluidKind & kMaterialFluidKindMask) == 0u)
                        bottom.CommitNonOpaqueTriangleHit();
                }
            }
            depth = bottom.CommittedStatus() != COMMITTED_NOTHING ? bottom.CommittedRayT() : kWaterMapDepthLimit;
            if ((fluidKind & kMaterialFluidFlowing) != 0)
                depth = -depth;
        }
    }
    if (sky.CommittedStatus() == COMMITTED_NOTHING && canopy < ray.TMax)
        depth = ray.Origin.y - canopy;
    const uint4 cell = uint4(asuint(column.x), asuint(column.y), asuint(height), asuint(depth));
    vk::RawBufferStore<uint4>(cellAddress, cell, 16);
    vk::RawBufferStore<uint>(WaterColourAddress(map, n, column), colour, 4);
    return cell;
}

[numthreads(WATER_MAP_GROUP_SIZE, 1, 1)]
void SurveyWaterMap(uint3 id : SV_DispatchThreadID)
{
    const uint64_t map = WaterMapAddress();
    const uint n = g_Minecraft.waterMap.z;
    if (map == 0u || id.x >= n * n)
        return;
    const int2 slot = int2(id.x % n, id.x / n);
    const int2 window = g_Minecraft.waterWindow.xy;
    const int2 column = window + ((slot - window) & int(n - 1u));
    const uint64_t cellAddress = map + uint64_t(id.x) * 16u;
    uint4 cell = vk::RawBufferLoad<uint4>(cellAddress, 16);
    const uint refresh = (uint(column.x) * 7u + uint(column.y) * 13u + uint(g_Minecraft.waterWindow.z)) & 63u;
    if (!WaterMapCellCurrent(cell, column) || refresh == 0u)
        cell = SurveyColumn(map, n, cellAddress, column);
}

// The medium of a biome water colour (sRGB-encoded, 0-1) among the frame's
// optical classes, as the camera's is picked (native/src/renderer_runtime.cpp,
// camera_water): an anchor's own class, else the classes weighted by the
// inverse fourth power of the colour's distance from each anchor.
WaterMedium WaterClassMedium(float3 colour)
{
    WaterMedium sum = (WaterMedium)0;
    float total = 0.0;
    for (uint index = 0u; index < MINECRAFT_WATER_CLASSES; ++index)
    {
        const float4 anchor = g_Minecraft.waterClasses[3u * index];
        if (!(anchor.w > 0.0))
            continue;
        const float4 absorption = g_Minecraft.waterClasses[3u * index + 1u];
        const float3 scattering = g_Minecraft.waterClasses[3u * index + 2u].rgb;
        const float3 offset = colour - anchor.rgb;
        const float distanceSquared = dot(offset, offset);
        if (distanceSquared < 1.0e-8)
        {
            WaterMedium exact;
            exact.absorption = absorption.rgb;
            exact.scattering = scattering;
            exact.g = absorption.w;
            return exact;
        }
        const float weight = 1.0 / (distanceSquared * distanceSquared);
        sum.absorption += weight * absorption.rgb;
        sum.scattering += weight * scattering;
        sum.g += weight * absorption.w;
        total += weight;
    }
    if (!(total > 0.0))
        return CameraWaterMedium();
    sum.absorption /= total;
    sum.scattering /= total;
    sum.g /= total;
    return sum;
}

// The media's grid along one line of cells (BlurWaterMedia): per cell the
// mean medium of the water it is given, absorption with the share of its
// columns it is the mean over in w, scattering with the asymmetry in w.
groupshared float4 s_WaterMediumAbsorption[MINECRAFT_WATER_MEDIUM_SIDE];
groupshared float4 s_WaterMediumScattering[MINECRAFT_WATER_MEDIUM_SIDE];

// The Gaussian a line's cells are blurred by: its deviation (cells, 8 m)
// and its reach (cells, 4 deviations), at which a lake's shore leaves a
// sixtieth of the share of water a place takes the map's medium whole from
// (minecraft_water.hlsli, kWaterMediumMapped), so the camera's water takes
// over before it ends.
static const float kWaterMediumDeviation = 2.0;
static const int kWaterMediumRadius = 8;

// Cell `cell` of the line in s_WaterMedium*, blurred along it: the mean of
// the media within kWaterMediumRadius cells, each by the Gaussian and by its
// share of water, so land is no part of it, with the Gaussian's share of
// water about it in w; stored at `address` as half floats. The line ends at
// the grid's edge. A line blurred so along x and then along z holds the 2D
// Gaussian's mean of the water's media about each cell.
void BlurWaterMedia(uint cell, uint64_t address)
{
    float4 absorption = 0.0;
    float4 scattering = 0.0;
    float kernel = 0.0;
    for (int offset = -kWaterMediumRadius; offset <= kWaterMediumRadius; ++offset)
    {
        const float k = exp(-float(offset * offset) / (2.0 * kWaterMediumDeviation * kWaterMediumDeviation));
        kernel += k;
        const int at = int(cell) + offset;
        if (at < 0 || at >= int(MINECRAFT_WATER_MEDIUM_SIDE))
            continue;
        const float4 a = s_WaterMediumAbsorption[at];
        const float w = k * a.w;
        absorption += float4(w * a.rgb, w);
        scattering += w * s_WaterMediumScattering[at];
    }
    const bool water = absorption.w > 0.0;
    const float4 meanAbsorption = water ? float4(absorption.rgb / absorption.w, absorption.w / kernel) : 0.0;
    const float4 meanScattering = water ? scattering / absorption.w : 0.0;
    vk::RawBufferStore<uint4>(address, uint4(PackHalf4(meanAbsorption), PackHalf4(meanScattering)), 16);
}

// The water's media over the window (minecraft_water.hlsli, WaterMediumAt),
// each frame after the survey: a grid MINECRAFT_WATER_MEDIUM_SIDE cells a
// side from the cell the window starts in, each cell 4 columns square,
// aligned to the world, so a place takes the same medium wherever the camera
// stands. A group a row of cells, a thread a cell: the mean medium of its
// columns' water by their colours (WaterClassMedium) and the share of its 16
// columns that hold it, blurred along x (BlurWaterMedia); then
// BuildWaterMediaAlongZ, a group a column of cells, blurs that along z.
[numthreads(MINECRAFT_WATER_MEDIUM_SIDE, 1, 1)]
void BuildWaterMediaAlongX(uint3 thread : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u)
        return;
    const uint n = g_Minecraft.waterMap.z;
    const int2 window = g_Minecraft.waterWindow.xy;
    const int2 first = (WaterMediumCorner() + int2(thread.x, group.x)) << int(MINECRAFT_WATER_MEDIUM_SHIFT);
    const uint columns = 1u << (2u * MINECRAFT_WATER_MEDIUM_SHIFT);
    WaterMedium sum = (WaterMedium)0;
    WaterMedium medium = (WaterMedium)0;
    uint last = 0u;
    uint count = 0u;
    for (uint k = 0u; k < columns; ++k)
    {
        const int2 column = first + int2(k & ((1u << MINECRAFT_WATER_MEDIUM_SHIFT) - 1u), k >> MINECRAFT_WATER_MEDIUM_SHIFT);
        const int2 local = column - window;
        if (any(local < 0) || any(local >= int(n)))
            continue;
        const uint colour = vk::RawBufferLoad<uint>(WaterColourAddress(map, n, column), 4);
        if ((colour >> 24u) != 1u)
            continue;
        if (colour != last)
        {
            medium = WaterClassMedium(RgbFromPacked(colour));
            last = colour;
        }
        sum.absorption += medium.absorption;
        sum.scattering += medium.scattering;
        sum.g += medium.g;
        ++count;
    }
    const float mean = count > 0u ? 1.0 / float(count) : 0.0;
    s_WaterMediumAbsorption[thread.x] = float4(sum.absorption * mean, float(count) / float(columns));
    s_WaterMediumScattering[thread.x] = float4(sum.scattering * mean, sum.g * mean);
    GroupMemoryBarrierWithGroupSync();
    BlurWaterMedia(thread.x, map + WaterMapMediumOffset(n, 0u)
        + uint64_t(group.x * MINECRAFT_WATER_MEDIUM_SIDE + thread.x) * 16u);
}

[numthreads(MINECRAFT_WATER_MEDIUM_SIDE, 1, 1)]
void BuildWaterMediaAlongZ(uint3 thread : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u)
        return;
    const uint n = g_Minecraft.waterMap.z;
    const uint64_t cell = uint64_t(thread.x * MINECRAFT_WATER_MEDIUM_SIDE + group.x) * 16u;
    const uint4 packed = vk::RawBufferLoad<uint4>(map + WaterMapMediumOffset(n, 0u) + cell, 16);
    s_WaterMediumAbsorption[thread.x] = UnpackHalf4(packed.xy);
    s_WaterMediumScattering[thread.x] = UnpackHalf4(packed.zw);
    GroupMemoryBarrierWithGroupSync();
    BlurWaterMedia(thread.x, map + WaterMapMediumOffset(n, 1u) + cell);
}

// The water past the map's window (minecraft_water.hlsli, WaterMediumAt),
// measured each frame after the media: one group, a thread a few of the media's
// outer cells.
#define WATER_PAST_GROUP_SIZE 256

groupshared float4 s_WaterPastAbsorption[WATER_PAST_GROUP_SIZE];
groupshared float4 s_WaterPastScattering[WATER_PAST_GROUP_SIZE];

// How much water (cells' worth) the media's outer cells hold for the medium of
// the water past the window to take theirs whole.
static const float kWaterPastCells = 4.0;

// The mean medium of the media's outer cells by the water each holds about
// it; where they hold little, the camera's biome water's.
[numthreads(WATER_PAST_GROUP_SIZE, 1, 1)]
void MeasureWaterPastWindow(uint3 id : SV_GroupThreadID)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u)
        return;
    const uint n = g_Minecraft.waterMap.z;
    const uint64_t past = map + WaterMapPastOffset(n);
    float4 absorption = 0.0;
    float4 scattering = 0.0;
    // The 4 (SIDE - 1) outer cells, going round, 2 a thread at the most.
    const uint side = MINECRAFT_WATER_MEDIUM_SIDE;
    const uint64_t grid = map + WaterMapMediumOffset(n, 1u);
    [unroll]
    for (uint i = 0u; i < 2u; ++i)
    {
        const uint k = id.x + i * WATER_PAST_GROUP_SIZE;
        if (k >= 4u * (side - 1u))
            continue;
        const uint edge = k / (side - 1u);
        const uint j = k % (side - 1u);
        const uint2 cell = edge == 0u ? uint2(j, 0u) : edge == 1u ? uint2(side - 1u, j)
            : edge == 2u ? uint2(side - 1u - j, side - 1u) : uint2(0u, side - 1u - j);
        const uint4 packed = vk::RawBufferLoad<uint4>(grid + uint64_t(cell.y * side + cell.x) * 16u, 16);
        const float4 a = UnpackHalf4(packed.xy);
        absorption += float4(a.w * a.rgb, a.w);
        scattering += a.w * UnpackHalf4(packed.zw);
    }
    s_WaterPastAbsorption[id.x] = absorption;
    s_WaterPastScattering[id.x] = scattering;
    GroupMemoryBarrierWithGroupSync();
    for (uint half_ = WATER_PAST_GROUP_SIZE / 2u; half_ > 0u; half_ >>= 1u)
    {
        if (id.x < half_)
        {
            s_WaterPastAbsorption[id.x] += s_WaterPastAbsorption[id.x + half_];
            s_WaterPastScattering[id.x] += s_WaterPastScattering[id.x + half_];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (id.x != 0u)
        return;
    const WaterMedium camera = CameraWaterMedium();
    const float water = s_WaterPastAbsorption[0].w;
    const float held = saturate(water / kWaterPastCells);
    const float3 edgeAbsorption = water > 0.0 ? s_WaterPastAbsorption[0].rgb / water : camera.absorption;
    const float4 edgeScattering = water > 0.0 ? s_WaterPastScattering[0] / water : float4(camera.scattering, camera.g);
    vk::RawBufferStore<uint4>(past, uint4(PackHalf4(float4(lerp(camera.absorption, edgeAbsorption, held), 0.0)),
        PackHalf4(float4(lerp(camera.scattering, edgeScattering.rgb, held), lerp(camera.g, edgeScattering.w, held)))), 16);
}

// The sun's or moon's light the water scatters toward the camera under it,
// at Ultra water while the camera is in water (minecraft_water.hlsli,
// WaterLightAlong): froxels of the camera's view, MINECRAFT_WATER_LIGHT_*
// columns, rows and slices, the slices even in the logarithm of their
// distance from NEAR to FAR m. The frame's passes, in order:
// - MeasureWaterSun, every frame: the body's light on a plane facing it,
//   from the sky cube the rays read (the drawn disc, spread over its
//   texels), summed over the cap the cube holds it in; and the sky's on a
//   level plane, the disc's cap left out; kept ahead of the froxels for them
//   and for every path through the water (WaterSegmentInScatter).
// - ScatterWaterLight: a thread a froxel, at a point jittered within it
//   frame by frame: the light reaching it down the body's way bent at a
//   level surface, past one shadow ray to that surface, and what the water
//   takes on the way, which it scatters toward the camera, a metre of water's
//   worth.
// - GatherWaterLight: a thread a column, summing its froxels front to back
//   under what the water takes on the camera's way, each slice's sum the
//   light the camera's ray gathers up to its far end.

static const float kWaterLightNear = MINECRAFT_WATER_LIGHT_NEAR;
static const float kWaterLightFar = MINECRAFT_WATER_LIGHT_FAR;

float WaterLightSliceStart(float slice)
{
    return kWaterLightNear * pow(kWaterLightFar / kWaterLightNear, slice / float(MINECRAFT_WATER_LIGHT_SLICES));
}

// The camera's ray through a place on its image (0-1, y down), unit: the
// pinhole of RTXPT's thin lens (PathTracerHelpers.hlsli, ComputeRayThinlens).
float3 WaterLightRay(float2 screen)
{
    const PathTracerCameraData camera = g_Const.ptConsts.camera;
    const float2 ndc = float2(2.0, -2.0) * screen + float2(-1.0, 1.0);
    return normalize(ndc.x * camera.CameraU + ndc.y * camera.CameraV + camera.CameraW);
}

groupshared float3 s_WaterSun[64];

// The lights (pre-exposed): the first 32 threads the body's on a plane
// facing it, the sky cube's radiance over an 8 x 4 grid on the cap the cube
// holds the drawn disc's light in (waterLightBody.w its cosine), each point
// its share of the cap's solid angle (a sky cube's texel is wider than the
// drawn disc, so no one direction holds its light); none while no body is
// up. The other 32 the sky's on a level plane, pi / 32 of the radiance
// along 32 directions spread by the cosine (a Fibonacci spiral over the
// disc the hemisphere projects to), none from within the body's cap.
[numthreads(64, 1, 1)]
void MeasureWaterSun(uint3 id : SV_DispatchThreadID)
{
    const float3 body = normalize(g_Minecraft.waterLightBody.xyz);
    const bool bodyUp = g_Minecraft.waterLightBody.w <= 1.0;
    const float reach = acos(clamp(g_Minecraft.waterLightBody.w, -1.0, 1.0));
    EnvMap envMap = Bridge::CreateEnvMap();
    float3 light = 0.0;
    if (id.x < 32u)
    {
        if (bodyUp)
        {
            const float3 side = normalize(abs(body.y) < 0.99 ? cross(body, float3(0.0, 1.0, 0.0)) : float3(1.0, 0.0, 0.0));
            const float3 up = cross(side, body);
            const float2 at = (float2(id.x % 8u, id.x / 8u) + 0.5) / float2(8.0, 4.0) * 2.0 - 1.0;
            const float3 way = normalize(body + reach * (at.x * side + at.y * up));
            light = envMap.EvalLocal(envMap.ToLocal(way), 0.0) * ((2.0 * reach / 8.0) * (2.0 * reach / 4.0));
        }
    }
    else
    {
        const float i = float(id.x - 32u) + 0.5;
        const float r = sqrt(i / 32.0);
        const float turn = 2.39996323 * i;
        const float3 way = float3(r * cos(turn), sqrt(saturate(1.0 - r * r)), r * sin(turn));
        if (!(bodyUp && dot(way, body) > g_Minecraft.waterLightBody.w))
            light = envMap.EvalLocal(envMap.ToLocal(way), 0.0) * (3.14159265 / 32.0);
    }
    s_WaterSun[id.x] = light;
    GroupMemoryBarrierWithGroupSync();
    for (uint half_ = 16u; half_ > 0u; half_ >>= 1u)
    {
        if ((id.x & 31u) < half_)
            s_WaterSun[id.x] += s_WaterSun[id.x + half_];
        GroupMemoryBarrierWithGroupSync();
    }
    if (id.x == 0u || id.x == 32u)
        vk::RawBufferStore<float4>(DeviceAddress(g_Minecraft.waterLight.xy) + (id.x == 0u ? 0u : 16u),
            float4(s_WaterSun[id.x], 0.0), 16);
}

uint64_t WaterLightFroxel(uint3 froxel)
{
    return DeviceAddress(g_Minecraft.waterLight.xy) + 32u
        + uint64_t((froxel.z * MINECRAFT_WATER_LIGHT_ROWS + froxel.y) * MINECRAFT_WATER_LIGHT_COLUMNS + froxel.x) * 8u;
}

// The share of light a level water surface lets through from the air at
// a cosine c to the vertical (unpolarised Fresnel).
float WaterSurfaceTransmission(float c)
{
    const float sinWater = sqrt(saturate(1.0 - c * c)) / kWaterIor;
    const float w = sqrt(saturate(1.0 - sinWater * sinWater));
    const float s = (c - kWaterIor * w) / (c + kWaterIor * w);
    const float p = (kWaterIor * c - w) / (kWaterIor * c + w);
    return 1.0 - 0.5 * (s * s + p * p);
}

// Henyey and Greenstein's phase function (1/sr) at the cosine of the angle
// scattering turns light through (as minecraft_water_light.hlsli has it).
float WaterLightPhase(float cosTurn, float g)
{
    const float denominator = max(1.0 + g * g - 2.0 * g * cosTurn, 1.0e-8);
    return (1.0 - g * g) / (4.0 * 3.14159265 * denominator * sqrt(denominator));
}

// A froxel's light: at its jittered point, under the water map's surface
// over it and above the column's bottom, the body's light comes down along
// its way bent at a level surface (Snell), 1 - F of it through and its beam
// narrowed by cos(air) / cos(water), past one shadow ray to the surface and
// what the water takes on the way; and of it the water scatters toward the
// camera, per metre,
// its scattering under the delta-Eddington scaling the camera lights take in
// the water (minecraft_water_light.hlsli, CameraLightInScatter: g^2 of it
// goes on unscattered, the rest by Henyey-Greenstein at g / (1 + g)),
// turned from going down -way to going back to the camera, -direction,
// through the angle whose cosine is dot(way, direction), by the medium of
// the water where the froxel lies (minecraft_water.hlsli, WaterMediumAt).
// None in air, in a block, under a roof or where the light leaves through a
// column that is no open water at that surface.
[numthreads(WATER_MAP_GROUP_SIZE, 1, 1)]
void ScatterWaterLight(uint3 id : SV_DispatchThreadID)
{
    const uint columns = MINECRAFT_WATER_LIGHT_COLUMNS;
    const uint rows = MINECRAFT_WATER_LIGHT_ROWS;
    if (id.x >= columns * rows * MINECRAFT_WATER_LIGHT_SLICES)
        return;
    const uint3 froxel = uint3(id.x % columns, (id.x / columns) % rows, id.x / (columns * rows));
    // The frame's point within the froxel, an R2 sequence by the frame.
    const float frame = float(g_Minecraft.waterLight.z & 1023u);
    const float3 jitter = frac(float3(0.5, 0.5, 0.5) + frame * float3(0.8191725, 0.6710436, 0.5497005));
    const float2 screen = (float2(froxel.xy) + jitter.xy) / float2(columns, rows);
    const float3 direction = WaterLightRay(screen);
    const float t = WaterLightSliceStart(float(froxel.z) + jitter.z);
    const float3 place = g_Const.ptConsts.camera.PosW + direction * t;
    float3 light = 0.0;
    const uint64_t map = WaterMapAddress();
    const float3 toBody = normalize(g_Minecraft.waterLightBody.xyz);
    if (map != 0u && toBody.y > 1.0e-3)
    {
        const uint n = g_Minecraft.waterMap.z;
        const int2 column = int2(floor(place.xz));
        const int2 local = column - g_Minecraft.waterWindow.xy;
        const uint4 cell = WaterMapCell(map, n, column);
        const float surface = asfloat(cell.z);
        if (all(local >= 0) && all(local < int(n)) && WaterMapCellCurrent(cell, column) && surface > place.y
            && surface < place.y + abs(asfloat(cell.w)) + 1.0)
        {
            const float2 across = toBody.xz / kWaterIor;
            const float3 way = float3(across.x, sqrt(saturate(1.0 - dot(across, across))), across.y);
            const float under = (surface - place.y) / way.y;
            const float3 exitPoint = place + way * under;
            const int2 exitColumn = int2(floor(exitPoint.xz));
            const int2 exitLocal = exitColumn - g_Minecraft.waterWindow.xy;
            const uint4 exitCell = WaterMapCell(map, n, exitColumn);
            if (all(exitLocal >= 0) && all(exitLocal < int(n)) && WaterMapCellCurrent(exitCell, exitColumn)
                && abs(asfloat(exitCell.z) - surface) < kWaterMapSurfaceSlack)
            {
                RayDesc ray;
                ray.Origin = place;
                ray.Direction = way;
                ray.TMin = 0.0;
                ray.TMax = under * 0.999;
                RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> shadow;
                shadow.TraceRayInline(SceneBVH, RAY_FLAG_NONE, 0x01, ray);
                while (shadow.Proceed())
                {
                    // Only a carved block (rtxpt/relief_surface.h) is left
                    // to the query: it stops the light where its solid is.
                    float carved;
                    if (shadow.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE
                        && ReliefVisibilityCandidateHit(shadow.CandidateInstanceID(), shadow.CandidatePrimitiveIndex(),
                            shadow.CandidateObjectRayOrigin(), shadow.CandidateObjectRayDirection(), shadow.RayTMin(),
                            shadow.CommittedStatus() != COMMITTED_NOTHING ? shadow.CommittedRayT() : ray.TMax, carved))
                        shadow.CommitProceduralPrimitiveHit(carved);
                }
                if (shadow.CommittedStatus() == COMMITTED_NOTHING)
                {
                    const float3 sun = vk::RawBufferLoad<float4>(DeviceAddress(g_Minecraft.waterLight.xy), 16).rgb;
                    const WaterMedium water = WaterMediumAt(place);
                    const float g = water.g;
                    light = sun * (WaterSurfaceTransmission(toBody.y) * toBody.y / way.y)
                        * exp(-water.absorption * under)
                        * water.scattering * ((1.0 - g * g) * WaterLightPhase(dot(way, direction), g / (1.0 + g)));
                }
            }
        }
    }
    vk::RawBufferStore<uint2>(WaterLightFroxel(froxel), PackHalf4(float4(light, 0.0)), 8);
}

// A column's froxels summed front to back (each slice's light per metre
// over its length), under what the water takes on the camera's way to the
// slice's middle (WaterGatheringExtinction, as the camera's segment that
// gathers it takes, in the medium of a segment out to the last slice along
// the column's middle, WaterSegmentMedium), each slice keeping the sum to
// its far end.
[numthreads(WATER_MAP_GROUP_SIZE, 1, 1)]
void GatherWaterLight(uint3 id : SV_DispatchThreadID)
{
    const uint columns = MINECRAFT_WATER_LIGHT_COLUMNS;
    const uint rows = MINECRAFT_WATER_LIGHT_ROWS;
    if (id.x >= columns * rows)
        return;
    const float2 screen = (float2(id.x % columns, id.x / columns) + 0.5) / float2(columns, rows);
    const float3 extinction = WaterGatheringExtinction(
        WaterSegmentMedium(g_Const.ptConsts.camera.PosW, WaterLightRay(screen), kWaterLightFar));
    float3 sum = 0.0;
    for (uint slice = 0u; slice < MINECRAFT_WATER_LIGHT_SLICES; ++slice)
    {
        const uint64_t address = WaterLightFroxel(uint3(id.x % columns, id.x / columns, slice));
        const float near = WaterLightSliceStart(float(slice));
        const float far = WaterLightSliceStart(float(slice) + 1.0);
        const float3 light = UnpackHalf4(vk::RawBufferLoad<uint2>(address, 8)).rgb;
        sum += light * exp(-extinction * (0.5 * (near + far))) * (far - near);
        vk::RawBufferStore<uint2>(address, PackHalf4(float4(sum, 0.0)), 8);
    }
}
