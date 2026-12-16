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


// The water's surface for the bridge (path_tracer_surface_bridge_minecraft.hlsli):
// the waves of the frame's field (frame/water_waves.h, minecraft_water_waves.hlsl),
// a wind sea's FFT cascades under the wind, the same over every open water,
// which a hit reads at its place, filtered to its footprint; and the map of the water
// around the camera (minecraft_water.hlsl), which says where the water is open
// to the sky, what lies in it and how far, and what it scatters.
// Water the sky does not meet first, under a roof, in a cave or under ice, has
// no wind: it lies still.

#ifndef MINECRAFT_WATER_HLSLI
#define MINECRAFT_WATER_HLSLI

#include "minecraft_bindings.hlsli"
#include "minecraft_water_waves.h"
#include "PathTracer/Utils/NoiseAndSequences.hlsli"

// The field's image (rtxpt/water_wave_field.h): each frame's layers, its
// cascades' (minecraft_water_waves.hlsl, WaterWavesTexels: the mean slopes
// along the tile's axes over each texel, and the mean squares of the slopes
// along the wind and across it), then the gusts' (the two channels' shares),
// every level each the mean of the four texels under it; its sampler linear
// over every level and anisotropic, repeating. Read only while
// g_Minecraft.waterField.z is 1.
Texture2DArray<float4>                              t_WaterWaves            : register(t28);
SamplerState                                        s_WaterWaves            : register(s7);

// The index of refraction of water in the visible, without dispersion:
// IAPWS R9-97 gives 1.333 to 1.335 for 20 C water across 450-650 nm.
static const float kWaterIor = 1.333;

// The surface height a map column holds where the first surface the sky
// meets there is not water.
static const float kWaterMapNoWater = -1.0e30;
// How far (m) a hit may lie from its column's surveyed surface and still be
// on it: a flowing surface's slope within its column.
static const float kWaterMapSurfaceSlack = 0.75;

// How far (m) over its column's level a point of the water's surface can
// stand: the Ultra mesh's waves (water_waves.h) lift it, and a segment that
// starts on a crest is in the water still. The haze's checks had taken 5 cm
// over the level for the end of the water, so a path from a crest met none
// (owner, 11-24: "the water fog randomly cuts off").
static const float kWaterWaveReach = 1.0;

uint64_t WaterMapAddress()
{
    return DeviceAddress(g_Minecraft.waterMap.xy);
}

// The map's arrays (minecraft_water.hlsl), each column's by its slot, the
// world column modulo the map's side, each starting on 16 bytes for the
// uint4s read from it:
// - its survey, a uint4 (x, z, the surface's height and the water's depth
//   below it, negative where it flows; where the first surface the sky meets
//   is no water, kWaterMapNoWater and that surface's height);
// - the medium of the water past the window (WaterMapPastOffset), a uint4 as
//   a cell of the media's grid;
// - each column's water colour, a uint (SurveyWaterMap): the biome water
//   colour of the surface the survey found there with bit 24 set, 0 where it
//   found no water or no colour;
// - the grid of the media over the window (WaterMapMediumOffset), each frame.
uint64_t WaterMapPastOffset(uint n)
{
    return uint64_t(n) * uint64_t(n) * 16u;
}

uint64_t WaterMapColourOffset(uint n)
{
    return WaterMapPastOffset(n) + MINECRAFT_WATER_PAST_BYTES;
}

// The media over the window (minecraft_water.hlsl, BuildWaterMediaAlongX),
// a uint4 a cell, row after row: the pass along x (0), then the grid the
// rays read (1), the pass along z.
uint64_t WaterMapMediumOffset(uint n, uint pass)
{
    return WaterMapColourOffset(n) + uint64_t(n) * uint64_t(n) * 4u
        + uint64_t(pass) * uint64_t(MINECRAFT_WATER_MEDIUM_SIDE * MINECRAFT_WATER_MEDIUM_SIDE * 16u);
}

uint64_t WaterMapSlotOffset(uint n, int2 column)
{
    const int2 slot = column & int(n - 1u);
    return uint64_t(uint(slot.y) * n + uint(slot.x)) * 16u;
}

// Which of the world columns that share a slot a reach or waves entry is
// for: the column over the map's side, 16 bits along each axis.
uint WaterMapTag(int2 column, uint n)
{
    const int shift = int(firstbithigh(n));
    return (uint(column.x >> shift) & 0xffffu) | ((uint(column.y >> shift) & 0xffffu) << 16u);
}

// A column's survey at its slot.
uint4 WaterMapCell(uint64_t map, uint n, int2 column)
{
    return vk::RawBufferLoad<uint4>(map + WaterMapSlotOffset(n, column), 16);
}

bool WaterMapCellCurrent(uint4 cell, int2 column)
{
    return int(cell.x) == column.x && int(cell.y) == column.y;
}

float4 UnpackHalf4(uint2 packed)
{
    return float4(f16tof32(packed.x), f16tof32(packed.x >> 16), f16tof32(packed.y), f16tof32(packed.y >> 16));
}

uint2 PackHalf4(float4 value)
{
    const uint4 half = f32tof16(value);
    return uint2(half.x | (half.y << 16), half.z | (half.w << 16));
}

// How far (m) past the window its edge's medium gives way to that of the
// water across its whole edge (MeasureWaterPastWindow), so no stripe of the
// edge's water runs on to the horizon.
static const float kWaterPastFade = 64.0;

// The open, still water a map column holds at posW's height, within slack
// (m): flowing water lies on its own faces.
bool WaterMapOpenStill(float3 posW, float slack)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u)
        return false;
    const uint n = g_Minecraft.waterMap.z;
    const int2 column = int2(floor(posW.xz));
    const int2 local = column - g_Minecraft.waterWindow.xy;
    if (any(local < 0) || any(local >= int(n)))
        return false;
    const uint4 cell = WaterMapCell(map, n, column);
    return WaterMapCellCurrent(cell, column) && asfloat(cell.w) >= 0.0 && abs(asfloat(cell.z) - posW.y) < slack;
}

// Where the ray that met the water's surface at posW, going along rayDir,
// crosses its column's level: the place the ripples are laid. A hit on the
// surface mesh stands on a flat triangle, which differs from the waves' true
// surface by a few millimetres that change from one triangle to the next, and
// at a grazing view each millimetre moves the hit's place along the surface by
// as many centimetres, a ripple's width and more: the ripples kinked along the
// mesh's grid (owner, 11-24: "water has an obvious pattern"). The level is
// smooth, and is where the water's flat faces take the hit.
float3 WaterLevelPoint(float3 posW, float3 rayDir)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u || abs(rayDir.y) < 0.02)
        return posW;
    const uint n = g_Minecraft.waterMap.z;
    const int2 column = int2(floor(posW.xz));
    const int2 local = column - g_Minecraft.waterWindow.xy;
    if (any(local < 0) || any(local >= int(n)))
        return posW;
    const uint4 cell = WaterMapCell(map, n, column);
    const float level = asfloat(cell.z);
    if (!WaterMapCellCurrent(cell, column) || !(abs(level - posW.y) < 1.0))
        return posW;
    return posW + rayDir * ((level - posW.y) / rayDir.y);
}

bool WaterSurfacePresent()
{
    return g_Minecraft.waterSurfaceWindow.z != 0;
}

// The mesh's world origin: its first vertex.
float3 WaterSurfaceOrigin()
{
    const float step = g_Minecraft.waterSurfaceParams.x;
    return float3(float(g_Minecraft.waterSurfaceWindow.x) * step, 0.0, float(g_Minecraft.waterSurfaceWindow.y) * step);
}

// Whether posW lies over the mesh, by more than a step from its edge.
bool WaterSurfaceOver(float3 posW)
{
    const float step = g_Minecraft.waterSurfaceParams.x;
    const float2 local = (posW.xz - WaterSurfaceOrigin().xz) / step;
    const float quads = float(g_Minecraft.waterSurfaceWindow.z);
    return all(local >= 1.0) && all(local <= quads - 1.0);
}

// A hit on the mesh stands where the map holds open, still water within
// its waves' reach of the hit; elsewhere the rays pass the mesh, which lies
// level there.
bool WaterSurfaceHitKept(float3 posW)
{
    return WaterSurfaceOver(posW) && WaterMapOpenStill(posW, 1.5);
}

// A top face of still water the mesh covers: the rays meet the mesh there
// instead (WaterSurfaceHitKept, which keeps a hit over the same columns).
bool WaterSurfaceCovers(float3 posW)
{
    return WaterSurfacePresent() && WaterSurfaceOver(posW) && WaterMapOpenStill(posW, kWaterMapSurfaceSlack);
}

// A triangle of the mesh: its corners in world space, this frame and where
// each point was the frame before (rtxpt/water_surface.cpp, two a quad,
// wound counter-clockwise seen from above).
void WaterSurfaceTriangle(uint primitive, out float3 p[3], out float3 before[3])
{
    const uint quads = uint(g_Minecraft.waterSurfaceWindow.z);
    const uint quad = primitive / 2u;
    const uint side = quads + 1u;
    const uint v00 = (quad / quads) * side + quad % quads;
    const uint v01 = v00 + side;
    const uint3 corners = (primitive & 1u) == 0u ? uint3(v00, v01, v01 + 1u) : uint3(v00, v01 + 1u, v00 + 1u);
    const uint64_t now = DeviceAddress(g_Minecraft.waterSurfaceMesh.xy);
    const uint64_t last = DeviceAddress(g_Minecraft.waterSurfaceMesh.zw);
    const float3 origin = WaterSurfaceOrigin();
    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        p[k] = vk::RawBufferLoad<float3>(now + uint64_t(corners[k]) * 12u, 4) + origin;
        before[k] = vk::RawBufferLoad<float3>(last + uint64_t(corners[k]) * 12u, 4) + origin;
    }
}

// How wet a block's face is at posW just over open water beside it: a band
// over the water's surface in the column a side face looks into, or that a
// top face's nearest edge leads into, fading over the top's 40 cm from that
// edge, 15 cm deep in calm and up to 35 in a storm's wind, where the waves
// wash it; 0 else. A film of water fills a surface's pores, so it scatters
// less and reflects more sharply: the wet shore darker and glossier. 1 load.
float ShoreWetness(float3 posW, float3 faceNormal)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u || faceNormal.y < -0.5)
        return 0.0;
    float2 toward;
    float edge = 1.0;
    if (abs(faceNormal.y) < 0.5)
        toward = abs(faceNormal.x) > abs(faceNormal.z) ? float2(sign(faceNormal.x), 0.0) : float2(0.0, sign(faceNormal.z));
    else
    {
        const float2 e = frac(posW.xz) - 0.5;
        toward = abs(e.x) > abs(e.y) ? float2(sign(e.x), 0.0) : float2(0.0, sign(e.y));
        edge = saturate((max(abs(e.x), abs(e.y)) - 0.1) / 0.4);
    }
    const uint n = g_Minecraft.waterMap.z;
    const int2 column = int2(floor(posW.xz + toward * 0.5));
    const int2 local = column - g_Minecraft.waterWindow.xy;
    if (any(local < 0) || any(local >= int(n)))
        return 0.0;
    const uint4 cell = WaterMapCell(map, n, column);
    if (!WaterMapCellCurrent(cell, column) || !(asfloat(cell.z) > 0.5 * kWaterMapNoWater))
        return 0.0;
    const float above = posW.y - asfloat(cell.z);
    const float band = 0.15 + 0.2 * smoothstep(3.0, 12.0, g_Minecraft.waveWind.z);
    return above > -0.25 ? edge * (1.0 - smoothstep(0.0, band, above)) : 0.0;
}

// How far over the face (the cosine) the water's normal keeps the view and
// its mirror image (the GLSL trace's kWaveGraze, 6ea0e52e).
static const float kWaterGraze = 0.02;

// The waves' normal n on a face whose normal, toward the viewer, is face,
// bent no further than the view needs: toward the viewer where a facet would
// face away from it, which a crest in front would hide; and where it would
// mirror the view under the face, to the normal that mirrors it to that
// reflection folded back over the face, as the next wave's slope throws it
// up again. A mirror image under the face met the water again just beyond
// the hit and showed what lies under it: flat, hard-edged patches of the
// bottom's colour on the waves' far slopes, from a few metres up a sixth to
// half of the water by distance. A bend with no closed form; the GLSL
// trace's since 10-10.
float3 WaterViewNormal(float3 n, float3 face, float3 toViewer)
{
    float3 normal = dot(n, face) > 0.0 ? n : face;
    const float facing = dot(normal, toViewer);
    if (facing < kWaterGraze)
        normal = normalize(normal + (kWaterGraze - facing) * toViewer);
    const float3 reflected = reflect(-toViewer, normal);
    const float rise = dot(reflected, face);
    if (rise < kWaterGraze)
        normal = normalize(normalize(reflected + (max(-rise, kWaterGraze) - rise) * face) + toViewer);
    return normal;
}


// A pixel's footprint filters the waves over this share of its width, and the
// field's texels it reads span kWaterTexelSpan of that (the offline lab's
// filter, tools/water-lab-spectral.py): a filter of 0.45 of the width had kept
// waves of 2 to 4 pixels' length, which drew rows and columns of the pixels'
// own grid (owner, 11-24: "boxy and squarey", "an ordered grid").
static const float kWaterFilterWidth = 0.8;
static const float kWaterTexelSpan = 1.6;
// The field's texels lie at its frequencies' sample points, the image's
// texel centres half a texel on.
static const float kWaterHalfTexel = 0.5 / float(WATER_WAVE_SIZE);

// How much the water under a hit blurs what the surface's ripples do: the
// light that crosses it lands on the bottom displaced by the depth times a
// quarter of the surface's slope, a centimetre or two across a metre and a half
// of water for the ripples, so the bottom a pixel shows is a scramble of
// places, which Ray Reconstruction drew as streaks. The footprint the waves
// are filtered by grows by kWaterBottomBlur of the water's depth under the
// hit (at most kWaterBottomDepth), in quadrature.
static const float kWaterBottomBlur = 0.012;
static const float kWaterBottomDepth = 4.0;

float WaterBlurredFootprint(float3 posW, float footprint)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u)
        return footprint;
    const uint n = g_Minecraft.waterMap.z;
    const int2 column = int2(floor(posW.xz));
    const int2 local = column - g_Minecraft.waterWindow.xy;
    if (any(local < 0) || any(local >= int(n)))
        return footprint;
    const uint4 cell = WaterMapCell(map, n, column);
    if (!WaterMapCellCurrent(cell, column))
        return footprint;
    const float blur = kWaterBottomBlur * min(abs(asfloat(cell.w)), kWaterBottomDepth);
    return sqrt(footprint * footprint + blur * blur);
}

// How much open water holds the place at posW: the share of the four columns
// about it that hold open water at its height, or its own column. A column the
// map holds none of, under a roof or ice, is no open water, and the waves of the
// open water beside it fade into it over half a metre. Where the map does
// not know a column, new to its window or past it, it is open: the water goes
// on, and a column not yet surveyed is no reason for a patch of mirror.
// unknownOpen false takes those as not, for what must be water where the map
// says it is (WaterImageMove).
float WaterOpenShare(float3 posW, bool unknownOpen)
{
    const uint64_t map = WaterMapAddress();
    if (map == 0u)
        return unknownOpen ? 1.0 : 0.0;
    const uint n = g_Minecraft.waterMap.z;
    const int2 window = g_Minecraft.waterWindow.xy;
    const float2 at = posW.xz - 0.5;
    const int2 corner = int2(floor(at));
    const float2 f = at - float2(corner);
    const int2 own = int2(floor(posW.xz));
    float open = 0.0;
    bool ownOpen = false;
    [unroll]
    for (int k = 0; k < 4; ++k)
    {
        const int2 offset = int2(k & 1, k >> 1);
        const int2 column = corner + offset;
        const int2 local = column - window;
        const float weight = (offset.x != 0 ? f.x : 1.0 - f.x) * (offset.y != 0 ? f.y : 1.0 - f.y);
        bool holds = unknownOpen;
        if (all(local >= 0) && all(local < int(n)))
        {
            const uint4 cell = WaterMapCell(map, n, column);
            if (WaterMapCellCurrent(cell, column))
                holds = asfloat(cell.z) > 0.5 * kWaterMapNoWater && abs(asfloat(cell.z) - posW.y) < kWaterMapSurfaceSlack;
        }
        if (!holds)
            continue;
        open += weight;
        ownOpen = ownOpen || all(column == own);
    }
    // The own column's weight is at least a quarter.
    return ownOpen ? 1.0 : saturate(2.0 * open);
}

// The waves' mean slopes (dh/dx, dh/dz) at xz over a pixel's footprint (m)
// seen from toViewer, this frame's or the frame before's (before), and the
// variance of the slopes about that mean within the footprint along the view
// (unresolved). A pixel's footprint on level water is 1/c times as long along
// the view as across it (c the view's cosine to the face, at least 0.04), the
// round footprint the geometric mean of the two: each cascade's texels are
// read over that ellipse by the sampler's anisotropic filter (as Minecraft's
// textures are), which blurs the waves across the view and no more, so the
// water in the distance is not a moire that Ray Reconstruction warps (owner,
// 11-07: "The water waves alias and warp with DLSSD"). The waves the
// footprint averages away are not lost: their slope variance, the texels'
// mean squares less their squared means (LEAN mapping, Olano and Baker 2010,
// "LEAN Mapping", I3D), leans the facets the viewer sees (WaterLean). The
// squares are kept along the wind and across it, whose cross term the
// spreading, symmetric about the wind, makes none on average. The gusts'
// shares scale the chop and the ripples where they blow; a falling face
// (fall), whose frame is its own and not the wind's, takes none, and its
// waves from where its fall has carried them (frame/water_waves.h, shifts).
// Every pixel and every path reads the same surface, so the delta layers Ray
// Reconstruction is guided by hold still.
float2 WaterWaveSlope(float2 xz, float footprint, float3 toViewer, bool before, bool fall, out float unresolved)
{
    unresolved = 0.0;
    if (g_Minecraft.waterField.z < 0.5)
        return 0.0;
    const float c = max(abs(toViewer.y), 0.04);
    const float flatLength = length(toViewer.xz);
    const float2 along = flatLength > 1.0e-4 ? toViewer.xz / flatLength : float2(1.0, 0.0);
    const float2 across = float2(-along.y, along.x);
    // The footprint's axes (m), as long as the texels they read span.
    const float2 spanAlong = along * (footprint * rsqrt(c) * kWaterFilterWidth * kWaterTexelSpan);
    const float2 spanAcross = across * (footprint * sqrt(c) * kWaterFilterWidth * kWaterTexelSpan);
    const float2 at = xz - g_Minecraft.waterField.xy;
    const float layer = float(before ? g_Minecraft.waveLayers.y : g_Minecraft.waveLayers.x);
    float2 gusts = 1.0;
    if (!fall)
    {
        const float scale = g_Minecraft.waveGusts.z;
        gusts = t_WaterWaves.SampleGrad(s_WaterWaves,
            float3((at + g_Minecraft.waveGusts.xy) * scale + kWaterHalfTexel, layer + float(WATER_WAVE_GUST_LAYER)),
            spanAlong * scale, spanAcross * scale).xy;
    }
    const float2 wind = g_Minecraft.waveWind.xy;
    float2 slope = 0.0;
    [unroll]
    for (uint cascade = 0u; cascade < WATER_WAVE_CASCADES; ++cascade)
    {
        const float4 frame = g_Minecraft.waveCascades[cascade];
        const float4 shift = g_Minecraft.waveShifts[cascade];
        // Into the tile's axes: u = x cos + z sin, v = -x sin + z cos.
        const float2x2 into = float2x2(frame.y, frame.z, -frame.z, frame.y);
        const float2 uv = (mul(into, at) + (fall ? shift.zw : shift.xy)) * frame.x + kWaterHalfTexel;
        const float4 texel = t_WaterWaves.SampleGrad(s_WaterWaves, float3(uv, layer + float(cascade)),
            mul(into, spanAlong) * frame.x, mul(into, spanAcross) * frame.x);
        const float share = frame.w < 0.5 ? 1.0 : (frame.w < 1.5 ? gusts.x : gusts.y);
        // Out of the tile's axes.
        slope += share * mul(texel.xy, into);
        const float2 windAxis = mul(into, wind);
        const float2 viewAxis = mul(into, along);
        const float meanOn = dot(texel.xy, windAxis);
        const float meanOff = texel.y * windAxis.x - texel.x * windAxis.y;
        const float on = dot(viewAxis, windAxis);
        const float off = viewAxis.y * windAxis.x - viewAxis.x * windAxis.y;
        unresolved += share * share * (max(texel.z - meanOn * meanOn, 0.0) * on * on
            + max(texel.w - meanOff * meanOff, 0.0) * off * off);
    }
    return slope;
}

// How far the facets of the waves finer than the footprint lean toward a
// viewer seen at a cosine c from the face, given their slope variance along
// the view: the mean slope of the facets it sees, which face it more often
// than they face away (the distribution of visible normals, D(m) max(0, v.m) /
// v.n: Heitz 2014, "Understanding the Masking-Shadowing Function in
// Microfacet-Based BRDFs"). For Gaussian slopes of variance s^2 along the view
// that mean is s^2 tan(theta) while s tan(theta) is small, and tends to
// s sqrt(pi / 2) as it grows; this takes s^2 t / (1 + s t). Rougher water thus
// mirrors the sky higher up at a low view, under a lower Fresnel, and the
// shore's image shrinks.
float WaterLean(float variance, float c)
{
    const float t = sqrt(max(1.0 - c * c, 0.0)) / max(c, 0.02);
    const float s = sqrt(variance);
    return variance * t / (1.0 + s * t);
}

// The speed (m/s) a river's current carries its waves at, along its
// surface's flow (unit at its corners, WaterSurfaceFlow).
static const float kWaterCurrent = 0.28;

// How long (s) each of the flow map's two phases carries the waves along the
// current before it starts again (WaterWaveSlopes).
static const float kWaterFlowCycle = 2.0;

// The waves' mean slopes at xz (WaterWaveSlope), this frame's or the frame
// before's, carried by a river's current at velocity (m/s, east and south; 0
// on still water). A flow map's two phases
// (Vlachos 2010, "Water Flow in Portal 2", SIGGRAPH Advances in Real-Time
// Rendering): each carries the waves on along the current for kWaterFlowCycle,
// from half of it upstream of where they lie still to half of it down, and
// starts again, half a cycle after the other, and a triangle wave cross-fades
// them, the one starting again unseen. Each point's offset is bounded and goes
// as its own current, which runs on across the blocks' edges
// (WaterSurfaceFlow): a carry that grew with the clock had set every block's
// waves metres from the next's, a seam at each edge. The blend is scaled so
// that waves half correlated keep their strength. Still water, one sum;
// flowing, two.
float2 WaterWaveSlopes(float2 xz, float2 velocity, float footprint, float3 toViewer, bool before, out float unresolved)
{
    if (!any(velocity != 0.0))
        return WaterWaveSlope(xz, footprint, toViewer, before, false, unresolved);
    const float phase = frac(g_Minecraft.waterField.w / kWaterFlowCycle);
    const float share = abs(2.0 * phase - 1.0);
    const float2 first = velocity * ((phase - 0.5) * kWaterFlowCycle);
    const float2 second = velocity * ((frac(phase + 0.5) - 0.5) * kWaterFlowCycle);
    float unresolvedFirst;
    float unresolvedSecond;
    const float2 a = WaterWaveSlope(xz - first, footprint, toViewer, before, false, unresolvedFirst);
    const float2 b = WaterWaveSlope(xz - second, footprint, toViewer, before, false, unresolvedSecond);
    const float keep = rsqrt((1.0 - share) * (1.0 - share) + share * share + (1.0 - share) * share);
    unresolved = lerp(unresolvedFirst, unresolvedSecond, share);
    return (a * (1.0 - share) + b * share) * keep;
}

// The normal a still water surface's waves (slope, the waves' alone) give a
// view toward toViewer from above, as WaterShadingNormal gives a top face:
// leaned by the ripples finer than the footprint (unresolved), bent to the
// view.
float3 WaterMirrorNormal(float2 slope, float unresolved, float3 toViewer)
{
    const float c = toViewer.y;
    if (c > 0.0 && dot(toViewer.xz, toViewer.xz) > 1.0e-8)
        slope -= WaterLean(unresolved, c) * normalize(toViewer.xz);
    return WaterViewNormal(normalize(float3(-slope.x, 1.0, -slope.y)), float3(0.0, 1.0, 0.0), toViewer);
}

// What a water takes from the light through it and scatters of it: its
// absorption and scattering (1/m) and its Henyey-Greenstein phase
// function's asymmetry.
struct WaterMedium
{
    float3 absorption;
    float3 scattering;
    float g;
};

// The camera's biome water's (MinecraftConstants.waterAbsorption).
WaterMedium CameraWaterMedium()
{
    WaterMedium medium;
    medium.absorption = g_Minecraft.waterAbsorption.rgb;
    medium.scattering = g_Minecraft.waterScattering.rgb;
    medium.g = g_Minecraft.waterScattering.w;
    return medium;
}

// The world cell of the media's grid the map's window starts in.
int2 WaterMediumCorner()
{
    return g_Minecraft.waterWindow.xy >> int(MINECRAFT_WATER_MEDIUM_SHIFT);
}

// The medium of the water across the window's whole edge
// (minecraft_water.hlsl, MeasureWaterPastWindow): the water past the window
// fades into it.
WaterMedium WaterPastMedium(uint64_t map, uint n)
{
    const uint4 packed = vk::RawBufferLoad<uint4>(map + WaterMapPastOffset(n), 16);
    const float4 scattering = UnpackHalf4(packed.zw);
    WaterMedium medium;
    medium.absorption = UnpackHalf4(packed.xy).rgb;
    medium.scattering = scattering.rgb;
    medium.g = scattering.w;
    return medium;
}

// The share of water about a place (minecraft_water.hlsl, BlurWaterMedia)
// from which it takes the map's medium whole: about a lone column's. Less,
// from some 22 m past the last water the map holds to some 30 m, it fades
// to the camera's biome water's.
static const float kWaterMediumMapped = 0.002;

// The water's medium at posW, where it lies: the map's media
// (minecraft_water.hlsl, BuildWaterMediaAlongX), each cell's the mean of
// the waters about it by the colour of their biomes, bilinear between the
// four cells about posW, each by the water it holds about it, so a border
// between two biomes' waters runs as a blur 20 m wide (a tenth to nine
// tenths of the way). Where the map holds no water near, under ice or a
// roof, the camera's biome water's (CameraWaterMedium). Past the window a
// lake or sea goes on as it meets the edge, fading over kWaterPastFade into
// the medium of the water across the whole edge (WaterPastMedium), which
// also takes the place of the camera's there: the edge's own clamped out had
// run a stripe of each edge cell's water on to the horizon. The camera's had
// coloured every water in view, so every lake and sea changed at once as the
// camera crossed a biome's border (owner, 11-06: "It just suddenly changes
// how all water looks"). 4 loads, 5 past the window.
WaterMedium WaterMediumAt(float3 posW)
{
    WaterMedium fill = CameraWaterMedium();
    const uint64_t map = WaterMapAddress();
    if (map == 0u)
        return fill;
    const uint n = g_Minecraft.waterMap.z;
    const uint side = MINECRAFT_WATER_MEDIUM_SIDE;
    const float size = float(1u << MINECRAFT_WATER_MEDIUM_SHIFT);
    const float2 start = float2(WaterMediumCorner()) * size;
    const float past = length(max(start - posW.xz, 0.0) + max(posW.xz - start - float(side) * size, 0.0));
    if (past > 0.0)
        fill = WaterPastMedium(map, n);
    const float2 at = clamp(posW.xz / size - float2(WaterMediumCorner()) - 0.5, 0.0, float(side - 1u));
    const int2 corner = min(int2(floor(at)), int(side) - 2);
    const float2 f = at - float2(corner);
    const uint64_t grid = map + WaterMapMediumOffset(n, 1u);
    WaterMedium medium = (WaterMedium)0;
    float weight = 0.0;
    [unroll]
    for (int k = 0; k < 4; ++k)
    {
        const int2 cell = corner + int2(k & 1, k >> 1);
        const uint4 packed = vk::RawBufferLoad<uint4>(grid + uint64_t(uint(cell.y) * side + uint(cell.x)) * 16u, 16);
        const float4 absorption = UnpackHalf4(packed.xy);
        const float4 scattering = UnpackHalf4(packed.zw);
        const float w = ((k & 1) != 0 ? f.x : 1.0 - f.x) * ((k >> 1) != 0 ? f.y : 1.0 - f.y) * absorption.w;
        medium.absorption += w * absorption.rgb;
        medium.scattering += w * scattering.rgb;
        medium.g += w * scattering.w;
        weight += w;
    }
    if (!(weight > 0.0))
        return fill;
    // The map's own, by the water it holds about posW, and past the window
    // fading into the water's across the edge.
    const float mapped = saturate(weight / kWaterMediumMapped) * (1.0 - saturate(past / kWaterPastFade));
    medium.absorption = lerp(fill.absorption, medium.absorption / weight, mapped);
    medium.scattering = lerp(fill.scattering, medium.scattering / weight, mapped);
    medium.g = lerp(fill.g, medium.g / weight, mapped);
    return medium;
}

// How far along a segment (m) its medium is taken at the most
// (WaterSegmentMedium): the haze a segment gathers comes mostly from its
// first tens of metres.
static const float kWaterMediumReach = 16.0;

// The medium a segment of a path in water takes along all of it, from
// origin along direction for span metres: the water's at its middle, or
// kWaterMediumReach along it where it runs further (WaterMediumAt). Its
// transmittance and the light it gathers take the same medium, and so does
// the fill where it takes the build's segment back out
// (rtxpt_minecraft.hlsl, FirstHitFromVBuffer).
WaterMedium WaterSegmentMedium(float3 origin, float3 direction, float span)
{
    return WaterMediumAt(origin + direction * min(0.5 * span, kWaterMediumReach));
}

// What the water takes (1/m) from the light going on along a segment of a
// path that gathers the light the water scatters toward it. Those are the
// segments before the path's first diffuse bounce (minecraft_water_light.
// hlsli, GatherWaterInScatter), and the camera's own through the froxels
// (minecraft_water.hlsl, GatherWaterLight). It is the absorption, and the
// share of the scattering that the in-scatter's delta-Eddington scaling
// counts as scattered, (1 - g^2) of it (Joseph, Wiscombe and Weinman 1976,
// "The delta-Eddington approximation for radiative flux transfer", J.
// Atmos. Sci. 33(12)). What the in-scatter adds along such a segment, the
// water takes from the light going on along it. So the haze tends to the
// in-scatter over this extinction, not over the absorption alone, which had
// made it 1.5 times as bright in blue in the default ocean.
// Light on its way down to a place or a surface, the sun's, the sky's or a
// camera light's, still dims by the absorption alone. The water scatters it
// mostly on forward, and the share it sends back, a hundredth or two of the
// scattering, is small beside the absorption. Downwelling light dims by
// about (a + b_b) / mu0 (Gordon 1989, "Can the Lambert-Beer law be applied
// to the diffuse attenuation coefficient of ocean water?", Limnol. Oceanogr.
// 34(8)).
float3 WaterGatheringExtinction(WaterMedium water)
{
    return water.absorption + (1.0 - water.g * water.g) * water.scattering;
}

// The light the water scatters toward the camera along its ray through
// pixelPos, from it for t metres under water (minecraft_water.hlsl,
// GatherWaterLight; pre-exposed radiance): the froxels' sums, bilinear
// between the four columns about the pixel and linear in the slice's
// logarithmic distance between the sum to its near end and the sum to its
// far one, 0 nearer than the first. Past the last slice, all of it. 8 loads.
float3 WaterLightAlong(uint2 pixelPos, float t)
{
    if (g_Minecraft.waterLight.w == 0u || !(t > MINECRAFT_WATER_LIGHT_NEAR))
        return 0.0;
    const uint columns = MINECRAFT_WATER_LIGHT_COLUMNS;
    const uint rows = MINECRAFT_WATER_LIGHT_ROWS;
    const float2 screen = (float2(pixelPos) + 0.5) / float2(g_Const.ptConsts.camera.ViewportSize);
    const float2 at = clamp(screen * float2(columns, rows) - 0.5, 0.0, float2(columns, rows) - 1.0);
    const int2 corner = min(int2(floor(at)), int2(columns, rows) - 2);
    const float2 f = at - float2(corner);
    const float slices = float(MINECRAFT_WATER_LIGHT_SLICES);
    const float boundary = min(log(t / MINECRAFT_WATER_LIGHT_NEAR)
        / log(MINECRAFT_WATER_LIGHT_FAR / MINECRAFT_WATER_LIGHT_NEAR) * slices, slices);
    const uint far = min(uint(boundary), MINECRAFT_WATER_LIGHT_SLICES - 1u);
    const float along = boundary >= slices ? 1.0 : boundary - float(far);
    const uint64_t base = DeviceAddress(g_Minecraft.waterLight.xy) + 32u;
    float3 sums[2];
    [unroll]
    for (uint pick = 0u; pick < 2u; ++pick)
    {
        sums[pick] = 0.0;
        if (pick == 0u && far == 0u)
            continue;
        const uint slice = pick == 0u ? far - 1u : far;
        float3 corners[4];
        [unroll]
        for (uint k = 0u; k < 4u; ++k)
        {
            const uint2 c = uint2(corner) + uint2(k & 1u, k >> 1u);
            corners[k] = UnpackHalf4(vk::RawBufferLoad<uint2>(base + uint64_t((slice * rows + c.y) * columns + c.x) * 8u, 8)).rgb;
        }
        sums[pick] = lerp(lerp(corners[0], corners[1], f.x), lerp(corners[2], corners[3], f.x), f.y);
    }
    return lerp(sums[0], sums[1], along);
}

// Under a level water surface, the way toward light that comes down along
// -toAir (unit, upward) above it.
float3 RefractedSkyDirection(float3 toAir)
{
    const float2 across = toAir.xz / kWaterIor;
    return float3(across.x, sqrt(saturate(1.0 - dot(across, across))), across.y);
}

// Henyey and Greenstein's phase function (1/sr) at the cosine of the angle
// scattering turns light through.
float HenyeyGreenstein(float cosTurn, float g)
{
    const float denominator = max(1.0 + g * g - 2.0 * g * cosTurn, 1.0e-8);
    return (1.0 - g * g) / (4.0 * 3.141592653589793 * denominator * sqrt(denominator));
}

// The share of light a level water surface lets through from air at cosine
// cosAir to the vertical (unpolarised Fresnel).
float WaterAirTransmission(float cosAir)
{
    const float c = saturate(cosAir);
    const float sinWater = sqrt(saturate(1.0 - c * c)) / kWaterIor;
    const float w = sqrt(saturate(1.0 - sinWater * sinWater));
    const float s = (c - kWaterIor * w) / (c + kWaterIor * w);
    const float p = (kWaterIor * c - w) / (kWaterIor * c + w);
    return 1.0 - 0.5 * (s * s + p * p);
}

// The sun's or moon's light and the sky's that the water scatters once toward
// a path along a segment of it in the water, from origin along direction for
// span metres, per unit of the path's throughput at the segment's start,
// pre-exposed (minecraft_water.hlsl, MeasureWaterSun). Shared by the path
// tracer (minecraft_water_light.hlsli, GatherWaterInScatter) and the particle
// sheets pass (minecraft_particle_sheets.hlsl, FoggedSheet).
float3 WaterSegmentInScatter(float3 origin, float3 direction, float span, bool sunByFroxels, WaterMedium water)
{
    const uint64_t lights = DeviceAddress(g_Minecraft.waterLight.xy);
    const uint64_t map = WaterMapAddress();
    const float3 scattering = water.scattering;
    if ((g_Minecraft.waterLight.x | g_Minecraft.waterLight.y) == 0u || map == 0u || !(span > 0.0)
        || !any(scattering > 0.0))
        return 0.0;
    const uint n = g_Minecraft.waterMap.z;
    const int2 column = int2(floor(origin.xz));
    const int2 local = column - g_Minecraft.waterWindow.xy;
    float depth = 0.0;
    if (all(local >= 0) && all(local < int(n)))
    {
        const uint4 cell = WaterMapCell(map, n, column);
        const float surface = asfloat(cell.z);
        if (!WaterMapCellCurrent(cell, column) || !(surface > origin.y - kWaterWaveReach)
            || !(surface < origin.y + abs(asfloat(cell.w)) + 1.0))
            return 0.0;
        depth = max(surface - origin.y, 0.0);
    }
    if (direction.y > 0.0)
        span = min(span, depth / direction.y);
    const float3 absorption = water.absorption;
    const float3 extinction = WaterGatheringExtinction(water);
    const float g = water.g;
    const float forward = g / (1.0 + g);
    // The segment's sum of exp(-(absorption f z + extinction t)) over its length.
    const float3 skyK = extinction - absorption * (1.2 * direction.y);
    const float3 skyAlong = select(abs(skyK * span) < 1.0e-4, span.xxx, (1.0 - exp(-skyK * span)) / skyK);
    float3 light = vk::RawBufferLoad<float4>(lights + 16u, 16).rgb * 0.93 * exp(-absorption * 1.2 * depth) * skyAlong
        * (0.5 * saturate(1.0 + forward * direction.y) / 3.141592653589793);
    const float3 toBody = normalize(g_Minecraft.waterLightBody.xyz);
    if (!sunByFroxels && g_Minecraft.waterLightBody.w <= 1.0 && toBody.y > 1.0e-3)
    {
        const float3 way = RefractedSkyDirection(toBody);
        const float f = 1.0 / way.y;
        const float3 sunK = extinction - absorption * (f * direction.y);
        const float3 sunAlong = select(abs(sunK * span) < 1.0e-4, span.xxx, (1.0 - exp(-sunK * span)) / sunK);
        light += vk::RawBufferLoad<float4>(lights, 16).rgb
            * (WaterAirTransmission(toBody.y) * toBody.y / way.y)
            * exp(-absorption * f * depth) * sunAlong * HenyeyGreenstein(dot(way, direction), forward);
    }
    // A lightning flash's, each of its lights as the body's, toward the
    // surface over the segment's start; none while nothing flashes.
    const float3 over = float3(origin.x, origin.y + depth, origin.z);
    const uint flashLights = g_Minecraft.boltCounts.x;
    for (uint i = 0u; i < flashLights; ++i)
    {
        const float3 to = g_Minecraft.boltLights[i].xyz - over;
        const float squared = dot(to, to);
        if (!(squared > 0.0))
            continue;
        const float3 toAir = to / sqrt(squared);
        if (!(toAir.y > 1.0e-3))
            continue;
        const float3 way = RefractedSkyDirection(toAir);
        const float f = 1.0 / way.y;
        const float3 flashK = extinction - absorption * (f * direction.y);
        const float3 flashAlong = select(abs(flashK * span) < 1.0e-4, span.xxx, (1.0 - exp(-flashK * span)) / flashK);
        light += g_Minecraft.boltColour.rgb * (g_Minecraft.boltLights[i].w / max(squared, 1.0))
            * (WaterAirTransmission(toAir.y) * toAir.y / way.y)
            * exp(-absorption * f * depth) * flashAlong * HenyeyGreenstein(dot(way, direction), forward);
    }
    return light * scattering * (1.0 - g * g);
}

// The sun's and the sky's light the water scatters once toward a path along a
// segment of it in the water, as WaterSegmentInScatter gives it: on the
// camera's own segment at Ultra, while the camera is in water, the sun's from
// the froxels the frame made (minecraft_water.hlsl, ScatterWaterLight), which
// its shadow rays shade. It holds no noise.
float3 WaterHaze(uint2 pixelPos, float3 origin, float3 direction, float span, bool cameraSegment, WaterMedium water)
{
    const bool sunByFroxels = cameraSegment && g_Minecraft.waterLight.w != 0u;
    const float3 froxels = sunByFroxels ? WaterLightAlong(pixelPos, span) : 0.0.xxx;
    return froxels + WaterSegmentInScatter(origin, direction, span, sunByFroxels, water);
}

// Same ownership and height test as world_rt_weather.glsl. Unknown, snow,
// dry and covered columns cannot receive liquid impacts or wet a surface.
bool RainColumn(float3 p, out float roof)
{
    roof = 0.0;
    const uint64_t map = DeviceAddress(g_Minecraft.rainMap.xy);
    const int2 block = int2(floor(p.xz));
    const int2 chunk = block >> 4;
    if (map == 0 || any(chunk < g_Minecraft.rainBounds.xy) || any(chunk > g_Minecraft.rainBounds.zw))
        return false;
    const uint slot = uint(chunk.y & 127) * 128u + uint(chunk.x & 127);
    const uint tag = (uint(chunk.x >> 7) & 65535u) | (uint(chunk.y >> 7) << 16);
    // world_rt_precipitation.cpp: 256 uint columns and 16 uint4 covers per slot,
    // followed by the chunk covers whose last word names the occupant.
    const uint chunks = 128u * 128u * (1024u + 256u);
    if (vk::RawBufferLoad<uint>(map + chunks + slot * 16u + 12u, 4) != tag)
        return false;
    const uint index = slot * 256u + uint(block.y & 15) * 16u + uint(block.x & 15);
    const uint record = vk::RawBufferLoad<uint>(map + index * 4u, 4);
    roof = float(int(record & 4095u) - 2048);
    const int snow = int((record >> 12u) & 16383u) - 8192;
    return (record >> 26u) == 1u && max(p.y, roof) < float(snow);
}

bool ReceivesRain(float3 p)
{
    float roof;
    return RainColumn(p, roof) && p.y >= roof - 0.5;
}

// Wetness falls over the outer half block on the exposed side of a
// shelter. Use distance to the nearest dry cell's rectangle, in metres.
// The diagonal matters only when both adjacent sides are open. This
// keeps the same distance on both sides of a seam at a roof corner.
float RainFilm(float3 p)
{
    if (!ReceivesRain(p))
        return 0.0;
    const float2 local = frac(p.xz) - 0.5;
    const float2 edge = 0.5 - abs(local);
    const float3 dx = float3(sign(local.x), 0.0, 0.0);
    const float3 dz = float3(0.0, 0.0, sign(local.y));
    const float x = ReceivesRain(p + dx) ? 0.5 : edge.x;
    const float z = ReceivesRain(p + dz) ? 0.5 : edge.y;
    float distanceToShelter = min(x, z);
    if (distanceToShelter == 0.5 && dot(edge, edge) < 0.25 && !ReceivesRain(p + dx + dz))
        distanceToShelter = length(edge);
    return smoothstep(0.0, 0.5, distanceToShelter);
}

// An event belongs to a fixed slant column and a clock interval. At height
// y, the plane coordinates of a falling drop are xz + slope * (y - 63).
// ProjectRain and WaterRainRings invert the same flight equation, including
// at negative coordinates and across the clock's hourly wrap.
static const float kRainCell = 0.32;
static const float kRainPitch = 4.0;
static const float kRainPeriod = 0.625;
static const float kRainSpeed = kRainPitch / kRainPeriod;

float2 RainPlane(float3 p)
{
    return p.xz + g_Minecraft.rainTilt.xy * (p.y - 63.0);
}

uint RainSeed(int2 id)
{
    return Hash32Combine(Hash32(uint(id.x)), uint(id.y));
}

float RainClock(uint seed, float height)
{
    return g_Minecraft.rainInfo.x / kRainPeriod + (height - 63.0) / kRainPitch + float(seed & 65535u) / 65536.0;
}

uint RainEvent(uint seed, int tick)
{
    const int cycle = 5760; // 3600 s / 0.625 s
    return Hash32(Hash32Combine(seed, uint((tick % cycle + cycle) % cycle)));
}

float2 RainOffset(uint eventId)
{
    return (float2((eventId >> 10) & 2047u, eventId >> 21) + 0.5) / 2048.0;
}

float RainProbability()
{
    return 1.0 - exp(-0.15 * asfloat(g_Minecraft.rainMap.w));
}

float RainDiameter(uint eventId)
{
    // Conditional exponential tail of the Marshall-Palmer distribution (mm).
    const float rate = max(asfloat(g_Minecraft.rainMap.w), 0.01);
    const float u = float(Hash32(eventId) & 65535u) / 65536.0;
    return 0.001 * min(1.4 - log(1.0 - u) / (4.1 * pow(rate, -0.21)), 5.5);
}

// Impact, rebound and outward wave packet. For deep water the group speed
// d(omega)/dk follows omega^2 = g k + sigma/rho k^3 (Lamb, Hydrodynamics,
// capillary waves). Use phase speed for the crests and group speed for
// the envelope. Unresolved slopes join the water's existing variance.
float2 WaterRainRings(float3 posW, float footprint, out float folded)
{
    folded = 0.0;
    if (g_Minecraft.rainMap.w == 0u || !ReceivesRain(posW))
        return 0.0;
    const float probability = RainProbability();
    const float2 resolved = 1.0 - smoothstep(float2(0.014, 0.006), float2(0.064, 0.026), footprint.xx);
    folded = probability * dot(1.0 - resolved * resolved, float2(0.00065, 0.0012));
    if (resolved.x <= 0.0)
        return 0.0;

    const float2 at = RainPlane(posW) / kRainCell;
    const int2 base = int2(floor(at));
    float2 slope = 0.0;
    // A packet travels < 0.12 m in its lifetime. Its 3-sigma envelope
    // fits inside the remaining 0.20 m, so the neighbours cover the support.
    [loop]
    for (int j = 0; j < 9; ++j)
    {
        const int2 id = base + int2(j % 3, j / 3) - 1;
        const uint seed = RainSeed(id);
        const float clock = RainClock(seed, posW.y);
        const uint eventId = RainEvent(seed, int(floor(clock)));
        if (float(eventId & 1023u) >= 1024.0 * probability)
            continue;
        const float age = frac(clock) * kRainPeriod;
        const float2 delta = (at - float2(id) - RainOffset(eventId)) * kRainCell;
        const float d = length(delta);
        if (d > 0.18 * age + 0.15 || d < 1e-5)
            continue;
        const float3 centre = posW - float3(delta.x, 0.0, delta.y);
        if (any(int2(floor(posW.xz)) != int2(floor(centre.xz)))
            && (!ReceivesRain(centre) || !WaterMapOpenStill(centre, 0.30)))
            continue;
        const float diameter = RainDiameter(eventId);
        const float2 k = 6.2831853 / float2(0.067, 0.029);
        const float2 omega = sqrt(k * (9.81 + 0.000072 * k * k));
        const float2 group = (9.81 + 0.000216 * k * k) / (2.0 * omega);
        const float2 r = d - group * age;
        const float2 width = float2(0.026, 0.012) + 0.032 * age;
        const float2 phase = k * d - omega * age;
        const float2 a = diameter * float2(1.85, 0.74) * exp(-3.5 * age - r * r / (width * width))
            * (1.0 - smoothstep(0.42, kRainPeriod, age));
        const float2 rise = -a * (k * sin(phase) + 2.0 * r / (width * width) * cos(phase));
        slope += dot(resolved, rise) * delta / d;
    }
    return slope;
}

// The shading normal of water at posW on a side face whose normal, toward
// the ray, is faceNormal and whose own points out of the water, outward
// (axis-aligned), seen from toViewer, over the ray's footprint (m) on it,
// where fall of the water about it falls (WaterSurfaceFall). A falling
// column's flat sides had mirrored each other without end, a corridor of
// rectangles into the fog from inside it (owner, 11-23). The waves run down
// it, as strong as the share that falls, so still water's sides stay flat: in
// the face's own frame, v = y up and u = x + z along it, which goes on around
// a column's corners and across sides by each other, so their waves meet at
// every edge, carried down at the speed of water fallen a block
// (frame/water_waves.h, kWaterFallSpeed). Seen from outside, the slopes
// finer than the footprint lean it toward the viewer (WaterLean); then bent to
// the view (WaterViewNormal).
float3 FallingWaterNormal(float3 posW, float3 faceNormal, float3 outward, float3 toViewer, float fall, float footprint)
{
    const float3 along = abs(outward.x) > abs(outward.z) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    // toViewer in the face's frame: along it, out of it, up it.
    const float3 viewer = float3(dot(toViewer, along), dot(toViewer, outward), toViewer.y);
    float unresolved;
    float2 slope = fall * WaterWaveSlope(float2(posW.x + posW.z, posW.y), footprint, viewer, false, true, unresolved);
    const float side = dot(faceNormal, outward) >= 0.0 ? 1.0 : -1.0;
    if (side > 0.0 && viewer.y > 0.0 && dot(viewer.xz, viewer.xz) > 1.0e-8)
        slope -= WaterLean(fall * fall * unresolved, viewer.y) * normalize(viewer.xz);
    return WaterViewNormal(normalize(outward - slope.x * along - float3(0.0, slope.y, 0.0)) * side, faceNormal, toViewer);
}

// The shading normal of water at posW on a face whose normal, toward the ray,
// is faceNormal, seen from toViewer, over the ray's footprint (m) on it,
// flowing along flow (east and south, unit at its corners, WaterSurfaceFlow;
// 0 where it lies still), its waves carried at kWaterCurrent. A top
// face, or its underside seen from below, keeps the slope of its surface
// there, surfaceSlope (dh/dx, dh/dz; WaterSurfaceSlope), which runs on
// across the corners every quad meeting there shares: each triangle's own
// tilt had broken a flowing surface into tiles, seams at every block's edge
// and diagonal, where a view from under it near the critical angle crossed
// from the sky's light to the bottom's mirror (owner, 11-23). It takes the
// waves of the field (WaterWaveSlopes) where it holds open water
// (WaterOpenShare), their mean slopes over the footprint: the same surface in
// every frame and for every path, so the delta layers Ray Reconstruction is
// guided by hold still (a microfacet drawn anew each frame for the slopes finer
// than the footprint turned them to grain under the surface and to a smear
// over it); in rain, with the drops' rings (WaterRainRings); seen from above,
// the slopes finer than the footprint lean it toward the viewer (WaterLean);
// then bent to the view (WaterViewNormal). A side, whose own normal is
// outward, takes the waves as far as its water falls, fall
// (FallingWaterNormal), and stays flat beside still water.
float3 WaterShadingNormal(float3 posW, float3 faceNormal, float3 outward, float3 toViewer, float2 surfaceSlope, float2 flow,
    float fall, float footprint)
{
    if (g_Minecraft.waterField.z < 0.5)
        return faceNormal;
    if (abs(faceNormal.y) < 0.5)
        return fall > 0.0 ? FallingWaterNormal(posW, faceNormal, outward, toViewer, fall, footprint) : faceNormal;
    const float side = sign(faceNormal.y);
    const float3 face = faceNormal * side;
    const float blurred = side > 0.0 ? WaterBlurredFootprint(posW, footprint) : footprint;
    float2 slope = surfaceSlope;
    const float open = WaterOpenShare(posW, true);
    if (open > 0.0)
    {
        float unresolved;
        float folded;
        slope += open * WaterWaveSlopes(posW.xz, flow * kWaterCurrent, blurred, toViewer, false, unresolved)
            + open * WaterRainRings(posW, footprint, folded);
        const float c = dot(toViewer, face);
        const float2 toward = toViewer.xz;
        if (side > 0.0 && c > 0.0 && dot(toward, toward) > 1.0e-8)
            slope -= WaterLean(open * open * unresolved + 0.5 * folded, c) * normalize(toward);
    }
    return WaterViewNormal(normalize(float3(-slope.x, 1.0, -slope.y)) * side, faceNormal, toViewer);
}

#endif // MINECRAFT_WATER_HLSLI
