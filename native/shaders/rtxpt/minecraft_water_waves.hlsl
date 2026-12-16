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

// The water's wind waves for one frame (rtxpt/water_wave_field.h,
// frame/water_waves.h), over push constants and device addresses
// (WaterWavesPush, minecraft_water_waves.h), and the texels over the first
// level of the frame's layers of the field's image: a wind sea's spectrum over
// WATER_WAVE_CASCADES periodic tiles of WATER_WAVE_SIZE^2 frequencies, each a
// band of wavelengths, stepped to the weather's clock and brought to the
// surface's slopes and heights by an inverse FFT (Tessendorf 2001,
// "Simulating Ocean Water", SIGGRAPH course notes):
// - WaterWavesSpectrum: h(k, t) of every frequency;
// - WaterWavesRows, WaterWavesColumns: the inverse transform, along x, then z;
// - WaterWavesTexels: each texel's slopes (d/dx, d/dz) and their squares
//   along the wind and across it, in half floats into the image's first
//   level, whose mip chain the host makes by halving (their means over each
//   texel, which is what a pixel's footprint reads: LEAN mapping, Olano and
//   Baker 2010),
//   and the longest cascade's heights for the surface's mesh
//   (minecraft_water_surface.hlsl); and the gusts' patches, which raise or
//   calm the shorter bands' waves where they lie.
// The shading reads the image by each hit's footprint
// (minecraft_water.hlsli, WaterWaveSlope).

#include "minecraft_water_waves.h"

[[vk::push_constant]] WaterWavesPush g_Push;

static const float kPi = 3.14159265359;
static const float kGravity = 9.81;
// Water's surface tension over its density (m^3/s^2), 0.0728 N/m over
// 1000 kg/m^3: the capillary waves' restoring force.
static const float kTension = 7.28e-5;
// The waves turn a whole number of times an hour, so the field repeats with
// the weather's clock's hour.
static const float kHourTurn = 2.0 * kPi / 3600.0;

uint64_t Address(uint2 words)
{
    return (uint64_t(words.y) << 32) | uint64_t(words.x);
}

uint WaveHash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// A standard complex normal variate for a frequency, E|xi|^2 = 1: two
// independent normal variates of variance 1/2 (Box-Muller), the same every
// frame.
float2 WaveGaussian(uint column, uint row, uint cascade)
{
    const uint a = WaveHash(column + WaveHash(row + WaveHash(cascade + 0x9e3779b9u)));
    const uint b = WaveHash(a ^ 0x68e31da4u);
    const float u = max(float(a) / 4294967296.0, 1.0e-7);
    const float v = float(b) / 4294967296.0;
    return sqrt(-log(u)) * float2(cos(2.0 * kPi * v), sin(2.0 * kPi * v));
}

// The deep-water dispersion relation with surface tension,
// omega^2 = g k + (sigma / rho) k^3 (rad/s for k in rad/m).
float WaveOmega(float k)
{
    return sqrt(kGravity * k + kTension * k * k * k);
}

// The wind sea's curvature spectrum B(k) = k^3 F(k) (dimensionless; F the
// elevation spectrum over wavenumber, m^3), the same as the host's
// (frame/water_waves.cpp, water_wave_curvature): Phillips' saturation range,
// B constant, 0.5 alpha with alpha = 0.0081 (Phillips 1958); below the peak
// the Pierson-Moskowitz cut exp(-5/4 (omega_p / omega)^4), in deep water
// exp(-5/4 (k_p / k)^2), and JONSWAP's peak enhancement gamma^r, gamma = 3.3,
// r = exp(-(omega / omega_p - 1)^2 / (2 sigma^2)), sigma 0.07 below the peak
// and 0.09 above (Hasselmann et al. 1973); past the capillary wavenumber
// 363 rad/m, where gravity and surface tension restore a wave equally, it
// falls as k^-2. The peak k_p = 3 g / U^2: a lake's fetch-limited sea,
// its wavelength 2 pi U^2 / (3 g), 7.7 m at 6 m/s. The calibration on the host
// sets the slopes' total variance, so only the shape matters here.
float WaveCurvature(float k, float wind)
{
    const float peak = 3.0 * kGravity / (wind * wind);
    const float ratio = sqrt(k / peak);
    const float sigma = ratio <= 1.0 ? 0.07 : 0.09;
    const float r = exp(-(ratio - 1.0) * (ratio - 1.0) / (2.0 * sigma * sigma));
    const float capillary = k / 363.0;
    return 0.5 * 0.0081 * exp(-1.25 * (peak / k) * (peak / k)) * pow(3.3, r) / (1.0 + capillary * capillary);
}

// Donelan and Banner's sech^2 spreading over the angle theta from the wind
// (Donelan, Hamilton and Hui 1985; Banner 1990 past 1.6 omega_p),
// normalised over the circle, at the frequency ratio omega / omega_p.
float WaveSpreading(float ratio, float theta)
{
    const float beta = ratio < 0.95 ? 2.61 * pow(ratio, 1.3)
        : ratio < 1.6 ? 2.28 * pow(ratio, -1.3)
        : pow(10.0, -0.4 + 0.8393 * exp(-0.567 * log(ratio * ratio)));
    const float c = cosh(min(beta * abs(theta), 40.0));
    return beta / (2.0 * tanh(beta * kPi) * c * c);
}

// A frequency's wavenumber in FFT order, for a tile (m).
float2 WaveNumber(uint column, uint row, float tile)
{
    const int x = column < WATER_WAVE_SIZE / 2u ? int(column) : int(column) - int(WATER_WAVE_SIZE);
    const int z = row < WATER_WAVE_SIZE / 2u ? int(row) : int(row) - int(WATER_WAVE_SIZE);
    return 2.0 * kPi * float2(x, z) / tile;
}

WaterWaveCascade LoadCascade(uint cascade)
{
    const uint64_t at = Address(g_Push.heights.zw) + uint64_t(cascade) * 32u;
    WaterWaveCascade result;
    result.shape = vk::RawBufferLoad<float4>(at, 16);
    result.motion = vk::RawBufferLoad<float4>(at + 16u, 16);
    return result;
}

// h0 at a wavevector k of a cascade: a Gaussian of variance S(k) dk^2, S the
// spectrum over the plane of wavenumbers, F(k) D(theta) / (2 pi k) with
// F = B / k^3 (m^4), dk = 2 pi / tile, times the band's window, smooth
// edges at its shortest and longest wavelengths, and the gain the host
// calibrates (m).
float2 WaveAmplitude(float2 k, uint column, uint row, uint cascade, WaterWaveCascade shape)
{
    const float kLength = length(k);
    if (kLength <= 0.0)
        return 0.0;
    const float wind = g_Push.wind.x;
    const float wavelength = 2.0 * kPi / kLength;
    const float shortest = shape.shape.y / wavelength;
    const float longest = shape.shape.z > 0.0 ? wavelength / shape.shape.z : 0.0;
    const float window = 1.0 / ((1.0 + pow(shortest, 6.0)) * (1.0 + pow(longest, 6.0)));
    const float peak = 3.0 * kGravity / (wind * wind);
    const float theta = atan2(shape.motion.y * k.y - shape.motion.z * k.x, dot(shape.motion.yz, k));
    const float density = WaveCurvature(kLength, wind) / (kLength * kLength * kLength * kLength)
        * WaveSpreading(sqrt(kLength / peak), theta) / (2.0 * kPi);
    const float dk = 2.0 * kPi / shape.shape.x;
    return WaveGaussian(column, row, cascade) * (sqrt(max(density, 0.0)) * dk * window * shape.shape.w);
}

float2 ComplexMul(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The field: per cascade, per row (z), per column (x), two complex values:
// the slopes packed as d/dx + i d/dz, and the height.
uint64_t FieldAddress(uint cascade, uint index)
{
    return Address(g_Push.buffers.xy) + (uint64_t(cascade) * WATER_WAVE_SIZE * WATER_WAVE_SIZE + uint64_t(index)) * 16u;
}

[numthreads(WATER_WAVE_GROUP, 1, 1)]
void WaterWavesSpectrum(uint3 id : SV_DispatchThreadID)
{
    const uint n = WATER_WAVE_SIZE;
    const uint index = id.x;
    const uint cascade = id.z;
    if (index >= n * n)
        return;
    const uint row = index / n;
    const uint column = index % n;
    // The Nyquist row and column hold no wave: their mirror is themselves,
    // which would break the field's symmetry.
    const WaterWaveCascade shape = LoadCascade(cascade);
    if (row == n / 2u || column == n / 2u || !(shape.shape.w > 0.0))
    {
        vk::RawBufferStore<float4>(FieldAddress(cascade, index), 0.0, 16);
        return;
    }
    const float2 k = WaveNumber(column, row, shape.shape.x);
    const uint mirrorColumn = (n - column) % n;
    const uint mirrorRow = (n - row) % n;
    const float2 forward = WaveAmplitude(k, column, row, cascade, shape);
    const float2 backward = WaveAmplitude(-k, mirrorColumn, mirrorRow, cascade, shape);
    // h(k, t) = h0(k) e^{-i w t} + conj(h0(-k)) e^{i w t}, w a whole number
    // of turns an hour, the clock's whole seconds' turns taken in integers
    // (at most 36,000 turns an hour times 3,599 s): with the inverse
    // transform's e^{i k x} each wave runs along its k, downwind.
    const uint turns = uint(shape.motion.x * WaveOmega(length(k)) / kHourTurn);
    const float hours = (float((turns * g_Push.clock.x) % 3600u) + float(turns) * g_Push.wind.y) / 3600.0;
    const float phase = 2.0 * kPi * frac(hours);
    const float2 spin = float2(cos(phase), sin(phase));
    const float2 h = ComplexMul(forward, float2(spin.x, -spin.y)) + ComplexMul(float2(backward.x, -backward.y), spin);
    // The slopes i kx h + i (i kz h): their inverse transform is the slope
    // along x plus i times the one along z.
    const float2 ih = float2(-h.y, h.x);
    vk::RawBufferStore<float4>(FieldAddress(cascade, index), float4(k.x * ih - k.y * h, h), 16);
}

groupshared float4 s_Line[WATER_WAVE_SIZE];

// An inverse FFT (radix 2, decimation in time) of the WATER_WAVE_SIZE values
// of a cascade from first, stride apart, in place: two complex values each.
void TransformLine(uint cascade, uint first, uint stride, uint thread)
{
    const uint n = WATER_WAVE_SIZE;
    for (uint i = thread; i < n; i += WATER_WAVE_GROUP)
        s_Line[reversebits(i) >> (32u - WATER_WAVE_LOG_SIZE)] =
            vk::RawBufferLoad<float4>(FieldAddress(cascade, first + i * stride), 16);
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stage = 1u; stage <= WATER_WAVE_LOG_SIZE; ++stage)
    {
        const uint span = 1u << (stage - 1u);
        // One butterfly a thread: n / 2 of them a stage (WATER_WAVE_GROUP).
        const uint offset = thread & (span - 1u);
        const uint top = (thread - offset) * 2u + offset;
        const uint bottom = top + span;
        const float angle = kPi * float(offset) / float(span);
        const float2 twiddle = float2(cos(angle), sin(angle));
        const float4 lower = s_Line[bottom];
        const float4 turned = float4(ComplexMul(twiddle, lower.xy), ComplexMul(twiddle, lower.zw));
        const float4 upper = s_Line[top];
        s_Line[top] = upper + turned;
        s_Line[bottom] = upper - turned;
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint j = thread; j < n; j += WATER_WAVE_GROUP)
        vk::RawBufferStore<float4>(FieldAddress(cascade, first + j * stride), s_Line[j], 16);
}

[numthreads(WATER_WAVE_GROUP, 1, 1)]
void WaterWavesRows(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    TransformLine(group.z, group.x * WATER_WAVE_SIZE, 1u, thread);
}

[numthreads(WATER_WAVE_GROUP, 1, 1)]
void WaterWavesColumns(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    TransformLine(group.z, group.x, WATER_WAVE_SIZE, thread);
}

// The gusts: patches of wind that ruffle the water where they blow and leave
// it calmer between, drifting downwind (the host moves the whole by its
// shift) and changing as they go. Each channel is a smooth random field of
// unit variance, the sum of kGustWaves plane waves on the tile's lattice
// whose wavelengths run over its range, each travelling at kGustTravel along
// its own heading, its share s of its band's slope amplitude
// (lo + (hi - lo) w) / rms, w the field's smoothstep about its mean, rms
// that share's root mean square over the field (0.979 and 1.020), so the
// water's mean slope variance is the calibrated one. Channel 1 raises the
// chop (0.35 to 3 m) in patches of about 14 m, at 0.64 to 1.28 of its
// slopes; channel 2 the ripples (4 to 35 cm) in patches of about 9 m, at
// 0.56 to 1.27, a tenth more often raised than calmed (the offline lab's
// "gusts" at half their depth, tools/water-lab-spectral.py "pick").
static const uint kGustWaves = 30u;
static const float kGustTravel = 0.15;

float GustField(float2 at, uint seed, float shortest, float longest, float tile)
{
    float sum = 0.0;
    [loop]
    for (uint j = 0u; j < kGustWaves; ++j)
    {
        const uint a = WaveHash(j + WaveHash(seed));
        const uint b = WaveHash(a ^ 0x5bd1e995u);
        const uint c = WaveHash(b ^ 0x27d4eb2fu);
        const float wavelength = shortest * pow(longest / shortest, (float(j) + float(a) / 4294967296.0) / float(kGustWaves));
        const float heading = 2.0 * kPi * float(b) / 4294967296.0;
        // Its wavevector on the tile's lattice, so the field repeats with it.
        const float2 cycles = round(tile / wavelength * float2(cos(heading), sin(heading)));
        const float2 k = 2.0 * kPi * cycles / tile;
        const uint turns = uint(round(kGustTravel * length(k) / kHourTurn));
        const float hours = (float((turns * g_Push.clock.x) % 3600u) + float(turns) * g_Push.wind.y) / 3600.0;
        sum += cos(dot(k, at) - 2.0 * kPi * frac(hours) + 2.0 * kPi * float(c) / 4294967296.0);
    }
    return sum * sqrt(2.0 / float(kGustWaves));
}

float GustShare(float field, float calm, float raised, float bias, float rms)
{
    const float w = smoothstep(0.0, 1.0, saturate((field + bias) * 1.1 + 0.5));
    return (calm + (raised - calm) * w) / rms;
}

// All mip levels of this frame's layers of the field's image
// (rtxpt/water_wave_field.cpp, mip_views_), read and written as unsigned
// integers over the same bits: each half lands as f32tof16 rounded it, where
// a store as half floats would be the device's own conversion, which need not
// round alike or keep denormals.
[[vk::binding(0, 0)]] [[vk::image_format("rgba16ui")]] RWTexture2DArray<uint4> g_Mips[WATER_WAVE_LEVELS];

[numthreads(WATER_WAVE_GROUP, 1, 1)]
void WaterWavesTexels(uint3 id : SV_DispatchThreadID)
{
    const uint n = WATER_WAVE_SIZE;
    const uint index = id.x;
    const uint layer = id.z;
    if (index >= n * n)
        return;
    const uint3 texel = uint3(index % n, index / n, layer);
    if (layer == WATER_WAVE_GUST_LAYER)
    {
        const float tile = g_Push.wind.z;
        const float2 at = float2(index % n, index / n) * (tile / float(n));
        const float chop = GustShare(GustField(at, 101u, 7.0, 35.0, tile), 0.625, 1.25, 0.0, 0.979);
        const float ripples = GustShare(GustField(at, 102u, 4.5, 22.5, tile), 0.575, 1.3, 0.1, 1.020);
        g_Mips[0][texel] = uint4(f32tof16(chop), f32tof16(ripples), 0u, 0u);
        return;
    }
    const float4 field = vk::RawBufferLoad<float4>(FieldAddress(layer, index), 16);
    const WaterWaveCascade shape = LoadCascade(layer);
    const float2 wind = shape.motion.yz;
    const float along = dot(field.xy, wind);
    const float across = field.y * wind.x - field.x * wind.y;
    g_Mips[0][texel] = f32tof16(float4(field.xy, along * along, across * across));
    if (layer == 0u)
        vk::RawBufferStore<float>(Address(g_Push.heights.xy) + uint64_t(index) * 4u, field.z, 4);
}

groupshared float4 s_Mip0[16][16];
groupshared float4 s_Mip1[8][8];

// Reduces a 32x32 tile of level 0 through levels 1..5 in one dispatch per
// layer (16x16xWATER_WAVE_LAYERS workgroups), rounding each level through
// IEEE-754 fp16 so every coarser level is the exact mean of the four stored
// texels below it.
[numthreads(16, 16, 1)]
void WaterWavesMips1To5(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    const uint layer = group.z;
    const uint tx = local.x;
    const uint ty = local.y;
    const uint baseX = (group.x * 16u + tx) * 2u;
    const uint baseY = (group.y * 16u + ty) * 2u;
    const float4 m1 = 0.25 * (
        f16tof32(g_Mips[0][uint3(baseX, baseY, layer)])
        + f16tof32(g_Mips[0][uint3(baseX + 1u, baseY, layer)])
        + f16tof32(g_Mips[0][uint3(baseX, baseY + 1u, layer)])
        + f16tof32(g_Mips[0][uint3(baseX + 1u, baseY + 1u, layer)]));
    const uint4 h1 = f32tof16(m1);
    g_Mips[1][uint3(group.x * 16u + tx, group.y * 16u + ty, layer)] = h1;
    s_Mip0[ty][tx] = f16tof32(h1);
    GroupMemoryBarrierWithGroupSync();

    if (tx < 8u && ty < 8u)
    {
        const float4 m2 = 0.25 * (
            s_Mip0[ty * 2u][tx * 2u] + s_Mip0[ty * 2u][tx * 2u + 1u]
            + s_Mip0[ty * 2u + 1u][tx * 2u] + s_Mip0[ty * 2u + 1u][tx * 2u + 1u]);
        const uint4 h2 = f32tof16(m2);
        g_Mips[2][uint3(group.x * 8u + tx, group.y * 8u + ty, layer)] = h2;
        s_Mip1[ty][tx] = f16tof32(h2);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tx < 4u && ty < 4u)
    {
        const float4 m3 = 0.25 * (
            s_Mip1[ty * 2u][tx * 2u] + s_Mip1[ty * 2u][tx * 2u + 1u]
            + s_Mip1[ty * 2u + 1u][tx * 2u] + s_Mip1[ty * 2u + 1u][tx * 2u + 1u]);
        const uint4 h3 = f32tof16(m3);
        g_Mips[3][uint3(group.x * 4u + tx, group.y * 4u + ty, layer)] = h3;
        s_Mip0[ty][tx] = f16tof32(h3);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tx < 2u && ty < 2u)
    {
        const float4 m4 = 0.25 * (
            s_Mip0[ty * 2u][tx * 2u] + s_Mip0[ty * 2u][tx * 2u + 1u]
            + s_Mip0[ty * 2u + 1u][tx * 2u] + s_Mip0[ty * 2u + 1u][tx * 2u + 1u]);
        const uint4 h4 = f32tof16(m4);
        g_Mips[4][uint3(group.x * 2u + tx, group.y * 2u + ty, layer)] = h4;
        s_Mip1[ty][tx] = f16tof32(h4);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tx == 0u && ty == 0u)
    {
        const float4 m5 = 0.25 * (s_Mip1[0][0] + s_Mip1[0][1] + s_Mip1[1][0] + s_Mip1[1][1]);
        g_Mips[5][uint3(group.x, group.y, layer)] = f32tof16(m5);
    }
}

// Reduces the whole 16x16 level 5 through levels 6..9 in one workgroup per
// layer (1x1xWATER_WAVE_LAYERS).
[numthreads(8, 8, 1)]
void WaterWavesMips6To9(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    const uint layer = group.z;
    const uint tx = local.x;
    const uint ty = local.y;
    const uint baseX = tx * 2u;
    const uint baseY = ty * 2u;
    const float4 m6 = 0.25 * (
        f16tof32(g_Mips[5][uint3(baseX, baseY, layer)])
        + f16tof32(g_Mips[5][uint3(baseX + 1u, baseY, layer)])
        + f16tof32(g_Mips[5][uint3(baseX, baseY + 1u, layer)])
        + f16tof32(g_Mips[5][uint3(baseX + 1u, baseY + 1u, layer)]));
    const uint4 h6 = f32tof16(m6);
    g_Mips[6][uint3(tx, ty, layer)] = h6;
    s_Mip1[ty][tx] = f16tof32(h6);
    GroupMemoryBarrierWithGroupSync();

    if (tx < 4u && ty < 4u)
    {
        const float4 m7 = 0.25 * (
            s_Mip1[ty * 2u][tx * 2u] + s_Mip1[ty * 2u][tx * 2u + 1u]
            + s_Mip1[ty * 2u + 1u][tx * 2u] + s_Mip1[ty * 2u + 1u][tx * 2u + 1u]);
        const uint4 h7 = f32tof16(m7);
        g_Mips[7][uint3(tx, ty, layer)] = h7;
        s_Mip0[ty][tx] = f16tof32(h7);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tx < 2u && ty < 2u)
    {
        const float4 m8 = 0.25 * (
            s_Mip0[ty * 2u][tx * 2u] + s_Mip0[ty * 2u][tx * 2u + 1u]
            + s_Mip0[ty * 2u + 1u][tx * 2u] + s_Mip0[ty * 2u + 1u][tx * 2u + 1u]);
        const uint4 h8 = f32tof16(m8);
        g_Mips[8][uint3(tx, ty, layer)] = h8;
        s_Mip1[ty][tx] = f16tof32(h8);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tx == 0u && ty == 0u)
    {
        const float4 m9 = 0.25 * (s_Mip1[0][0] + s_Mip1[0][1] + s_Mip1[1][0] + s_Mip1[1][1]);
        g_Mips[9][uint3(0u, 0u, layer)] = f32tof16(m9);
    }
}
