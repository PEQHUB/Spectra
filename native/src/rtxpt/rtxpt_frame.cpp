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
* Modified for RADSER2: RTXPT's reference path tracer in Minecraft's frame.
*/

#include "rtxpt/rtxpt_frame.h"

#include "device/deferred_pipeline.h"
#include "device/gpu_labels.h"
#include "frame/world_rt_frame_resources.h"
#include "rtxpt/env_map_importance.h"
#include "rtxpt_spv.hpp"
#include "world_rt_spv.hpp"

#include <donut/core/math/math.h>
#include <nvrhi/vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace donut::math;
#include "SampleConstantBuffer.h"
#include "PathTracer/DenoisingLayers.hlsli"
#include "minecraft_constants.h"
#include "minecraft_water_waves.h"

namespace renderer::rtxpt {
namespace {

// The sky cube's texels along a face's side, and the parts of its rows a
// real-time frame makes one of (RtxptFrame::record, next_cube).
constexpr std::uint32_t kCubeSize = 1024;
constexpr std::uint32_t kCubeParts = 4;
static_assert(kCubeSize % (kCubeParts * 8) == 0, "a part is whole groups of rows");
// The rows NEE-AT's baker is made for at least: the section table's first
// capacity (frame/world_rt_section_table.cpp), so it is remade only should
// the table grow past it.
constexpr std::uint32_t kMinimumRows = 1u << 18;
// What the brightest radiance the cube may hold is stored as at most: half
// floats end at 65504.
constexpr float kCubeHeadroom = 3.0e4f;
// The cube's scale besides: its texels hold radiance at an eighth of the
// pre-exposure, so a sky brighter than the exposed view's white still fits.
constexpr float kCubeExposure = 0.125f;
constexpr float kPi = 3.14159265358979f;

// What reads set 0 and the push constants: the libraries' shaders (a carved
// block's intersection among them) and the DLSS-RR guides pass.
constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR
    | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR
    | VK_SHADER_STAGE_COMPUTE_BIT;

// RTXPT's denoising layer (PathTracer/DenoisingLayers.hlsli) as the
// libraries' structured buffer strides it: 20 words.
static_assert(sizeof(DenoisingLayer) == 80, "RTXPT's denoising layer changed");

// The path tracer's set 0 (shaders/rtxpt/minecraft_bindings.hlsli and
// RTXPT's bindings it includes, and the clouds' in minecraft_clouds.hlsli),
// at the bindings its registers take under the build's shifts: s +128,
// b +256, u +384 (native/CMakeLists.txt).
enum Binding : std::uint32_t {
    kSceneBvh = 0,
    kSectionTable = 1,
    kEmitterLightBases = 2,
    kEnvironmentMap = 10,
    kLightsControl = 12,
    kLights = 13,
    kLightsEx = 14,
    kLightProxyCounters = 15,
    kLightProxyIndices = 16,
    kLightLocalSampling = 17,
    kEnvLookupMap = 18,
    kLightWeightsBoost = 19,
    kCloudShadow = 20,
    kCloudFarShadow = 21,
    kCloudEnvironment = 23,
    kCloudEnvironmentHeight = 24,
    kCloudView = 25,
    kSheetsBvh = 26,
    kCloudViewDepth = 27,
    kWaterWaves = 28,
    kEnvironmentSampler = 129,
    kCloudClampSampler = 132,
    kCloudEnvironmentSampler = 134,
    kWaterWaveSampler = 135,
    kSampleConstants = 256,
    kMinecraftConstants = 258,
    kOutputColor = 384,
    kAccumulation = 385,
    kCounters = 386,
    kMotionVectors = 389,
    kDepth = 390,
    kSpecularHitT = 391,
    kScratchFloat1 = 392,
    kFeedbackTotalWeight = 404,
    kFeedbackCandidates = 405,
    kDenoisingLayersHeader = 424,
    kDenoisingLayersBuffer = 426,
    kStableRadiance = 428,
    kFeedbackBuffer = 435,
    kRRDiffuseAlbedo = 454,
    kRRSpecAlbedo = 455,
    kRRNormalsAndRoughness = 456,
    kRRSpecMotionVectors = 457,
    kTransparency = 464,
    kTransparencyMotion = 465,
    kSheetTiles = 466,
    kSharcHashEntries = 474,
    kSharcAccumulation = 475,
    kSharcResolved = 476,
    kSharcPathState = 477,
};

// partial: bound only while the frame has what it holds, which the shaders
// read only then (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT).
struct BindingType {
    std::uint32_t binding;
    VkDescriptorType type;
    bool partial = false;
};

constexpr std::array<BindingType, 50> kBindings{{
    {kSceneBvh, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
    {kSheetsBvh, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, true},
    {kSectionTable, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kEmitterLightBases, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER},
    {kEnvironmentMap, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kLightsControl, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kLights, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kLightsEx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kLightProxyCounters, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER},
    {kLightProxyIndices, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER},
    {kLightLocalSampling, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER},
    {kEnvLookupMap, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kLightWeightsBoost, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER},
    {kCloudShadow, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, true},
    {kCloudFarShadow, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, true},
    {kCloudEnvironment, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, true},
    {kCloudEnvironmentHeight, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, true},
    {kCloudView, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, true},
    {kCloudViewDepth, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, true},
    {kWaterWaves, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, true},
    {kEnvironmentSampler, VK_DESCRIPTOR_TYPE_SAMPLER},
    {kCloudClampSampler, VK_DESCRIPTOR_TYPE_SAMPLER, true},
    {kCloudEnvironmentSampler, VK_DESCRIPTOR_TYPE_SAMPLER, true},
    {kWaterWaveSampler, VK_DESCRIPTOR_TYPE_SAMPLER, true},
    {kSampleConstants, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
    {kMinecraftConstants, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
    {kOutputColor, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kAccumulation, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kCounters, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kMotionVectors, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kDepth, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kSpecularHitT, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kScratchFloat1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kFeedbackTotalWeight, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kFeedbackCandidates, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kDenoisingLayersHeader, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kDenoisingLayersBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kStableRadiance, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kFeedbackBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kRRDiffuseAlbedo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kRRSpecAlbedo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kRRNormalsAndRoughness, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kRRSpecMotionVectors, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kTransparency, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, true},
    {kTransparencyMotion, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, true},
    {kSheetTiles, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, true},
    {kSharcHashEntries, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kSharcAccumulation, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kSharcResolved, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kSharcPathState, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
}};

// The threads in a group along each side of the DLSS-RR guides pass and of
// the filter of the specular hit distances before it
// (shaders/rtxpt/minecraft_denoising_guides.hlsl), and of the particle
// sheets' pass after it, a group a tile of the transparency layer
// (shaders/rtxpt/minecraft_particle_sheets.hlsl).
constexpr std::uint32_t kGuidesGroupSize = 8;
static_assert(kGuidesGroupSize == frame::kWorldRtSheetTileSize, "a sheets pass group is a tile");

// The fill's sub-sampling, RTXPT's real-time modes (SampleUI.h,
// RealtimeSubSamplingMode; SubSamplingScaleX, SubSamplingScaleY and
// SubSamplingRateNum): it traces rate_num of every scale_x by scale_y
// pixels, every pixel at 1 by 1, its threads walking blocks of 8x8 pixels in
// the pattern its library is compiled with (native/CMakeLists.txt,
// SobolBlock: AdaptiveSampling::PrepareSubSampling). At three quarters each
// block traces 48 pixels a frame, every pixel in 3 frames of each 4.
struct FillRate {
    std::uint32_t scale_x = 1;
    std::uint32_t scale_y = 1;
    std::uint32_t rate_num = 1;
};

FillRate fill_rate(const RtxptFillRate rate) {
    switch (rate) {
    case RtxptFillRate::three_quarters:
        return {2, 2, 3};
    case RtxptFillRate::half:
        return {2, 1, 1};
    case RtxptFillRate::quarter:
        return {2, 2, 1};
    case RtxptFillRate::every_pixel:
        break;
    }
    return {};
}

constexpr std::uint32_t kFillBlockSize = 8;

// SHaRC as RTXPT's sample runs it in real time (Sharc/SharcIntegration.h,
// SharcSettings, and SharcIntegration.cpp):
// - a cache of 4M entries, its voxels 2/35 m out to 4 m from the camera,
//   doubling with each doubling of the distance past that; each frame's
//   samples are averaged with the last 10 frames', and an entry that gets
//   none for 64 frames is dropped;
// - a training path a block of 4x4 pixels, the scale its library is
//   compiled with (native/CMakeLists.txt), each to 8 bounces, 4 diffuse,
//   its glossy lobes at least 0.4 rough, its textures a level blurrier, its
//   fireflies filtered at 0.5;
// - and the fill reads the cache where its path's cone is 3.5 voxels wide.
// Spectra's RTXPT page sets those but the cache's size, the training's
// scale, textures and firefly filter (RtxptSettings).
constexpr std::uint32_t kSharcEntries = 4u * 1024u * 1024u;
constexpr std::uint32_t kSharcDownscale = 4;
constexpr float kSharcTextureLodBias = 1.0f;
constexpr float kSharcFireflyThreshold = 0.5f;
// What RTXPT's thread group resolves of the cache's entries
// (shaders/rtxpt/minecraft_sharc_resolve.hlsl).
constexpr std::uint32_t kSharcResolveGroupSize = 256;

// The map of the water around the camera (shaders/rtxpt/minecraft_water.hlsl):
// its columns along a side, the threads of a group, and its buffer: per column
// its survey, a uint4; the medium of the water past its window, a uint4; per
// column its water's colour, a uint; and the grid of the water's media over its
// window twice, a uint4 a cell. Each array starts on 16 bytes
// (shaders/rtxpt/minecraft_water.hlsli, WaterMapPastOffset).
constexpr std::uint32_t kWaterMapSize = 512;
static_assert((MINECRAFT_WATER_MEDIUM_SIDE << MINECRAFT_WATER_MEDIUM_SHIFT) == kWaterMapSize,
    "the media's grid spans the map's window");
constexpr std::uint32_t kWaterMapGroupSize = 64;
constexpr VkDeviceSize kWaterMapColumns = VkDeviceSize{kWaterMapSize} * kWaterMapSize;
static_assert(kWaterMapColumns * 4 % 16 == 0, "the media's grid starts on 16 bytes after the colours");
static_assert(MINECRAFT_WATER_PAST_BYTES % 16 == 0, "the colours start on 16 bytes after the water past the window");
constexpr VkDeviceSize kWaterMapBytes = kWaterMapColumns * 16 + MINECRAFT_WATER_PAST_BYTES + kWaterMapColumns * 4
    + 2 * VkDeviceSize{MINECRAFT_WATER_MEDIUM_SIDE} * MINECRAFT_WATER_MEDIUM_SIDE * 16;
static_assert(WATER_WAVE_CASCADES == frame::kWaterWaveCascades, "the constants hold the field's cascades");

// The sky cube's set: its faces and the camera history.
constexpr std::uint32_t kSkyCubeBinding = 0;
constexpr std::uint32_t kSkyCameraHistoryBinding = 12;

// std430 mirror of SkyCubePush in shaders/world_rt_sky_cube.comp.
struct SkyCubePush {
    std::uint32_t size = 0;
    float scale = 0.0f;
    std::uint32_t part = 0;
    std::uint32_t parts = 1;
    std::uint32_t boxes[6][4]{};
    std::uint32_t in_boxes = 0;
};
static_assert(sizeof(SkyCubePush) == 116, "sky cube push constants changed");

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

template <typename T>
T zeroed() {
    T value;
    std::memset(&value, 0, sizeof(value));
    return value;
}

VkDeviceSize align_up(const VkDeviceSize value, const VkDeviceSize alignment) {
    return alignment == 0 ? value : (value + alignment - 1) / alignment * alignment;
}

float3 to_float3(const float (&v)[3]) {
    return float3(v[0], v[1], v[2]);
}

void memory_barrier(const VkCommandBuffer cmd, const VkPipelineStageFlags2 source_stage,
    const VkAccessFlags2 source_access, const VkPipelineStageFlags2 destination_stage,
    const VkAccessFlags2 destination_access) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = source_stage;
    barrier.srcAccessMask = source_access;
    barrier.dstStageMask = destination_stage;
    barrier.dstAccessMask = destination_access;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// The brightest radiance (cd/m^2) the frame's sky cube can hold: the sun's
// disc as drawn, unattenuated, the moon's with a margin for its phase's and
// face's shading, or the sky's own, which a twilight's never passes.
float cube_radiance_bound(const frame::WorldRtSkyGpuData& sky) {
    float light = 0.0f;
    for (int channel = 0; channel < 3; ++channel) {
        float sum = 0.0f;
        for (int c = 0; c < renderer::sky::kPragueChannels; ++c) {
            sum += std::max(sky.channel_sun[c][channel], 0.0f);
        }
        light = std::max(light, sum);
    }
    const auto disc = [&](const float illuminance, const float drawn) {
        const float projected = kPi * drawn * (2.0f - drawn);
        return drawn > 0.0f && illuminance > 0.0f && projected > 0.0f ? illuminance * light / projected : 0.0f;
    };
    const float lit_share = sky.moon_illuminance[1] > 0.0f ? sky.moon_illuminance[1] : 1.0f;
    const float moon = 8.0f * disc(sky.moon_illuminance[0] / lit_share, sky.moon_disc[0]);
    return std::max({1.0e5f, disc(sky.sun_illuminance[0], sky.sun_disc[0]), moon});
}

// What the frame's sky cube holds its radiance times: an eighth of the
// pre-exposure, or less where the sun's disc would pass the headroom.
float cube_scale(const frame::WorldRtSkyGpuData& sky, const float pre_exposure) {
    const float limit = kCubeHeadroom / cube_radiance_bound(sky);
    return std::isfinite(pre_exposure) && pre_exposure > 0.0f ? std::min(kCubeExposure * pre_exposure, limit) : limit;
}

// Whether a redraw of a part of the sky cube may leave its other rows, which
// hold `before`'s sky for up to three frames. What the clock moves, moves far
// less than this in them (the sun 0.013 degrees, the rain's ramp 1% a tick);
// a bolt's flash, a command's jump of a body, another dimension, dataset or
// setting does not, and the whole cube is drawn (next_cube). The frame's
// slot's tables (prague_tables) and what the cube never reads (the eye's star
// sight) are left out.
bool sky_holds(const frame::WorldRtSkyGpuData& before, const frame::WorldRtSkyGpuData& now) {
    // Within a part in fifty of each other; a value that appears or goes does
    // not hold.
    const auto close_to = [](const float a, const float b) {
        return std::abs(a - b) <= 0.02f * std::max(std::abs(a), std::abs(b));
    };
    // Within 0.1 degree, for unit directions.
    const auto aimed = [](const float (&a)[4], const float (&b)[4]) {
        return std::abs(a[0] - b[0]) <= 1.7e-3f && std::abs(a[1] - b[1]) <= 1.7e-3f
            && std::abs(a[2] - b[2]) <= 1.7e-3f;
    };
    const auto same_words = [](const std::uint32_t (&a)[4], const std::uint32_t (&b)[4]) {
        return std::equal(std::begin(a), std::end(a), std::begin(b));
    };
    bool holds = std::equal(std::begin(before.flash), std::end(before.flash), std::begin(now.flash))
        && aimed(before.sun_direction, now.sun_direction) && aimed(before.moon_direction, now.moon_direction)
        && aimed(before.moon_sunward, now.moon_sunward)
        && close_to(before.sun_direction[3], now.sun_direction[3])
        && close_to(before.moon_direction[3], now.moon_direction[3])
        // The sun's light above the atmosphere is 1 less what the rain takes:
        // within 0.02 of it.
        && std::abs(before.sun_illuminance[0] - now.sun_illuminance[0]) <= 0.02f
        && close_to(before.moon_illuminance[0], now.moon_illuminance[0])
        && close_to(before.moon_illuminance[1], now.moon_illuminance[1])
        && close_to(before.sun_disc[0], now.sun_disc[0])
        && before.background[3] == now.background[3]
        && same_words(before.prague, now.prague) && same_words(before.end_sky, now.end_sky)
        && same_words(before.moon_map, now.moon_map) && same_words(before.stars, now.stars);
    for (int i = 0; i < 4; ++i) {
        holds = holds && close_to(before.moon_disc[i], now.moon_disc[i])
            && close_to(before.moon_tint[i], now.moon_tint[i]);
    }
    for (int i = 0; i < 3; ++i) {
        // The rain's and thunder's shares of the sky: its colour, grey and
        // stars.
        holds = holds && close_to(before.background[i], now.background[i])
            && std::abs(before.prague_view[i + 1] - now.prague_view[i + 1]) <= 0.02f;
    }
    return holds;
}

// The sky cube's faces as world_rt_sky_cube.comp's cubeDirection draws them:
// a face's point c = (x, y), -1 to 1 from its top left, lies along
// e + x a + y b.
struct CubeFace {
    double e[3];
    double a[3];
    double b[3];
};
constexpr std::array<CubeFace, 6> kCubeFaces{{
    {{1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, {0.0, -1.0, 0.0}},
    {{-1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}},
    {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}},
    {{0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}},
    {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}},
    {{0.0, 0.0, -1.0}, {-1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}},
}};

// The box of a face's texels whose centres may lie within `angle` of the
// unit direction `centre`, as world_rt_sky_cube.comp's boxes hold it: the
// first and last column in the low and high 16 bits of the first word, the
// rows in the second's; none as the first past the last. The face shows d
// at x = d.a / d.e, which the cap reaches while the plane d.(a - x e) = 0
// passes within sin(angle) of its centre, (c.a - x c.e)^2 <= sin^2(angle)
// (1 + x^2): x between the roots, while the cap stays in front of the face
// (c.e > sin(angle)). A cap past the face's horizon reaches the face only
// within acos(1 / sqrt(3)) of e, its corners' angle, and then takes it
// whole, as does a cap of a right angle or more. Two texels more each way
// hold the shader's rounding.
std::array<std::uint32_t, 2> cube_box(const double (&centre)[3], const double angle, const CubeFace& face) {
    constexpr std::uint32_t last = kCubeSize - 1;
    constexpr std::array<std::uint32_t, 2> none{1u, 1u};
    constexpr std::array<std::uint32_t, 2> whole{last << 16, last << 16};
    const auto along = [&](const double (&axis)[3]) {
        return centre[0] * axis[0] + centre[1] * axis[1] + centre[2] * axis[2];
    };
    if (!(angle < 0.5 * std::numbers::pi)) {
        return whole;
    }
    const double ce = along(face.e);
    const double s = std::sin(angle);
    const double cone = ce * ce - s * s;
    if (!(ce > s) || !(cone > 0.0)) {
        return std::acos(std::clamp(ce, -1.0, 1.0)) - angle <= std::acos(1.0 / std::sqrt(3.0)) ? whole : none;
    }
    // Texel i's centre lies at x = (2 i + 1) / kCubeSize - 1.
    const auto span = [&](const double c) -> std::uint32_t {
        const double root = s * std::sqrt(c * c + cone);
        const double half = 0.5 * kCubeSize;
        const double first = std::floor(((c * ce - root) / cone + 1.0) * half - 0.5) - 2.0;
        const double end = std::ceil(((c * ce + root) / cone + 1.0) * half - 0.5) + 2.0;
        if (!(first <= last) || !(end >= 0.0)) {
            return none[0];
        }
        return static_cast<std::uint32_t>(std::max(first, 0.0))
            | static_cast<std::uint32_t>(std::min(end, static_cast<double>(last))) << 16;
    };
    const std::array<std::uint32_t, 2> box{span(along(face.a)), span(along(face.b))};
    return box[0] != none[0] && box[1] != none[1] ? box : none;
}

// Fills push.boxes with each face's boxes about the sun's and the moon's
// discs (cube_box): the texels within the drawn disc's radius and a
// texel's reach of its centre (world_rt_sky_cube.comp, nearDisc), the reach
// at most 0.75 of the 2 / kCubeSize radians across a face's middle texel.
// Returns their launch's groups across and down: the widest box's columns,
// and the most of the push's rows a box holds.
std::array<std::uint32_t, 2> sky_cube_boxes(const frame::WorldRtSkyGpuData& sky, SkyCubePush& push) {
    const float* const directions[2]{sky.sun_direction, sky.moon_direction};
    const float extents[2]{sky.sun_disc[0], sky.moon_disc[0]};
    std::array<std::uint32_t, 2> groups{0u, 0u};
    for (std::size_t body = 0; body < 2; ++body) {
        const double centre[3]{directions[body][0], directions[body][1], directions[body][2]};
        const double extent = extents[body];
        // The radius from 1 - cos r = 2 sin^2(r / 2), without the
        // cancellation.
        const double angle = 2.0 * std::asin(std::sqrt(std::min(0.5 * extent, 1.0))) + 1.5 / kCubeSize;
        for (std::size_t face = 0; face < kCubeFaces.size(); ++face) {
            const std::array<std::uint32_t, 2> box = extent > 0.0
                ? cube_box(centre, angle, kCubeFaces[face])
                : std::array<std::uint32_t, 2>{1u, 1u};
            push.boxes[face][2 * body] = box[0];
            push.boxes[face][2 * body + 1] = box[1];
            const std::uint32_t left = box[0] & 0xFFFFu;
            const std::uint32_t right = box[0] >> 16;
            const std::uint32_t top = box[1] & 0xFFFFu;
            const std::uint32_t bottom = box[1] >> 16;
            // The box's first row of the push's, as the shader takes it.
            const std::uint32_t first = top + (push.part + push.parts - top % push.parts) % push.parts;
            if (left <= right && first <= bottom) {
                groups[0] = std::max(groups[0], right - left + 1);
                groups[1] = std::max(groups[1], (bottom - first) / push.parts + 1);
            }
        }
    }
    return groups;
}

// RTXPT's camera from the renderer's: BridgeCamera, its image plane on the
// renderer's own right and up, so the rays are the GLSL trace's
// (shaders/world_rt.rgen, cameraDirection) whatever way cross(forward, up)
// turns, through the pixels' centres minus the jitter.
PathTracerCameraData camera(const RtxptFrameInput& input, const float2 jitter) {
    PathTracerCameraData data = BridgeCamera(input.width, input.height, input.aspect, to_float3(input.origin),
        to_float3(input.forward), to_float3(input.up), input.vertical_fov_radians, 0.0f, 1.0e6f, 1.0f, 0.0f, jitter);
    const float tan_half = std::tan(0.5f * input.vertical_fov_radians);
    data.CameraU = to_float3(input.right) * (tan_half * input.aspect);
    data.CameraV = to_float3(input.up) * tan_half;
    return data;
}

// The camera's view as RTXPT keeps it (SampleConstantBuffer.h,
// SimpleViewConstants), of row vectors (v' = v M): x right, y up and z
// forward, and a left-handed perspective with depth from 0 at the near
// plane to 1 at infinity, as Ray Reconstruction's matrices are
// (renderer_runtime.cpp, rr_world_to_view and rr_view_to_clip). Its window
// is the image in pixels, y down: the motion is from the unjittered
// matrices (ComputeMotionVector), and the jittered ones move the image by
// the jitter, as the rays do (camera).
SimpleViewConstants view_constants(const RtxptFrameInput& input, const float2 jitter) {
    constexpr float kNearPlane = 0.05f;
    const float3 origin = to_float3(input.origin);
    const float3 right = to_float3(input.right);
    const float3 up = to_float3(input.up);
    const float3 forward = to_float3(input.forward);
    const float tan_half = std::tan(0.5f * input.vertical_fov_radians);
    const float4x4 world_to_view(right.x, up.x, forward.x, 0.0f, right.y, up.y, forward.y, 0.0f, right.z, up.z,
        forward.z, 0.0f, -dot(right, origin), -dot(up, origin), -dot(forward, origin), 1.0f);
    const float4x4 view_to_clip(1.0f / (tan_half * input.aspect), 0.0f, 0.0f, 0.0f, 0.0f, 1.0f / tan_half, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, -kNearPlane, 0.0f);
    const float2 size(float(input.width), float(input.height));
    const float4x4 pixel_offset(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
        2.0f * jitter.x / size.x, -2.0f * jitter.y / size.y, 0.0f, 1.0f);
    SimpleViewConstants view = zeroed<SimpleViewConstants>();
    view.matWorldToView = world_to_view;
    view.matViewToClip = view_to_clip;
    view.matWorldToClipNoOffset = world_to_view * view_to_clip;
    view.matWorldToClip = view.matWorldToClipNoOffset * pixel_offset;
    view.matClipToWorldNoOffset = inverse(view.matWorldToClipNoOffset);
    view.viewportSize = size;
    view.viewportSizeInv = float2(1.0f / size.x, 1.0f / size.y);
    view.pixelOffset = jitter;
    view.clipToWindowScale = float2(0.5f * size.x, -0.5f * size.y);
    view.clipToWindowBias = float2(0.5f * size.x, 0.5f * size.y);
    return view;
}

// RTXPT's firefly filter's threshold for a setting and the pre-exposed
// luminance of the mid grey (Sample::FireflyFilterThreshold).
float firefly_filter_threshold(const float setting, const float grey) {
    return setting * grey * (1.0e3f / std::sqrt(0.18f));
}

// The path tracer's constants: the environment's mip 0 (the sky cube has no
// other) and no firefly filter, which would bias it. Reference mode jitters
// every sample over its pixel. In real time, RTXPT's real-time defaults for
// DLSS-RR (SampleUI.h, Sample.cpp): a pixel's rays keep to its middle but
// for a jitter of a hundredth of a pixel, as the guides want them, and
// three denoising layers, built as deep as the settings say, the first
// replaced through a mirror while they allow it. A firefly filter the
// settings ask for is the frame's (RtxptFrame::record).
SampleConstants sample_constants(
    const RtxptFrameInput& input, const RtxptMode mode, const float environment, const std::uint32_t frame) {
    const RtxptSettings& settings = input.settings;
    SampleConstants constants = zeroed<SampleConstants>();
    PathTracerConstants& pt = constants.ptConsts;
    pt.imageWidth = input.width;
    pt.imageHeight = input.height;
    pt.perPixelJitterAAScale = mode == RtxptMode::realtime ? 0.01f : 1.0f;
    pt.bounceCount = settings.bounces;
    pt.diffuseBounceCount = settings.diffuse_bounces;
    pt.EnvironmentMapDiffuseSampleMIPLevel = 0.0f;
    pt.invSubSampleCount = 1.0f;
    pt.fireflyFilterThreshold = 0.0f;
    pt.preExposedGrayLuminance = 1.0f;
    pt.frameIndex = frame;
    if (mode == RtxptMode::realtime) {
        pt._activeDenoisingLayerCount = cDenoisingLayerCount;
        pt.maxDenoisingLayerVertexDepth =
            std::min({settings.layer_depth, cDenoisingLayerMaxVertexIndex, settings.bounces});
        pt.allowPrimarySurfaceReplacement = settings.primary_surface_replacement ? 1u : 0u;
        pt.denoisingLayersSplitStopThreshold = 0.95f;
        pt.genericTSLineStride = GenericTSComputeLineStride(input.width, input.height);
        pt.genericTSPlaneStride = GenericTSComputePlaneStride(input.width, input.height);
    }
    // A real-time frame's rays are jittered as DLSS-RR asks; its motion runs
    // to the last frame's view (RtxptFrame::record), none before one.
    const float2 jitter = mode == RtxptMode::realtime ? float2(input.jitter[0], input.jitter[1]) : float2(0.0f, 0.0f);
    pt.camera = camera(input, jitter);
    pt.prevCamera = pt.camera;
    constants.view = view_constants(input, jitter);
    constants.previousView = constants.view;
    constants.envMapSceneParams.Transform = float3x4::identity();
    constants.envMapSceneParams.InvTransform = float3x4::identity();
    constants.envMapSceneParams.ColorMultiplier = float3(environment, environment, environment);
    constants.envMapSceneParams.Enabled = environment > 0.0f ? 1.0f : 0.0f;
    constants.debug.pickX = -1;
    constants.debug.pickY = -1;
    constants.debug.imageWidth = static_cast<int>(input.width);
    constants.debug.imageHeight = static_cast<int>(input.height);
    return constants;
}

// SHaRC's constants (SharcIntegration::UpdateConstants), which its training
// and the fill share: its hash grid's levels are about the camera, and its
// resolve blends an entry's level with the one next to it as the camera
// moves from where it was the frame before. With SHaRC off no cone is ever
// wide enough for the fill to read the cache.
SharcConstants sharc_constants(const RtxptFrameInput& input, const float3 previous_origin) {
    const RtxptSettings& settings = input.settings;
    SharcConstants sharc = zeroed<SharcConstants>();
    sharc.AccumulationFrameNum = static_cast<int>(settings.sharc_accumulation_frames);
    sharc.StaleFrameNum = static_cast<int>(settings.sharc_stale_frames);
    sharc.EntriesNum = static_cast<int>(kSharcEntries);
    sharc.DownscaleFactor = static_cast<int>(kSharcDownscale);
    sharc.SceneScale = settings.sharc_scene_scale;
    sharc.MinRoughnessOverride = settings.sharc_roughness_min;
    sharc.MaterialDemodulation = 1;
    sharc.SeparateEmissive = 1;
    sharc.PathStateCapacity = ((input.width + kSharcDownscale - 1) / kSharcDownscale)
        * ((input.height + kSharcDownscale - 1) / kSharcDownscale);
    sharc.TerminateThreshold =
        settings.sharc ? settings.sharc_terminate_threshold : std::numeric_limits<float>::infinity();
    sharc.CameraPosition = float4(to_float3(input.origin), 0.0f);
    sharc.CameraPositionPrev = float4(previous_origin, 0.0f);
    return sharc;
}

// Whether real time draws the particle sheets: the frame has their layer,
// its motion and its tiles' words.
bool sheets_drawn(const RtxptFrameInput& input) {
    return input.transparency != VK_NULL_HANDLE && input.transparency_motion != VK_NULL_HANDLE
        && input.sheet_tiles != VK_NULL_HANDLE;
}

// Whether the frame binds the camera's own clouds of the last frame beside
// the clouds' images (shaders/rtxpt/minecraft_clouds.hlsli, CloudViewed):
// they hold this render's.
bool cloud_view_bound(const RtxptClouds& clouds) {
    return clouds.view != VK_NULL_HANDLE && clouds.view_depth != VK_NULL_HANDLE && clouds.view_extent[0] > 0.0f
        && clouds.view_extent[1] > 0.0f;
}

// Whether the frame binds the clouds' images (shaders/rtxpt/minecraft_clouds.hlsli):
// it has clouds, and their images and samplers.
// Whether the frame's field of waves is bound: its image and sampler, which
// the shaders read only then (MinecraftConstants.waterField.z).
bool wave_field_bound(const WaterWaveView& field) {
    return field.present && field.image != VK_NULL_HANDLE && field.sampler != VK_NULL_HANDLE;
}

bool clouds_bound(const RtxptClouds& clouds) {
    return clouds.data != nullptr && clouds.data->optics2[3] > 0.5f && clouds.shadow != VK_NULL_HANDLE
        && clouds.far_shadow != VK_NULL_HANDLE
        && clouds.environment != VK_NULL_HANDLE && clouds.environment_height != VK_NULL_HANDLE
        && clouds.clamp_sampler != VK_NULL_HANDLE
        && clouds.environment_sampler != VK_NULL_HANDLE;
}

// The body the clouds' shadows were made toward (shaders/world_rt_clouds.glsl,
// cloudBodyLight): the sun or the moon, whichever brings the more light
// (world_rt_sky.glsl, celestialPickWeight). xyz its direction; w the cosine
// of how far from it the sky cube holds its drawn disc's light, the disc's
// radius and two of the cube's texels, or 2 while neither lights the clouds.
float4 cloud_body(const frame::WorldRtSkyGpuData& sky) {
    float direction[3];
    bool by_sun = true;
    if (!frame::world_rt_cloud_body(sky, direction, by_sun)) {
        return float4(0.0f, 1.0f, 0.0f, 2.0f);
    }
    const float drawn = by_sun ? sky.sun_disc[0] : sky.moon_disc[0];
    const float reach = std::acos(std::clamp(1.0f - drawn, -1.0f, 1.0f)) + 4.0f / static_cast<float>(kCubeSize);
    return float4(direction[0], direction[1], direction[2], std::cos(std::min(reach, kPi)));
}

// A camera light's intensity in the measure RTXPT's paths keep: theirs takes
// no eta^2 across the water's surface (BxDF.hlsli, the delta lobe's weight),
// so radiance under it is 1 / eta^2 of what it is (n^2 cos d(omega) holds
// across), and a light under it shines 1 / eta^2 of its intensity
// (shaders/rtxpt/minecraft_water_light.hlsli).
float camera_light_medium_scale(const bool in_water) noexcept {
    constexpr float kWaterIor = 1.333f;
    return in_water ? 1.0f / (kWaterIor * kWaterIor) : 1.0f;
}

// RADSER2_COUNT_ANY_HITS=1, read once: the paths count their any-hit tests
// by pass and kind (MINECRAFT_COUNTER_ANY_HITS), at the cost of an atomic each,
// so a run that counts them is timed apart from one that does not.
bool any_hit_census() {
    static const bool census = [] {
        char* value = nullptr;
        std::size_t length = 0;
        const bool set = _dupenv_s(&value, &length, "RADSER2_COUNT_ANY_HITS") == 0 && value != nullptr
            && std::strcmp(value, "1") == 0;
        std::free(value);
        return set;
    }();
    return census;
}

MinecraftConstants minecraft_constants(const RtxptFrameInput& input, const std::uint32_t accumulated,
    const float pre_exposure, const float texture_lod_scale) {
    MinecraftConstants constants = zeroed<MinecraftConstants>();
    constants.diagnostics = uint4(any_hit_census() ? 1u : 0u, 0u, 0u, 0u);
#if RADSER2_GPU_COST
    // Dev builds: the per-pixel cost cells (shaders/rtxpt/minecraft_gpu_cost.hlsli).
    if (input.gpu_cost != 0) {
        constants.diagnostics.y = static_cast<std::uint32_t>(input.gpu_cost);
        constants.diagnostics.z = static_cast<std::uint32_t>(input.gpu_cost >> 32);
        constants.diagnostics.w = input.width | input.height << 16;
    }
#endif
    for (int group = 0; group < 8; ++group) {
        const float (&colour)[4] = input.emitter_groups[group];
        constants.emitterGroups[group] = float4(colour[0], colour[1], colour[2], colour[3]);
    }
    constants.waterAbsorption =
        float4(input.water_absorption[0], input.water_absorption[1], input.water_absorption[2], 0.0f);
    constants.waterScattering = float4(
        input.water_scattering[0], input.water_scattering[1], input.water_scattering[2], input.water_asymmetry);
    static_assert(MINECRAFT_WATER_CLASSES == frame::kWorldRtWaterClassSlots, "a class a slot");
    const std::size_t classes = std::min<std::size_t>(input.water_classes.size(), MINECRAFT_WATER_CLASSES);
    for (std::size_t index = 0; index < classes; ++index) {
        const frame::WorldRtWaterClassGpuData& water = input.water_classes[index];
        constants.waterClasses[3 * index] = float4(water.anchor[0], water.anchor[1], water.anchor[2], 1.0f);
        constants.waterClasses[3 * index + 1] =
            float4(water.absorption[0], water.absorption[1], water.absorption[2], water.absorption[3]);
        constants.waterClasses[3 * index + 2] =
            float4(water.scattering[0], water.scattering[1], water.scattering[2], 0.0f);
    }
    // A camera light's w: 1 under a water surface, 0 in the air.
    for (int hand = 0; hand < 2; ++hand) {
        const float scale = camera_light_medium_scale(input.hand_light_in_water[hand]);
        constants.handLightIntensity[hand] = float4(input.hand_light_intensity[hand][0] * scale,
            input.hand_light_intensity[hand][1] * scale, input.hand_light_intensity[hand][2] * scale, 0.0f);
        constants.handLightPosition[hand] = float4(input.hand_light_position[hand][0],
            input.hand_light_position[hand][1], input.hand_light_position[hand][2],
            input.hand_light_in_water[hand] ? 1.0f : 0.0f);
    }
    const float beam_scale = camera_light_medium_scale(input.flashlight_in_water);
    constants.flashlightIntensity = float4(input.flashlight_intensity[0] * beam_scale,
        input.flashlight_intensity[1] * beam_scale, input.flashlight_intensity[2] * beam_scale,
        input.flashlight_cos_edge);
    constants.flashlightPosition = float4(input.flashlight_position[0], input.flashlight_position[1],
        input.flashlight_position[2], input.flashlight_cos_full);
    constants.flashlightDirection = float4(input.flashlight_direction[0], input.flashlight_direction[1],
        input.flashlight_direction[2], input.flashlight_in_water ? 1.0f : 0.0f);
    static_assert(MINECRAFT_BOLT_LIGHTS == frame::kBoltMaxLights
            && MINECRAFT_BOLT_POINTS == frame::kBoltMaxChannelPoints,
        "the lightning's lights and points");
    if (input.bolts != nullptr && input.bolts->light_count > 0) {
        const frame::WorldRtBoltEmission& bolts = *input.bolts;
        constants.boltCounts = uint4(bolts.light_count, bolts.point_count, 0u, 0u);
        constants.boltColour = float4(bolts.colour[0] * pre_exposure, bolts.colour[1] * pre_exposure,
            bolts.colour[2] * pre_exposure, 0.0f);
        for (std::uint32_t i = 0; i < bolts.light_count; ++i) {
            const frame::WorldRtBoltEmission::Light& light = bolts.lights[i];
            constants.boltLights[i] =
                float4(light.position[0], light.position[1], light.position[2], light.intensity);
        }
        for (std::uint32_t i = 0; i < bolts.point_count; ++i) {
            const std::array<float, 4>& point = bolts.points[i];
            constants.boltPoints[i] = float4(point[0], point[1], point[2], point[3]);
        }
    }
    static_assert(MINECRAFT_WATER_MASKS == frame::kWorldRtWaterMaskCapacity, "a box a mask");
    if (input.water_masks != nullptr && input.water_masks->count > 0) {
        const frame::WorldRtWaterMasks& masks = *input.water_masks;
        const std::uint32_t count = std::min<std::uint32_t>(masks.count, MINECRAFT_WATER_MASKS);
        constants.waterMaskCount = uint4(count, 0u, 0u, 0u);
        constants.waterMaskBounds[0] = float4(masks.bounds.min_x, masks.bounds.min_y, masks.bounds.min_z, 0.0f);
        constants.waterMaskBounds[1] = float4(masks.bounds.max_x, masks.bounds.max_y, masks.bounds.max_z, 0.0f);
        for (std::uint32_t box = 0; box < count; ++box) {
            const frame::WorldRtWaterMask& mask = masks.boxes[box];
            for (int edge = 0; edge < 3; ++edge) {
                constants.waterMasks[3 * box + edge] = float4(mask.edges[edge][0], mask.edges[edge][1],
                    mask.edges[edge][2], mask.corner[edge]);
            }
        }
    }
    constants.textureTicks = input.texture_ticks;
    constants.materialFeatures = input.material_features;
    constants.accumulatedSamples = accumulated;
    constants.cameraMedium = input.camera_in_water ? MINECRAFT_MATERIAL_WATER
        : input.camera_in_ice ? MINECRAFT_MATERIAL_ICE : MINECRAFT_MATERIAL_OPAQUE;
    constants.preExposure = pre_exposure;
    constants.ambientLight = float4(input.ambient_light[0] * pre_exposure, input.ambient_light[1] * pre_exposure,
        input.ambient_light[2] * pre_exposure, 0.0f);
    constants.fogColour = float4(input.fog.colour[0], input.fog.colour[1], input.fog.colour[2], input.fog.colour[3]);
    constants.fogDistances =
        float4(input.fog.distances[0], input.fog.distances[1], input.fog.distances[2], input.fog.distances[3]);
    constants.fogSky = input.fog.sky ? 1u : 0u;
    constants.fogSkyFade = float4(input.fog.sky_end, 0.0f, 0.0f, 0.0f);
    constants.sheetLayers = input.sheet_layers;
    constants.textureLodScale = texture_lod_scale;
    // Ultra's relief is geometry, every full block's carved
    // (rtxpt/relief_surface.h): the bridge's march is for the other settings.
    const bool relief_on = input.settings.relief != RtxptRelief::off && input.settings.relief != RtxptRelief::ultra;
    const bool relief_derived = input.settings.relief == RtxptRelief::from_normals;
    constants.relief = float4(relief_on ? input.settings.relief_depth : 0.0f,
        relief_derived ? 1.0f : 0.0f,
        static_cast<float>(static_cast<std::uint32_t>(input.settings.relief_filter)),
        input.settings.relief_distance);
    constants.reliefSurface = float4(input.settings.relief == RtxptRelief::ultra ? input.settings.relief_depth : 0.0f,
        input.settings.relief_detail == RtxptReliefDetail::high ? 0.5f : 1.0f,
        input.settings.relief_sharp_corners ? 1.0f : 0.0f, 0.0f);
    // The water's waves over the frame's own pixel: they move every frame,
    // so Ray Reconstruction cannot gather their detail from its jittered
    // history as it does a still texture's, and a frame's samples are all a
    // moving pattern is ever resolved by. A quarter of the displayed pixel
    // had aliased into a moire past some 25 m at Performance and warped
    // under Ray Reconstruction (owner, 11-07: "The water waves alias and
    // warp with DLSSD"); the textures' bias, at the owner's +1, had filtered
    // them over two frame pixels at DLAA, the shore's image squeezed to the
    // waterline (owner, 11-07: "the water is also blurring too early").
    constants.waveFootprint = float4(1.0f, 0.0f, 0.0f, 0.0f);
    const FillRate fill = fill_rate(input.settings.fill_rate);
    constants.fillScaleX = fill.scale_x;
    constants.fillScaleY = fill.scale_y;
    constants.fillRateNum = fill.rate_num;
    constants.lowDiscrepancyBounces = input.settings.low_discrepancy ? 1u : 0u;
    // The clouds the GLSL trace's passes made, which the paths see past the
    // camera's own rays (shaders/rtxpt/minecraft_clouds.hlsli).
    if (input.weather && input.weather->map[2]) {
        const auto& w = *input.weather;
        constants.rainMap = uint4(w.map_address[0], w.map_address[1],
            std::bit_cast<std::uint32_t>(w.precipitation[2]), std::bit_cast<std::uint32_t>(w.precipitation[0]));
        constants.rainBounds = int4(w.map_bounds[0], w.map_bounds[1], w.map_bounds[2], w.map_bounds[3]);
        constants.rainInfo = float4(w.precipitation[3], w.detail[1], w.detail[0], w.layer[0]);
        constants.rainTilt = float4(w.detail[3], w.wind[3], 0.0f, 0.0f);
    }
    constants.cloudBody = float4(0.0f, 1.0f, 0.0f, 2.0f);
    if (clouds_bound(input.clouds)) {
        const frame::WorldRtCloudGpuData& clouds = *input.clouds.data;
        constants.cloudShadow = float4(clouds.shadow[0], clouds.shadow[1], clouds.shadow[2], 1.0f);
        constants.cloudFarShadow =
            float4(clouds.far_shadow[0], clouds.far_shadow[1], clouds.far_shadow[2], clouds.shadow[3]);
        constants.cloudGroundShadow = float4(clouds.ground_shadow[0], clouds.ground_shadow[1], clouds.ground_shadow[2],
            static_cast<float>(input.clouds.environment_parts));
        constants.cloudLayer = float4(clouds.air[2], clouds.air[3], clouds.optics2[2], clouds.wind[3]);
        if (input.sky != nullptr) {
            constants.cloudBody = cloud_body(*input.sky);
        }
        constants.cloudCamera = float4(to_float3(input.origin), input.clouds.previous ? 1.0f : 0.0f);
        constants.cloudPreviousCamera = float4(to_float3(input.clouds.previous_origin), 0.0f);
        if (cloud_view_bound(input.clouds)) {
            constants.cloudView = float4(input.clouds.view_extent[0], input.clouds.view_extent[1], 1.0f, 0.0f);
        }
    }
    return constants;
}

// What SHaRC's training traces with: the frame's constants with its own
// bounces, textures and firefly filter (SharcIntegration::
// ApplyTrainingConstantOverrides), the filter's threshold scaled as the
// sample scales its own at the grey of 1 (GOAL.md: RTXPT's sample takes
// its tone mapper's). The bridge takes the textures' level of detail as a
// scale of the ray's cone (path_tracer_surface_bridge_minecraft.hlsli): a
// level more is a cone twice as wide.
void sharc_training_constants(
    const RtxptSettings& settings, SampleConstants& constants, MinecraftConstants& minecraft) {
    PathTracerConstants& pt = constants.ptConsts;
    pt.bounceCount = settings.sharc_bounces;
    pt.diffuseBounceCount = settings.sharc_diffuse_bounces;
    pt.fireflyFilterThreshold = firefly_filter_threshold(kSharcFireflyThreshold, 1.0f);
    minecraft.textureLodScale *= std::exp2(kSharcTextureLodBias);
    minecraft.waveFootprint.x *= std::exp2(kSharcTextureLodBias);
    // The cache's light follows no relief: its surfaces are seen from afar.
    minecraft.relief = float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// What the mean holds still for: a change to any of it starts it over. Not
// the sky, which turns slowly with the day, nor the textures' animation,
// both of which the mean then follows.
struct ViewKey {
    float origin[3]{};
    float right[3]{};
    float up[3]{};
    float forward[3]{};
    float vertical_fov_radians = 0.0f;
    float aspect = 0.0f;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    float emitter_groups[8][4]{};
    float water_absorption[3]{};
    float water_scattering[3]{};
    float water_asymmetry = 0.0f;
    std::uint32_t material_features = 0;
    bool camera_in_water = false;
    bool camera_in_ice = false;
    float texture_lod_scale = 0.0f;
    std::uint32_t bounces = 0;
    std::uint32_t diffuse_bounces = 0;
    bool low_discrepancy = false;
    float relief_depth = 0.0f;
    float relief_distance = 0.0f;
    std::uint32_t relief = 0;
    RtxptReliefFilter relief_filter = RtxptReliefFilter::automatic;
    RtxptReliefDetail relief_detail = RtxptReliefDetail::high;
    bool sharp_corners = true;
    std::uint64_t scene_revision = 0;

    bool operator==(const ViewKey&) const = default;
};

ViewKey view_key(const RtxptFrameInput& input, const float texture_lod_scale) {
    ViewKey key;
    std::memcpy(key.origin, input.origin, sizeof(key.origin));
    std::memcpy(key.right, input.right, sizeof(key.right));
    std::memcpy(key.up, input.up, sizeof(key.up));
    std::memcpy(key.forward, input.forward, sizeof(key.forward));
    key.vertical_fov_radians = input.vertical_fov_radians;
    key.aspect = input.aspect;
    key.width = input.width;
    key.height = input.height;
    std::memcpy(key.emitter_groups, input.emitter_groups, sizeof(key.emitter_groups));
    std::memcpy(key.water_absorption, input.water_absorption, sizeof(key.water_absorption));
    std::memcpy(key.water_scattering, input.water_scattering, sizeof(key.water_scattering));
    key.water_asymmetry = input.water_asymmetry;
    key.material_features = input.material_features;
    key.camera_in_water = input.camera_in_water;
    key.camera_in_ice = input.camera_in_ice;
    key.texture_lod_scale = texture_lod_scale;
    key.bounces = input.settings.bounces;
    key.diffuse_bounces = input.settings.diffuse_bounces;
    key.low_discrepancy = input.settings.low_discrepancy;
    key.relief_depth = input.settings.relief_depth;
    key.relief_distance = input.settings.relief_distance;
    key.relief = static_cast<std::uint32_t>(input.settings.relief);
    key.relief_filter = input.settings.relief_filter;
    key.relief_detail = input.settings.relief_detail;
    key.sharp_corners = input.settings.relief_sharp_corners;
    key.scene_revision = input.scene_revision;
    return key;
}

// A library's pipeline: its raygen, its miss and one hit group of its
// closest and any hit for every instance (all the TLAS's instances take hit
// group 0), and its shader table.
struct TracePipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    device::BufferResource shader_table{};
    VkStridedDeviceAddressRegionKHR raygen{};
    VkStridedDeviceAddressRegionKHR miss{};
    VkStridedDeviceAddressRegionKHR hit{};
    VkStridedDeviceAddressRegionKHR hit_columns{};
    VkStridedDeviceAddressRegionKHR callable{};
};

}  // namespace

struct RtxptFrame::State {
    nvrhi::DeviceHandle device;
    VkDevice vk = VK_NULL_HANDLE;
    RtxptPipelineFunctions functions;
    RtxptMode mode = RtxptMode::reference;
    std::uint32_t slot_count = 0;

    EnvMapImportance env_importance;
    // The sky cube RGBA16F in VK_IMAGE_LAYOUT_GENERAL, NVRHI's permanent
    // state for it, and its views, NVRHI's.
    nvrhi::TextureHandle cube;
    VkImageView cube_sampled = VK_NULL_HANDLE;
    VkImageView cube_storage = VK_NULL_HANDLE;
    nvrhi::BufferHandle sample_constants;
    nvrhi::BufferHandle minecraft_constants;
    // In real time, SHaRC's training's own.
    nvrhi::BufferHandle sharc_sample_constants;
    nvrhi::BufferHandle sharc_minecraft_constants;
    nvrhi::CommandListHandle commands;
    VkSampler environment_sampler = VK_NULL_HANDLE;
    // The bake's GPU time on its own submission, outside the frame's
    // stamps, whole and by stage (RtxptBakeSeconds): NVRHI's timer queries
    // in turn, each set read once NVRHI finds its results (pollTimerQuery
    // waits for nothing) and only then used again; the seconds read since
    // the last were taken.
    struct BakeTimers {
        nvrhi::TimerQueryHandle whole, environment, lights, local;
    };
    std::array<BakeTimers, 8> bake_timers;
    std::array<bool, 8> bake_timer_started{};
    std::size_t bake_timer_next = 0;
    std::vector<RtxptBakeSeconds> bake_seconds;
    // The pipelines' statistics lines (pipeline_statistics), until taken.
    std::vector<std::string> pipeline_statistics;
    // The last bake's CPU time, whole, its lights' and its submission's
    // (µs).
    std::uint64_t bake_micros = 0;
    std::uint64_t bake_lights_micros = 0;
    std::uint64_t bake_submit_micros = 0;
    // And up to the submission step by step (RtxptFrameResult).
    std::array<std::uint32_t, 7> bake_steps_micros{};

    // Set 0 and the layout every pass of the mode takes; reference mode's
    // library, or the real-time build's, SHaRC's training and resolve, the
    // fill, the filter of the specular hit distances and the DLSS-RR guides
    // pass after them.
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    TracePipeline reference;
    TracePipeline build;
    TracePipeline sharc;
    TracePipeline fill;
    TracePipeline fill_slim;
    VkPipeline sharc_resolve = VK_NULL_HANDLE;
    VkPipeline sharc_rescale = VK_NULL_HANDLE;
    VkPipeline spec_hit_t = VK_NULL_HANDLE;
    VkPipeline guides = VK_NULL_HANDLE;
    // The particle sheets' pass after the guides, into DLSS-RR's
    // transparency layer.
    VkPipeline rain = VK_NULL_HANDLE;
    VkPipeline sheets = VK_NULL_HANDLE;
    // The map of the water around the camera, which the rays read by its
    // device address, and its survey pass.
    device::BufferResource water_map{};
    VkDeviceAddress water_map_address = 0;
    // The window the last recorded frame surveyed.
    std::int32_t water_window[2]{};
    VkPipeline water_survey = VK_NULL_HANDLE;
    // The water's media over the map's window, its passes along x and z.
    VkPipeline water_media_x = VK_NULL_HANDLE;
    VkPipeline water_media_z = VK_NULL_HANDLE;
    // The water past the map's window, its edge measured each frame.
    VkPipeline water_past = VK_NULL_HANDLE;
    // The light the water scatters toward the camera under it at Ultra
    // water (shaders/rtxpt/minecraft_water.hlsl, ScatterWaterLight): its
    // froxels' buffer and its three passes.
    device::BufferResource water_light{};
    VkDeviceAddress water_light_address = 0;
    VkPipeline water_sun = VK_NULL_HANDLE;
    VkPipeline water_scatter = VK_NULL_HANDLE;
    VkPipeline water_gather = VK_NULL_HANDLE;
    // SHaRC's cache in real time, in NVRHI's permanent states: its hash
    // entries, what the frame's training gathers for each and their
    // resolved radiance, cleared once (SharcIntegration's buffers).
    nvrhi::BufferHandle sharc_hash_entries;
    nvrhi::BufferHandle sharc_accumulation;
    nvrhi::BufferHandle sharc_resolved;
    // SHaRC as the last real-time frame ran it, and whether the next bake
    // empties its cache: a frame that turns it on, or changes the scale of
    // its grid, whose voxels the entries name, starts it afresh.
    bool sharc_on = false;
    float sharc_scene_scale = 0.0f;
    bool sharc_clear = false;

    VkDescriptorSetLayout sky_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout sky_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline sky_pipeline = VK_NULL_HANDLE;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    // In real time, SHaRC's training's: set 0 over its own constants.
    std::vector<VkDescriptorSet> sharc_sets;
    std::vector<VkDescriptorSet> sky_sets;
    // In real time, the camera's clouds' march's second set, the build's
    // first hits (frame/world_rt_frame_graph.h,
    // kWorldRtCloudMarchFirstHitsBinding), and its layout.
    VkDescriptorSetLayout first_hits_layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> first_hit_sets;
    // Per slot, host-visible: what its last frame's paths counted
    // (MINECRAFT_COUNTER_*), read when the slot comes round again.
    std::vector<device::BufferResource> counters;
    device::BufferResource debug_feedback{};

    // The extent's: the baker, the typed views of its buffers, and reference
    // mode's mean or the real-time passes' denoising layers, specular hit
    // distances and SHaRC's training's path state.
    std::unique_ptr<LightsBaker> baker;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t rows = 0;
    VkBufferView emitter_light_bases = VK_NULL_HANDLE;
    VkBufferView proxy_counters = VK_NULL_HANDLE;
    VkBufferView proxy_indices = VK_NULL_HANDLE;
    VkBufferView local_sampling = VK_NULL_HANDLE;
    VkBufferView weights_boost = VK_NULL_HANDLE;
    device::ImageResource accumulation{};
    nvrhi::TextureHandle stable_radiance;
    nvrhi::TextureHandle layers_header;
    nvrhi::BufferHandle layers;
    nvrhi::TextureHandle specular_hit_t;
    nvrhi::TextureHandle specular_hit_t_scratch;
    nvrhi::BufferHandle sharc_path_state;
    // The feedback starts over and its images are cleared at the next bake.
    bool fresh_feedback = true;
    // The history epoch the frames before ran in (RtxptFrameInput::history_epoch).
    std::uint64_t history_epoch = 0;
    bool history_epoch_known = false;

    // What a frame's command buffer leaves the next: the GPU's state that
    // the next frame's passes build on, and the view its motion runs to.
    struct Temporal {
        // log2 of the pre-exposure SHaRC's resolved radiance holds; unknown
        // before the first frame.
        bool exposure_known = false;
        int exposure_log2 = 0;
        // The view and the camera of the frame, which the next one's motion
        // runs to and SHaRC's resolve moves from.
        bool has_previous_view = false;
        SimpleViewConstants previous_view{};
        float3 previous_origin{0.0f, 0.0f, 0.0f};
        // What the sky cube's texels hold their radiance times; 0 before a
        // frame made it. And the part of its rows the next frame makes.
        float cube_scale = 0.0f;
        std::uint32_t cube_part = 0;
        // The sky the last frame's cube drew, and the history epoch it drew
        // it in (sky_holds).
        frame::WorldRtSkyGpuData cube_sky{};
        std::uint64_t cube_epoch = 0;
        // Reference mode's mean: its image in GENERAL, the samples in it
        // and what it holds still for.
        bool accumulation_initialized = false;
        std::uint32_t samples = 0;
        bool has_key = false;
        ViewKey key{};
        // The samples' index.
        std::uint32_t frame = 0;
        // The water map: filled with words no column matches.
        bool water_map_filled = false;
    };
    // The last submitted frame's, which the next frame starts from, and the
    // last recorded frame's, which take its place once that is submitted
    // (RtxptFrame::commit).
    Temporal temporal;
    Temporal recorded;
    bool recorded_pending = false;
    // The next frame's sky cube the last record() left to the caller
    // (RtxptFrameInput::sky_cube_later, record_sky_cube); recorded takes its
    // scale, part and sky as for a cube record() makes.
    bool cube_pending = false;
    SkyCubePush cube_push{};
    // NEE-AT's bakes, consecutive: each on its own submission.
    std::int64_t bake_frame = -1;
    diag::CountersSnapshot::RtxptCounters counts{};
};

namespace {

void destroy_buffer_view(const VkDevice device, VkBufferView& view) {
    if (view != VK_NULL_HANDLE) {
        vkDestroyBufferView(device, view, nullptr);
        view = VK_NULL_HANDLE;
    }
}

VkBufferView make_buffer_view(const VkDevice device, nvrhi::IBuffer* buffer, const VkFormat format) {
    VkBufferViewCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
    info.buffer = buffer->getNativeObject(nvrhi::ObjectTypes::VK_Buffer);
    info.format = format;
    info.range = VK_WHOLE_SIZE;
    VkBufferView view = VK_NULL_HANDLE;
    check(vkCreateBufferView(device, &info, nullptr, &view), "vkCreateBufferView rtxpt");
    return view;
}

void release_extent(RtxptFrame::State& s, device::GpuRuntimeContext& runtime) {
    destroy_buffer_view(s.vk, s.emitter_light_bases);
    destroy_buffer_view(s.vk, s.proxy_counters);
    destroy_buffer_view(s.vk, s.proxy_indices);
    destroy_buffer_view(s.vk, s.local_sampling);
    destroy_buffer_view(s.vk, s.weights_boost);
    if (s.accumulation.image != VK_NULL_HANDLE) {
        device::destroy_image(runtime, s.accumulation);
    }
    s.accumulation = {};
    s.temporal.accumulation_initialized = false;
    s.recorded_pending = false;
    s.stable_radiance = nullptr;
    s.layers_header = nullptr;
    s.layers = nullptr;
    s.specular_hit_t = nullptr;
    s.specular_hit_t_scratch = nullptr;
    s.sharc_path_state = nullptr;
    s.baker.reset();
    s.width = 0;
    s.height = 0;
    s.rows = 0;
}

void release_trace_pipeline(RtxptFrame::State& s, device::GpuRuntimeContext& runtime, TracePipeline& pass) {
    if (pass.pipeline != VK_NULL_HANDLE && s.vk != VK_NULL_HANDLE) {
        vkDestroyPipeline(s.vk, pass.pipeline, nullptr);
    }
    if (pass.shader_table.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, pass.shader_table);
    }
    pass = {};
}

void release(RtxptFrame::State& s, device::GpuRuntimeContext& runtime) {
    release_extent(s, runtime);
    release_trace_pipeline(s, runtime, s.reference);
    release_trace_pipeline(s, runtime, s.build);
    release_trace_pipeline(s, runtime, s.sharc);
    release_trace_pipeline(s, runtime, s.fill);
    release_trace_pipeline(s, runtime, s.fill_slim);
    const VkDevice device = s.vk;
    if (device != VK_NULL_HANDLE) {
        if (s.pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, s.pool, nullptr);
        }
        if (s.sharc_resolve != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, s.sharc_resolve, nullptr);
        }
        if (s.sharc_rescale != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, s.sharc_rescale, nullptr);
        }
        if (s.spec_hit_t != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, s.spec_hit_t, nullptr);
        }
        if (s.guides != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, s.guides, nullptr);
        }
        if (s.rain != VK_NULL_HANDLE) vkDestroyPipeline(device, s.rain, nullptr);
        if (s.sheets != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, s.sheets, nullptr);
        }
        for (const VkPipeline pipeline : {s.water_survey, s.water_media_x,
                 s.water_media_z, s.water_past, s.water_sun, s.water_scatter, s.water_gather}) {
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, pipeline, nullptr);
            }
        }
        if (s.pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, s.pipeline_layout, nullptr);
        }
        if (s.set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, s.set_layout, nullptr);
        }
        if (s.sky_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, s.sky_pipeline, nullptr);
        }
        if (s.sky_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, s.sky_pipeline_layout, nullptr);
        }
        if (s.sky_set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, s.sky_set_layout, nullptr);
        }
        if (s.first_hits_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, s.first_hits_layout, nullptr);
        }
        if (s.environment_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, s.environment_sampler, nullptr);
        }
    }
    s.pool = VK_NULL_HANDLE;
    s.sets.clear();
    s.sharc_sets.clear();
    s.sky_sets.clear();
    s.first_hits_layout = VK_NULL_HANDLE;
    s.first_hit_sets.clear();
    s.sharc_resolve = VK_NULL_HANDLE;
    s.sharc_rescale = VK_NULL_HANDLE;
    s.spec_hit_t = VK_NULL_HANDLE;
    s.guides = VK_NULL_HANDLE;
    s.rain = VK_NULL_HANDLE;
    s.sheets = VK_NULL_HANDLE;
    s.water_survey = VK_NULL_HANDLE;
    s.water_media_x = VK_NULL_HANDLE;
    s.water_media_z = VK_NULL_HANDLE;
    s.water_past = VK_NULL_HANDLE;
    s.water_sun = VK_NULL_HANDLE;
    s.water_scatter = VK_NULL_HANDLE;
    s.water_gather = VK_NULL_HANDLE;
    if (s.water_map.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, s.water_map);
    }
    s.water_map_address = 0;
    if (s.water_light.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, s.water_light);
    }
    s.water_light_address = 0;
    s.pipeline_layout = VK_NULL_HANDLE;
    s.set_layout = VK_NULL_HANDLE;
    s.sky_pipeline = VK_NULL_HANDLE;
    s.sky_pipeline_layout = VK_NULL_HANDLE;
    s.sky_set_layout = VK_NULL_HANDLE;
    s.environment_sampler = VK_NULL_HANDLE;
    for (device::BufferResource& buffer : s.counters) {
        if (buffer.buffer != VK_NULL_HANDLE) {
            device::destroy_buffer(runtime, buffer);
        }
    }
    s.counters.clear();
    if (s.debug_feedback.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, s.debug_feedback);
    }
    s.cube_sampled = VK_NULL_HANDLE;
    s.cube_storage = VK_NULL_HANDLE;
    s.cube = nullptr;
    s.sample_constants = nullptr;
    s.minecraft_constants = nullptr;
    s.sharc_sample_constants = nullptr;
    s.sharc_minecraft_constants = nullptr;
    s.sharc_hash_entries = nullptr;
    s.sharc_accumulation = nullptr;
    s.sharc_resolved = nullptr;
    s.commands = nullptr;
    s.env_importance = EnvMapImportance{};
    if (s.device) {
        s.device->runGarbageCollection();
    }
    s.device = nullptr;
}

VkShaderModule make_module(const VkDevice device, const std::uint8_t* code, const std::size_t size, const char* name) {
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = size;
    info.pCode = reinterpret_cast<const std::uint32_t*>(code);
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device, &info, nullptr, &module), name);
    return module;
}

// Set 0 and the pipeline layout of set 0, the texture store's set and the
// push constants, which every pass of the frame takes.
void make_layouts(const VkDevice vk, const VkDescriptorSetLayout texture_layout, VkDescriptorSetLayout& set_layout,
    VkPipelineLayout& pipeline_layout) {
    std::array<VkDescriptorSetLayoutBinding, kBindings.size()> bindings{};
    std::array<VkDescriptorBindingFlags, kBindings.size()> binding_flags{};
    for (std::size_t index = 0; index < kBindings.size(); ++index) {
        bindings[index].binding = kBindings[index].binding;
        bindings[index].descriptorType = kBindings[index].type;
        bindings[index].descriptorCount = 1;
        bindings[index].stageFlags = kStages;
        binding_flags[index] = kBindings[index].partial ? VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT : 0;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flags_info.bindingCount = static_cast<std::uint32_t>(binding_flags.size());
    flags_info.pBindingFlags = binding_flags.data();
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.pNext = &flags_info;
    layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
    layout_info.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(vk, &layout_info, nullptr, &set_layout), "vkCreateDescriptorSetLayout rtxpt");
    const std::array<VkDescriptorSetLayout, 2> set_layouts{set_layout, texture_layout};
    VkPushConstantRange push{};
    push.stageFlags = kStages;
    push.size = sizeof(SampleMiniConstants);
    VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = static_cast<std::uint32_t>(set_layouts.size());
    pipeline_layout_info.pSetLayouts = set_layouts.data();
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push;
    check(vkCreatePipelineLayout(vk, &pipeline_layout_info, nullptr, &pipeline_layout), "vkCreatePipelineLayout rtxpt");
}

// The driver's statistics of each of a pipeline's executables, a line each
// into `lines`: RTXPT_PIPELINE_STATS pipeline=<name> executable=<its name>
// <statistic>=<value>.
void pipeline_statistics(const VkDevice device, const VkPipeline pipeline, const char* name,
    std::vector<std::string>& lines) {
    const auto properties_of = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
    const auto statistics_of = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
    if (properties_of == nullptr || statistics_of == nullptr) {
        return;
    }
    const auto word = [](const char* text) {
        std::string out(text);
        std::replace(out.begin(), out.end(), ' ', '_');
        return out;
    };
    VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    info.pipeline = pipeline;
    std::uint32_t count = 0;
    if (properties_of(device, &info, &count, nullptr) != VK_SUCCESS) {
        return;
    }
    std::vector<VkPipelineExecutablePropertiesKHR> executables(count);
    for (VkPipelineExecutablePropertiesKHR& executable : executables) {
        executable.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    }
    if (properties_of(device, &info, &count, executables.data()) != VK_SUCCESS) {
        return;
    }
    for (std::uint32_t index = 0; index < count; ++index) {
        VkPipelineExecutableInfoKHR executable{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        executable.pipeline = pipeline;
        executable.executableIndex = index;
        std::uint32_t statistics = 0;
        if (statistics_of(device, &executable, &statistics, nullptr) != VK_SUCCESS) {
            continue;
        }
        std::vector<VkPipelineExecutableStatisticKHR> values(statistics);
        for (VkPipelineExecutableStatisticKHR& value : values) {
            value.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        }
        if (statistics_of(device, &executable, &statistics, values.data()) != VK_SUCCESS) {
            continue;
        }
        std::string line = std::string("RTXPT_PIPELINE_STATS pipeline=") + name + " executable="
            + word(executables[index].name);
        for (const VkPipelineExecutableStatisticKHR& value : values) {
            line += " " + word(value.name) + "=";
            switch (value.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                line += value.value.b32 ? "true" : "false";
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                line += std::to_string(value.value.i64);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                line += std::to_string(value.value.u64);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
                line += std::to_string(value.value.f64);
                break;
            default:
                line += "?";
                break;
            }
        }
        lines.push_back(std::move(line));
    }
}

// A library's shader groups (compile_trace_pipeline), which its shader table
// lays out (make_shader_table).
constexpr std::uint32_t kTraceGroups = 12;

// A library's pipeline over its shaders on `layout`, compiled across the
// device's threads (device/deferred_pipeline.h); with the driver's statistics
// added to `statistics` under `name` where the device captures them. Any
// thread.
VkPipeline compile_trace_pipeline(const VkDevice vk, const RtxptPipelineFunctions& functions,
    const VkPipelineLayout layout, const std::uint8_t* code, const std::size_t size, const char* name,
    std::vector<std::string>& statistics) {
    const VkShaderModule module = make_module(vk, code, size, "vkCreateShaderModule rtxpt");
    VkShaderModule intersect_module = VK_NULL_HANDLE;
    VkShaderModule intersect_columns_module = VK_NULL_HANDLE;
    try {
        intersect_module = make_module(vk, rtxpt_shaders::MinecraftReliefIntersection,
            rtxpt_shaders::MinecraftReliefIntersection_size, "vkCreateShaderModule relief intersection");
        intersect_columns_module = make_module(vk, rtxpt_shaders::MinecraftReliefIntersectionColumns,
            rtxpt_shaders::MinecraftReliefIntersectionColumns_size, "vkCreateShaderModule relief intersection columns");
    } catch (...) {
        if (intersect_columns_module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(vk, intersect_columns_module, nullptr);
        }
        if (intersect_module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(vk, intersect_module, nullptr);
        }
        vkDestroyShaderModule(vk, module, nullptr);
        throw;
    }
    const std::array<std::tuple<VkShaderStageFlagBits, const char*, VkShaderModule>, 15> entries{{
        {VK_SHADER_STAGE_RAYGEN_BIT_KHR, "RayGen", module},
        {VK_SHADER_STAGE_MISS_BIT_KHR, "Miss", module},
        {VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, "ClosestHit", module},
        {VK_SHADER_STAGE_ANY_HIT_BIT_KHR, "AnyHit", module},
        {VK_SHADER_STAGE_INTERSECTION_BIT_KHR, "ReliefIntersection", intersect_module},
        {VK_SHADER_STAGE_ANY_HIT_BIT_KHR, "ReliefAnyHit", module},
        {VK_SHADER_STAGE_MISS_BIT_KHR, "ShadowMiss", module},
        {VK_SHADER_STAGE_ANY_HIT_BIT_KHR, "ShadowAnyHit", module},
        {VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, "ShadowClosestHit", module},
        {VK_SHADER_STAGE_INTERSECTION_BIT_KHR, "ReliefVisibilityIntersection", intersect_module},
        {VK_SHADER_STAGE_ANY_HIT_BIT_KHR, "ShadowReliefAnyHit", module},
        {VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, "WaterSurfaceClosestHit", module},
        {VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, "WaterBlockedClosestHit", module},
        {VK_SHADER_STAGE_INTERSECTION_BIT_KHR, "ReliefIntersection", intersect_columns_module},
        {VK_SHADER_STAGE_INTERSECTION_BIT_KHR, "ReliefVisibilityIntersection", intersect_columns_module},
    }};
    std::array<VkPipelineShaderStageCreateInfo, 15> all_stages{};
    for (std::size_t index = 0; index < entries.size(); ++index) {
        all_stages[index].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        all_stages[index].stage = std::get<0>(entries[index]);
        all_stages[index].module = std::get<2>(entries[index]);
        all_stages[index].pName = std::get<1>(entries[index]);
    }
    std::array<VkRayTracingShaderGroupCreateInfoKHR, kTraceGroups> groups{};
    for (VkRayTracingShaderGroupCreateInfoKHR& group : groups) {
        group.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        group.generalShader = VK_SHADER_UNUSED_KHR;
        group.closestHitShader = VK_SHADER_UNUSED_KHR;
        group.anyHitShader = VK_SHADER_UNUSED_KHR;
        group.intersectionShader = VK_SHADER_UNUSED_KHR;
    }
    // 0: RayGen
    groups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    groups[0].generalShader = 0;
    // 1..2: Miss, ShadowMiss
    groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    groups[1].generalShader = 1;
    groups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    groups[2].generalShader = 6;
    // 3..4 (hit 0..1): Primary/bounce triangles and carved blocks (general)
    groups[3].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
    groups[3].closestHitShader = 2;
    groups[3].anyHitShader = 3;
    groups[4].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    groups[4].intersectionShader = 4;
    groups[4].closestHitShader = 2;
    groups[4].anyHitShader = 5;
    // 5..6 (hit 2..3): Visibility/air triangles and carved blocks (general)
    groups[5].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
    groups[5].closestHitShader = 8;
    groups[5].anyHitShader = 7;
    groups[6].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    groups[6].intersectionShader = 9;
    groups[6].closestHitShader = 8;
    groups[6].anyHitShader = 10;
    // 7..8 (hit 4..5): Water-surface triangles and carved blocks (general)
    groups[7].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
    groups[7].closestHitShader = 11;
    groups[7].anyHitShader = 7;
    groups[8].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    groups[8].intersectionShader = 4;
    groups[8].closestHitShader = 12;
    groups[8].anyHitShader = 10;
    // 9..11: Carved-block hit groups specialized for non-smooth filters (columns/pixelated)
    groups[9].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    groups[9].intersectionShader = 13;
    groups[9].closestHitShader = 2;
    groups[9].anyHitShader = 5;
    groups[10].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    groups[10].intersectionShader = 14;
    groups[10].closestHitShader = 8;
    groups[10].anyHitShader = 10;
    groups[11].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    groups[11].intersectionShader = 13;
    groups[11].closestHitShader = 12;
    groups[11].anyHitShader = 10;
    VkRayTracingPipelineCreateInfoKHR pipeline_info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    // Every group has its shaders. With the micromaps, a cut-out's texels the
    // micromap knows skip the any-hit shader, as the GLSL trace's pipeline
    // lets them (frame/world_rt_pipeline_cache.cpp).
    pipeline_info.flags = VK_PIPELINE_CREATE_RAY_TRACING_NO_NULL_ANY_HIT_SHADERS_BIT_KHR
        | VK_PIPELINE_CREATE_RAY_TRACING_NO_NULL_CLOSEST_HIT_SHADERS_BIT_KHR
        | VK_PIPELINE_CREATE_RAY_TRACING_NO_NULL_MISS_SHADERS_BIT_KHR
        | (functions.opacity_micromap ? VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT : 0)
        | (functions.capture_statistics ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0);
    pipeline_info.stageCount = static_cast<std::uint32_t>(all_stages.size());
    pipeline_info.pStages = all_stages.data();
    pipeline_info.groupCount = static_cast<std::uint32_t>(groups.size());
    pipeline_info.pGroups = groups.data();
    pipeline_info.maxPipelineRayRecursionDepth = 2;
    pipeline_info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult created =
        device::create_ray_tracing_pipeline_joined(vk, functions.create_ray_tracing_pipelines, pipeline_info, pipeline);
    vkDestroyShaderModule(vk, intersect_columns_module, nullptr);
    vkDestroyShaderModule(vk, intersect_module, nullptr);
    vkDestroyShaderModule(vk, module, nullptr);
    check(created, "vkCreateRayTracingPipelinesKHR rtxpt");
    if (functions.capture_statistics) {
        pipeline_statistics(vk, pipeline, name, statistics);
    }
    return pipeline;
}

// A compiled library's pipeline with its shader table, which it then owns: one
// record a group, each on the base alignment. Hit records:
// - 0, 1: primary/bounce rays (triangles, carved blocks);
// - 2, 3: visibility/air rays (triangles, carved blocks with fast-path);
// - 4, 5: water-surface rays (triangles, carved blocks).
// Miss records: 0 path miss, 1 shadow/water miss.
TracePipeline make_shader_table(RtxptFrame::State& s, device::GpuRuntimeContext& runtime, const VkPipeline pipeline) {
    TracePipeline pass;
    pass.pipeline = pipeline;
    const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& properties = s.functions.properties;
    const std::uint32_t handle_size = properties.shaderGroupHandleSize;
    const VkDeviceSize stride = align_up(handle_size, properties.shaderGroupBaseAlignment);
    // SBT records: 0 RayGen, 1..2 Miss, 3..8 General hit table (6), 9..14 Columns hit table (6).
    static constexpr std::array<std::size_t, 15> kRecordGroups{
        0, 1, 2,
        3, 4, 5, 6, 7, 8,
        3, 9, 5, 10, 7, 11,
    };
    try {
        std::vector<std::uint8_t> handles(std::size_t{kTraceGroups} * handle_size);
        check(s.functions.get_ray_tracing_shader_group_handles(s.vk, pass.pipeline, 0, kTraceGroups, handles.size(),
                  handles.data()),
            "vkGetRayTracingShaderGroupHandlesKHR rtxpt");
        std::vector<std::uint8_t> records(static_cast<std::size_t>(stride * kRecordGroups.size()), 0);
        for (std::size_t record = 0; record < kRecordGroups.size(); ++record) {
            std::memcpy(records.data() + record * stride, handles.data() + kRecordGroups[record] * handle_size,
                handle_size);
        }
        pass.shader_table = device::create_buffer(runtime, records.size(),
            VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            device::GpuMemoryPool::general, properties.shaderGroupBaseAlignment);
        device::upload_host_visible(runtime, pass.shader_table, records.data(), records.size());
    } catch (...) {
        release_trace_pipeline(s, runtime, pass);
        throw;
    }
    const VkDeviceAddress address = device::buffer_address(runtime, pass.shader_table);
    pass.raygen = {address, stride, stride};
    pass.miss = {address + stride, stride, 2 * stride};
    pass.hit = {address + 3 * stride, stride, 6 * stride};
    pass.hit_columns = {address + 9 * stride, stride, 6 * stride};
    pass.callable = {};
    return pass;
}

// A compute pass of the frame, over set 0's layout: SHaRC's resolve, the
// filter of the specular hit distances, the DLSS-RR guides pass, the water's.
// Any thread.
VkPipeline make_compute_pipeline(const VkDevice vk, const VkPipelineLayout layout, const std::uint8_t* code,
    const std::size_t size, const char* entry, const char* name) {
    const VkShaderModule module = make_module(vk, code, size, name);
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = module;
    pipeline_info.stage.pName = entry;
    pipeline_info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult created = vkCreateComputePipelines(vk, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
    vkDestroyShaderModule(vk, module, nullptr);
    check(created, name);
    return pipeline;
}

// The sky cube's pass and its own layouts. Any thread.
void make_sky_pipeline(const VkDevice vk, VkDescriptorSetLayout& set_layout, VkPipelineLayout& pipeline_layout,
    VkPipeline& pipeline) {
    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    bindings[0].binding = kSkyCubeBinding;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = kSkyCameraHistoryBinding;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
    layout_info.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(vk, &layout_info, nullptr, &set_layout),
        "vkCreateDescriptorSetLayout rtxpt sky cube");
    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.size = sizeof(SkyCubePush);
    VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &set_layout;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push;
    check(vkCreatePipelineLayout(vk, &pipeline_layout_info, nullptr, &pipeline_layout),
        "vkCreatePipelineLayout rtxpt sky cube");
    const VkShaderModule module = make_module(vk, renderer_shaders::world_rt_sky_cube_comp,
        renderer_shaders::world_rt_sky_cube_comp_size, "vkCreateShaderModule world_rt_sky_cube");
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = module;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = pipeline_layout;
    const VkResult created = vkCreateComputePipelines(vk, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
    vkDestroyShaderModule(vk, module, nullptr);
    check(created, "vkCreateComputePipelines world_rt_sky_cube");
}

// The trace libraries: the State member each fills, its shaders, its name in
// the log, and the mode it belongs to.
struct TraceLibrary {
    TracePipeline RtxptFrame::State::*pass;
    const std::uint8_t* code;
    std::size_t size;
    const char* name;
    RtxptMode mode;
};
constexpr std::array<TraceLibrary, 5> kTraceLibraries{{
    {&RtxptFrame::State::reference, rtxpt_shaders::MinecraftPathTracer, rtxpt_shaders::MinecraftPathTracer_size,
        "reference", RtxptMode::reference},
    {&RtxptFrame::State::build, rtxpt_shaders::MinecraftPathTracerBuild, rtxpt_shaders::MinecraftPathTracerBuild_size,
        "build", RtxptMode::realtime},
    {&RtxptFrame::State::sharc, rtxpt_shaders::MinecraftPathTracerSharc, rtxpt_shaders::MinecraftPathTracerSharc_size,
        "sharc", RtxptMode::realtime},
    {&RtxptFrame::State::fill, rtxpt_shaders::MinecraftPathTracerFill, rtxpt_shaders::MinecraftPathTracerFill_size,
        "fill", RtxptMode::realtime},
    {&RtxptFrame::State::fill_slim, rtxpt_shaders::MinecraftPathTracerFillSlim,
        rtxpt_shaders::MinecraftPathTracerFillSlim_size, "fill_slim", RtxptMode::realtime},
}};

// The compute passes: the State member each fills, its shader and entry
// point, its name in errors, and whether only real time has it.
struct ComputePass {
    VkPipeline RtxptFrame::State::*pipeline;
    const std::uint8_t* code;
    std::size_t size;
    const char* entry;
    const char* name;
    bool realtime_only;
};
constexpr std::array<ComputePass, 13> kComputePasses{{
    {&RtxptFrame::State::sharc_resolve, rtxpt_shaders::MinecraftSharcResolve, rtxpt_shaders::MinecraftSharcResolve_size,
        "SharcResolve", "rtxpt sharc resolve", true},
    {&RtxptFrame::State::sharc_rescale, rtxpt_shaders::MinecraftSharcRescale, rtxpt_shaders::MinecraftSharcRescale_size,
        "SharcRescale", "rtxpt sharc rescale", true},
    {&RtxptFrame::State::spec_hit_t, rtxpt_shaders::MinecraftDenoiseSpecHitT,
        rtxpt_shaders::MinecraftDenoiseSpecHitT_size, "DenoiseSpecHitT", "rtxpt specular hit distances", true},
    {&RtxptFrame::State::guides, rtxpt_shaders::MinecraftDLSSRRGuides, rtxpt_shaders::MinecraftDLSSRRGuides_size,
        "PrepareDLSSRRGuides", "rtxpt guides", true},
    {&RtxptFrame::State::rain, rtxpt_shaders::MinecraftRain, rtxpt_shaders::MinecraftRain_size,
        "ProjectRain", "rtxpt rain", true},
    {&RtxptFrame::State::sheets, rtxpt_shaders::MinecraftParticleSheets, rtxpt_shaders::MinecraftParticleSheets_size,
        "DrawParticleSheets", "rtxpt particle sheets", true},
    {&RtxptFrame::State::water_survey, rtxpt_shaders::MinecraftSurveyWaterMap,
        rtxpt_shaders::MinecraftSurveyWaterMap_size, "SurveyWaterMap", "rtxpt water survey", false},
    {&RtxptFrame::State::water_media_x, rtxpt_shaders::MinecraftBuildWaterMediaAlongX,
        rtxpt_shaders::MinecraftBuildWaterMediaAlongX_size, "BuildWaterMediaAlongX", "rtxpt water media x", false},
    {&RtxptFrame::State::water_media_z, rtxpt_shaders::MinecraftBuildWaterMediaAlongZ,
        rtxpt_shaders::MinecraftBuildWaterMediaAlongZ_size, "BuildWaterMediaAlongZ", "rtxpt water media z", false},
    {&RtxptFrame::State::water_past, rtxpt_shaders::MinecraftMeasureWaterPastWindow,
        rtxpt_shaders::MinecraftMeasureWaterPastWindow_size, "MeasureWaterPastWindow", "rtxpt water past", false},
    {&RtxptFrame::State::water_sun, rtxpt_shaders::MinecraftMeasureWaterSun, rtxpt_shaders::MinecraftMeasureWaterSun_size,
        "MeasureWaterSun", "rtxpt water sun", false},
    {&RtxptFrame::State::water_scatter, rtxpt_shaders::MinecraftScatterWaterLight,
        rtxpt_shaders::MinecraftScatterWaterLight_size, "ScatterWaterLight", "rtxpt water light scatter", false},
    {&RtxptFrame::State::water_gather, rtxpt_shaders::MinecraftGatherWaterLight,
        rtxpt_shaders::MinecraftGatherWaterLight_size, "GatherWaterLight", "rtxpt water light gather", false},
}};

bool library_in(const TraceLibrary& library, const RtxptMode mode) {
    return library.mode == mode;
}

bool pass_in(const ComputePass& pass, const RtxptMode mode) {
    return !pass.realtime_only || mode == RtxptMode::realtime;
}

std::uint64_t micros_since(const std::chrono::steady_clock::time_point started) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count());
}

}  // namespace

// The mode's layouts and pipelines, compiled and not yet taken by a frame;
// what is left is destroyed with it.
struct RtxptPipelines::Compiled {
    VkDevice vk = VK_NULL_HANDLE;
    RtxptMode mode = RtxptMode::realtime;
    VkDescriptorSetLayout texture_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::array<VkPipeline, kTraceLibraries.size()> traces{};
    std::array<VkPipeline, kComputePasses.size()> computes{};
    VkDescriptorSetLayout sky_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout sky_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline sky_pipeline = VK_NULL_HANDLE;
    std::vector<std::string> statistics;

    Compiled() = default;
    Compiled(const Compiled&) = delete;
    Compiled& operator=(const Compiled&) = delete;
    ~Compiled() {
        if (vk == VK_NULL_HANDLE) {
            return;
        }
        for (const VkPipeline pipeline : traces) {
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(vk, pipeline, nullptr);
            }
        }
        for (const VkPipeline pipeline : computes) {
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(vk, pipeline, nullptr);
            }
        }
        if (sky_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(vk, sky_pipeline, nullptr);
        }
        if (sky_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk, sky_pipeline_layout, nullptr);
        }
        if (sky_set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(vk, sky_set_layout, nullptr);
        }
        if (pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk, pipeline_layout, nullptr);
        }
        if (set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(vk, set_layout, nullptr);
        }
    }
};

namespace {

// Compiles into `c` the mode's pipelines: its trace libraries side by side,
// each on a thread of its own and across the device's threads, its compute
// passes meanwhile on this one; with RTXPT_PIPELINE_COMPILE, the time each
// took, among the statistics. Any thread. Throws as the compiles do, once
// every thread has finished.
void compile_into(RtxptPipelines::Compiled& c, const VkDevice vk, const RtxptPipelineFunctions& functions,
    const VkDescriptorSetLayout texture_layout, const RtxptMode mode) {
    const auto started = std::chrono::steady_clock::now();
    c.vk = vk;
    c.mode = mode;
    c.texture_layout = texture_layout;
    make_layouts(vk, texture_layout, c.set_layout, c.pipeline_layout);
    std::array<std::thread, kTraceLibraries.size()> threads;
    std::array<std::exception_ptr, kTraceLibraries.size() + 1> failures{};
    std::array<std::vector<std::string>, kTraceLibraries.size()> statistics;
    std::array<std::uint64_t, kTraceLibraries.size()> micros{};
    const auto compile_library = [&](const std::size_t index) {
        try {
            const auto library_started = std::chrono::steady_clock::now();
            const TraceLibrary& library = kTraceLibraries[index];
            c.traces[index] = compile_trace_pipeline(
                vk, functions, c.pipeline_layout, library.code, library.size, library.name, statistics[index]);
            micros[index] = micros_since(library_started);
        } catch (...) {
            failures[index] = std::current_exception();
        }
    };
    for (std::size_t index = 0; index < kTraceLibraries.size(); ++index) {
        if (!library_in(kTraceLibraries[index], mode)) {
            continue;
        }
        try {
            threads[index] = std::thread(compile_library, index);
        } catch (...) {
            // No thread: this one compiles it.
            compile_library(index);
        }
    }
    const auto computes_started = std::chrono::steady_clock::now();
    try {
        for (std::size_t index = 0; index < kComputePasses.size(); ++index) {
            const ComputePass& pass = kComputePasses[index];
            if (pass_in(pass, mode)) {
                c.computes[index] =
                    make_compute_pipeline(vk, c.pipeline_layout, pass.code, pass.size, pass.entry, pass.name);
            }
        }
        make_sky_pipeline(vk, c.sky_set_layout, c.sky_pipeline_layout, c.sky_pipeline);
    } catch (...) {
        failures.back() = std::current_exception();
    }
    const std::uint64_t compute_micros = micros_since(computes_started);
    for (std::thread& thread : threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    for (const std::exception_ptr& failure : failures) {
        if (failure) {
            std::rethrow_exception(failure);
        }
    }
    std::string line = "RTXPT_PIPELINE_COMPILE";
    for (std::size_t index = 0; index < kTraceLibraries.size(); ++index) {
        if (library_in(kTraceLibraries[index], mode)) {
            line += std::string(" ") + kTraceLibraries[index].name + "Us=" + std::to_string(micros[index]);
        }
        for (std::string& statistic : statistics[index]) {
            c.statistics.push_back(std::move(statistic));
        }
    }
    line += " computeUs=" + std::to_string(compute_micros) + " wholeUs=" + std::to_string(micros_since(started));
    c.statistics.push_back(std::move(line));
}

// The compiled pipelines taken into the frame's state, the trace libraries
// with their shader tables; what is taken is no longer the Compiled's, and
// what a throw leaves it is still its own.
void adopt(RtxptFrame::State& s, device::GpuRuntimeContext& runtime, RtxptPipelines::Compiled& c) {
    s.set_layout = std::exchange(c.set_layout, VK_NULL_HANDLE);
    s.pipeline_layout = std::exchange(c.pipeline_layout, VK_NULL_HANDLE);
    s.sky_set_layout = std::exchange(c.sky_set_layout, VK_NULL_HANDLE);
    s.sky_pipeline_layout = std::exchange(c.sky_pipeline_layout, VK_NULL_HANDLE);
    s.sky_pipeline = std::exchange(c.sky_pipeline, VK_NULL_HANDLE);
    for (std::size_t index = 0; index < kComputePasses.size(); ++index) {
        s.*(kComputePasses[index].pipeline) = std::exchange(c.computes[index], VK_NULL_HANDLE);
    }
    for (std::string& line : c.statistics) {
        s.pipeline_statistics.push_back(std::move(line));
    }
    c.statistics.clear();
    for (std::size_t index = 0; index < kTraceLibraries.size(); ++index) {
        const VkPipeline pipeline = std::exchange(c.traces[index], VK_NULL_HANDLE);
        if (pipeline != VK_NULL_HANDLE) {
            s.*(kTraceLibraries[index].pass) = make_shader_table(s, runtime, pipeline);
        }
    }
}

void make_sets(RtxptFrame::State& s) {
    std::array<VkDescriptorPoolSize, 7> sizes{{
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 0},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 0},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 0},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 0},
    }};
    const auto add = [&](const VkDescriptorType type, const std::uint32_t count) {
        for (VkDescriptorPoolSize& size : sizes) {
            if (size.type == type) {
                size.descriptorCount += count;
            }
        }
    };
    // Per slot, set 0, and in real time SHaRC's training's besides, and the
    // sky cube's set; and in real time the clouds' march's of the first hits.
    const bool realtime = s.mode == RtxptMode::realtime;
    const std::uint32_t trace_sets = realtime ? 2 * s.slot_count : s.slot_count;
    const std::uint32_t first_hit_sets = realtime ? s.slot_count : 0;
    for (const BindingType& binding : kBindings) {
        add(binding.type, trace_sets);
    }
    add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, s.slot_count);
    add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, s.slot_count);
    add(frame::kWorldRtCloudMarchFirstHitsBinding.descriptorType, first_hit_sets);
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = trace_sets + s.slot_count + first_hit_sets;
    pool_info.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
    pool_info.pPoolSizes = sizes.data();
    check(vkCreateDescriptorPool(s.vk, &pool_info, nullptr, &s.pool), "vkCreateDescriptorPool rtxpt");
    const std::vector<VkDescriptorSetLayout> layouts(s.slot_count, s.set_layout);
    const std::vector<VkDescriptorSetLayout> sky_layouts(s.slot_count, s.sky_set_layout);
    s.sets.assign(s.slot_count, VK_NULL_HANDLE);
    s.sky_sets.assign(s.slot_count, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = s.pool;
    allocate.descriptorSetCount = s.slot_count;
    allocate.pSetLayouts = layouts.data();
    check(vkAllocateDescriptorSets(s.vk, &allocate, s.sets.data()), "vkAllocateDescriptorSets rtxpt");
    if (realtime) {
        s.sharc_sets.assign(s.slot_count, VK_NULL_HANDLE);
        check(vkAllocateDescriptorSets(s.vk, &allocate, s.sharc_sets.data()), "vkAllocateDescriptorSets rtxpt sharc");
    }
    allocate.pSetLayouts = sky_layouts.data();
    check(vkAllocateDescriptorSets(s.vk, &allocate, s.sky_sets.data()), "vkAllocateDescriptorSets rtxpt sky cube");
    if (realtime) {
        VkDescriptorSetLayoutCreateInfo first_hits{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        first_hits.bindingCount = 1;
        first_hits.pBindings = &frame::kWorldRtCloudMarchFirstHitsBinding;
        check(vkCreateDescriptorSetLayout(s.vk, &first_hits, nullptr, &s.first_hits_layout),
            "vkCreateDescriptorSetLayout rtxpt first hits");
        const std::vector<VkDescriptorSetLayout> first_hits_layouts(s.slot_count, s.first_hits_layout);
        s.first_hit_sets.assign(s.slot_count, VK_NULL_HANDLE);
        allocate.pSetLayouts = first_hits_layouts.data();
        check(vkAllocateDescriptorSets(s.vk, &allocate, s.first_hit_sets.data()),
            "vkAllocateDescriptorSets rtxpt first hits");
    }
}

// Submits `commands`, closed, on NVRHI's queue, Minecraft's (device/
// device_context.h), under its submit mutex, once `waits` are reached. When a
// retire timeline semaphore and value are provided, signals them on the same
// submission and returns true.
bool execute(RtxptFrame::State& s, device::GpuRuntimeContext& runtime,
    const VkSemaphore signal_semaphore = VK_NULL_HANDLE, const std::uint64_t signal_value = 0,
    const std::span<const device::TimelineWait> waits = {}) {
    bool signalled = false;
    const auto submit = [&] {
        nvrhi::vulkan::IDevice* const vk_device = s.device->getNativeObject(nvrhi::ObjectTypes::Nvrhi_VK_Device);
        if (vk_device != nullptr) {
            for (const device::TimelineWait& wait : waits) {
                if (wait.semaphore != VK_NULL_HANDLE && wait.value != 0) {
                    vk_device->queueWaitForSemaphore(nvrhi::CommandQueue::Graphics, wait.semaphore, wait.value);
                }
            }
            if (signal_semaphore != VK_NULL_HANDLE && signal_value != 0) {
                vk_device->queueSignalSemaphore(nvrhi::CommandQueue::Graphics, signal_semaphore, signal_value);
                signalled = true;
            }
        }
        s.device->executeCommandList(s.commands);
    };
    if (runtime.queue_submit_mutex != nullptr) {
        const std::scoped_lock lock(*runtime.queue_submit_mutex);
        submit();
    } else {
        submit();
    }
    return signalled;
}

// The real-time passes' denoising layers for the extent (PathTracer/
// DenoisingLayers.hlsli, RTXPT's RenderTargets.cpp), in their permanent
// states, GENERAL for the images, before the first build writes them: the
// stable radiance, per pixel its layers' branch IDs and its first hit's
// length, and the layers; the specular hit distances the fill measures and
// their filter's scratch; and SHaRC's training's path state, a slot a
// thread, which each path starts over (SharcIntegration::
// UpdatePathStateBuffer).
void make_layers(RtxptFrame::State& s, device::GpuRuntimeContext& runtime, const std::uint32_t width,
    const std::uint32_t height) {
    nvrhi::TextureDesc image;
    image.width = width;
    image.height = height;
    image.isUAV = true;
    image.initialState = nvrhi::ResourceStates::UnorderedAccess;
    image.keepInitialState = true;
    image.format = nvrhi::Format::RGBA32_FLOAT;
    image.debugName = "RTXPT stable radiance";
    s.stable_radiance = s.device->createTexture(image);
    image.format = nvrhi::Format::R32_FLOAT;
    image.debugName = "RTXPT specular hit distances";
    s.specular_hit_t = s.device->createTexture(image);
    image.debugName = "RTXPT specular hit distance scratch";
    s.specular_hit_t_scratch = s.device->createTexture(image);
    image.format = nvrhi::Format::R32_UINT;
    image.dimension = nvrhi::TextureDimension::Texture2DArray;
    image.arraySize = 4;
    image.debugName = "RTXPT denoising layers header";
    s.layers_header = s.device->createTexture(image);
    nvrhi::BufferDesc buffer;
    buffer.byteSize = std::uint64_t{sizeof(DenoisingLayer)}
        * GenericTSComputeStorageElementCount(width, height, cDenoisingLayerCount);
    buffer.structStride = sizeof(DenoisingLayer);
    buffer.canHaveUAVs = true;
    buffer.initialState = nvrhi::ResourceStates::UnorderedAccess;
    buffer.keepInitialState = true;
    buffer.debugName = "RTXPT denoising layers";
    s.layers = s.device->createBuffer(buffer);
    nvrhi::BufferDesc path_state;
    path_state.byteSize = std::uint64_t{RTXPT_SHARC_PATH_STATE_STRIDE}
        * ((width + kSharcDownscale - 1) / kSharcDownscale) * ((height + kSharcDownscale - 1) / kSharcDownscale);
    path_state.canHaveUAVs = true;
    path_state.canHaveRawViews = true;
    path_state.initialState = nvrhi::ResourceStates::UnorderedAccess;
    path_state.keepInitialState = true;
    path_state.debugName = "RTXPT SHaRC path state";
    s.sharc_path_state = s.device->createBuffer(path_state);
    if (!s.stable_radiance || !s.specular_hit_t || !s.specular_hit_t_scratch || !s.layers_header || !s.layers
        || !s.sharc_path_state) {
        throw std::runtime_error("denoising-layers");
    }
    s.commands->open();
    s.commands->clearTextureFloat(s.stable_radiance, nvrhi::AllSubresources, nvrhi::Color(0.0f));
    s.commands->clearTextureFloat(s.specular_hit_t, nvrhi::AllSubresources, nvrhi::Color(0.0f));
    s.commands->clearTextureFloat(s.specular_hit_t_scratch, nvrhi::AllSubresources, nvrhi::Color(0.0f));
    s.commands->clearTextureUInt(s.layers_header, nvrhi::AllSubresources, cDenoisingLayerInvalidBranchID);
    s.commands->close();
    execute(s, runtime);
}

// The baker, its buffers' typed views and, for the extent, the mean or the
// real-time passes' layers, made anew when it changes or the section table
// outgrows the baker. The frames still in flight read the old ones: the
// queue is idled first. False where one cannot be made.
bool ensure_extent(RtxptFrame::State& s, device::GpuRuntimeContext& runtime, const std::uint32_t width,
    const std::uint32_t height, const std::uint32_t rows) {
    if (s.baker && s.width == width && s.height == height && s.rows >= rows) {
        return true;
    }
    if (s.baker || s.accumulation.image != VK_NULL_HANDLE || s.layers) {
        VkResult idle = VK_SUCCESS;
        if (runtime.queue_submit_mutex != nullptr) {
            const std::scoped_lock lock(*runtime.queue_submit_mutex);
            idle = vkQueueWaitIdle(runtime.queue);
        } else {
            idle = vkQueueWaitIdle(runtime.queue);
        }
        check(idle, "vkQueueWaitIdle rtxpt extent");
    }
    release_extent(s, runtime);
    try {
        auto baker = std::make_unique<LightsBaker>();
        const std::uint32_t baker_rows = std::max(rows, kMinimumRows);
        if (!baker->create(*s.device, width, height, EnvMapImportance::resolution(), baker_rows)) {
            return false;
        }
        s.baker = std::move(baker);
        s.width = width;
        s.height = height;
        s.rows = baker_rows;
        s.emitter_light_bases = make_buffer_view(s.vk, s.baker->emitter_light_bases(), VK_FORMAT_R32_UINT);
        s.proxy_counters = make_buffer_view(s.vk, s.baker->proxy_counters(), VK_FORMAT_R32_UINT);
        s.proxy_indices = make_buffer_view(s.vk, s.baker->proxy_indices(), VK_FORMAT_R32_UINT);
        s.local_sampling = make_buffer_view(s.vk, s.baker->local_sampling(), VK_FORMAT_R32_UINT);
        s.weights_boost = make_buffer_view(s.vk, s.baker->weights_boost(), VK_FORMAT_R32_SFLOAT);
        if (s.mode == RtxptMode::reference) {
            s.accumulation = device::create_storage_image(
                runtime, width, height, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        } else {
            make_layers(s, runtime, width, height);
        }
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception&) {
        release_extent(s, runtime);
        return false;
    }
    s.temporal.accumulation_initialized = false;
    s.temporal.samples = 0;
    s.temporal.has_key = false;
    s.recorded_pending = false;
    s.fresh_feedback = true;
    return true;
}

// The world column the water map's window starts at, x and z: the camera's
// column less half the map's side.
std::array<int, 2> water_window(const RtxptFrameInput& input) {
    constexpr int kHalf = static_cast<int>(kWaterMapSize / 2);
    return {static_cast<int>(std::floor(input.origin[0])) - kHalf, static_cast<int>(std::floor(input.origin[2])) - kHalf};
}

// Whether the frame makes the light the water scatters toward the camera
// under it: at Ultra water while the camera is in water, with its passes.
bool water_light_wanted(const RtxptFrame::State& s, const RtxptFrameInput& input) {
    return input.settings.water_quality == RtxptWaterQuality::ultra && input.camera_in_water
        && s.water_light_address != 0 && s.water_sun != VK_NULL_HANDLE && s.water_scatter != VK_NULL_HANDLE
        && s.water_gather != VK_NULL_HANDLE;
}

// What the bridge reads of the water (shaders/rtxpt/minecraft_water.hlsli):
// the frame's field of waves (frame/water_waves.h, rtxpt/water_wave_field.h),
// the wind and the rain over them, and the map's window about the camera,
// with the frame's index for the survey's rolling refresh.
void water_constants(RtxptFrame::State& s, const RtxptFrameInput& input, const std::uint32_t frame_index,
    MinecraftConstants& constants) {
    // No waves without the frame's field: the shading is the level face's.
    const WaterWaveView& field = input.wave_field;
    const bool waves_stand = wave_field_bound(field);
    constants.waterField = float4(input.waves.origin[0], input.waves.origin[1], waves_stand ? 1.0f : 0.0f,
        input.waves.clock);
    if (waves_stand) {
        constants.waveLayers = uint4(field.layer, field.layer_before, 0u, 0u);
        for (std::uint32_t c = 0; c < frame::kWaterWaveCascades; ++c) {
            const frame::WaterWaveShape& shape = frame::kWaterWaveShapes[c];
            constants.waveCascades[c] = float4(static_cast<float>(1.0 / shape.tile),
                static_cast<float>(std::cos(shape.turn)), static_cast<float>(std::sin(shape.turn)),
                static_cast<float>(shape.gusts));
            const auto& shift = input.waves.shifts[c];
            constants.waveShifts[c] = float4(shift[0], shift[1], shift[2], shift[3]);
        }
        // Where the origin lies in the gusts' tile, their drift taken off:
        // the patches move downwind.
        const auto in_gusts = [](const float origin, const float drift) {
            const double rest = std::fmod(static_cast<double>(origin) - static_cast<double>(drift), frame::kWaterGustTile);
            return static_cast<float>(rest < 0.0 ? rest + frame::kWaterGustTile : rest);
        };
        constants.waveGusts = float4(in_gusts(input.waves.origin[0], field.gust_shift[0]),
            in_gusts(input.waves.origin[1], field.gust_shift[1]), static_cast<float>(1.0 / frame::kWaterGustTile), 0.0f);
    }
    const float heading = std::isfinite(input.wind_heading) ? input.wind_heading : 0.0f;
    const float wind = std::isfinite(input.wind) ? std::clamp(input.wind, 0.0f, 40.0f) : 0.0f;
    const float rain = std::isfinite(input.wave_rain) ? std::clamp(input.wave_rain, 0.0f, 1.0f) : 0.0f;
    constants.waveWind = float4(std::cos(heading), std::sin(heading), wind, rain);
    if (s.water_map_address != 0) {
        const std::array<int, 2> window = water_window(input);
        constants.waterMap = uint4(static_cast<std::uint32_t>(s.water_map_address),
            static_cast<std::uint32_t>(s.water_map_address >> 32), kWaterMapSize, 0u);
        constants.waterWindow = int4(window[0], window[1], static_cast<int>(frame_index), 0);
        s.water_window[0] = window[0];
        s.water_window[1] = window[1];
    }
    const WaterSurfaceView& surface = input.water_surface;
    if (surface.present && surface.vertices != 0 && surface.previous != 0) {
        constants.waterSurfaceMesh = uint4(static_cast<std::uint32_t>(surface.vertices),
            static_cast<std::uint32_t>(surface.vertices >> 32), static_cast<std::uint32_t>(surface.previous),
            static_cast<std::uint32_t>(surface.previous >> 32));
        constants.waterSurfaceWindow =
            int4(surface.mesh_window[0], surface.mesh_window[1], static_cast<std::int32_t>(surface.quads), 0);
        constants.waterSurfaceParams = float4(surface.step, 0.0f, 0.0f, 0.0f);
    }
    // The lights the water scatters, each frame, and its froxels where
    // wanted (record_water_light).
    if (s.water_light_address != 0 && s.water_sun != VK_NULL_HANDLE) {
        const float4 body = input.sky != nullptr ? cloud_body(*input.sky) : float4(0.0f, 1.0f, 0.0f, 2.0f);
        constants.waterLight = uint4(static_cast<std::uint32_t>(s.water_light_address),
            static_cast<std::uint32_t>(s.water_light_address >> 32), frame_index,
            water_light_wanted(s, input) && body.w <= 1.0f ? 1u : 0u);
        constants.waterLightBody = body;
    }
}

// The map of the water around the camera, before the rays read it, over the
// path tracer's sets: the survey of the columns new to the window and of a
// 64th of the rest, and the water's media over the window, a group a line of
// its grid along x and then along z; last, one group, the water past the
// window from its edge's. The first frame first fills the map with words no
// column matches.
void record_water_map(RtxptFrame::State& s, RtxptFrame::State::Temporal& t, const VkCommandBuffer cmd,
    const RtxptFrameInput& input) {
    if (!t.water_map_filled) {
        vkCmdFillBuffer(cmd, s.water_map.buffer, 0, VK_WHOLE_SIZE, 0x7FFFFFFFu);
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        t.water_map_filled = true;
    }
    const std::array<VkDescriptorSet, 2> sets{s.sets[input.slot], input.texture_set};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0,
        static_cast<std::uint32_t>(sets.size()), sets.data(), 0, nullptr);
    const SampleMiniConstants push = zeroed<SampleMiniConstants>();
    const auto groups = [&](const VkPipeline pipeline, const std::uint32_t count) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, count, 1, 1);
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    };
    const auto pass = [&](const VkPipeline pipeline, const VkDeviceSize threads) {
        groups(pipeline, static_cast<std::uint32_t>((threads + kWaterMapGroupSize - 1) / kWaterMapGroupSize));
    };
    pass(s.water_survey, kWaterMapColumns);
    groups(s.water_media_x, MINECRAFT_WATER_MEDIUM_SIDE);
    groups(s.water_media_z, MINECRAFT_WATER_MEDIUM_SIDE);
    groups(s.water_past, 1);
}

// The light the water scatters, after the water map and before the rays
// read it, over the path tracer's sets (shaders/rtxpt/minecraft_water.hlsl):
// the body's and the sky's light each frame, one group; and where the
// constants ask for them (water_constants), the froxels, a thread each,
// then a thread a column.
void record_water_light(const RtxptFrame::State& s, const VkCommandBuffer cmd, const RtxptFrameInput& input,
    const MinecraftConstants& constants) {
    if ((constants.waterLight.x | constants.waterLight.y) == 0u) {
        return;
    }
    const std::array<VkDescriptorSet, 2> sets{s.sets[input.slot], input.texture_set};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0,
        static_cast<std::uint32_t>(sets.size()), sets.data(), 0, nullptr);
    const SampleMiniConstants push = zeroed<SampleMiniConstants>();
    const auto pass = [&](const VkPipeline pipeline, const std::uint32_t groups) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groups, 1, 1);
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    };
    constexpr std::uint32_t kColumns = MINECRAFT_WATER_LIGHT_COLUMNS * MINECRAFT_WATER_LIGHT_ROWS;
    constexpr std::uint32_t kFroxels = kColumns * MINECRAFT_WATER_LIGHT_SLICES;
    pass(s.water_sun, 1);
    if (constants.waterLight.w == 0u) {
        return;
    }
    pass(s.water_scatter, (kFroxels + kWaterMapGroupSize - 1) / kWaterMapGroupSize);
    pass(s.water_gather, (kColumns + kWaterMapGroupSize - 1) / kWaterMapGroupSize);
}

// NEE-AT's lights for the frame, on NVRHI's queue: the constants the trace
// and the bake read, the environment's importance from the cube the last
// frame made, and the bake.
void bake(RtxptFrame::State& s, device::GpuRuntimeContext& runtime, const RtxptFrameInput& input,
    const SampleConstants& constants, const MinecraftConstants& minecraft, const float environment) {
    const auto started = std::chrono::steady_clock::now();
    const auto micros_since = [](const std::chrono::steady_clock::time_point from) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - from).count());
    };
    // Each step's time since the last step ended, in bake_steps_micros.
    auto step_started = started;
    std::size_t step = 0;
    const auto step_done = [&] {
        s.bake_steps_micros[step++] = static_cast<std::uint32_t>(std::min<std::uint64_t>(micros_since(step_started), UINT32_MAX));
        step_started = std::chrono::steady_clock::now();
    };
    RtxptFrame::State::BakeTimers* timers = &s.bake_timers[s.bake_timer_next];
    if (!timers->whole || !timers->environment || !timers->lights || !timers->local) {
        timers = nullptr;
    } else if (s.bake_timer_started[s.bake_timer_next]) {
        nvrhi::ITimerQuery* const all[] = {timers->whole, timers->environment, timers->lights, timers->local};
        bool ready = true;
        for (nvrhi::ITimerQuery* const timer : all) {
            ready = ready && s.device->pollTimerQuery(timer);
        }
        if (ready) {
            RtxptBakeSeconds seconds;
            seconds.whole = s.device->getTimerQueryTime(timers->whole);
            seconds.environment = s.device->getTimerQueryTime(timers->environment);
            seconds.lights = s.device->getTimerQueryTime(timers->lights);
            seconds.local = s.device->getTimerQueryTime(timers->local);
            s.bake_seconds.push_back(seconds);
            for (nvrhi::ITimerQuery* const timer : all) {
                s.device->resetTimerQuery(timer);
            }
        } else {
            timers = nullptr;
        }
    }
    if (timers != nullptr) {
        s.bake_timer_started[s.bake_timer_next] = true;
        s.bake_timer_next = (s.bake_timer_next + 1) % s.bake_timers.size();
    }
    step_done();
    nvrhi::ICommandList& commands = *s.commands;
    commands.open();
    commands.beginMarker("Light bake");
    if (timers != nullptr) {
        commands.beginTimerQuery(timers->whole);
    }
    step_done();
    // Every earlier submission on the queue before the bake: the last
    // frame's trace read what the bake writes and made the cube it reads.
    // So are the build queue's writes the submission waits for
    // (input.bake_waits): NVRHI waits at TOP_OF_PIPE (nvrhi/src/vulkan/
    // vulkan-queue.cpp, Queue::submit), which as a second scope is every
    // stage with no access; this barrier chains with it and makes the writes
    // visible.
    const VkCommandBuffer native = commands.getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer);
    memory_barrier(native, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    if (s.fresh_feedback) {
        // The trace's feedback images, which it writes before any bake reads
        // them.
        commands.clearTextureFloat(s.baker->feedback_total_weight(), nvrhi::AllSubresources, nvrhi::Color(0.0f));
        commands.clearTextureUInt(s.baker->feedback_candidates(), nvrhi::AllSubresources, 0u);
        commands.clearTextureUInt(s.baker->env_lookup_map(), nvrhi::AllSubresources, 0u);
    }
    commands.writeBuffer(s.sample_constants, &constants, sizeof(constants));
    commands.writeBuffer(s.minecraft_constants, &minecraft, sizeof(minecraft));
    if (s.mode == RtxptMode::realtime) {
        SampleConstants training = constants;
        MinecraftConstants training_minecraft = minecraft;
        sharc_training_constants(input.settings, training, training_minecraft);
        commands.writeBuffer(s.sharc_sample_constants, &training, sizeof(training));
        commands.writeBuffer(s.sharc_minecraft_constants, &training_minecraft, sizeof(training_minecraft));
        if (s.sharc_clear) {
            // An empty cache: its hash entries' invalid key is 0.
            commands.clearBufferUInt(s.sharc_hash_entries, 0u);
            commands.clearBufferUInt(s.sharc_accumulation, 0u);
            commands.clearBufferUInt(s.sharc_resolved, 0u);
            s.sharc_clear = false;
        }
    }
    LightsBakeSettings settings;
    std::memcpy(settings.camera_position, input.origin, sizeof(settings.camera_position));
    std::memcpy(settings.camera_direction, input.forward, sizeof(settings.camera_direction));
    std::memcpy(settings.camera_up, input.up, sizeof(settings.camera_up));
    settings.vertical_fov_radians = input.vertical_fov_radians;
    settings.aspect = input.aspect;
    settings.near_z = 0.05f;
    settings.viewport[0] = settings.previous_viewport[0] = input.width;
    settings.viewport[1] = settings.previous_viewport[1] = input.height;
    settings.reset_feedback = s.fresh_feedback;
    settings.environment = environment > 0.0f;
    settings.environment_colour[0] = settings.environment_colour[1] = settings.environment_colour[2] = environment;
    settings.emitter_rows = input.emitter_rows;
    settings.merged_light_distance = input.merged_light_distance;
    settings.global_feedback_weight = input.settings.neeat_feedback_weight;
    // The camera's lights, pre-exposed as every radiance the paths carry:
    // the hands' (keys 1 and 3) and the flashlight (key 2); then the
    // lightning's, keyed from 16 (frame/world_rt_lightning.h).
    std::array<AnalyticLight, 3 + frame::kBoltMaxLights> camera_lights{};
    std::size_t camera_light_count = 0;
    const auto add_camera_light = [&](const std::uint32_t key, const float (&intensity)[3], const float (&position)[3],
                                      const bool in_water) {
        if (!(std::max({intensity[0], intensity[1], intensity[2]}) > 0.0f)) {
            return static_cast<AnalyticLight*>(nullptr);
        }
        AnalyticLight& light = camera_lights[camera_light_count++];
        light.key = key;
        for (int axis = 0; axis < 3; ++axis) {
            light.position[axis] = position[axis];
            light.intensity[axis] = intensity[axis] * camera_light_medium_scale(in_water) * minecraft.preExposure;
        }
        return &light;
    };
    add_camera_light(1, input.hand_light_intensity[0], input.hand_light_position[0], input.hand_light_in_water[0]);
    add_camera_light(3, input.hand_light_intensity[1], input.hand_light_position[1], input.hand_light_in_water[1]);
    if (AnalyticLight* const flashlight =
            add_camera_light(2, input.flashlight_intensity, input.flashlight_position, input.flashlight_in_water)) {
        flashlight->spot = true;
        std::memcpy(flashlight->axis, input.flashlight_direction, sizeof(flashlight->axis));
        flashlight->cos_edge = input.flashlight_cos_edge;
        flashlight->cos_full = input.flashlight_cos_full;
    }
    if (input.bolts != nullptr) {
        for (std::uint32_t i = 0; i < input.bolts->light_count; ++i) {
            const frame::WorldRtBoltEmission::Light& bolt = input.bolts->lights[i];
            AnalyticLight& light = camera_lights[camera_light_count++];
            light.key = bolt.key;
            for (int axis = 0; axis < 3; ++axis) {
                light.position[axis] = bolt.position[axis];
                light.intensity[axis] = bolt.intensity * input.bolts->colour[axis] * minecraft.preExposure;
            }
        }
    }
    settings.analytic_lights = std::span<const AnalyticLight>(camera_lights.data(), camera_light_count);
    settings.frame_index = ++s.bake_frame;
    // The lights' uploads ahead of the environment's importance map, which
    // they do not touch, so that the passes' first barrier holds both.
    commands.beginMarker("Light bake: uploads");
    step_done();
    const auto lights_started = std::chrono::steady_clock::now();
    s.baker->upload(commands, settings, s.env_importance.radiance_and_importance_map(), s.minecraft_constants);
    s.bake_lights_micros = micros_since(lights_started);
    commands.endMarker();
    step_done();
    if (timers != nullptr) {
        commands.beginTimerQuery(timers->environment);
    }
    commands.beginMarker("Light bake: environment");
    s.env_importance.update(commands, s.cube);
    commands.endMarker();
    step_done();
    if (timers != nullptr) {
        commands.endTimerQuery(timers->environment);
        commands.beginTimerQuery(timers->lights);
    }
    commands.beginMarker("Light bake: lights");
    s.baker->update_begin(commands);
    commands.endMarker();
    if (timers != nullptr) {
        commands.endTimerQuery(timers->lights);
        commands.beginTimerQuery(timers->local);
    }
    commands.beginMarker("Light bake: local");
    s.baker->update_end(commands, nullptr, nullptr);
    commands.endMarker();
    step_done();
    if (timers != nullptr) {
        commands.endTimerQuery(timers->local);
        commands.endTimerQuery(timers->whole);
    }
    commands.endMarker();
    commands.close();
    step_done();
    const auto submit_started = std::chrono::steady_clock::now();
    if (execute(s, runtime, input.bake_retire_semaphore, input.bake_retire_value, input.bake_waits)
        && input.bake_retire_submitted != nullptr) {
        *input.bake_retire_submitted = true;
    }
    s.device->runGarbageCollection();
    s.bake_submit_micros = micros_since(submit_started);
    s.bake_micros = micros_since(started);
    s.fresh_feedback = false;
    const LightsBaker::Stats& stats = s.baker->stats();
    s.counts.light_overflows += stats.overflowed() ? 1u : 0u;
    s.counts.lights = stats.lights;
    s.counts.lights_wanted = stats.lights_wanted;
    s.counts.emitter_rows = stats.rows;
    s.counts.rows_over_lights = stats.rows_over_lights;
    s.counts.rows_over_tasks = stats.rows_over_tasks;
    s.counts.rows_over_index = stats.rows_over_index;
    s.counts.nearest_left_out = stats.nearest_left_out;
    s.counts.rows_merged = stats.rows_merged;
    s.counts.lights_unmerged = stats.lights_unmerged;
}

void write_trace_set(RtxptFrame::State& s, const RtxptFrameInput& input) {
    const VkDescriptorSet set = s.sets[input.slot];
    const auto buffer = [](nvrhi::IBuffer* resource) {
        return VkDescriptorBufferInfo{resource->getNativeObject(nvrhi::ObjectTypes::VK_Buffer), 0, VK_WHOLE_SIZE};
    };
    const auto image = [](const VkImageView view) {
        return VkDescriptorImageInfo{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    };
    const auto texture_view = [](nvrhi::ITexture* texture) -> VkImageView {
        return texture->getNativeView(nvrhi::ObjectTypes::VK_ImageView);
    };
    const VkDescriptorBufferInfo section_table{input.section_table, 0, input.section_table_range};
    const VkDescriptorBufferInfo control = buffer(s.baker->control());
    const VkDescriptorBufferInfo lights = buffer(s.baker->lights());
    const VkDescriptorBufferInfo lights_ex = buffer(s.baker->lights_ex());
    const VkDescriptorBufferInfo sample_constants = buffer(s.sample_constants);
    const VkDescriptorBufferInfo minecraft_constants = buffer(s.minecraft_constants);
    const VkDescriptorBufferInfo counters{s.counters[input.slot].buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo feedback{s.debug_feedback.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorImageInfo environment_map = image(s.cube_sampled);
    const VkDescriptorImageInfo env_lookup = image(texture_view(s.baker->env_lookup_map()));
    const VkDescriptorImageInfo sampler{s.environment_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo output = image(input.output);
    const VkDescriptorImageInfo accumulation = image(s.accumulation.view);
    const VkDescriptorImageInfo total_weight = image(texture_view(s.baker->feedback_total_weight()));
    const VkDescriptorImageInfo candidates = image(texture_view(s.baker->feedback_candidates()));
    const bool realtime = s.mode == RtxptMode::realtime;
    const VkDescriptorImageInfo layers_header = realtime
        ? image(s.layers_header->getNativeView(nvrhi::ObjectTypes::VK_ImageView, nvrhi::Format::UNKNOWN,
              nvrhi::AllSubresources, nvrhi::TextureDimension::Texture2DArray))
        : VkDescriptorImageInfo{};
    const VkDescriptorBufferInfo layers = realtime ? buffer(s.layers) : VkDescriptorBufferInfo{};
    const VkDescriptorImageInfo stable_radiance = realtime ? image(texture_view(s.stable_radiance)) : VkDescriptorImageInfo{};
    const VkDescriptorImageInfo specular_hit_t = realtime ? image(texture_view(s.specular_hit_t)) : VkDescriptorImageInfo{};
    const VkDescriptorImageInfo specular_hit_t_scratch =
        realtime ? image(texture_view(s.specular_hit_t_scratch)) : VkDescriptorImageInfo{};
    const VkDescriptorImageInfo motion_vectors = image(input.motion_vectors);
    const VkDescriptorImageInfo depth = image(input.linear_depth);
    const VkDescriptorImageInfo diffuse_albedo = image(input.diffuse_albedo);
    const VkDescriptorImageInfo specular_albedo = image(input.specular_albedo);
    const VkDescriptorImageInfo normal_roughness = image(input.normal_roughness);
    const VkDescriptorImageInfo specular_motion_vectors = image(input.specular_motion_vectors);
    const RtxptClouds& clouds = input.clouds;
    const VkDescriptorImageInfo cloud_shadow = image(clouds.shadow);
    const VkDescriptorImageInfo cloud_far_shadow = image(clouds.far_shadow);
    const VkDescriptorImageInfo cloud_environment = image(clouds.environment);
    const VkDescriptorImageInfo cloud_environment_height = image(clouds.environment_height);
    const VkDescriptorImageInfo cloud_view = image(clouds.view);
    const VkDescriptorImageInfo cloud_view_depth = image(clouds.view_depth);
    const VkDescriptorImageInfo cloud_clamp{clouds.clamp_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo cloud_environment_sampler{
        clouds.environment_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo water_waves = image(input.wave_field.image);
    const VkDescriptorImageInfo water_wave_sampler{input.wave_field.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorBufferInfo sharc_hash_entries = realtime ? buffer(s.sharc_hash_entries) : VkDescriptorBufferInfo{};
    const VkDescriptorBufferInfo sharc_accumulation = realtime ? buffer(s.sharc_accumulation) : VkDescriptorBufferInfo{};
    const VkDescriptorBufferInfo sharc_resolved = realtime ? buffer(s.sharc_resolved) : VkDescriptorBufferInfo{};
    const VkDescriptorBufferInfo sharc_path_state = realtime ? buffer(s.sharc_path_state) : VkDescriptorBufferInfo{};
    const VkDescriptorImageInfo transparency = image(input.transparency);
    const VkDescriptorImageInfo transparency_motion = image(input.transparency_motion);
    const VkDescriptorBufferInfo sheet_tiles{input.sheet_tiles, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSetAccelerationStructureKHR tlas{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    tlas.accelerationStructureCount = 1;
    tlas.pAccelerationStructures = &input.tlas;
    VkWriteDescriptorSetAccelerationStructureKHR sheets_tlas{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    sheets_tlas.accelerationStructureCount = 1;
    sheets_tlas.pAccelerationStructures = &input.sheets_tlas;

    std::array<VkWriteDescriptorSet, kBindings.size()> writes{};
    std::size_t count = 0;
    const auto write = [&](const std::uint32_t binding, const VkDescriptorType type) -> VkWriteDescriptorSet& {
        VkWriteDescriptorSet& entry = writes[count++];
        entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        entry.dstSet = set;
        entry.dstBinding = binding;
        entry.descriptorCount = 1;
        entry.descriptorType = type;
        return entry;
    };
    write(kSceneBvh, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR).pNext = &tlas;
    write(kSectionTable, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &section_table;
    write(kEmitterLightBases, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER).pTexelBufferView = &s.emitter_light_bases;
    write(kEnvironmentMap, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &environment_map;
    write(kLightsControl, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &control;
    write(kLights, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &lights;
    write(kLightsEx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &lights_ex;
    write(kLightProxyCounters, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER).pTexelBufferView = &s.proxy_counters;
    write(kLightProxyIndices, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER).pTexelBufferView = &s.proxy_indices;
    write(kLightLocalSampling, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER).pTexelBufferView = &s.local_sampling;
    write(kEnvLookupMap, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &env_lookup;
    write(kLightWeightsBoost, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER).pTexelBufferView = &s.weights_boost;
    write(kEnvironmentSampler, VK_DESCRIPTOR_TYPE_SAMPLER).pImageInfo = &sampler;
    write(kSampleConstants, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).pBufferInfo = &sample_constants;
    write(kMinecraftConstants, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).pBufferInfo = &minecraft_constants;
    write(kOutputColor, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &output;
    write(kCounters, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &counters;
    write(kFeedbackTotalWeight, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &total_weight;
    write(kFeedbackCandidates, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &candidates;
    write(kFeedbackBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &feedback;
    // The clouds' images while the frame has clouds, which the shaders read
    // only then (MinecraftConstants.cloudShadow.w).
    if (clouds_bound(clouds)) {
        write(kCloudShadow, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &cloud_shadow;
        write(kCloudFarShadow, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &cloud_far_shadow;
        write(kCloudEnvironment, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &cloud_environment;
        write(kCloudEnvironmentHeight, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &cloud_environment_height;
        if (cloud_view_bound(clouds)) {
            write(kCloudView, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &cloud_view;
            write(kCloudViewDepth, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &cloud_view_depth;
        }
        write(kCloudClampSampler, VK_DESCRIPTOR_TYPE_SAMPLER).pImageInfo = &cloud_clamp;
        write(kCloudEnvironmentSampler, VK_DESCRIPTOR_TYPE_SAMPLER).pImageInfo = &cloud_environment_sampler;
    }
    // The field of waves while the frame has one, which the shaders read only
    // then (MinecraftConstants.waterField.z).
    if (wave_field_bound(input.wave_field)) {
        write(kWaterWaves, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &water_waves;
        write(kWaterWaveSampler, VK_DESCRIPTOR_TYPE_SAMPLER).pImageInfo = &water_wave_sampler;
    }
    // The mode's own: reference mode's mean, or the denoising layers, SHaRC's
    // cache and the guides.
    if (realtime) {
        write(kSharcHashEntries, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &sharc_hash_entries;
        write(kSharcAccumulation, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &sharc_accumulation;
        write(kSharcResolved, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &sharc_resolved;
        write(kSharcPathState, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &sharc_path_state;
        write(kDenoisingLayersHeader, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &layers_header;
        write(kDenoisingLayersBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &layers;
        write(kStableRadiance, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &stable_radiance;
        write(kSpecularHitT, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &specular_hit_t;
        write(kScratchFloat1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &specular_hit_t_scratch;
        write(kMotionVectors, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &motion_vectors;
        write(kDepth, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &depth;
        write(kRRDiffuseAlbedo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &diffuse_albedo;
        write(kRRSpecAlbedo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &specular_albedo;
        write(kRRNormalsAndRoughness, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &normal_roughness;
        write(kRRSpecMotionVectors, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &specular_motion_vectors;
        // The particle sheets' layer, its motion and its tiles' words, and
        // their TLAS on a frame with sheets, which the sheets pass reads only
        // then (g_MiniConst.params1.x).
        if (sheets_drawn(input)) {
            write(kTransparency, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &transparency;
            write(kTransparencyMotion, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &transparency_motion;
            write(kSheetTiles, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &sheet_tiles;
            if (input.sheets_tlas != VK_NULL_HANDLE) {
                write(kSheetsBvh, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR).pNext = &sheets_tlas;
            }
        }
    } else {
        write(kAccumulation, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &accumulation;
    }
    vkUpdateDescriptorSets(s.vk, static_cast<std::uint32_t>(count), writes.data(), 0, nullptr);
    if (realtime) {
        // SHaRC's training's set: the same, over its own constants.
        const VkDescriptorBufferInfo sharc_sample_constants = buffer(s.sharc_sample_constants);
        const VkDescriptorBufferInfo sharc_minecraft_constants = buffer(s.sharc_minecraft_constants);
        for (std::size_t index = 0; index < count; ++index) {
            VkWriteDescriptorSet& entry = writes[index];
            entry.dstSet = s.sharc_sets[input.slot];
            if (entry.dstBinding == kSampleConstants) {
                entry.pBufferInfo = &sharc_sample_constants;
            } else if (entry.dstBinding == kMinecraftConstants) {
                entry.pBufferInfo = &sharc_minecraft_constants;
            }
        }
        vkUpdateDescriptorSets(s.vk, static_cast<std::uint32_t>(count), writes.data(), 0, nullptr);
        // The clouds' march's set: the header, whose layer 3 the build fills
        // with the first hits.
        VkWriteDescriptorSet first_hits{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        first_hits.dstSet = s.first_hit_sets[input.slot];
        first_hits.dstBinding = frame::kWorldRtCloudMarchFirstHitsBinding.binding;
        first_hits.descriptorCount = 1;
        first_hits.descriptorType = frame::kWorldRtCloudMarchFirstHitsBinding.descriptorType;
        first_hits.pImageInfo = &layers_header;
        vkUpdateDescriptorSets(s.vk, 1, &first_hits, 0, nullptr);
    }
}

void write_sky_set(RtxptFrame::State& s, const RtxptFrameInput& input) {
    const VkDescriptorImageInfo cube{VK_NULL_HANDLE, s.cube_storage, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo history{input.camera_history, 0, input.camera_history_range};
    std::array<VkWriteDescriptorSet, 2> writes{};
    for (VkWriteDescriptorSet& entry : writes) {
        entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        entry.dstSet = s.sky_sets[input.slot];
        entry.descriptorCount = 1;
    }
    writes[0].dstBinding = kSkyCubeBinding;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &cube;
    writes[1].dstBinding = kSkyCameraHistoryBinding;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &history;
    vkUpdateDescriptorSets(s.vk, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

// The next frame's sky cube (shaders/world_rt_sky_cube.comp) at `push`'s
// scale and rows: the texels about the discs a group each, the sun's six
// boxes and the moon's, then the rest beside them, as the launches write
// apart.
void record_cube(RtxptFrame::State& s, const RtxptFrameInput& input, SkyCubePush push) {
    const VkCommandBuffer cmd = input.cmd;
    const device::GpuLabel label(cmd, "RTXPT: sky cube");
    write_sky_set(s, input);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.sky_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.sky_pipeline_layout, 0, 1, &s.sky_sets[input.slot],
        0, nullptr);
    const std::array<std::uint32_t, 2> boxed = sky_cube_boxes(*input.sky, push);
    if (boxed[0] > 0 && boxed[1] > 0) {
        push.in_boxes = 1;
        vkCmdPushConstants(cmd, s.sky_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, boxed[0], boxed[1], 12);
        push.in_boxes = 0;
    }
    vkCmdPushConstants(cmd, s.sky_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (kCubeSize + 7) / 8, (kCubeSize / push.parts + 7) / 8, 6);
}

}  // namespace

RtxptPipelines::RtxptPipelines() = default;

RtxptPipelines::~RtxptPipelines() = default;

bool RtxptPipelines::compile(const VkDevice device, const RtxptPipelineFunctions& functions,
    const VkDescriptorSetLayout texture_layout, const RtxptMode mode, std::string& error) {
    compiled_.reset();
    if (device == VK_NULL_HANDLE || functions.create_ray_tracing_pipelines == nullptr
        || texture_layout == VK_NULL_HANDLE) {
        error = "inputs-missing";
        return false;
    }
    auto compiled = std::make_unique<Compiled>();
    try {
        compile_into(*compiled, device, functions, texture_layout, mode);
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    compiled_ = std::move(compiled);
    return true;
}

bool RtxptPipelines::compiled() const {
    return compiled_ != nullptr;
}

void RtxptPipelines::abandon() {
    (void)compiled_.release();
}

RtxptFrame::RtxptFrame() = default;

RtxptFrame::~RtxptFrame() = default;

bool RtxptFrame::create(nvrhi::IDevice& device, device::GpuRuntimeContext& runtime,
    const RtxptPipelineFunctions& functions, const VkDescriptorSetLayout texture_layout, const RtxptMode mode,
    const std::uint32_t slot_count, RtxptPipelines* const precompiled, std::string& error) {
    destroy(runtime);
    if (functions.create_ray_tracing_pipelines == nullptr || functions.get_ray_tracing_shader_group_handles == nullptr
        || functions.cmd_trace_rays == nullptr || texture_layout == VK_NULL_HANDLE || slot_count == 0
        || runtime.device == VK_NULL_HANDLE || runtime.queue == VK_NULL_HANDLE) {
        error = "inputs-missing";
        return false;
    }
    auto state = std::make_unique<State>();
    State& s = *state;
    s.device = &device;
    s.vk = runtime.device;
    s.functions = functions;
    s.mode = mode;
    s.slot_count = slot_count;
    try {
        if (!s.env_importance.create(device)) {
            throw std::runtime_error("env-map-importance");
        }
        nvrhi::TextureDesc cube_desc;
        cube_desc.width = kCubeSize;
        cube_desc.height = kCubeSize;
        cube_desc.arraySize = 6;
        cube_desc.dimension = nvrhi::TextureDimension::TextureCube;
        cube_desc.format = nvrhi::Format::RGBA16_FLOAT;
        cube_desc.isUAV = true;
        cube_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
        cube_desc.keepInitialState = true;
        cube_desc.debugName = "RTXPT sky cube";
        s.cube = device.createTexture(cube_desc);
        nvrhi::BufferDesc constants_desc;
        constants_desc.isConstantBuffer = true;
        constants_desc.initialState = nvrhi::ResourceStates::ConstantBuffer;
        constants_desc.keepInitialState = true;
        constants_desc.byteSize = sizeof(SampleConstants);
        constants_desc.debugName = "RTXPT sample constants";
        s.sample_constants = device.createBuffer(constants_desc);
        constants_desc.byteSize = sizeof(MinecraftConstants);
        constants_desc.debugName = "RTXPT minecraft constants";
        s.minecraft_constants = device.createBuffer(constants_desc);
        s.commands = device.createCommandList();
        if (!s.cube || !s.sample_constants || !s.minecraft_constants || !s.commands) {
            throw std::runtime_error("nvrhi-resources");
        }
        for (State::BakeTimers& timers : s.bake_timers) {
            timers.whole = device.createTimerQuery();
            timers.environment = device.createTimerQuery();
            timers.lights = device.createTimerQuery();
            timers.local = device.createTimerQuery();
        }
        const bool realtime = mode == RtxptMode::realtime;
        if (realtime) {
            constants_desc.byteSize = sizeof(SampleConstants);
            constants_desc.debugName = "RTXPT SHaRC training sample constants";
            s.sharc_sample_constants = device.createBuffer(constants_desc);
            constants_desc.byteSize = sizeof(MinecraftConstants);
            constants_desc.debugName = "RTXPT SHaRC training minecraft constants";
            s.sharc_minecraft_constants = device.createBuffer(constants_desc);
            nvrhi::BufferDesc cache;
            cache.canHaveUAVs = true;
            cache.initialState = nvrhi::ResourceStates::UnorderedAccess;
            cache.keepInitialState = true;
            cache.structStride = sizeof(std::uint64_t);
            cache.byteSize = std::uint64_t{kSharcEntries} * cache.structStride;
            cache.debugName = "RTXPT SHaRC hash entries";
            s.sharc_hash_entries = device.createBuffer(cache);
            cache.structStride = 4 * sizeof(std::uint32_t);
            cache.byteSize = std::uint64_t{kSharcEntries} * cache.structStride;
            cache.debugName = "RTXPT SHaRC accumulation";
            s.sharc_accumulation = device.createBuffer(cache);
            cache.debugName = "RTXPT SHaRC resolved";
            s.sharc_resolved = device.createBuffer(cache);
            if (!s.sharc_sample_constants || !s.sharc_minecraft_constants || !s.sharc_hash_entries
                || !s.sharc_accumulation || !s.sharc_resolved) {
                throw std::runtime_error("sharc-resources");
            }
        }
        // The cube black until the first frame makes it, in its permanent
        // layout from here on, and SHaRC's cache empty: its hash entries'
        // invalid key is 0.
        s.commands->open();
        s.commands->clearTextureFloat(s.cube, nvrhi::AllSubresources, nvrhi::Color(0.0f));
        if (realtime) {
            s.commands->clearBufferUInt(s.sharc_hash_entries, 0u);
            s.commands->clearBufferUInt(s.sharc_accumulation, 0u);
            s.commands->clearBufferUInt(s.sharc_resolved, 0u);
        }
        s.commands->close();
        execute(s, runtime);
        s.cube_sampled = s.cube->getNativeView(nvrhi::ObjectTypes::VK_ImageView, nvrhi::Format::UNKNOWN,
            nvrhi::AllSubresources, nvrhi::TextureDimension::TextureCube);
        s.cube_storage = s.cube->getNativeView(nvrhi::ObjectTypes::VK_ImageView, nvrhi::Format::UNKNOWN,
            nvrhi::AllSubresources, nvrhi::TextureDimension::Texture2DArray);
        if (s.cube_sampled == VK_NULL_HANDLE || s.cube_storage == VK_NULL_HANDLE) {
            throw std::runtime_error("sky-cube-views");
        }

        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = VK_FILTER_LINEAR;
        sampler.minFilter = VK_FILTER_LINEAR;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.maxLod = VK_LOD_CLAMP_NONE;
        check(vkCreateSampler(s.vk, &sampler, nullptr, &s.environment_sampler), "vkCreateSampler rtxpt");

        // The mode's pipelines: those compiled ahead where they are this
        // mode's over this texture store, else compiled now.
        RtxptPipelines own;
        RtxptPipelines& pipelines =
            precompiled != nullptr && precompiled->compiled_ && precompiled->compiled_->vk == runtime.device
                && precompiled->compiled_->mode == mode && precompiled->compiled_->texture_layout == texture_layout
            ? *precompiled
            : own;
        if (&pipelines == &own) {
            std::string compile_error;
            if (!own.compile(runtime.device, functions, texture_layout, mode, compile_error)) {
                throw std::runtime_error(compile_error);
            }
        }
        adopt(s, runtime, *pipelines.compiled_);
        pipelines.compiled_.reset();
        s.water_map = device::create_buffer(runtime, kWaterMapBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, device::GpuMemoryPool::general, 16);
        s.water_map_address = device::buffer_address(runtime, s.water_map);
        s.water_light = device::create_buffer(runtime, MINECRAFT_WATER_LIGHT_BYTES,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, device::GpuMemoryPool::general, 16);
        s.water_light_address = device::buffer_address(runtime, s.water_light);
        make_sets(s);
        s.counters.resize(slot_count);
        for (device::BufferResource& counters : s.counters) {
            counters = device::create_buffer(runtime, MINECRAFT_COUNTER_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (counters.mapped == nullptr) {
                throw std::runtime_error("counters-not-mapped");
            }
            std::memset(counters.mapped, 0, MINECRAFT_COUNTER_BYTES);
        }
        s.debug_feedback = device::create_buffer(runtime, sizeof(DebugFeedbackStruct),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } catch (const device::VulkanDeviceLostError&) {
        release(s, runtime);
        throw;
    } catch (const std::exception& e) {
        error = e.what();
        // The cube's clear, already submitted, may still run.
        if (runtime.queue_submit_mutex != nullptr) {
            const std::scoped_lock lock(*runtime.queue_submit_mutex);
            vkQueueWaitIdle(runtime.queue);
        } else {
            vkQueueWaitIdle(runtime.queue);
        }
        release(s, runtime);
        return false;
    }
    state_ = std::move(state);
    return true;
}

void RtxptFrame::destroy(device::GpuRuntimeContext& runtime) {
    if (state_) {
        release(*state_, runtime);
        state_.reset();
    }
}

void RtxptFrame::abandon() {
    (void)state_.release();
}

bool RtxptFrame::prepare_extent(device::GpuRuntimeContext& runtime, const std::uint32_t width, const std::uint32_t height) {
    return ready() && width != 0 && height != 0 && ensure_extent(*state_, runtime, width, height, 0);
}

bool RtxptFrame::ready() const {
    if (!state_ || state_->sky_pipeline == VK_NULL_HANDLE) {
        return false;
    }
    const State& s = *state_;
    if (s.water_survey == VK_NULL_HANDLE || s.water_media_x == VK_NULL_HANDLE || s.water_media_z == VK_NULL_HANDLE || s.water_past == VK_NULL_HANDLE
        || s.water_map_address == 0) {
        return false;
    }
    return s.mode == RtxptMode::reference
        ? s.reference.pipeline != VK_NULL_HANDLE
        : s.build.pipeline != VK_NULL_HANDLE && s.sharc.pipeline != VK_NULL_HANDLE && s.fill.pipeline != VK_NULL_HANDLE
            && s.fill_slim.pipeline != VK_NULL_HANDLE
            && s.sharc_resolve != VK_NULL_HANDLE && s.sharc_rescale != VK_NULL_HANDLE && s.spec_hit_t != VK_NULL_HANDLE
            && s.guides != VK_NULL_HANDLE && s.rain != VK_NULL_HANDLE && s.sheets != VK_NULL_HANDLE;
}

RtxptFrameResult RtxptFrame::record(device::GpuRuntimeContext& runtime, const RtxptFrameInput& input) {
    if (!state_) {
        return {};
    }
    State& s = *state_;
    ++s.counts.frames;
    s.cube_pending = false;
    const bool realtime = s.mode == RtxptMode::realtime;
    const bool guides = input.diffuse_albedo != VK_NULL_HANDLE && input.specular_albedo != VK_NULL_HANDLE
        && input.normal_roughness != VK_NULL_HANDLE && input.motion_vectors != VK_NULL_HANDLE
        && input.linear_depth != VK_NULL_HANDLE && input.specular_motion_vectors != VK_NULL_HANDLE;
    if (!ready() || input.cmd == VK_NULL_HANDLE || input.slot >= s.slot_count || input.output == VK_NULL_HANDLE
        || (realtime && !guides) || input.width == 0 || input.height == 0 || input.tlas == VK_NULL_HANDLE
        || input.section_table == VK_NULL_HANDLE || input.texture_set == VK_NULL_HANDLE
        || input.camera_history == VK_NULL_HANDLE || input.sky == nullptr
        || !ensure_extent(s, runtime, input.width, input.height, input.section_rows)) {
        ++s.counts.frames_skipped;
        return {};
    }

    // A new history epoch: SHaRC's cache and NEE-AT's feedback hold the old
    // light, and start over at this frame's bake (owner, 11-05: /time set
    // left a glow of the day behind at midnight).
    if (s.history_epoch_known && input.history_epoch != s.history_epoch) {
        s.sharc_clear = true;
        s.fresh_feedback = true;
    }
    s.history_epoch = input.history_epoch;
    s.history_epoch_known = true;

    // The slot's last frame retired: what its paths counted.
    auto* const counter_words = static_cast<std::uint32_t*>(s.counters[input.slot].mapped);
    s.counts.non_finite_samples += counter_words[MINECRAFT_COUNTER_NON_FINITE_SAMPLES / 4];
    if (any_hit_census()) {
        for (std::uint32_t pass = 0; pass < MINECRAFT_ANY_HIT_PASSES; ++pass) {
            for (std::uint32_t kind = 0; kind < MINECRAFT_ANY_HIT_KINDS; ++kind) {
                s.counts.any_hits[pass][kind] +=
                    counter_words[MINECRAFT_COUNTER_ANY_HITS / 4 + pass * MINECRAFT_ANY_HIT_KINDS + kind];
            }
        }
        ++s.counts.any_hit_frames;
    }
    std::memset(counter_words, 0, MINECRAFT_COUNTER_BYTES);
    // The frame starts from what the last submitted one left.
    State::Temporal t = s.temporal;

    // The pre-exposure 2^n the frame traces at. SHaRC's cache holds its
    // radiance times the last frame's, so n moves as the GLSL trace's
    // cache's does, only when the exposure leaves it by more than a stop,
    // and the cache is then rescaled before the frame reads it. Reference
    // mode's mean holds radiance unexposed.
    const int exposure_log2 =
        frame::world_rt_radiance_cache_exposure_log2(input.exposure, t.exposure_known, t.exposure_log2);
    const float pre_exposure = std::ldexp(1.0f, exposure_log2);
    const float rescale = realtime && t.exposure_known && exposure_log2 != t.exposure_log2
        ? std::ldexp(1.0f, exposure_log2 - t.exposure_log2)
        : 0.0f;
    t.exposure_log2 = exposure_log2;
    t.exposure_known = true;

    // One mip level doubles the ray cone footprint. Reference rays stay unbiased.
    const float texture_lod_scale = realtime ? std::exp2(input.texture_lod_bias) : 1.0f;

    // Reference mode's mean starts over when what it holds still for
    // changed, or before the first cube: a frame without one sees a black
    // sky. A real-time frame is a sample of its own.
    const ViewKey key = view_key(input, texture_lod_scale);
    const bool restart = !t.has_key || !(key == t.key) || t.samples == 0;
    if (!realtime && restart && t.samples > 0) {
        ++s.counts.restarts;
    }
    t.key = key;
    t.has_key = true;
    const std::uint32_t accumulated = realtime || restart ? 0u : t.samples;
    // The cube the last frame made holds the sky times its scale.
    const float environment = t.cube_scale > 0.0f ? pre_exposure / t.cube_scale : 0.0f;
    SampleConstants constants = sample_constants(input, s.mode, environment, t.frame);
    const bool sharc = realtime && input.settings.sharc;
    if (realtime) {
        constants.ptConsts.sharc =
            sharc_constants(input, t.has_previous_view ? t.previous_origin : to_float3(input.origin));
        // The filter's threshold scales with the pre-exposed mid grey: the
        // key, as the exposure renders it, times the pre-exposure.
        const float grey = input.exposure > 0.0f ? input.exposure_key * pre_exposure / input.exposure
                                                 : input.exposure_key;
        if (input.settings.firefly_threshold > 0.0f) {
            constants.ptConsts.fireflyFilterThreshold = firefly_filter_threshold(input.settings.firefly_threshold, grey);
        }
        if (sharc && (!s.sharc_on || input.settings.sharc_scene_scale != s.sharc_scene_scale)) {
            s.sharc_clear = true;
        }
        s.sharc_on = sharc;
        s.sharc_scene_scale = input.settings.sharc_scene_scale;
    }
    // The camera's move since the view the motion runs to: the difference
    // of the two positions the frames traced from, exact (Sterbenz) while
    // they are within a factor of two of each other, as nearby ones are.
    const float3 origin = to_float3(input.origin);
    const float3 camera_moved = t.has_previous_view ? origin - t.previous_origin : float3(0.0f, 0.0f, 0.0f);
    if (t.has_previous_view) {
        constants.previousView = t.previous_view;
    }
    t.previous_view = constants.view;
    t.previous_origin = origin;
    t.has_previous_view = true;
    MinecraftConstants minecraft = minecraft_constants(input, accumulated, pre_exposure, texture_lod_scale);
    minecraft.cameraMoved = float4(camera_moved, 0.0f);
    water_constants(s, input, t.frame, minecraft);
    bake(s, runtime, input, constants, minecraft, environment);

    const VkCommandBuffer cmd = input.cmd;
    // The bake, submitted before this command buffer, the TLAS's build and
    // the sky's tables, before the rays; and the last frame's rays and sky
    // cube, which wrote what these read.
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    if (!realtime && !t.accumulation_initialized) {
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = s.accumulation.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dependency);
        t.accumulation_initialized = true;
    }
    write_trace_set(s, input);
    if (sharc && rescale > 0.0f) {
        // The cache's radiance times the new pre-exposure's ratio to the
        // old, a thread an entry, before the training reads it.
        SampleMiniConstants ratio = zeroed<SampleMiniConstants>();
        ratio.params1.x = std::bit_cast<std::uint32_t>(rescale);
        vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(ratio), &ratio);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0, 1, &s.sets[input.slot], 0,
            nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.sharc_rescale);
        vkCmdDispatch(cmd, kSharcEntries / kSharcResolveGroupSize, 1, 1);
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    {
        const device::GpuLabel label(cmd, "RTXPT: water map");
        if (input.timestamp_pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, input.timestamp_pool,
                input.water_map_queries[0]);
        }
        record_water_map(s, t, cmd, input);
        if (input.timestamp_pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, input.timestamp_pool,
                input.water_map_queries[1]);
        }
    }
    {
        const device::GpuLabel label(cmd, "RTXPT: water light");
        record_water_light(s, cmd, input, minecraft);
        if (input.timestamp_pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, input.timestamp_pool,
                input.water_light_query);
        }
    }
    // The sample's index seeds RTXPT's sample generators
    // (Bridge::getSampleIndex), and SHaRC's training's pixels.
    SampleMiniConstants mini = zeroed<SampleMiniConstants>();
    mini.params.x = t.frame;
    vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(mini), &mini);
    const bool columns_only = input.settings.relief_filter == RtxptReliefFilter::columns
        || input.settings.relief_filter == RtxptReliefFilter::pixelated;
    const auto trace = [&](const TracePipeline& pass, const VkDescriptorSet set, const std::uint32_t width,
                           const std::uint32_t height) {
        const std::array<VkDescriptorSet, 2> sets{set, input.texture_set};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pass.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, s.pipeline_layout, 0,
            static_cast<std::uint32_t>(sets.size()), sets.data(), 0, nullptr);
        const VkStridedDeviceAddressRegionKHR& hit = columns_only ? pass.hit_columns : pass.hit;
        s.functions.cmd_trace_rays(cmd, &pass.raygen, &pass.miss, &hit, &pass.callable, width, height, 1);
    };
    const auto stamp = [&](const std::uint32_t query) {
        if (input.timestamp_pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, input.timestamp_pool, query);
        }
    };
    // The next frame's sky cube (shaders/world_rt_sky_cube.comp, record_cube),
    // once every pass that reads this frame's is done: in real time every
    // fourth row of each face a frame (kCubeParts), from the next part on,
    // while the sky holds since the last frame's (sky_holds, the same
    // history epoch) and its scale stays within a part in a thousand of that
    // frame's; else whole. A row is then at most three frames older than the
    // sky, in which the sun and the moon cross 0.013 degrees at their 0.0042
    // a frame, 0.15 of the cube's texels, and what it holds times the scale
    // is the last frame's to that part in a thousand (the frame's readers
    // take t.cube_scale). The frame's temporal state takes the cube as this
    // makes it ready, recorded here or later (record_sky_cube).
    const auto next_cube = [&] {
        const float scale = cube_scale(*input.sky, pre_exposure);
        const bool whole = !realtime || !(t.cube_scale > 0.0f) || std::abs(scale - t.cube_scale) > 1.0e-3f * t.cube_scale
            || t.cube_epoch != input.history_epoch || !sky_holds(t.cube_sky, *input.sky);
        SkyCubePush push{};
        push.size = kCubeSize;
        push.scale = scale;
        push.part = whole ? 0u : t.cube_part;
        push.parts = whole ? 1u : kCubeParts;
        t.cube_sky = *input.sky;
        t.cube_epoch = input.history_epoch;
        t.cube_scale = scale;
        t.cube_part = whole ? 0u : (t.cube_part + 1u) % kCubeParts;
        return push;
    };
    if (realtime) {
        device::begin_gpu_label(cmd, "RTXPT: build");
        trace(s.build, s.sets[input.slot], input.width, input.height);
        device::end_gpu_label(cmd);
        stamp(input.pass_end_queries[0]);
        // The camera's clouds at High cloud quality
        // (shaders/world_rt_cloud_march.comp) beside SHaRC's training, with
        // no barrier between them, as two passes overlap at all on NVIDIA:
        // the march takes 0.44 ms at 7% occupancy and the training 0.87 at
        // 18% (GPU Trace 12-10), and neither touches what the other writes.
        // The march samples the clouds' volumes the frame's passes made
        // before RTXPT's, which the frame's first barrier holds; it reads
        // the first hits the build left in the header's layer 3, which only
        // the build writes (DenoisingLayers.hlsli,
        // StoreFirstHitRayLengthAndClearDominantToZero), after the barrier
        // below, which also discards the view's samples once the last
        // frame's overlay has read them; and it rewrites them whole for the
        // overlay, which lays them after the paths
        // (frame/world_rt_frame_graph.cpp, record_overlay).
        const frame::WorldRtCloudMarch& march = input.cloud_march;
        const bool clouds_marched = march.pipeline != VK_NULL_HANDLE;
        if (clouds_marched) {
            VkMemoryBarrier2 built{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            built.srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
            built.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            built.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            built.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &built;
            dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(march.barriers.size());
            dependency.pImageMemoryBarriers = march.barriers.data();
            vkCmdPipelineBarrier2(cmd, &dependency);
        }
        // SHaRC's training, a thread a block of pixels over its own set, and
        // after its writes the cache's resolve, a thread an entry
        // (SharcIntegration::RenderUpdate); the build's layers and the
        // resolved cache before the fill reads them and adds to the layers,
        // and the fill's layers before the guides pass sums them.
        if (sharc) {
            device::begin_gpu_label(cmd, "SHaRC: training");
            trace(s.sharc, s.sharc_sets[input.slot], (input.width + kSharcDownscale - 1) / kSharcDownscale,
                (input.height + kSharcDownscale - 1) / kSharcDownscale);
            device::end_gpu_label(cmd);
        }
        if (clouds_marched) {
            const device::GpuLabel label(cmd, "Clouds: view march");
            const std::array<VkDescriptorSet, 2> march_sets{march.set, s.first_hit_sets[input.slot]};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, march.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, march.layout, 0,
                static_cast<std::uint32_t>(march_sets.size()), march_sets.data(), 0, nullptr);
            vkCmdPushConstants(cmd, march.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, march.push_constants_size,
                march.push_constants);
            vkCmdDispatch(cmd, march.groups[0], march.groups[1], 1);
            // The march's layout leaves the path tracer's compute sets and
            // push constants undefined.
            const std::array<VkDescriptorSet, 2> sets{s.sets[input.slot], input.texture_set};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0,
                static_cast<std::uint32_t>(sets.size()), sets.data(), 0, nullptr);
            vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(mini), &mini);
        }
        if (sharc) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0, 1, &s.sets[input.slot],
                0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.sharc_resolve);
            device::begin_gpu_label(cmd, "SHaRC: resolve");
            vkCmdDispatch(cmd, kSharcEntries / kSharcResolveGroupSize, 1, 1);
            device::end_gpu_label(cmd);
        }
        stamp(input.pass_end_queries[1]);
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        // The fill's threads (SubSampling_ThreadToPixel): a pixel each, or
        // the pixels it traces of each block of 8x8 in a row of blocks.
        // Without active hand lights, flashlight, or lightning, the slim fill
        // pipeline omits all dynamic-light code paths for identical output.
        const auto has_intensity = [](const float (&intensity)[3]) {
            return std::max({intensity[0], intensity[1], intensity[2]}) > 0.0f;
        };
        const bool dynamic_lights = has_intensity(input.hand_light_intensity[0])
            || has_intensity(input.hand_light_intensity[1])
            || has_intensity(input.flashlight_intensity)
            || (input.bolts != nullptr && (input.bolts->light_count > 0 || input.bolts->point_count > 1));
        const TracePipeline& fill_pipeline = dynamic_lights ? s.fill : s.fill_slim;
        const FillRate fill = fill_rate(input.settings.fill_rate);
        const std::uint32_t block_paths = kFillBlockSize * kFillBlockSize * fill.rate_num / (fill.scale_x * fill.scale_y);
        device::begin_gpu_label(cmd, "RTXPT: fill");
        if (fill.scale_x * fill.scale_y == 1) {
            trace(fill_pipeline, s.sets[input.slot], input.width, input.height);
        } else {
            trace(fill_pipeline, s.sets[input.slot],
                (input.width + kFillBlockSize - 1) / kFillBlockSize * block_paths,
                (input.height + kFillBlockSize - 1) / kFillBlockSize);
        }
        device::end_gpu_label(cmd);
        stamp(input.pass_end_queries[2]);
        // The fill's specular hit distances, filtered into the scratch and
        // back (DenoiseSpecHitT's ping, params1.y), then the guides pass over
        // the fill's layers and the filtered distances: each pass after the
        // writes it reads.
        const std::uint32_t groups_x = (input.width + kGuidesGroupSize - 1) / kGuidesGroupSize;
        const std::uint32_t groups_y = (input.height + kGuidesGroupSize - 1) / kGuidesGroupSize;
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0, 1, &s.sets[input.slot], 0,
            nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.spec_hit_t);
        device::begin_gpu_label(cmd, "RTXPT: specular hit distances");
        for (const std::uint32_t ping : {1u, 0u}) {
            mini.params1.y = ping;
            vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(mini), &mini);
            vkCmdDispatch(cmd, groups_x, groups_y, 1);
            memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        device::end_gpu_label(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.guides);
        device::begin_gpu_label(cmd, "RTXPT: guides");
        vkCmdDispatch(cmd, groups_x, groups_y, 1);
        device::end_gpu_label(cmd);
        // The particle sheets the camera sees, into DLSS-RR's transparency
        // layer beside the guides, a group a tile: they read the build's
        // first hits and motion, which the barrier before the hit distances'
        // filter holds, and the sheets' TLAS and light, which the frame's
        // first barrier holds; nothing before them touches what they write.
        // A frame without sheets clears the tiles that showed some.
        stamp(input.rain_queries[0]);
        if (sheets_drawn(input)) {
            if (!input.camera_in_water && input.weather && input.weather->map[2] && (input.weather->map[1] & 1)
                && input.weather->precipitation[0] > 0.0f && input.origin[1] < input.weather->layer[0] + input.weather->detail[1]) {
                // Enumerate every 0.32 x 0.32 x 4 m drop cell intersecting the
                // view sphere. The fall basis shears horizontally by at most 0.2.
                const float reach = input.weather->detail[1];
                const auto radius = static_cast<std::uint32_t>(std::ceil(reach * 1.02f / 0.32f)) + 1u;
                const auto layers = static_cast<std::uint32_t>(std::ceil(reach / 4.0f)) + 1u;
                mini.params1.x = radius;
                mini.params1.y = layers;
                vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(mini), &mini);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.rain);
                device::begin_gpu_label(cmd, "Rain: project drops");
                vkCmdDispatch(cmd, (2 * radius + 8) / 8, (2 * radius + 8) / 8, 2 * layers + 1);
                device::end_gpu_label(cmd);
                memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }
        }
        stamp(input.rain_queries[1]);
        if (sheets_drawn(input)) {
            mini.params1.x = input.sheets_tlas != VK_NULL_HANDLE ? 1u : 0u;
            vkCmdPushConstants(cmd, s.pipeline_layout, kStages, 0, sizeof(mini), &mini);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.sheets);
            device::begin_gpu_label(cmd, "RTXPT: particle sheets");
            vkCmdDispatch(cmd, groups_x, groups_y, 1);
            device::end_gpu_label(cmd);
        }
        // The next frame's sky. The guides read this frame's where the
        // chunks' edge fades into it (minecraft_denoising_guides.hlsl,
        // fogEdge), so where the caller takes it (sky_cube_later), the cube
        // is recorded after a barrier that holds them, beside the overlay's
        // launch (record_sky_cube). Else it goes beside the guides, after
        // the barrier before the hit distances' filter, which holds the
        // rays' reads; the guides' may then meet texels it has redrawn.
        const SkyCubePush cube = next_cube();
        if (input.sky_cube_later) {
            s.cube_push = cube;
            s.cube_pending = true;
        } else {
            record_cube(s, input, cube);
        }
    } else {
        stamp(input.rain_queries[0]);
        stamp(input.rain_queries[1]);
        device::begin_gpu_label(cmd, "RTXPT: reference");
        trace(s.reference, s.sets[input.slot], input.width, input.height);
        device::end_gpu_label(cmd);
        for (const std::uint32_t query : input.pass_end_queries) {
            stamp(query);
        }
        // The rays' reads of the cube before the next frame's sky
        // overwrites it.
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
        record_cube(s, input, next_cube());
    }
    for (const std::uint32_t query : input.rays_end_queries) {
        stamp(query);
    }

    // The counters for the host once the slot retires.
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_HOST_READ_BIT);

    ++t.frame;
    t.samples = environment > 0.0f ? accumulated + 1u : 0u;
    s.counts.samples = t.samples;
    s.recorded = t;
    s.recorded_pending = true;
    return {true, t.samples, s.bake_micros, s.bake_lights_micros, s.bake_submit_micros, s.bake_steps_micros};
}

void RtxptFrame::record_sky_cube(const RtxptFrameInput& input) {
    if (!state_ || !state_->cube_pending) {
        return;
    }
    State& s = *state_;
    s.cube_pending = false;
    record_cube(s, input, s.cube_push);
}

void RtxptFrame::commit() {
    if (state_ && state_->recorded_pending) {
        state_->temporal = state_->recorded;
        state_->recorded_pending = false;
    }
}

void RtxptFrame::abort() {
    if (state_) {
        state_->recorded_pending = false;
    }
}

WaterMapView RtxptFrame::water_map() const {
    WaterMapView view;
    if (state_ && state_->water_map_address != 0) {
        view.address = state_->water_map_address;
        view.size = kWaterMapSize;
        view.window[0] = state_->water_window[0];
        view.window[1] = state_->water_window[1];
    }
    return view;
}

const diag::CountersSnapshot::RtxptCounters& RtxptFrame::counts() const {
    static const diag::CountersSnapshot::RtxptCounters none{};
    return state_ ? state_->counts : none;
}

std::vector<std::string> RtxptFrame::take_pipeline_statistics() {
    return state_ ? std::exchange(state_->pipeline_statistics, {}) : std::vector<std::string>{};
}

std::vector<RtxptBakeSeconds> RtxptFrame::take_bake_seconds() {
    return state_ ? std::exchange(state_->bake_seconds, {}) : std::vector<RtxptBakeSeconds>{};
}

}  // namespace renderer::rtxpt
