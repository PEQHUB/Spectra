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
* Modified for RADSER2: Minecraft's lights, on NVRHI alone.
*/

// RTXPT's LightsBaker.cpp, the scene's side replaced: the analytic lights are
// the frame's own, its emitters come in rows of the section table in place
// of Donut's emissive geometry, Donut's engine is not built, the passes come
// from rtxpt_spv.hpp, and RTXPT's black textures, which a Vulkan fetch past
// their one texel leaves undefined, are cleared textures of the feedback's
// extent. The debug views, the readback for RTXPT's UI and the sub-instance
// patches for Donut's scene are left out. What remains follows RTXPT line for
// line.

#include "rtxpt/lights_baker.h"

#include "rtxpt/rtxpt_compute.h"
#include "rtxpt_spv.hpp"

#include <donut/core/math/math.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

using namespace donut::math;
#include "Shaders/PathTracer/Config.h"
#define NEEAT_BAKER_ONLY 1
#include "Shaders/PathTracer/Lighting/LightingTypes.hlsli"
#include "Shaders/Libraries/NEE-AT/NEEATBaker.hlsli"
#include "Shaders/Libraries/LightsBaker/LightsBaker.hlsl"
#include "Shaders/Libraries/ShaderDebug/ShaderDebug.hlsl"
#include "minecraft_lights.h"

static_assert(sizeof(MinecraftEmitterTask) * LLB_MAX_PROC_TASKS <= LLB_SCRATCH_BUFFER_SIZE);

namespace renderer::rtxpt {

namespace {

// Tile size and local proxy count of NEEAT_QUALITY_PRESET 0, which the
// passes and the path tracer are compiled with (NEEATConfig.h).
constexpr std::uint32_t kLocalSamplingTileSize = RTXPT_LIGHTING_SAMPLING_BUFFER_TILE_SIZE;
constexpr std::uint32_t kLocalProxyCount = RTXPT_LIGHTING_LOCAL_PROXY_COUNT;

// RTXPT's tuning (LightsBaker.h, its members' initial values).
constexpr float kScreenSpaceVsWorldSpaceThreshold = 0.3f;
constexpr float kImportanceBoostIntensityDeltaMul = 12.0f;
constexpr float kImportanceBoostFrustumMul = 8.0f;
constexpr float kImportanceBoostFrustumFadeDistance = 5.0f;
constexpr bool kImportanceBoostPreFilter = true;
constexpr float kReservoirHistoryDropoff = 0.005f;
constexpr bool kLightClustersEnabled = true;
constexpr float kLightClusterLODExponent = 2.0f;
constexpr float kLightClusterLODMultiplier = 3000.0f;
constexpr float kLightClusterBrightnessExponent = 0.5f;
constexpr float kDepthDisocclusionThreshold = 1.5f;
// The sample's NEE-AT settings (SampleUI.h): BakeSettings' defaults; its
// global feedback weight is LightsBakeSettings'.
constexpr float kLocalToGlobalSampleRatio = 0.65f;
constexpr float kAverageContentsDistance = 10.0f;
// How much nearer or farther than merged_light_distance (m) a row keeps the
// lights it took the frame before.
constexpr float kMergeMargin = 8.0f;
// The lights a group of ComputeWeightsWide weighs: MINECRAFT_WEIGHTS_THREADS
// times MINECRAFT_WEIGHTS_PER_THREAD (shaders/rtxpt/minecraft_weights.hlsl);
// and its most groups, whose sums its partials buffer holds before the count.
constexpr std::uint32_t kWeightsLightsPerGroup = 256u * 4u;
constexpr std::uint32_t kWeightsMaxGroups = (NEEAT_MAX_LIGHTS + kWeightsLightsPerGroup - 1u) / kWeightsLightsPerGroup;

std::uint32_t div_ceil_u(const std::uint32_t value, const std::uint32_t divisor) {
    return (value + divisor - 1u) / divisor;
}

float3 to_float3(const float (&value)[3]) {
    return float3(value[0], value[1], value[2]);
}

// RTXPT's PackingUtils (SampleCommon/PackingUtils.cpp), as the shaders read
// them back. A unit direction in two 16-bit octahedral coordinates
// (OctToNDirUnorm32, which maps them back twice as this maps them in).
std::uint32_t oct_unorm32(float3 n) {
    n /= std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    float2 p(n.x, n.y);
    if (n.z < 0.0f) {
        p = float2((1.0f - std::abs(n.y)) * (n.x >= 0.0f ? 1.0f : -1.0f),
            (1.0f - std::abs(n.x)) * (n.y >= 0.0f ? 1.0f : -1.0f));
    }
    p = saturate((p * 0.5f + 0.5f) * 0.5f + 0.5f);
    return std::uint32_t(p.x * 0xfffe) | (std::uint32_t(p.y * 0xfffe) << 16);
}

// A half float's bits (f16tof32's), rounded to the nearest, ties to even,
// where RTXPT's fp32ToFp16 truncates (Giesen's float_to_half_fast3_rtne).
std::uint32_t half_bits(const float value) {
    constexpr std::uint32_t kInfinity = 255u << 23;
    constexpr std::uint32_t kHalfOverflow = (127u + 16u) << 23;
    constexpr std::uint32_t kSubnormalMagic = ((127u - 15u) + (23u - 10u) + 1u) << 23;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = bits & 0x80000000u;
    bits ^= sign;
    std::uint32_t half = 0;
    if (bits >= kHalfOverflow) {
        half = bits > kInfinity ? 0x7e00u : 0x7c00u;
    } else if (bits < (113u << 23)) {
        float magic = 0.0f;
        std::memcpy(&magic, &kSubnormalMagic, sizeof(magic));
        float aligned = 0.0f;
        std::memcpy(&aligned, &bits, sizeof(aligned));
        aligned += magic;
        std::memcpy(&half, &aligned, sizeof(half));
        half -= kSubnormalMagic;
    } else {
        const std::uint32_t odd = (bits >> 13) & 1u;
        bits += ((15u - 127u) << 23) + 0xfffu + odd;
        half = bits >> 13;
    }
    return (half | (sign >> 16)) & 0xffffu;
}

// The value of a half float's bits (f16tof32).
float half_value(const std::uint32_t half) {
    const std::uint32_t exponent = (half >> 10) & 0x1fu;
    const std::uint32_t mantissa = half & 0x3ffu;
    const float value = exponent == 0
        ? std::ldexp(static_cast<float>(mantissa), -24)
        : std::ldexp(static_cast<float>(mantissa | 0x400u), static_cast<int>(exponent) - 25);
    return (half & 0x8000u) != 0 ? -value : value;
}

// The largest half float at or below a positive value: positive halves
// order as their bits.
float half_floor(const float value) {
    const std::uint32_t half = half_bits(value);
    const float near = half_value(half);
    return near > value && half > 0 ? half_value(half - 1u) : near;
}

// A light's colour (PolymorphicLight::UnpackColor): RGB8 under 16 bits of
// the log2 of its largest channel over [2^-8, 2^40], rounded up.
void pack_light_colour(const float3& colour, PolymorphicLightInfo& light) {
    const float largest = std::max(colour.x, std::max(colour.y, colour.z));
    if (!(largest > 0.0f)) {
        return;
    }
    const float span = kPolymorphicLightMaxLog2Radiance - kPolymorphicLightMinLog2Radiance;
    const float log_radiance = saturate((std::log2(largest) - kPolymorphicLightMinLog2Radiance) / span);
    const std::uint32_t packed = std::min(std::uint32_t(std::ceil(log_radiance * 65534.f)) + 1u, 0xffffu);
    const float unpacked = std::exp2((float(packed - 1u) / 65534.f) * span + kPolymorphicLightMinLog2Radiance);
    const auto unorm8 = [&](const float channel) {
        return std::uint32_t(std::floor(saturate(channel / unpacked) * 255.0f + 0.5f)) & 0xffu;
    };
    light.ColorTypeAndFlags |= unorm8(colour.x) | (unorm8(colour.y) << 8) | (unorm8(colour.z) << 16);
    light.LogRadiance |= packed;
}

// Donut's perspProjD3DStyleReverse (src/core/math/matrix.cpp), the
// projection RTXPT's views use: an infinite far plane, depth 1 at zNear.
float4x4 reverse_projection(const float vertical_fov, const float aspect, const float near_z) {
    const float y_scale = 1.0f / std::tan(0.5f * vertical_fov);
    const float x_scale = y_scale / aspect;
    return float4x4(
        x_scale, 0, 0, 0,
        0, y_scale, 0, 0,
        0, 0, 0, 1,
        0, 0, near_z, 0);
}

// The view's world to clip matrix as Donut's BaseCamera::BaseLookAt and
// PlanarView make it: row vectors, x right, y up, z ahead.
float4x4 view_projection(const LightsBakeSettings& settings) {
    const float3 position = to_float3(settings.camera_position);
    const float3 direction = normalize(to_float3(settings.camera_direction));
    const float3 right = normalize(cross(direction, normalize(to_float3(settings.camera_up))));
    const float3 up = normalize(cross(right, direction));
    const affine3 world_to_view = translation(-position) * affine3::from_cols(right, up, direction, float3(0.f));
    return affineToHomogeneous(world_to_view)
        * reverse_projection(settings.vertical_fov_radians, settings.aspect, settings.near_z);
}

nvrhi::TextureHandle make_texture(nvrhi::IDevice& device, const std::uint32_t width, const std::uint32_t height,
    const nvrhi::Format format, const char* name) {
    nvrhi::TextureDesc desc;
    desc.width = width;
    desc.height = height;
    desc.format = format;
    desc.dimension = nvrhi::TextureDimension::Texture2D;
    desc.isUAV = true;
    desc.mipLevels = 1;
    desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    desc.keepInitialState = true;
    desc.debugName = name;
    return device.createTexture(desc);
}

}  // namespace

struct LightsBaker::State {
    nvrhi::DeviceHandle device;

    ComputePass env_lights_backup_past;
    ComputePass env_lights_subdivide_base;
    ComputePass env_lights_subdivide_boost;
    ComputePass env_lights_fill_lookup_map;
    ComputePass env_lights_map_past_to_current;
    ComputePass clear_feedback_history;
    ComputePass process_feedback_history_p0;
    ComputePass process_feedback_history_p1a;
    ComputePass process_feedback_history_p1b;
    ComputePass process_feedback_history_p2;
    ComputePass process_feedback_history_p3;
    ComputePass process_feedback_history_pre_filter_a;
    ComputePass process_feedback_history_pre_filter_b;
    ComputePass compute_weights;
    ComputePass process_clusters;
    ComputePass compute_proxy_counts;
    ComputePass scan_proxy_baseline_offsets;
    ComputePass create_proxy_jobs;
    ComputePass execute_proxy_jobs;
    ComputePass bake_minecraft_emitters;

    nvrhi::BindingLayoutHandle layout;
    nvrhi::SamplerHandle point_sampler;
    nvrhi::SamplerHandle linear_sampler;

    nvrhi::BufferHandle control_buffer;
    nvrhi::BufferHandle lights_buffer;
    nvrhi::BufferHandle lights_ex_buffer;
    nvrhi::BufferHandle scratch_buffer;
    nvrhi::BufferHandle scratch_list;
    nvrhi::BufferHandle history_remap_current_to_past;
    nvrhi::BufferHandle history_remap_past_to_current;
    nvrhi::BufferHandle light_weights;
    nvrhi::BufferHandle light_weights_boost;
    nvrhi::BufferHandle per_light_proxy_counters;
    nvrhi::BufferHandle light_sampling_proxies;

    nvrhi::TextureHandle feedback_total_weight;
    nvrhi::TextureHandle feedback_candidates;
    nvrhi::TextureHandle feedback_total_weight_scratch;
    nvrhi::TextureHandle feedback_candidates_scratch;
    nvrhi::TextureHandle feedback_total_weight_blended;
    nvrhi::TextureHandle feedback_candidates_blended;
    nvrhi::TextureHandle history_depth;
    nvrhi::BufferHandle local_sampling_buffer;
    nvrhi::TextureHandle env_light_lookup_map;
    // In place of a missing environment map, depth and motion: zero, which
    // holds the feedback still (LightsBaker.hlsl, Reproject).
    nvrhi::TextureHandle still_depth;
    nvrhi::TextureHandle still_motion;
    nvrhi::TextureHandle black_environment;
    // RTXPT's shader debug view (Libraries/ShaderDebug), which the feedback
    // passes name but write only for NEE-AT's debug views.
    nvrhi::TextureHandle debug_viz;
    bool still_textures_cleared = false;
    // Per section table row, its first emitter's light (the bridge's
    // t_EmitterLightBases), or NEEAT_INVALID_LIGHT_INDEX.
    nvrhi::BufferHandle emitter_light_bases;
    std::uint32_t row_count = 0;
    // ComputeWeightsWide's groups' sums, then how many have stored theirs
    // (u_weightPartials).
    nvrhi::BufferHandle weight_partials;

    // The binding set and what it was made over: the begin and end passes
    // read the same resources but for depth, motion, the environment and
    // the frame's constants.
    nvrhi::BindingSetHandle bindings;
    nvrhi::ITexture* bound_depth = nullptr;
    nvrhi::ITexture* bound_motion = nullptr;
    nvrhi::ITexture* bound_environment = nullptr;
    nvrhi::IBuffer* bound_constants = nullptr;
    // What upload chose for this frame's passes: the environment's map, or
    // black, and the frame's constants.
    nvrhi::ITexture* frame_environment = nullptr;
    nvrhi::IBuffer* frame_constants = nullptr;

    std::uint32_t render_resolution[2]{};
    std::uint32_t local_sampling_width = 0;
    std::uint32_t local_sampling_height = 0;

    LightsBakeSettings current_settings{};
    NEEAT::ControlData current_control{};
    bool control_cleared = false;
    bool bake_skipped = false;
    bool feedback_buffer_filled = false;
    LightsBaker::Stats stats{};
    bool ping = false;
    std::int64_t last_frame_index = -1;
    std::uint32_t historic_total_light_count = 0;
    std::uint32_t update_counter = 0;
    float local_jitter_f[2]{};
    std::uint32_t local_jitter[2]{};
    std::uint32_t previous_local_jitter[2]{};

    std::vector<PolymorphicLightInfo> scratch_lights;
    std::vector<PolymorphicLightInfoEx> scratch_lights_ex;
    std::vector<std::uint32_t> scratch_current_to_past;
    std::vector<std::uint32_t> scratch_past_to_current;

    // The frame's BakeMinecraftEmitters tasks, and by each row's key where
    // its lights and clusters were last frame and are this one (RTXPT's
    // LightSamplerLink per geometry); clusters relative to their block,
    // which last frame started at historic_light_cluster_base.
    struct EmitterHistory {
        std::uint32_t light_offset = NEEAT_INVALID_LIGHT_INDEX;
        std::uint32_t cluster_offset = NEEAT_INVALID_LIGHT_INDEX;
        std::uint32_t emitter_count = 0;
        bool merged = false;
    };
    std::vector<MinecraftEmitterTask> emitter_tasks;
    // The histories in the rows' order, a key of 0 for a row that had no
    // lights: last frame's, where a row in the same place finds its own at
    // once, and this frame's. A row that moved finds its own by key in a
    // table of last frame's (indices + 1, 0 empty; open addressing over a
    // power of two slots, at least twice the rows), made the first time a
    // frame needs it. Every array is kept from frame to frame.
    struct RowHistory {
        std::uint64_t key = 0;
        EmitterHistory history;
    };
    std::vector<RowHistory> history_past;
    std::vector<RowHistory> history_current;
    std::vector<std::uint32_t> history_table;
    bool history_table_made = false;
    std::uint32_t historic_light_cluster_base = 0;
    // By its key, where each analytic light was last frame and is this one
    // (RTXPT's LightSamplerLink per light).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> analytic_history_past;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> analytic_history_current;
    // Each row with emitters as the frame takes it: its squared distance
    // from the camera, its index, its history, and its lights merged or not.
    struct RowPlan {
        float distance_sq = 0.0f;
        std::uint32_t index = 0;
        EmitterHistory past;
        bool has_past = false;
        bool merged = false;
        std::uint32_t emitter_count = 0;
        std::uint32_t triangle_count = 0;
        std::uint32_t cluster_count = 0;
        std::uint32_t task_count = 0;
    };
    std::vector<RowPlan> row_plans;

    bool passes_ready() const {
        for (const ComputePass* pass : {&env_lights_backup_past,
                 &env_lights_subdivide_base, &env_lights_subdivide_boost, &env_lights_fill_lookup_map,
                 &env_lights_map_past_to_current, &clear_feedback_history, &process_feedback_history_p0,
                 &process_feedback_history_p1a, &process_feedback_history_p1b, &process_feedback_history_p2,
                 &process_feedback_history_p3, &process_feedback_history_pre_filter_a,
                 &process_feedback_history_pre_filter_b, &compute_weights,
                 &process_clusters, &compute_proxy_counts, &scan_proxy_baseline_offsets, &create_proxy_jobs,
                 &execute_proxy_jobs, &bake_minecraft_emitters}) {
            if (!pass->pipeline) {
                return false;
            }
        }
        return true;
    }

    // LightsBaker::FillBindings over Minecraft's resources.
    nvrhi::BindingSetHandle binding_set(
        nvrhi::ITexture* depth, nvrhi::ITexture* motion, nvrhi::ITexture* environment, nvrhi::IBuffer* constants) {
        if (bindings && depth == bound_depth && motion == bound_motion && environment == bound_environment
            && constants == bound_constants) {
            return bindings;
        }
        nvrhi::BindingSetDesc desc;
        desc.bindings = {
            nvrhi::BindingSetItem::StructuredBuffer_UAV(0, control_buffer),
            nvrhi::BindingSetItem::StructuredBuffer_UAV(1, lights_buffer),
            nvrhi::BindingSetItem::StructuredBuffer_UAV(2, lights_ex_buffer),
            nvrhi::BindingSetItem::RawBuffer_UAV(3, scratch_buffer),
            nvrhi::BindingSetItem::TypedBuffer_UAV(4, scratch_list),
            nvrhi::BindingSetItem::TypedBuffer_UAV(5, light_weights),
            nvrhi::BindingSetItem::TypedBuffer_UAV(6, history_remap_current_to_past),
            nvrhi::BindingSetItem::TypedBuffer_UAV(7, history_remap_past_to_current),
            nvrhi::BindingSetItem::TypedBuffer_UAV(8, per_light_proxy_counters),
            nvrhi::BindingSetItem::TypedBuffer_UAV(9, light_sampling_proxies),
            nvrhi::BindingSetItem::Texture_UAV(10, env_light_lookup_map),
            nvrhi::BindingSetItem::Texture_UAV(11, feedback_total_weight),
            nvrhi::BindingSetItem::Texture_UAV(12, feedback_candidates),
            nvrhi::BindingSetItem::Texture_UAV(13, feedback_total_weight_scratch),
            nvrhi::BindingSetItem::Texture_UAV(14, feedback_candidates_scratch),
            nvrhi::BindingSetItem::Texture_UAV(15, feedback_total_weight_blended),
            nvrhi::BindingSetItem::Texture_UAV(16, feedback_candidates_blended),
            nvrhi::BindingSetItem::Texture_UAV(17, history_depth),
            nvrhi::BindingSetItem::TypedBuffer_UAV(18, local_sampling_buffer),
            nvrhi::BindingSetItem::TypedBuffer_UAV(19, light_weights_boost),
            nvrhi::BindingSetItem::Texture_SRV(10, depth),
            nvrhi::BindingSetItem::Texture_SRV(11, motion),
            nvrhi::BindingSetItem::Texture_SRV(12, environment),
            nvrhi::BindingSetItem::Sampler(0, point_sampler),
            nvrhi::BindingSetItem::Sampler(1, linear_sampler),
            nvrhi::BindingSetItem::Texture_UAV(SHADER_DEBUG_VIZ_TEXTURE_UAV_INDEX, debug_viz),
            nvrhi::BindingSetItem::ConstantBuffer(2, constants),
            nvrhi::BindingSetItem::TypedBuffer_UAV(22, emitter_light_bases),
            nvrhi::BindingSetItem::TypedBuffer_UAV(23, weight_partials),
        };
        bindings = device->createBindingSet(desc, layout);
        bound_depth = depth;
        bound_motion = motion;
        bound_environment = environment;
        bound_constants = constants;
        return bindings;
    }

    // LightsBaker::UpdateFrustumConsts.
    void update_frustum(NEEAT::LightsBakerConstants& constants, const LightsBakeSettings& settings) const {
        const float4x4 view_proj = view_projection(settings);
        float4 planes[6];
        const auto vp = [&view_proj](const int row, const int column) { return view_proj.col(column)[row]; };
        planes[0] = float4(vp(0, 3) + vp(0, 0), vp(1, 3) + vp(1, 0), vp(2, 3) + vp(2, 0), -(vp(3, 3) + vp(3, 0)));
        planes[1] = float4(vp(0, 3) - vp(0, 0), vp(1, 3) - vp(1, 0), vp(2, 3) - vp(2, 0), -(vp(3, 3) - vp(3, 0)));
        planes[2] = float4(vp(0, 3) - vp(0, 1), vp(1, 3) - vp(1, 1), vp(2, 3) - vp(2, 1), -(vp(3, 3) - vp(3, 1)));
        planes[3] = float4(vp(0, 3) + vp(0, 1), vp(1, 3) + vp(1, 1), vp(2, 3) + vp(2, 1), -(vp(3, 3) + vp(3, 1)));
        planes[4] = float4(vp(0, 3) - vp(0, 2), vp(1, 3) - vp(1, 2), vp(2, 3) - vp(2, 2), -(vp(3, 3) - vp(3, 2)));
        for (int i = 0; i < 5; ++i) {
            const float length_sq = dot(planes[i].xyz(), planes[i].xyz());
            planes[i] *= length_sq > 0.f ? 1.0f / std::sqrt(length_sq) : 0.f;
        }
        planes[5] = float4(-planes[4].xyz(), -planes[4].w - static_cast<float>(DISTANT_LIGHT_DISTANCE));
        for (int i = 0; i < 6; ++i) {
            constants.FrustumPlanes[i] = planes[i];
        }
        constants.DebugDrawFrustum = false;
        const auto corner = [&planes](const int index) {
            const bool one = (index & 1) != 0;
            const bool two = (index & 2) != 0;
            const float4& a = one == two ? planes[1] : planes[0];
            const float4& b = (index & 2) != 0 ? planes[3] : planes[2];
            const float4& c = (index & 4) != 0 ? planes[5] : planes[4];
            const float3x3 m = float3x3(a.xyz(), b.xyz(), c.xyz());
            return inverse(m) * float3(a.w, b.w, c.w);
        };
        for (int i = 0; i < 8; ++i) {
            constants.FrustumCorners[i] = float4(corner(i), 0);
        }
    }

    // LightsBaker::UpdateLocalJitter: the R2 sequence over a tile.
    void update_local_jitter() {
        previous_local_jitter[0] = local_jitter[0];
        previous_local_jitter[1] = local_jitter[1];
        if ((update_counter % 1024u) == 0u) {
            local_jitter_f[0] = 0.f;
            local_jitter_f[1] = 0.f;
        }
        constexpr float g = 1.32471795724474602596f;
        constexpr float a1 = 1.0f / g;
        constexpr float a2 = 1.0f / (g * g);
        local_jitter_f[0] = std::fmod(local_jitter_f[0] + a1, 1.0f);
        local_jitter_f[1] = std::fmod(local_jitter_f[1] + a2, 1.0f);
        for (int axis = 0; axis < 2; ++axis) {
            local_jitter[axis] = std::min(
                static_cast<std::uint32_t>(local_jitter_f[axis] * static_cast<float>(kLocalSamplingTileSize)),
                kLocalSamplingTileSize - 1u);
        }
    }

    // LightsBaker::CollectEnvmapLightPlaceholders: the environment's quad
    // tree nodes, which its passes fill on the GPU.
    void collect_env_map_light_placeholders(NEEAT::ControlData& control) {
        control.EnvmapQuadNodeCount += RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT;
        control.TotalLightCount += RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT;
        PolymorphicLightInfo dummy;
        std::memset(&dummy, 0, sizeof(dummy));
        dummy.ColorTypeAndFlags = static_cast<std::uint32_t>(PolymorphicLightType::kEnvironmentQuad) << kPolymorphicLightTypeShift;
        scratch_lights.insert(scratch_lights.end(), RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT, dummy);
        scratch_lights_ex.insert(scratch_lights_ex.end(), RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT, PolymorphicLightInfoEx::empty());
        scratch_current_to_past.insert(scratch_current_to_past.end(), RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT, NEEAT_INVALID_LIGHT_INDEX);
        scratch_past_to_current.insert(scratch_past_to_current.end(), control.EnvmapQuadNodeCount, NEEAT_INVALID_LIGHT_INDEX);
        stats.lights_wanted += RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT;
    }

    // LightsBaker::CollectAnalyticLightsCPU over the frame's point lights,
    // after the environment's quads and before every triangle light
    // (ControlData::TriangleLightOffset), as PackingUtils::ConvertLight
    // packs a point light, a spot's beam in its shaping, which it leaves
    // out for a point.
    void collect_analytic_lights(NEEAT::ControlData& control, const std::span<const AnalyticLight> lights) {
        analytic_history_current.clear();
        const std::uint32_t first = control.TotalLightCount;
        for (const AnalyticLight& light : lights) {
            PolymorphicLightInfo base;
            std::memset(&base, 0, sizeof(base));
            PolymorphicLightInfoEx extended = PolymorphicLightInfoEx::empty();
            base.ColorTypeAndFlags = static_cast<std::uint32_t>(PolymorphicLightType::kPoint) << kPolymorphicLightTypeShift;
            pack_light_colour(to_float3(light.intensity), base);
            base.Center = to_float3(light.position);
            if (light.spot) {
                base.ColorTypeAndFlags |= kPolymorphicLightShapingEnableBit;
                extended.PrimaryAxis = oct_unorm32(normalize(to_float3(light.axis)));
                // RTXPT reads the cone in half floats, which hold no cosine
                // between 0.99951 and 1: a beam narrower than 3.6 degrees lit
                // nothing. Its cone is one at least as wide, full from the
                // half at or below the beam's outer cosine, and the paths give
                // the beam its own edge (shaders/rtxpt/minecraft_nee.hlsli,
                // FlashlightBeam).
                const float full = half_floor(light.cos_edge);
                const float edge = half_floor(full - 1.0f / 1024.0f);
                extended.CosConeAngleAndSoftness = half_bits(edge) | (half_bits(full - edge) << 16);
            }
            scratch_lights.push_back(base);
            scratch_lights_ex.push_back(extended);
            std::uint32_t historic = NEEAT_INVALID_LIGHT_INDEX;
            for (const auto& [key, index] : analytic_history_past) {
                if (key == light.key) {
                    historic = index;
                }
            }
            scratch_current_to_past.push_back(historic);
            analytic_history_current.emplace_back(light.key, control.TotalLightCount);
            ++control.AnalyticLightCount;
            ++control.TotalLightCount;
        }
        stats.lights_wanted += lights.size();
        // Each found again where it was, the rest from nowhere.
        scratch_past_to_current.insert(scratch_past_to_current.end(), control.AnalyticLightCount, NEEAT_INVALID_LIGHT_INDEX);
        for (std::uint32_t index = first; index < control.TotalLightCount; ++index) {
            const std::uint32_t historic = scratch_current_to_past[index];
            if (historic != NEEAT_INVALID_LIGHT_INDEX) {
                if (historic >= scratch_past_to_current.size()) {
                    scratch_past_to_current.resize(historic + 1u, NEEAT_INVALID_LIGHT_INDEX);
                }
                scratch_past_to_current[historic] = index;
            }
        }
        std::swap(analytic_history_past, analytic_history_current);
    }

    static std::size_t key_hash(std::uint64_t key) {
        key ^= key >> 33;
        key *= 0xff51afd7ed558ccdull;
        key ^= key >> 33;
        return static_cast<std::size_t>(key);
    }

    void make_history_table() {
        history_table_made = true;
        std::size_t size = 16;
        while (size < history_past.size() * 2) {
            size <<= 1;
        }
        history_table.assign(size, 0u);
        const std::size_t mask = size - 1;
        for (std::uint32_t index = 0; index < history_past.size(); ++index) {
            if (history_past[index].key == 0) {
                continue;
            }
            std::size_t slot = key_hash(history_past[index].key) & mask;
            while (history_table[slot] != 0) {
                slot = (slot + 1) & mask;
            }
            history_table[slot] = index + 1;
        }
    }

    // Where the row at `index` with `key` had its lights last frame, if it
    // had any.
    const EmitterHistory* find_past(const std::uint32_t index, const std::uint64_t key) {
        if (index < history_past.size() && history_past[index].key == key) {
            return &history_past[index].history;
        }
        if (!history_table_made) {
            make_history_table();
        }
        const std::size_t mask = history_table.size() - 1;
        for (std::size_t slot = key_hash(key) & mask;; slot = (slot + 1) & mask) {
            const std::uint32_t entry = history_table[slot];
            if (entry == 0) {
                return nullptr;
            }
            if (history_past[entry - 1].key == key) {
                return &history_past[entry - 1].history;
            }
        }
    }

    // LightsBaker::ProcessEmissiveGeometry over the rows' emitters: each
    // row's triangle lights in a block of their own, LLB_MAX_TRIANGLES_PER_TASK
    // a task, and its clusters in a block after every row's triangles. A row
    // that does not fit gets no lights, and the paths' own hits alone find
    // its light: when not every row fits, the rows go in nearest the camera
    // first, so those left out are the farthest.
    void collect_emitters(NEEAT::ControlData& control, const std::span<const EmitterRow> rows,
        const float3& camera) {
        emitter_tasks.clear();
        history_current.assign(rows.size(), RowHistory{});
        row_plans.clear();
        std::uint64_t wanted_tasks = 0;
        std::uint64_t wanted_lights = 0;
        for (std::uint32_t index = 0; index < rows.size(); ++index) {
            const EmitterRow& source = rows[index];
            if (source.emitter_count == 0 || source.emitters == 0) {
                continue;
            }
            RowPlan& plan = row_plans.emplace_back();
            plan.index = index;
            for (int axis = 0; axis < 3; ++axis) {
                const float outside =
                    std::max({source.bounds_min[axis] - camera[axis], 0.0f, camera[axis] - source.bounds_max[axis]});
                plan.distance_sq += outside * outside;
            }
            // Past merged_light_distance the row's merged lights, kMergeMargin
            // nearer once it has them and farther before.
            const EmitterHistory* const past = find_past(index, source.key);
            if (past != nullptr) {
                plan.past = *past;
                plan.has_past = true;
            }
            const float reach = current_settings.merged_light_distance
                + (past == nullptr ? 0.0f : past->merged ? -kMergeMargin : kMergeMargin);
            plan.merged = source.merged_count > 0 && source.merged != 0
                && (reach <= 0.0f || plan.distance_sq > reach * reach);
            plan.emitter_count = plan.merged ? source.merged_count : source.emitter_count;
            plan.triangle_count = 2u * plan.emitter_count;
            plan.cluster_count = plan.triangle_count > LLB_CLUSTER_SKIP_TRIANGLE_COUNT
                ? div_ceil_u(plan.triangle_count, LLB_MAX_CLUSTER_SIZE)
                : 0u;
            plan.task_count = div_ceil_u(plan.triangle_count, LLB_MAX_TRIANGLES_PER_TASK);
            if (source.row < row_count) {
                wanted_tasks += plan.task_count;
                wanted_lights += plan.triangle_count + plan.cluster_count;
            }
        }
        if (wanted_tasks > LLB_MAX_PROC_TASKS
            || std::uint64_t(control.TotalLightCount) + control.LightClusterCount + wanted_lights >= NEEAT_MAX_LIGHTS) {
            std::sort(row_plans.begin(), row_plans.end(), [](const RowPlan& a, const RowPlan& b) {
                return a.distance_sq < b.distance_sq || (a.distance_sq == b.distance_sq && a.index < b.index);
            });
        }
        const auto lights_of = [](const std::uint32_t emitters) {
            const std::uint32_t triangles = 2u * emitters;
            return triangles + (triangles > LLB_CLUSTER_SKIP_TRIANGLE_COUNT ? div_ceil_u(triangles, LLB_MAX_CLUSTER_SIZE) : 0u);
        };
        for (const RowPlan& plan : row_plans) {
            const EmitterRow& source = rows[plan.index];
            const bool merged = plan.merged;
            const std::uint32_t emitter_count = plan.emitter_count;
            const std::uint32_t triangle_count = plan.triangle_count;
            const std::uint32_t cluster_count = plan.cluster_count;
            ++stats.rows;
            stats.rows_merged += merged ? 1u : 0u;
            stats.lights_wanted += triangle_count + cluster_count;
            stats.lights_unmerged += lights_of(source.emitter_count);
            const auto left_out = [&](std::uint32_t& count) {
                ++count;
                const float distance = std::sqrt(plan.distance_sq);
                if (stats.nearest_left_out < 0.0f || distance < stats.nearest_left_out) {
                    stats.nearest_left_out = distance;
                }
            };
            if (source.row >= row_count) {
                left_out(stats.rows_over_index);
                continue;
            }
            if (emitter_tasks.size() + plan.task_count > LLB_MAX_PROC_TASKS) {
                left_out(stats.rows_over_tasks);
                continue;
            }
            if (std::uint64_t(control.TotalLightCount) + control.LightClusterCount + triangle_count + cluster_count
                >= NEEAT_MAX_LIGHTS) {
                left_out(stats.rows_over_lights);
                continue;
            }

            std::uint32_t historic = NEEAT_INVALID_LIGHT_INDEX;
            std::uint32_t historic_cluster = NEEAT_INVALID_LIGHT_INDEX;
            if (plan.has_past && plan.past.emitter_count == emitter_count && plan.past.merged == merged) {
                historic = plan.past.light_offset;
                if (cluster_count > 0 && plan.past.cluster_offset != NEEAT_INVALID_LIGHT_INDEX) {
                    historic_cluster = historic_light_cluster_base + plan.past.cluster_offset;
                }
            }
            const std::uint32_t cluster_block_offset = control.LightClusterCount;
            history_current[plan.index] = RowHistory{source.key, EmitterHistory{control.TotalLightCount,
                cluster_count > 0 ? cluster_block_offset : NEEAT_INVALID_LIGHT_INDEX, emitter_count, merged}};

            for (std::uint32_t from = 0; from < triangle_count; from += LLB_MAX_TRIANGLES_PER_TASK) {
                const std::uint32_t count = std::min<std::uint32_t>(triangle_count - from, LLB_MAX_TRIANGLES_PER_TASK);
                MinecraftEmitterTask task{};
                const std::uint64_t emitters = merged ? source.merged : source.emitters;
                task.Emitters = uint2(static_cast<uint>(emitters & 0xFFFFFFFFull), static_cast<uint>(emitters >> 32));
                task.Row = source.row | (merged ? MINECRAFT_EMITTER_TASK_MERGED : 0u);
                task.TriangleIndexFrom = from;
                task.TriangleIndexTo = from + count;
                task.DestinationBufferOffset = control.TotalLightCount;
                task.HistoricBufferOffset = historic;
                task.ClusterBufferOffset =
                    cluster_count > 0 ? cluster_block_offset + from / LLB_MAX_CLUSTER_SIZE : NEEAT_INVALID_LIGHT_INDEX;
                task.HistoricClusterBufferOffset = historic_cluster != NEEAT_INVALID_LIGHT_INDEX
                    ? historic_cluster + from / LLB_MAX_CLUSTER_SIZE
                    : NEEAT_INVALID_LIGHT_INDEX;
                emitter_tasks.push_back(task);
                control.TotalLightCount += count;
                control.TriangleLightCount += count;
                if (historic != NEEAT_INVALID_LIGHT_INDEX) {
                    historic += count;
                }
            }
            control.LightClusterCount += cluster_count;
        }

        // The cluster block starts right after the last triangle.
        const std::uint32_t cluster_block_base = control.TotalLightCount;
        for (MinecraftEmitterTask& task : emitter_tasks) {
            if (task.ClusterBufferOffset != NEEAT_INVALID_LIGHT_INDEX) {
                task.ClusterBufferOffset += cluster_block_base;
            }
        }
        control.TotalLightCount += control.LightClusterCount;
        historic_light_cluster_base = cluster_block_base;
        std::swap(history_past, history_current);
        history_table_made = false;
    }
};

LightsBaker::LightsBaker() : state_(std::make_unique<State>()) {}

LightsBaker::~LightsBaker() = default;

bool LightsBaker::create(nvrhi::IDevice& device, const std::uint32_t width, const std::uint32_t height,
    const std::uint32_t env_map_resolution, const std::uint32_t row_count) {
    State& s = *state_;
    s.device = &device;
    s.render_resolution[0] = width;
    s.render_resolution[1] = height;
    s.row_count = row_count;

    nvrhi::BindingLayoutDesc layout_desc;
    layout_desc.visibility = nvrhi::ShaderType::Compute;
    layout_desc.bindings = {
        nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0),
        nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1),
        nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2),
        nvrhi::BindingLayoutItem::RawBuffer_UAV(3),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(4),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(5),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(6),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(7),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(8),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(9),
        nvrhi::BindingLayoutItem::Texture_UAV(10),
        nvrhi::BindingLayoutItem::Texture_UAV(11),
        nvrhi::BindingLayoutItem::Texture_UAV(12),
        nvrhi::BindingLayoutItem::Texture_UAV(13),
        nvrhi::BindingLayoutItem::Texture_UAV(14),
        nvrhi::BindingLayoutItem::Texture_UAV(15),
        nvrhi::BindingLayoutItem::Texture_UAV(16),
        nvrhi::BindingLayoutItem::Texture_UAV(17),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(18),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(19),
        nvrhi::BindingLayoutItem::Texture_SRV(10),
        nvrhi::BindingLayoutItem::Texture_SRV(11),
        nvrhi::BindingLayoutItem::Texture_SRV(12),
        nvrhi::BindingLayoutItem::Sampler(0),
        nvrhi::BindingLayoutItem::Sampler(1),
        nvrhi::BindingLayoutItem::Texture_UAV(SHADER_DEBUG_VIZ_TEXTURE_UAV_INDEX),
        nvrhi::BindingLayoutItem::ConstantBuffer(2),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(22),
        nvrhi::BindingLayoutItem::TypedBuffer_UAV(23),
    };
    s.layout = device.createBindingLayout(layout_desc);
    const nvrhi::BindingLayoutVector layouts = {s.layout};
    s.env_lights_backup_past = RTXPT_COMPUTE_PASS(device, EnvLightsBackupPast, layouts);
    s.env_lights_subdivide_base = RTXPT_COMPUTE_PASS(device, EnvLightsSubdivideBase, layouts);
    s.env_lights_subdivide_boost = RTXPT_COMPUTE_PASS(device, EnvLightsSubdivideBoost, layouts);
    s.env_lights_fill_lookup_map = RTXPT_COMPUTE_PASS(device, EnvLightsFillLookupMap, layouts);
    s.env_lights_map_past_to_current = RTXPT_COMPUTE_PASS(device, EnvLightsMapPastToCurrent, layouts);
    s.clear_feedback_history = RTXPT_COMPUTE_PASS(device, ClearFeedbackHistory, layouts);
    s.process_feedback_history_p0 = RTXPT_COMPUTE_PASS(device, ProcessFeedbackHistoryP0Matched, layouts);
    s.process_feedback_history_p1a = RTXPT_COMPUTE_PASS(device, ProcessFeedbackHistoryP1a, layouts);
    s.process_feedback_history_p1b = RTXPT_COMPUTE_PASS(device, ProcessFeedbackHistoryP1b, layouts);
    s.process_feedback_history_p2 = RTXPT_COMPUTE_PASS(device, ProcessFeedbackHistoryP2, layouts);
    s.process_feedback_history_p3 = RTXPT_COMPUTE_PASS(device, ProcessFeedbackHistoryP3, layouts);
    s.process_feedback_history_pre_filter_a = RTXPT_COMPUTE_PASS(device, ProcessFeedbackHistoryPreFilterA, layouts);
    s.process_feedback_history_pre_filter_b = RTXPT_COMPUTE_PASS(device, ProcessFeedbackHistoryPreFilterB, layouts);
    s.compute_weights = RTXPT_COMPUTE_PASS(device, ComputeWeightsWide, layouts);
    s.process_clusters = RTXPT_COMPUTE_PASS(device, ProcessClusters, layouts);
    s.compute_proxy_counts = RTXPT_COMPUTE_PASS(device, ComputeProxyCounts, layouts);
    s.scan_proxy_baseline_offsets = RTXPT_COMPUTE_PASS(device, ScanProxyBaselineOffsets, layouts);
    s.create_proxy_jobs = RTXPT_COMPUTE_PASS(device, CreateProxyJobs, layouts);
    s.execute_proxy_jobs = RTXPT_COMPUTE_PASS(device, ExecuteProxyJobs, layouts);
    s.bake_minecraft_emitters = RTXPT_COMPUTE_PASS(device, BakeMinecraftEmitters, layouts);

    nvrhi::SamplerDesc sampler_desc;
    sampler_desc.setBorderColor(nvrhi::Color(0.f));
    sampler_desc.setAllFilters(true);
    sampler_desc.setMipFilter(true);
    sampler_desc.setAllAddressModes(nvrhi::SamplerAddressMode::Wrap);
    s.linear_sampler = device.createSampler(sampler_desc);
    sampler_desc.setAllFilters(false);
    s.point_sampler = device.createSampler(sampler_desc);

    // LightsBaker::CreateRenderPasses' buffers.
    nvrhi::BufferDesc buffer_desc;
    buffer_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    buffer_desc.keepInitialState = true;
    buffer_desc.canHaveUAVs = true;
    buffer_desc.byteSize = sizeof(NEEAT::ControlData);
    buffer_desc.structStride = sizeof(NEEAT::ControlData);
    buffer_desc.debugName = "NEEAT::ControlData";
    s.control_buffer = device.createBuffer(buffer_desc);
    buffer_desc.byteSize = sizeof(PolymorphicLightInfo) * NEEAT_MAX_LIGHTS;
    buffer_desc.structStride = sizeof(PolymorphicLightInfo);
    buffer_desc.debugName = "LightsBuffer";
    s.lights_buffer = device.createBuffer(buffer_desc);
    buffer_desc.byteSize = sizeof(PolymorphicLightInfoEx) * NEEAT_MAX_LIGHTS;
    buffer_desc.structStride = sizeof(PolymorphicLightInfoEx);
    buffer_desc.debugName = "LightsExBuffer";
    s.lights_ex_buffer = device.createBuffer(buffer_desc);
    buffer_desc.structStride = 0;
    buffer_desc.byteSize = LLB_SCRATCH_BUFFER_SIZE;
    buffer_desc.canHaveRawViews = true;
    buffer_desc.debugName = "LightsScratchBuffer";
    s.scratch_buffer = device.createBuffer(buffer_desc);
    buffer_desc.canHaveTypedViews = true;
    buffer_desc.canHaveRawViews = false;
    buffer_desc.byteSize = 2 * sizeof(float) * RTXPT_LIGHTING_WEIGHTS_COUNT_HALF;
    buffer_desc.format = nvrhi::Format::R32_FLOAT;
    buffer_desc.debugName = "LightsWeights";
    s.light_weights = device.createBuffer(buffer_desc);
    buffer_desc.byteSize = sizeof(float) * RTXPT_LIGHTING_WEIGHTS_COUNT_HALF;
    buffer_desc.debugName = "LightsWeightsBoost";
    s.light_weights_boost = device.createBuffer(buffer_desc);
    buffer_desc.byteSize = sizeof(float) * (NEEAT_MAX_LIGHTS + 1);
    buffer_desc.format = nvrhi::Format::R32_UINT;
    buffer_desc.debugName = "HistoryRemapCurrentToPast";
    s.history_remap_current_to_past = device.createBuffer(buffer_desc);
    buffer_desc.debugName = "HistoryRemapPastToCurrent";
    s.history_remap_past_to_current = device.createBuffer(buffer_desc);
    buffer_desc.debugName = "PerLightProxyCounters";
    s.per_light_proxy_counters = device.createBuffer(buffer_desc);
    const std::uint64_t light_list_bytes = buffer_desc.byteSize;
    buffer_desc.byteSize = sizeof(std::uint32_t) * (kWeightsMaxGroups + 1u);
    buffer_desc.debugName = "LightsWeightPartials";
    s.weight_partials = device.createBuffer(buffer_desc);
    buffer_desc.byteSize = light_list_bytes;
    buffer_desc.debugName = "ScratchList";
    s.scratch_list = device.createBuffer(buffer_desc);
    buffer_desc.byteSize = sizeof(std::uint32_t) * RTXPT_LIGHTING_MAX_SAMPLING_PROXIES;
    buffer_desc.debugName = "LightSamplingProxies";
    s.light_sampling_proxies = device.createBuffer(buffer_desc);

    s.env_light_lookup_map =
        make_texture(device, env_map_resolution, env_map_resolution, nvrhi::Format::R32_UINT, "EnvLightLookupMap");
    // The two main reservoir surfaces are LLB_PREPROCESS_PINGPONG_SLICES
    // times taller, for the prefilter's ping-pong.
    const std::uint32_t ping_pong_height = height * LLB_PREPROCESS_PINGPONG_SLICES;
    const std::uint32_t blended_width = div_ceil_u(width, RTXPT_NEEAT_EARLY_FEEDBACK_TILE_SIZE);
    const std::uint32_t blended_height = div_ceil_u(height, RTXPT_NEEAT_EARLY_FEEDBACK_TILE_SIZE);
    s.history_depth = make_texture(device, width, height, nvrhi::Format::R32_FLOAT, "NEE_AT_HistoryDepth");
    s.feedback_total_weight =
        make_texture(device, width, ping_pong_height, nvrhi::Format::R32_FLOAT, "NEE_AT_FeedbackTotalWeight");
    s.feedback_total_weight_scratch =
        make_texture(device, width, height, nvrhi::Format::R32_FLOAT, "NEE_AT_FeedbackTotalWeightScratch");
    s.feedback_total_weight_blended = make_texture(
        device, blended_width, blended_height, nvrhi::Format::R32_FLOAT, "NEE_AT_EarlyFeedbackTotalWeightScratch");
    s.feedback_candidates =
        make_texture(device, width, ping_pong_height, nvrhi::Format::R32_UINT, "NEE_AT_FeedbackCandidates");
    s.feedback_candidates_scratch =
        make_texture(device, width, height, nvrhi::Format::R32_UINT, "NEE_AT_FeedbackCandidatesScratch");
    s.feedback_candidates_blended = make_texture(
        device, blended_width, blended_height, nvrhi::Format::R32_UINT, "NEE_AT_EarlyFeedbackCandidatesScratch");
    s.feedback_buffer_filled = false;

    // A border for the local sampling buffers' jitter offset.
    s.local_sampling_width = div_ceil_u(width, kLocalSamplingTileSize) + 1u;
    s.local_sampling_height = div_ceil_u(height, kLocalSamplingTileSize) + 1u;
    nvrhi::BufferDesc local_desc;
    local_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    local_desc.keepInitialState = true;
    local_desc.byteSize =
        sizeof(std::uint32_t) * s.local_sampling_width * s.local_sampling_height * kLocalProxyCount;
    local_desc.canHaveUAVs = true;
    local_desc.canHaveTypedViews = true;
    local_desc.format = nvrhi::Format::R32_UINT;
    local_desc.debugName = "NEE_AT_LocalSamplingBuffer";
    s.local_sampling_buffer = device.createBuffer(local_desc);

    s.still_depth = make_texture(device, width, height, nvrhi::Format::R32_FLOAT, "NEE_AT_StillDepth");
    s.still_motion = make_texture(device, width, height, nvrhi::Format::RGBA16_FLOAT, "NEE_AT_StillMotion");
    s.black_environment = make_texture(device, env_map_resolution, env_map_resolution, nvrhi::Format::RGBA16_FLOAT,
        "NEE_AT_BlackEnvironment");
    s.debug_viz = make_texture(device, width, height, nvrhi::Format::RGBA32_FLOAT, "ShaderDebugVizTexture");
    nvrhi::BufferDesc bases_desc = local_desc;
    bases_desc.byteSize = sizeof(std::uint32_t) * std::max(row_count, 1u);
    bases_desc.debugName = "EmitterLightBases";
    s.emitter_light_bases = device.createBuffer(bases_desc);
    s.still_textures_cleared = false;

    s.current_control = {};
    s.historic_total_light_count = 0;
    s.last_frame_index = -1;
    s.current_settings = {};
    return s.layout && s.passes_ready() && s.control_buffer && s.lights_buffer && s.lights_ex_buffer
        && s.scratch_buffer && s.scratch_list && s.light_weights && s.light_weights_boost && s.weight_partials
        && s.history_remap_current_to_past && s.history_remap_past_to_current && s.per_light_proxy_counters
        && s.light_sampling_proxies && s.env_light_lookup_map && s.history_depth && s.feedback_total_weight
        && s.feedback_total_weight_scratch && s.feedback_total_weight_blended && s.feedback_candidates
        && s.feedback_candidates_scratch && s.feedback_candidates_blended && s.local_sampling_buffer
        && s.still_depth && s.still_motion && s.black_environment && s.debug_viz && s.emitter_light_bases;
}

void LightsBaker::upload(nvrhi::ICommandList& commands, const LightsBakeSettings& settings,
    nvrhi::ITexture* env_radiance_and_importance, nvrhi::IBuffer* minecraft_constants) {
    State& s = *state_;
    if (!s.still_textures_cleared) {
        commands.clearTextureFloat(s.still_depth, nvrhi::AllSubresources, nvrhi::Color(0.f));
        commands.clearTextureFloat(s.still_motion, nvrhi::AllSubresources, nvrhi::Color(0.f));
        commands.clearTextureFloat(s.black_environment, nvrhi::AllSubresources, nvrhi::Color(0.f));
        s.still_textures_cleared = true;
    }

    // The passes are one chain over shared buffers: without all of them
    // the path tracer sees no lights (LightSampler::IsEmpty).
    s.bake_skipped = !s.passes_ready() || minecraft_constants == nullptr;
    if (s.bake_skipped) {
        if (!s.control_cleared) {
            std::memset(&s.current_control, 0, sizeof(s.current_control));
            commands.writeBuffer(s.control_buffer, &s.current_control, sizeof(s.current_control));
            // Nor does any hit name one.
            if (s.emitter_light_bases) {
                commands.clearBufferUInt(s.emitter_light_bases, NEEAT_INVALID_LIGHT_INDEX);
            }
            s.control_cleared = true;
        }
        return;
    }

    s.ping = !s.ping;
    s.last_frame_index = s.current_settings.frame_index;
    s.current_settings = settings;
    s.current_settings.emitter_rows = {};
    s.current_settings.analytic_lights = {};
    if (s.current_settings.frame_index - 1 != s.last_frame_index) {
        s.current_settings.reset_feedback = true;
    }
    if (s.current_settings.reset_feedback) {
        s.update_counter = 0;
        s.local_jitter_f[0] = s.local_jitter_f[1] = 0.f;
        s.local_jitter[0] = s.local_jitter[1] = 0;
        s.previous_local_jitter[0] = s.previous_local_jitter[1] = 0;
        s.feedback_buffer_filled = false;
    }
    s.update_local_jitter();
    ++s.update_counter;

    // If the last frame had temporal feedback, it built local (tile)
    // sampling.
    bool last_frame_local_samples_available = s.current_control.LastFrameTemporalFeedbackAvailable != 0;
    float global_temporal_feedback_weight = std::clamp(s.current_settings.global_feedback_weight, 0.0f, 0.95f);
    float local_to_global_sample_ratio = std::clamp(kLocalToGlobalSampleRatio, 0.0f, 1.0f);
    if (s.current_settings.importance_sampling != 2) {
        global_temporal_feedback_weight = 0.0f;
        local_to_global_sample_ratio = 0.0f;
        last_frame_local_samples_available = false;
        s.feedback_buffer_filled = false;
    }

    NEEAT::ControlData control;
    std::memset(&control, 0, sizeof(control));
    NEEAT::LightsBakerConstants& baker = control.BakerConstants;
    s.update_frustum(baker, s.current_settings);
    baker.UpdateCounter = s.update_counter;
    baker.EnableMotionReprojection = last_frame_local_samples_available && s.current_settings.reproject;
    baker.DepthDisocclusionThreshold = kDepthDisocclusionThreshold;
    control.LocalSamplingTileJitter = uint2(s.local_jitter[0], s.local_jitter[1]);
    control.LocalSamplingTileJitterPrev = uint2(s.previous_local_jitter[0], s.previous_local_jitter[1]);
    const float2 viewport(static_cast<float>(std::max(1u, settings.viewport[0])),
        static_cast<float>(std::max(1u, settings.viewport[1])));
    const float2 previous_viewport(static_cast<float>(std::max(1u, settings.previous_viewport[0])),
        static_cast<float>(std::max(1u, settings.previous_viewport[1])));
    baker.PrevOverCurrentViewportSize = previous_viewport / viewport;

    const bool last_frame_feedback_available = s.feedback_buffer_filled;
    const bool temporal_feedback_required = s.current_settings.importance_sampling == 2;

    nvrhi::ITexture* environment = s.black_environment;
    if (s.current_settings.environment && env_radiance_and_importance != nullptr) {
        environment = env_radiance_and_importance;
        baker.EnvMapParams = NEEAT::LightsBakerEnvMapParams{float3x4::identity(), float3x4::identity(),
            to_float3(s.current_settings.environment_colour), 1.0f};
        constexpr float kBaseScale = 0.0002f;
        baker.DistantVsLocalRelativeImportance = 1.0f * kBaseScale;
        baker.EnvMapImportanceMapMIPCount = environment->getDesc().mipLevels;
        baker.EnvMapImportanceMapResolution = environment->getDesc().width;
    } else {
        baker.DistantVsLocalRelativeImportance = 0.0f;
        baker.EnvMapParams = NEEAT::LightsBakerEnvMapParams{
            float3x4::identity(), float3x4::identity(), float3(1, 1, 1), 0.0f};
        baker.EnvMapImportanceMapMIPCount = 0;
        baker.EnvMapImportanceMapResolution = 0;
    }

    baker.FeedbackResolution = uint2(s.render_resolution[0], s.render_resolution[1]);
    baker.BlendedFeedbackResolution =
        uint2(s.feedback_candidates_blended->getDesc().width, s.feedback_candidates_blended->getDesc().height);
    const std::uint32_t p0_threads = div_ceil_u(baker.FeedbackResolution.x, LLB_NUM_COMPUTE_THREADS_2D)
        * div_ceil_u(baker.FeedbackResolution.y, LLB_NUM_COMPUTE_THREADS_2D) * LLB_NUM_COMPUTE_THREADS_2D
        * LLB_NUM_COMPUTE_THREADS_2D;
    control.TotalMaxFeedbackCount = last_frame_feedback_available ? p0_threads : 0;
    control.LocalSamplingResolution = uint2(s.local_sampling_width, s.local_sampling_height);
    control.GlobalFeedbackUseWeight = last_frame_feedback_available ? global_temporal_feedback_weight : 0.0f;
    control.LocalToGlobalSampleRatio = last_frame_feedback_available ? local_to_global_sample_ratio : 0.0f;
    baker.ReservoirHistoryDropoff = kReservoirHistoryDropoff;
    baker.EnableLightClusters = kLightClustersEnabled;
    baker.LightClusterLODExponent = kLightClusterLODExponent;
    baker.LightClusterLODMultiplier = kLightClusterLODMultiplier;
    baker.LightClusterBrightnessExponent = kLightClusterBrightnessExponent;
    control.ScreenSpaceVsWorldSpaceThreshold = kScreenSpaceVsWorldSpaceThreshold;
    control.ImportanceSamplingType = s.current_settings.importance_sampling;
    control.TileBufferHeight = control.LocalSamplingResolution.y;
    baker.DebugDrawType = static_cast<int>(NEEAT::DebugViewType::Disabled);
    baker.DebugDrawTileLights = false;
    baker.MouseCursorPos = uint2(0, 0);
    baker.ImportanceBoostIntensityDelta = kImportanceBoostIntensityDeltaMul;
    baker.ImportanceBoostFrustumMul = kImportanceBoostFrustumMul;
    baker.ImportanceBoostFrustumFadeDistance = kImportanceBoostFrustumFadeDistance;
    baker.SceneCameraPos = to_float3(s.current_settings.camera_position);
    baker.SceneAverageContentsDistance = kAverageContentsDistance;
    control.LastFrameLocalSamplesAvailable = last_frame_local_samples_available && last_frame_feedback_available;
    control.LastFrameTemporalFeedbackAvailable = last_frame_feedback_available;
    control.TemporalFeedbackRequired = temporal_feedback_required;
    control.DbgFreezeFeedback = false;

    s.scratch_lights.clear();
    s.scratch_lights_ex.clear();
    s.scratch_current_to_past.clear();
    s.scratch_past_to_current.clear();
    s.stats = {};
    s.collect_env_map_light_placeholders(control);
    s.collect_analytic_lights(control, settings.analytic_lights);
    s.collect_emitters(control, settings.emitter_rows, to_float3(settings.camera_position));
    s.stats.lights = control.TotalLightCount;
    baker.TriangleLightTaskCount = static_cast<int>(s.emitter_tasks.size());
    control.HistoricTotalLightCount = s.historic_total_light_count;
    s.historic_total_light_count = control.TotalLightCount;
    baker.CurrentWeightsBufferOffset = s.ping ? 0 : RTXPT_LIGHTING_WEIGHTS_COUNT_HALF;
    baker.HistoricWeightsBufferOffset = s.ping ? RTXPT_LIGHTING_WEIGHTS_COUNT_HALF : 0;

    s.control_cleared = false;
    s.current_control = control;
    s.frame_environment = environment;
    s.frame_constants = minecraft_constants;

    // Every copy and fill at once, behind one barrier, while nothing of the
    // bake runs yet; the passes' first barrier holds them all. Of the
    // lights the CPU made whole only the point lights go: the environment's
    // quads' slots, and their history, are written by SubdivideBoost before
    // any pass reads them, and BackupPast reads the last frame's there
    // first. RTXPT's ResetLightProxyCounters and ResetPastToCurrentHistory
    // are the fills here, the past-to-current one past the CPU's part; and
    // the weights' count of groups starts at none.
    commands.setBufferState(s.control_buffer, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.lights_buffer, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.lights_ex_buffer, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.history_remap_current_to_past, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.history_remap_past_to_current, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.scratch_buffer, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.emitter_light_bases, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.per_light_proxy_counters, nvrhi::ResourceStates::CopyDest);
    commands.setBufferState(s.weight_partials, nvrhi::ResourceStates::CopyDest);
    commands.commitBarriers();
    commands.writeBuffer(s.control_buffer, &control, sizeof(control));
    commands.clearBufferUInt(s.emitter_light_bases, NEEAT_INVALID_LIGHT_INDEX);
    const VkCommandBuffer native = commands.getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer);
    const auto native_buffer = [](nvrhi::IBuffer* buffer) {
        return static_cast<VkBuffer>(buffer->getNativeObject(nvrhi::ObjectTypes::VK_Buffer));
    };
    // +1: the last entry counts the valid feedback.
    vkCmdFillBuffer(native, native_buffer(s.per_light_proxy_counters), 0,
        sizeof(std::uint32_t) * (std::uint64_t(control.TotalLightCount) + 1u), 0u);
    vkCmdFillBuffer(native, native_buffer(s.weight_partials), sizeof(std::uint32_t) * kWeightsMaxGroups,
        sizeof(std::uint32_t), 0u);
    const std::uint64_t remapped = std::max(control.HistoricTotalLightCount, control.TotalLightCount);
    const std::uint64_t uploaded = s.scratch_past_to_current.size();
    if (remapped > uploaded) {
        vkCmdFillBuffer(native, native_buffer(s.history_remap_past_to_current), sizeof(std::uint32_t) * uploaded,
            sizeof(std::uint32_t) * (remapped - uploaded), NEEAT_INVALID_LIGHT_INDEX);
    }
    if (!s.emitter_tasks.empty()) {
        commands.writeBuffer(
            s.scratch_buffer, s.emitter_tasks.data(), sizeof(MinecraftEmitterTask) * s.emitter_tasks.size());
    }
    const std::size_t quads = RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT;
    if (s.scratch_lights.size() > quads) {
        const std::size_t points = s.scratch_lights.size() - quads;
        commands.writeBuffer(s.lights_buffer, s.scratch_lights.data() + quads, sizeof(PolymorphicLightInfo) * points,
            sizeof(PolymorphicLightInfo) * quads);
        commands.writeBuffer(s.lights_ex_buffer, s.scratch_lights_ex.data() + quads,
            sizeof(PolymorphicLightInfoEx) * points, sizeof(PolymorphicLightInfoEx) * quads);
        commands.writeBuffer(s.history_remap_current_to_past, s.scratch_current_to_past.data() + quads,
            sizeof(std::uint32_t) * points, sizeof(std::uint32_t) * quads);
    }
    commands.writeBuffer(s.history_remap_past_to_current, s.scratch_past_to_current.data(),
        sizeof(std::uint32_t) * s.scratch_past_to_current.size());
}

void LightsBaker::update_begin(nvrhi::ICommandList& commands) {
    State& s = *state_;
    if (s.bake_skipped) {
        return;
    }
    const NEEAT::ControlData& control = s.current_control;
    const NEEAT::LightsBakerConstants& baker = control.BakerConstants;
    nvrhi::IBindingSet* const bindings =
        s.binding_set(s.still_depth, s.still_motion, s.frame_environment, s.frame_constants);
    if (bindings == nullptr) {
        s.bake_skipped = true;
        return;
    }
    const nvrhi::BindingSetVector sets = {bindings};

    // Up to P0 the passes run in groups of independent dispatches, one
    // barrier over all of the set's UAVs between groups.
    const auto group_barrier = [&]() {
        commands.setResourceStatesForBindingSet(bindings);
        commands.commitBarriers();
    };
    commands.setEnableAutomaticBarriers(false);

    const bool pre_filter = control.LastFrameTemporalFeedbackAvailable != 0 && kImportanceBoostPreFilter;
    const std::uint32_t pre_filter_groups_x = div_ceil_u(baker.FeedbackResolution.x, LLB_PREPROCESS_BLOCK_SIZE_INNER);
    const std::uint32_t pre_filter_groups_y = div_ceil_u(baker.FeedbackResolution.y, LLB_PREPROCESS_BLOCK_SIZE_INNER);

    // Group 1: last frame's data, and the uploads. The emitters' bake writes
    // only this frame's triangle lights' slots (and their history), which no
    // other pass of the group touches. No row has emitters until their bake
    // names its first.
    commands.beginMarker("NEE-AT: history and emitters");
    group_barrier();
    dispatch(commands, s.env_lights_subdivide_base, sets, 1);
    if (pre_filter) {
        dispatch(commands, s.process_feedback_history_pre_filter_a, sets, pre_filter_groups_x, pre_filter_groups_y);
    }
    dispatch(commands, s.env_lights_backup_past, sets, div_ceil_u(RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT, LLB_NUM_COMPUTE_THREADS));
    if (!s.emitter_tasks.empty()) {
        // One group a task.
        dispatch(commands, s.bake_minecraft_emitters, sets, static_cast<std::uint32_t>(s.emitter_tasks.size()));
    }
    commands.endMarker();

    // Group 2: SubdivideBoost needs SubdivideBase's seed nodes, PreFilterB
    // pass A's rows.
    commands.beginMarker("NEE-AT: environment quads");
    group_barrier();
    dispatch(commands, s.env_lights_subdivide_boost, sets, RTXPT_NEEAT_ENVMAP_QT_UNBOOSTED_NODE_COUNT);
    if (pre_filter) {
        dispatch(commands, s.process_feedback_history_pre_filter_b, sets, pre_filter_groups_x, pre_filter_groups_y);
    }
    commands.endMarker();

    // Group 3: both need this frame's lights, and FillLookupMap must not
    // overwrite the lookup map before SubdivideBoost has read it.
    commands.beginMarker("NEE-AT: weights");
    group_barrier();
    if (control.TotalLightCount > 0) {
        dispatch(commands, s.compute_weights, sets, div_ceil_u(control.TotalLightCount, kWeightsLightsPerGroup));
    }
    dispatch(commands, s.env_lights_fill_lookup_map, sets, RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT);

    commands.endMarker();

    // Group 4: ProcessClusters needs the weights and their sum,
    // MapPastToCurrent the new lookup map.
    commands.beginMarker("NEE-AT: clusters");
    group_barrier();
    if (control.LightClusterCount > 0 && kLightClustersEnabled) {
        dispatch(commands, s.process_clusters, sets, div_ceil_u(control.LightClusterCount, LLB_NUM_COMPUTE_THREADS));
    }
    dispatch(commands, s.env_lights_map_past_to_current, sets,
        div_ceil_u(RTXPT_NEEAT_ENVMAP_QT_TOTAL_NODE_COUNT, LLB_NUM_COMPUTE_THREADS));

    group_barrier();
    commands.endMarker();
    commands.setEnableAutomaticBarriers(true);

    commands.beginMarker("NEE-AT: proxies");
    if (control.LastFrameTemporalFeedbackAvailable != 0) {
        dispatch(commands, s.process_feedback_history_p0, sets,
            div_ceil_u(baker.FeedbackResolution.x, LLB_NUM_COMPUTE_THREADS_2D),
            div_ceil_u(baker.FeedbackResolution.y, LLB_NUM_COMPUTE_THREADS_2D));
        commands.setTextureState(s.feedback_total_weight, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
        commands.setTextureState(s.feedback_candidates, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
        commands.setBufferState(s.control_buffer, nvrhi::ResourceStates::UnorderedAccess);
        commands.setBufferState(s.per_light_proxy_counters, nvrhi::ResourceStates::UnorderedAccess);
    }
    if (control.TotalLightCount > 0) {
        dispatch(commands, s.compute_proxy_counts, sets, div_ceil_u(control.TotalLightCount, LLB_NUM_COMPUTE_THREADS));
        commands.setBufferState(s.per_light_proxy_counters, nvrhi::ResourceStates::UnorderedAccess);
        commands.setBufferState(s.control_buffer, nvrhi::ResourceStates::UnorderedAccess);
        commands.setBufferState(s.scratch_list, nvrhi::ResourceStates::UnorderedAccess);
        // The blocks' counts, which the scan reads.
        commands.setBufferState(s.light_sampling_proxies, nvrhi::ResourceStates::UnorderedAccess);

        dispatch(commands, s.scan_proxy_baseline_offsets, sets, 1);
        commands.setBufferState(s.light_sampling_proxies, nvrhi::ResourceStates::UnorderedAccess);

        dispatch(commands, s.create_proxy_jobs, sets, div_ceil_u(control.TotalLightCount, LLB_NUM_COMPUTE_THREADS));
        commands.setBufferState(s.control_buffer, nvrhi::ResourceStates::UnorderedAccess);
        commands.setBufferState(s.scratch_buffer, nvrhi::ResourceStates::UnorderedAccess);

        // The task count is known only on the GPU: its bound, which the
        // shader trims.
        const std::uint32_t items = control.TotalLightCount
            + div_ceil_u(RTXPT_LIGHTING_MAX_SAMPLING_PROXIES, LLB_MAX_PROXIES_PER_TASK);
        dispatch(commands, s.execute_proxy_jobs, sets, div_ceil_u(items, LLB_NUM_COMPUTE_THREADS));
        commands.setBufferState(s.light_sampling_proxies, nvrhi::ResourceStates::UnorderedAccess);
    }
    commands.commitBarriers();
    commands.endMarker();
}

void LightsBaker::update_end(nvrhi::ICommandList& commands, nvrhi::ITexture* depth, nvrhi::ITexture* motion_vectors) {
    State& s = *state_;
    if (s.bake_skipped || s.current_settings.importance_sampling != 2) {
        return;
    }
    nvrhi::IBindingSet* const bindings = s.binding_set(depth != nullptr ? depth : s.still_depth.Get(),
        motion_vectors != nullptr ? motion_vectors : s.still_motion.Get(), s.bound_environment, s.bound_constants);
    if (bindings == nullptr) {
        return;
    }
    const nvrhi::BindingSetVector sets = {bindings};
    const std::uint32_t threads = LLB_NUM_COMPUTE_THREADS_2D;
    const NEEAT::ControlData& control = s.current_control;

    commands.setTextureState(s.feedback_total_weight, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_total_weight_scratch, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates_scratch, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.beginMarker("NEE-AT: feedback P1");
    dispatch(commands, s.process_feedback_history_p1a, sets,
        div_ceil_u(control.BakerConstants.BlendedFeedbackResolution.x, threads),
        div_ceil_u(control.BakerConstants.BlendedFeedbackResolution.y, threads));
    commands.setTextureState(s.feedback_total_weight_scratch, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates_scratch, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_total_weight_blended, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates_blended, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);

    commands.setTextureState(s.feedback_total_weight, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    dispatch(commands, s.process_feedback_history_p1b, sets,
        div_ceil_u(control.BakerConstants.FeedbackResolution.x, threads),
        div_ceil_u(control.BakerConstants.FeedbackResolution.y, threads));
    commands.setTextureState(s.feedback_total_weight_scratch, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates_scratch, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    // ClearFeedbackHistory overwrites these, which P1a and P1b read.
    commands.setTextureState(s.feedback_total_weight, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.history_depth, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);

    commands.endMarker();
    commands.beginMarker("NEE-AT: feedback P2");
    dispatch(commands, s.process_feedback_history_p2, sets, div_ceil_u(control.LocalSamplingResolution.x, threads),
        div_ceil_u(control.LocalSamplingResolution.y, threads));
    // Overlaps P2, which reads only the scratch and blended feedback and
    // writes the local sampling buffer.
    if (control.TemporalFeedbackRequired) {
        dispatch(commands, s.clear_feedback_history, sets,
            div_ceil_u(control.BakerConstants.FeedbackResolution.x, threads),
            div_ceil_u(control.BakerConstants.FeedbackResolution.y, threads));
        // The path tracer fills it next; the clear leaves it empty if not.
        s.feedback_buffer_filled = true;
    }
    commands.endMarker();
    commands.beginMarker("NEE-AT: local sampling P3");
    commands.setBufferState(s.local_sampling_buffer, nvrhi::ResourceStates::UnorderedAccess);
    dispatch(commands, s.process_feedback_history_p3, sets, control.LocalSamplingResolution.x,
        control.LocalSamplingResolution.y);
    commands.endMarker();
    commands.setBufferState(s.local_sampling_buffer, nvrhi::ResourceStates::UnorderedAccess);

    // ClearFeedbackHistory's writes, for the path tracer.
    commands.setTextureState(s.feedback_total_weight, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.setTextureState(s.feedback_candidates, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    commands.commitBarriers();
}

nvrhi::IBuffer* LightsBaker::control() const { return state_->control_buffer; }
nvrhi::IBuffer* LightsBaker::lights() const { return state_->lights_buffer; }
nvrhi::IBuffer* LightsBaker::lights_ex() const { return state_->lights_ex_buffer; }
nvrhi::IBuffer* LightsBaker::proxy_counters() const { return state_->per_light_proxy_counters; }
nvrhi::IBuffer* LightsBaker::proxy_indices() const { return state_->light_sampling_proxies; }
nvrhi::IBuffer* LightsBaker::local_sampling() const { return state_->local_sampling_buffer; }
nvrhi::ITexture* LightsBaker::env_lookup_map() const { return state_->env_light_lookup_map; }
nvrhi::IBuffer* LightsBaker::weights_boost() const { return state_->light_weights_boost; }
nvrhi::ITexture* LightsBaker::feedback_total_weight() const { return state_->feedback_total_weight; }
nvrhi::ITexture* LightsBaker::feedback_candidates() const { return state_->feedback_candidates; }
nvrhi::IBuffer* LightsBaker::emitter_light_bases() const { return state_->emitter_light_bases; }

const LightsBaker::Stats& LightsBaker::stats() const {
    return state_->stats;
}

}  // namespace renderer::rtxpt
