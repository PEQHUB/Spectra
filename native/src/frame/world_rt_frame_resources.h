#pragma once

#include "world_rt_descriptor_cache.h"

#include "../device/gpu_resources.h"
#include "../device/gpu_runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::frame {

using WorldRtBufferResource = renderer::device::BufferResource;
using WorldRtImageResource = renderer::device::ImageResource;

struct WorldRtFrameResources {
    WorldRtFrameResources() = default;
    WorldRtFrameResources(const WorldRtFrameResources&) = delete;
    WorldRtFrameResources& operator=(const WorldRtFrameResources&) = delete;
    WorldRtFrameResources(WorldRtFrameResources&& other) noexcept;
    WorldRtFrameResources& operator=(WorldRtFrameResources&& other) noexcept;

    // Unexposed radiance, RGBA32F, and the guides Ray Reconstruction reads
    // (shaders/world_rt.rgen), at the render extent R.
    WorldRtImageResource radiance{};
    WorldRtImageResource linear_depth{};
    WorldRtImageResource diffuse_albedo{};
    WorldRtImageResource normal_roughness{};
    WorldRtImageResource motion_vector{};
    WorldRtImageResource specular_albedo{};
    WorldRtImageResource specular_hit_distance{};
    // The motion of what the surfaces reflect, RG32F like the motion (RR
    // §3.4.8): RTXPT's real-time passes write it (rtxpt/rtxpt_frame.h) for
    // Ray Reconstruction in place of the specular hit distance. The GLSL
    // trace leaves it be.
    WorldRtImageResource specular_motion_vector{};
    // The particle sheets the camera sees (GOAL.md G6), premultiplied RGBA32F:
    // Ray Reconstruction's transparency layer (RR §3.4.10), which it upscales
    // and lays over its output undenoised.
    WorldRtImageResource transparency{};
    // RTXPT's real time (shaders/rtxpt/minecraft_particle_sheets.hlsl): the
    // layer's motion, RG32F like the motion, and a word per 8x8 tile of it,
    // nonzero where the tile shows a sheet, which the sheets pass alone
    // writes the layer at; whether the words describe the layer, which a
    // frame of another path tracer leaves undescribed.
    WorldRtImageResource transparency_motion{};
    // Ray Reconstruction's responsivity mask (RR §3.4.14, preset F alone),
    // R16F: +1 over the whole view, filled on the resources' first frame and
    // then only read, in SHADER_READ_ONLY_OPTIMAL. RR is given it for the
    // frames after the light changes at once (renderer_runtime.cpp,
    // rr_respond).
    WorldRtImageResource responsivity{};
    // A tile-ownership word per 8x8 followed by two uints per pixel for the
    // accumulated rain optical depth and motion of the strongest contribution.
    WorldRtBufferResource sheet_tiles{};
    bool sheet_tiles_ready = false;
    bool weather_transparency_dirty = false;
    // Ray Reconstruction's output at the output extent O, RGBA32F (RR
    // §3.4.16); null in resources made for frames without it.
    WorldRtImageResource rr_output{};
    WorldRtBufferResource camera_history{};
    bool storage_images_initialized = false;
};

// The usage of the images Ray Reconstruction reads, which it samples (PG
// §3.4), and of its output, a storage image that OpenRR copies its result
// into (ngx/dlss_rr.h, RrImage::usage).
inline constexpr VkImageUsageFlags kWorldRtRrInputUsage =
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
inline constexpr VkImageUsageFlags kWorldRtRrOutputUsage =
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

// RTXPT's SHaRC holds radiance times its pre-exposure k = 2^n
// (rtxpt/rtxpt_frame.cpp), so that its fixed-point sums and half floats
// cover what the frame shows. n follows the exposure the present applies
// (frame/world_rt_exposure.h), rounded, and moves only when the exposure
// leaves it by more than one stop; before the meter has a value it is that
// of the sunny-16 camera, EV100 14.64 at the 0.18 key:
// log2 0.18 + 3 - 14.64 = -14.11. The limit keeps 2^n and the ratio of two
// of them finite in single precision, far outside the exposure's range.
inline constexpr int kWorldRtRadianceCacheDefaultExposureLog2 = -14;
inline constexpr int kWorldRtRadianceCacheExposureLog2Limit = 60;

// n for a frame shown at `exposure` of a cache that holds radiance times
// 2^held, where `known`: held while the exposure stays within a stop of it,
// else the exposure's, as above.
inline int world_rt_radiance_cache_exposure_log2(const float exposure, const bool known, const int held) noexcept {
    int exposure_log2 = known ? held : kWorldRtRadianceCacheDefaultExposureLog2;
    if (std::isfinite(exposure) && exposure > 0.0f) {
        const float target = std::log2(exposure);
        if (!known || std::fabs(target - static_cast<float>(exposure_log2)) > 1.0f) {
            exposure_log2 = static_cast<int>(std::clamp(
                std::round(target),
                static_cast<float>(-kWorldRtRadianceCacheExposureLog2Limit),
                static_cast<float>(kWorldRtRadianceCacheExposureLog2Limit)));
        }
    }
    return exposure_log2;
}

// The side of the transparency layer's tiles the sheets pass writes whole or
// not at all (shaders/rtxpt/minecraft_particle_sheets.hlsl, a thread group's),
// and the bytes of their words at a render extent.
inline constexpr std::uint32_t kWorldRtSheetTileSize = 8;
VkDeviceSize world_rt_sheet_tile_bytes(std::uint32_t width, std::uint32_t height) noexcept;

// The images at the render extent, for code that treats each of them alike.
std::array<WorldRtImageResource*, 11> world_rt_frame_images(
    WorldRtFrameResources& frame) noexcept;
std::array<const WorldRtImageResource*, 11> world_rt_frame_images(
    const WorldRtFrameResources& frame) noexcept;

// A pool slot's frame resources while no frame records into them, and the
// retire value of the last frame submitted with them.
struct WorldRtPresentTraceResources {
    WorldRtFrameResources frame{};
    std::uint64_t last_submitted_frame_retire_signal_value = 0;
    bool active = false;
};

// What a frame's resources are made for: the render extent R, the camera
// history's size and, for a frame Ray Reconstruction runs on, the output
// extent O (0x0 otherwise).
struct WorldRtFrameResourceShape {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    VkDeviceSize camera_history_size = 0;
    std::uint32_t output_width = 0;
    std::uint32_t output_height = 0;

    bool operator==(const WorldRtFrameResourceShape&) const = default;
};

enum class WorldRtPresentTraceResourceReuseState {
    kUnavailable,
    kInFlight,
    kReusable,
};

struct WorldRtFrameResourceToken {
    std::uint32_t slot_index = UINT32_MAX;
    std::uint64_t slot_generation = 0;
    bool valid = false;
    std::uintptr_t owner_identity = 0;
};

struct WorldRtFrameResourcePoolSlot {
    WorldRtPresentTraceResources resources{};
    WorldRtFrameResources checked_out_resources{};
    WorldRtDescriptorCache descriptor_cache{};
    std::uint64_t generation = 1;
    bool checked_out = false;
};

struct WorldRtFrameResourcePool {
    std::vector<WorldRtFrameResourcePoolSlot> slots;
    WorldRtFrameResourceToken last_successful{};
};

struct WorldRtFrameResourcePoolAcquireResult;

class WorldRtFrameResourceLease {
public:
    WorldRtFrameResourceLease() = default;
    WorldRtFrameResourceLease(const WorldRtFrameResourceLease&) = delete;
    WorldRtFrameResourceLease& operator=(const WorldRtFrameResourceLease&) = delete;
    WorldRtFrameResourceLease(WorldRtFrameResourceLease&& other) noexcept;
    WorldRtFrameResourceLease& operator=(WorldRtFrameResourceLease&& other) noexcept;
    ~WorldRtFrameResourceLease();

    bool valid() const noexcept;
    bool checked_out() const noexcept;
    bool adopted() const noexcept;
    WorldRtFrameResources& resources();
    const WorldRtFrameResources& resources() const;
    const WorldRtFrameResourceToken& token() const noexcept;
    WorldRtDescriptorCache* descriptor_cache() const noexcept;

private:
    enum class State : std::uint8_t {
        invalid,
        checked_out,
        adopted,
    };

    WorldRtFrameResourceLease(
        WorldRtFrameResourcePool& owner,
        WorldRtFrameResourceToken token) noexcept;
    void clear() noexcept;

    WorldRtFrameResourcePool* owner_ = nullptr;
    WorldRtFrameResourceToken token_{};
    State state_ = State::invalid;

    friend WorldRtFrameResourcePoolAcquireResult acquire_world_rt_frame_resource_pool_slot(
        WorldRtFrameResourcePool& pool,
        const WorldRtFrameResourceShape& shape,
        std::uint64_t completed_frame_retire_signal_value,
        std::size_t max_slots);
    friend WorldRtFrameResourcePoolAcquireResult reserve_world_rt_frame_resource_pool_prewarm_slot(
        WorldRtFrameResourcePool& pool,
        const WorldRtFrameResourceShape& shape,
        std::uint64_t completed_frame_retire_signal_value,
        std::size_t max_slots);
    friend WorldRtFrameResourceToken adopt_world_rt_frame_resources(
        WorldRtFrameResourceLease& lease);
    friend WorldRtFrameResourceToken release_adopted_world_rt_frame_resource_token(
        WorldRtFrameResourceLease& lease);
    friend WorldRtPresentTraceResources release_world_rt_frame_resources_after_record_failure(
        WorldRtFrameResourceLease& lease);
};

struct WorldRtFrameResourcePoolAcquireResult {
    WorldRtFrameResourceLease lease{};
    WorldRtPresentTraceResources retired_replaced_resources{};
    bool reused = false;
    bool create_required = false;
    bool recreated_retired = false;
    bool pool_exhausted_in_flight = false;
};

WorldRtFrameResources create_world_rt_frame_resources(
    renderer::device::GpuRuntimeContext& context,
    const WorldRtFrameResourceShape& shape);

void destroy_world_rt_frame_resources(
    renderer::device::GpuRuntimeContext& context,
    WorldRtFrameResources& resources);

void destroy_world_rt_present_trace_resources(
    renderer::device::GpuRuntimeContext& context,
    WorldRtPresentTraceResources& resources);

void destroy_world_rt_frame_resource_pool(
    renderer::device::GpuRuntimeContext& context,
    WorldRtFrameResourcePool& pool);

bool reusable_world_rt_present_trace_resources(
    const WorldRtPresentTraceResources& resources,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value);

WorldRtPresentTraceResourceReuseState world_rt_present_trace_resource_reuse_state(
    const WorldRtPresentTraceResources& resources,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value);

WorldRtFrameResourcePoolAcquireResult acquire_world_rt_frame_resource_pool_slot(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value,
    std::size_t max_slots);

std::size_t reusable_world_rt_frame_resource_pool_slot_count(
    const WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value);

WorldRtFrameResourcePoolAcquireResult reserve_world_rt_frame_resource_pool_prewarm_slot(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value,
    std::size_t max_slots);

WorldRtFrameResources take_world_rt_present_trace_resources(
    WorldRtPresentTraceResources& resources);

void adopt_world_rt_frame_resources(
    WorldRtPresentTraceResources& destination,
    WorldRtFrameResources& source);

void mark_world_rt_present_trace_resources_submitted(
    WorldRtPresentTraceResources& resources,
    std::uint64_t frame_retire_signal_value);

WorldRtFrameResourceToken adopt_world_rt_frame_resources(
    WorldRtFrameResourceLease& lease);

WorldRtFrameResourceToken release_adopted_world_rt_frame_resource_token(
    WorldRtFrameResourceLease& lease);

void mark_world_rt_frame_resources_submitted(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token,
    std::uint64_t frame_retire_signal_value);

WorldRtPresentTraceResources release_world_rt_frame_resources_after_record_failure(
    WorldRtFrameResourceLease& lease);

WorldRtPresentTraceResources release_world_rt_frame_resources_after_record_failure(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& adopted_token);

void release_and_destroy_world_rt_frame_resources_after_record_failure(
    renderer::device::GpuRuntimeContext& context,
    WorldRtFrameResourceLease& lease);

const WorldRtPresentTraceResources* adopted_world_rt_frame_resources(
    const WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token);

WorldRtDescriptorCache* world_rt_frame_resource_pool_descriptor_cache(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token);

const WorldRtDescriptorCache* world_rt_frame_resource_pool_descriptor_cache(
    const WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token);

const WorldRtPresentTraceResources* last_successful_world_rt_present_trace_resources(
    const WorldRtFrameResourcePool& pool);

void clear_world_rt_present_trace_resources(
    WorldRtPresentTraceResources& resources);

}  // namespace renderer::frame
