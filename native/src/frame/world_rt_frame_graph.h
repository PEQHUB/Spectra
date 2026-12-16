#pragma once

#include <vulkan/vulkan.h>

#include <array>

#include "world_rt_clouds.h"
#include "world_rt_frame_resources.h"

namespace renderer::frame {

// The clouds' view at High cloud quality (frame/world_rt_clouds.h): the
// frame's samples by twos, the history they are laid into and its next
// state, which the next frame reads as its history (the two are the view's
// two states in turn). quarter: a compute pass marches a quarter of the
// render's pixels by twos (WorldRtCloudMarch) and the overlay lays them in a
// launch over every pixel; else the overlay marches every pixel in its one
// launch. laid_out: a submitted frame left the images in GENERAL; else their
// first use discards them.
struct WorldRtCloudViewImages {
    VkImage samples = VK_NULL_HANDLE;
    VkImage sample_depths = VK_NULL_HANDLE;
    VkImage history = VK_NULL_HANDLE;
    VkImage history_depths = VK_NULL_HANDLE;
    VkImage resolved = VK_NULL_HANDLE;
    VkImage resolved_depths = VK_NULL_HANDLE;
    bool quarter = false;
    bool laid_out = false;
};

struct WorldRtPipelineFrameResult;
struct WorldRtQuadBlasBuilds;
struct WorldRtTlasBuilds;

struct WorldRtFrameGraphImage {
    VkImage image = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct WorldRtFrameGraphShaderTable {
    VkStridedDeviceAddressRegionKHR callable{};
};

// Optional timestamps written before the trace's passes, after each of them
// (frame/frame_gpu_timestamps.h), after the camera's paths and after the
// overlay pass.
struct WorldRtFrameGraphTraceTimestamps {
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t begin_query = 0;
    uint32_t clouds_end_query = 0;
    uint32_t air_end_query = 0;
    uint32_t cache_end_query = 0;
    uint32_t particles_end_query = 0;
    uint32_t paths_end_query = 0;
    uint32_t end_query = 0;
    // Within the clouds' passes: after the cloud map, after the shadow passes.
    uint32_t cloud_map_end_query = 0;
    uint32_t cloud_shadow_end_query = 0;
    // After the camera's paths, before their reflection pass; before the
    // overlay's launch, after its barrier.
    uint32_t reflection_begin_query = 0;
    uint32_t overlay_clouds_end_query = 0;
};

struct WorldRtFrameGraphRecordInfo {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    bool command_buffer_already_begun = false;
    bool leave_command_buffer_open = false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    // Set 1: the texture pages.
    VkDescriptorSet texture_set = VK_NULL_HANDLE;
    PFN_vkCmdTraceRaysKHR cmd_trace_rays = nullptr;
    WorldRtFrameGraphTraceTimestamps trace_timestamps{};
    WorldRtFrameGraphShaderTable shader_table{};
    WorldRtFrameGraphImage radiance{};
    bool storage_images_initialized = false;
    WorldRtFrameGraphImage linear_depth{};
    WorldRtFrameGraphImage diffuse_albedo{};
    WorldRtFrameGraphImage normal_roughness{};
    WorldRtFrameGraphImage motion_vector{};
    WorldRtFrameGraphImage specular_albedo{};
    WorldRtFrameGraphImage specular_hit_distance{};
    WorldRtFrameGraphImage transparency{};
    // The particle sheets the frame traces, one thread each of the particle
    // light pass (frame/world_rt_particles.h), and its raygen record.
    std::uint32_t particle_sheets = 0;
    VkStridedDeviceAddressRegionKHR particle_light{};
    // The clouds' volumes and their passes (frame/world_rt_clouds.h): the
    // noise is made while noise_pending, the shadow every frame with clouds.
    VkImage cloud_noise = VK_NULL_HANDLE;
    VkImage cloud_high_noise = VK_NULL_HANDLE;
    VkImage cloud_shadow = VK_NULL_HANDLE;
    VkImage cloud_far_shadow = VK_NULL_HANDLE;
    VkImage cloud_map = VK_NULL_HANDLE;
    bool cloud_noise_pending = false;
    bool clouds = false;
    bool camera_history = false;
    // Whole (1) or the frame's part (kWorldRtCloudShadowParts) of the cloud
    // map, the shadow volume, the far map and the sky's map
    // (plan_world_rt_cloud_shadow).
    WorldRtCloudShadowParts cloud_shadow_parts{};
    VkStridedDeviceAddressRegionKHR cloud_noise_raygen{};
    VkStridedDeviceAddressRegionKHR cloud_shadow_raygen{};
    // The sky's map and its pass, made each frame after the shadow.
    VkImage cloud_environment = VK_NULL_HANDLE;
    VkImage cloud_environment_height = VK_NULL_HANDLE;
    VkStridedDeviceAddressRegionKHR cloud_environment_raygen{};
    // The frame's entity and particle BLAS builds (frame/world_rt_quad_blas.h),
    // recorded beside the cloud map, whose rays read none of them; null for none.
    WorldRtQuadBlasBuilds* quad_blas_builds = nullptr;
    // The frame's TLAS builds (frame/world_rt_tlas_builds.h), recorded beside
    // the sky's map, whose rays read neither; null for none.
    WorldRtTlasBuilds* tlas_builds = nullptr;
    // The overlay pass's raygen record (shaders/world_rt.rgen, OVERLAY), the
    // clouds' view it lays them through at High cloud quality, and the
    // compute pass that marches the view's samples (WorldRtCloudMarch).
    VkStridedDeviceAddressRegionKHR overlay_raygen{};
    WorldRtCloudViewImages cloud_view{};
    VkPipeline cloud_march_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout cloud_march_pipeline_layout = VK_NULL_HANDLE;
    // The sky constants' raygen record (shaders/world_rt.rgen, SKY_CONSTANTS).
    VkStridedDeviceAddressRegionKHR sky_constants_raygen{};
    const void* push_constants = nullptr;
    uint32_t push_constants_size = 0;
    VkShaderStageFlags push_constant_stages = 0;
};

// The trace leaves its images in GENERAL for the passes after it.
struct WorldRtFrameGraphRecordResult {
    bool trace_rays_called = false;
};

struct WorldRtFrameGraphFrameInput {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    bool command_buffer_already_begun = false;
    bool leave_command_buffer_open = false;
    const WorldRtPipelineFrameResult* pipeline_frame = nullptr;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkDescriptorSet texture_set = VK_NULL_HANDLE;
    PFN_vkCmdTraceRaysKHR cmd_trace_rays = nullptr;
    WorldRtFrameGraphTraceTimestamps trace_timestamps{};
    const WorldRtFrameResources* resources = nullptr;
    const void* push_constants = nullptr;
    uint32_t push_constants_size = 0;
    VkShaderStageFlags push_constant_stages = 0;
    std::uint32_t particle_sheets = 0;
    VkImage cloud_noise = VK_NULL_HANDLE;
    VkImage cloud_high_noise = VK_NULL_HANDLE;
    VkImage cloud_shadow = VK_NULL_HANDLE;
    VkImage cloud_far_shadow = VK_NULL_HANDLE;
    VkImage cloud_map = VK_NULL_HANDLE;
    VkImage cloud_environment = VK_NULL_HANDLE;
    VkImage cloud_environment_height = VK_NULL_HANDLE;
    WorldRtCloudViewImages cloud_view{};
    bool cloud_noise_pending = false;
    bool clouds = false;
    // The camera has a frame before (the camera history's motion history):
    // the sky's map is remade by halves, else whole.
    bool camera_history = false;
    WorldRtCloudShadowParts cloud_shadow_parts{};
    WorldRtQuadBlasBuilds* quad_blas_builds = nullptr;
    WorldRtTlasBuilds* tlas_builds = nullptr;
};

WorldRtFrameGraphRecordInfo build_world_rt_frame_graph_frame_record_info(
    const WorldRtFrameGraphFrameInput& input) noexcept;

// The march's second set (shaders/world_rt_cloud_march.comp, firstHits):
// RTXPT's denoising layers' header, R32_UINT layers in GENERAL, whose layer
// 3 holds each pixel's first hit as the build leaves it. The march's layout
// (frame/world_rt_pipeline_cache.cpp) and RTXPT's sets (rtxpt/rtxpt_frame.cpp)
// make their set layouts of this one binding, so the sets bind to the
// layout: identically defined set layouts are compatible.
inline constexpr VkDescriptorSetLayoutBinding kWorldRtCloudMarchFirstHitsBinding{
    0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

// The camera's clouds' march at High cloud quality (shaders/
// world_rt_cloud_march.comp): one pixel of each 2 x 2 block of the render,
// marched to its first hit into the view's samples, which the overlay then
// lays (record_world_rt_overlay). RTXPT's real time records it beside
// SHaRC's training, from its build's first hits (rtxpt/rtxpt_frame.h,
// RtxptFrameInput::cloud_march): the pipeline over the trace's set and
// RTXPT's of the first hits (kWorldRtCloudMarchFirstHitsBinding), with the
// trace's push constants, a group of 8 x 8 blocks each; after the samples'
// barriers, which discard them, rewritten whole, once the last frame's
// overlay has read them.
struct WorldRtCloudMarch {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    const void* push_constants = nullptr;
    uint32_t push_constants_size = 0;
    uint32_t groups[2]{};
    std::array<VkImageMemoryBarrier2, 2> barriers{};
};

// The frame's march where its overlay lays the view's samples; none (no
// pipeline) where the overlay is not recordable or marches every pixel in
// its own launch.
WorldRtCloudMarch world_rt_cloud_march(const WorldRtFrameGraphRecordInfo& info) noexcept;

// The trace's clouds for RTXPT's frame (src/rtxpt/rtxpt_frame.h), which
// takes them from it: the sky's constants beside the cloud map, the shadows
// and the sky's map with the frame's TLAS builds beside it, each stamped as
// it ends, before RTXPT's passes, whose paths read them past the camera's own
// rays; and the overlay (shaders/world_rt.rgen, OVERLAY) over the radiance
// RTXPT's passes leave, with each pixel's first hit in its alpha as the trace
// leaves it, which at High cloud quality lays the samples RTXPT's frame
// marched (world_rt_cloud_march). The overlay is recorded in two parts: its
// barrier over every pass before it and its clouds' stamp, which hold
// whatever compute work the caller records beside its launch (RTXPT's next
// sky cube, rtxpt/rtxpt_frame.h, RtxptFrameInput::sky_cube_later); then the
// launch. Each binds the trace's pipeline and sets in the command buffer,
// left open, where it records a pass; false where the frame has no pipeline
// to record them with, the overlay then unstamped and its launch not
// recorded (world_rt_overlay_recordable false). Builds the clouds leave
// unrecorded, the frame records alone (world_rt_tlas_builds.h,
// record_world_rt_tlas_builds).
bool world_rt_overlay_recordable(const WorldRtFrameGraphRecordInfo& info) noexcept;
bool record_world_rt_clouds(const WorldRtFrameGraphRecordInfo& info) noexcept;
bool record_world_rt_overlay_barrier(const WorldRtFrameGraphRecordInfo& info) noexcept;
void record_world_rt_overlay(const WorldRtFrameGraphRecordInfo& info) noexcept;
// And the light at each particle sheet (shaders/world_rt.rgen,
// PARTICLE_LIGHT) before RTXPT's passes, whose sheets pass lights them by it
// (shaders/rtxpt/minecraft_particle_sheets.hlsl); false, and nothing
// recorded, for a frame without sheets.
bool record_world_rt_particle_light(const WorldRtFrameGraphRecordInfo& info) noexcept;

}  // namespace renderer::frame
