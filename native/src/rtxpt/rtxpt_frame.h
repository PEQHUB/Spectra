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

#pragma once

#include "device/gpu_runtime.h"
#include "diag/status_json.h"
#include "frame/water_waves.h"
#include "frame/world_rt_frame_constants.h"
#include "frame/world_rt_frame_graph.h"
#include "frame/world_rt_lightning.h"
#include "frame/world_rt_sky.h"
#include "rtxpt/lights_baker.h"
#include "rtxpt/rtxpt_settings.h"
#include "rtxpt/water_surface.h"
#include "rtxpt/water_wave_field.h"

#include <nvrhi/nvrhi.h>
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace renderer::rtxpt {

// How RTXPT's path tracer traces the frame (shaders/rtxpt/rtxpt_minecraft.hlsl):
// its reference mode, the running mean of its samples, or its real-time
// passes, a sample a frame for DLSS-RR, which build the denoising layers and
// fill them.
enum class RtxptMode : std::uint8_t { reference, realtime };

// The shared device's ray tracing pipeline functions and properties
// (device/device_context.h), which the path tracer's pipeline is made with.
struct RtxptPipelineFunctions {
    PFN_vkCreateRayTracingPipelinesKHR create_ray_tracing_pipelines = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR get_ray_tracing_shader_group_handles = nullptr;
    PFN_vkCmdTraceRaysKHR cmd_trace_rays = nullptr;
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR properties{};
    // VK_EXT_opacity_micromap is enabled, and the section BLASes carry
    // micromaps (scene/section_opacity_micromap.h), which a pipeline's rays
    // use only when it is made for them.
    bool opacity_micromap = false;
    // The ray tracing pipelines capture the driver's statistics, logged as
    // RTXPT_PIPELINE_STATS (device/shared_device.h, pipeline_statistics).
    bool capture_statistics = false;
};

// The clouds the GLSL trace's passes made this frame before RTXPT's
// (frame/world_rt_frame_graph.h, record_world_rt_clouds), in
// VK_IMAGE_LAYOUT_GENERAL, which the paths see past the camera's own rays
// (shaders/rtxpt/minecraft_clouds.hlsli): the optical depth toward the sun
// or moon over the shadow volume and the far map including the ice layer, the sky's map of the clouds' own light and what
// they let through, and the heights its clouds hide the sky at; their
// samplers, clamped and the map's; and the frame's cloud
// parameters.
struct RtxptClouds {
    VkImageView shadow = VK_NULL_HANDLE;
    VkImageView far_shadow = VK_NULL_HANDLE;
    VkImageView environment = VK_NULL_HANDLE;
    VkImageView environment_height = VK_NULL_HANDLE;
    VkSampler clamp_sampler = VK_NULL_HANDLE;
    VkSampler environment_sampler = VK_NULL_HANDLE;
    // The camera's own clouds as the last submitted frame left them
    // (frame/world_rt_clouds.h, view_states at High cloud quality, GENERAL):
    // their light and what they let through, and where along each ray they
    // begin and how far it reached; and the share of each image's side that
    // frame's render filled, 0 where none holds this render's.
    VkImageView view = VK_NULL_HANDLE;
    VkImageView view_depth = VK_NULL_HANDLE;
    float view_extent[2]{};
    const frame::WorldRtCloudGpuData* data = nullptr;
    // Whether the columns of the sky's map this frame did not remake were
    // made from where the camera was before, and where it was the frame
    // before; and the parts the map is made by, every parts-th column from
    // the frame's part (the clouds' data, shadow w) this frame.
    bool previous = false;
    float previous_origin[3]{};
    std::uint32_t environment_parts = 1;
};

// What a frame gives RTXPT's path tracer.
struct RtxptFrameInput {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::uint32_t slot = 0;
    // The frame's radiance image, RGBA32F in VK_IMAGE_LAYOUT_GENERAL, which
    // the trace fills at its extent (cd/m^2): with the mean of its samples in
    // reference mode, from its ray tracing stage, and in real time with the
    // radiance DLSS-RR denoises, from a compute pass.
    VkImageView output = VK_NULL_HANDLE;
    // The frame's guides for DLSS-RR (ngx/dlss_rr.h, RrEvaluateInputs), in
    // VK_IMAGE_LAYOUT_GENERAL and the frame's formats
    // (frame/world_rt_frame_resources.cpp), which the real-time passes fill
    // at the extent: the albedos, the normal and roughness, the motion and
    // the depth; and the reflections' motion, RG32F as the motion. Reference
    // mode needs none.
    VkImageView diffuse_albedo = VK_NULL_HANDLE;
    VkImageView specular_albedo = VK_NULL_HANDLE;
    VkImageView normal_roughness = VK_NULL_HANDLE;
    VkImageView motion_vectors = VK_NULL_HANDLE;
    VkImageView linear_depth = VK_NULL_HANDLE;
    VkImageView specular_motion_vectors = VK_NULL_HANDLE;
    // The particle sheets the camera sees, which real time draws after the
    // guides (shaders/rtxpt/minecraft_particle_sheets.hlsl): DLSS-RR's
    // transparency layer, RGBA32F, and its motion, RG32F, in
    // VK_IMAGE_LAYOUT_GENERAL; the words of the layer's 8x8 tiles, nonzero
    // where a tile shows a sheet (frame/world_rt_frame_resources.h); the
    // sheets' own TLAS, VK_NULL_HANDLE for a frame without sheets; and how
    // many overlapping sheets a pixel shows. Without the layer no sheet is
    // drawn.
    VkImageView transparency = VK_NULL_HANDLE;
    VkImageView transparency_motion = VK_NULL_HANDLE;
    VkBuffer sheet_tiles = VK_NULL_HANDLE;
    VkAccelerationStructureKHR sheets_tlas = VK_NULL_HANDLE;
    std::uint32_t sheet_layers = 8;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    // The slot's section table (frame/world_rt_section_table.h) and the rows
    // it holds.
    VkBuffer section_table = VK_NULL_HANDLE;
    VkDeviceSize section_table_range = 0;
    std::uint32_t section_rows = 0;
    // The texture store's set (texture/texture_heap.h).
    VkDescriptorSet texture_set = VK_NULL_HANDLE;
    // The slot's camera history (shaders/world_rt_camera_history.glsl),
    // whose sky the next frame's sky cube is made from.
    VkBuffer camera_history = VK_NULL_HANDLE;
    VkDeviceSize camera_history_range = 0;
    // The clouds this frame's GLSL passes made before RTXPT's, which the
    // paths see past the camera's own rays (RtxptClouds); none without data.
    RtxptClouds clouds{};
    // The camera's clouds' march at High cloud quality
    // (frame/world_rt_frame_graph.h), which real time records beside SHaRC's
    // training from the build's first hits, for the overlay the frame lays
    // after RTXPT's passes; none (no pipeline) where it lays no samples.
    frame::WorldRtCloudMarch cloud_march{};
    // Real time leaves the next frame's sky cube to the caller, which
    // records it (RtxptFrame::record_sky_cube) after a barrier that holds
    // the guides' reads of this frame's: the overlay's, beside its launch.
    // Else record() makes it beside the guides.
    bool sky_cube_later = false;
    const frame::WorldRtSkyGpuData* sky = nullptr;
    // The camera in the TLAS's space: its origin, its unit right, up and
    // forward, its vertical field of view and its aspect.
    float origin[3]{};
    float right[3]{};
    float up[3]{};
    float forward[3]{};
    float vertical_fov_radians = 1.0f;
    float aspect = 1.0f;
    // The frame's sub-pixel jitter in render pixels, y down, each in
    // [-0.5, 0.5] (ngx/dlss_rr.h): a real-time ray samples its pixel's
    // centre minus it. Reference mode spreads its samples over the pixel.
    float jitter[2]{};
    // The bridge's constants (shaders/rtxpt/minecraft_constants.h): among
    // them the camera's biome water's medium, and the optical classes a biome
    // water colour picks among, of which the water map makes the media where
    // the water lies (shaders/rtxpt/minecraft_water.hlsl, WaterClassMedium).
    float emitter_groups[8][4]{};
    float water_absorption[3]{};
    float water_scattering[3]{};
    float water_asymmetry = 0.0f;
    std::span<const frame::WorldRtWaterClassGpuData> water_classes{};
    std::uint32_t texture_ticks = 0;
    std::uint32_t material_features = 0;
    bool camera_in_water = false;
    bool camera_in_ice = false;
    // The lightmap's floor on a white surface (cd/m^2).
    float ambient_light[3]{};
    frame::WorldRtTraceFog fog{};
    // The camera's lights (frame/world_rt_frame_constants.cpp), their
    // intensities in cd, 0 for none: the light each hand holds, the main
    // hand's first, where the hand holds it, and the flashlight's beam about
    // its direction, fading in between the cosines flashlight_cos_edge and
    // flashlight_cos_full.
    float hand_light_intensity[2][3]{};
    float hand_light_position[2][3]{};
    float flashlight_intensity[3]{};
    float flashlight_position[3]{};
    float flashlight_direction[3]{0.0f, 0.0f, 1.0f};
    float flashlight_cos_edge = 1.0f;
    float flashlight_cos_full = 1.0f;
    // Which of them stand under a water surface: their light reaches the air
    // through it (shaders/rtxpt/minecraft_water_light.hlsli).
    bool hand_light_in_water[2]{};
    bool flashlight_in_water = false;
    // The lightning flashing this frame (frame/world_rt_lightning.h), none
    // where null: its lights, which RTXPT's analytic lights carry, and its
    // channels, which rays off water and glass see
    // (shaders/rtxpt/minecraft_lightning.hlsli).
    const frame::WorldRtBoltEmission* bolts = nullptr;
    // The boats' water masks of the frame's entities, inside which no
    // water's surface shows; none without entities.
    const frame::WorldRtWaterMasks* water_masks = nullptr;
    // How far from the camera (m) a row's merged emitters stand in for its
    // own (rtxpt/lights_baker.h, merged_light_distance).
    float merged_light_distance = 64.0f;
    // The water's waves for the frame (frame/water_waves.h) and the field the
    // frame made of them (rtxpt/water_wave_field.h), none without; the wind
    // at 10 m (m/s), the heading it blows toward (radians from east toward
    // south) and how hard the rain falls on the water (Minecraft's rain
    // level, 0-1).
    frame::WaterWaves waves{};
    WaterWaveView wave_field{};
    float wind = 0.0f;
    float wind_heading = 0.0f;
    float wave_rain = 0.0f;
    const frame::WorldRtWeatherGpuData* weather = nullptr;
    // The water's surface about the camera the frame's TLAS holds
    // (rtxpt/water_surface.h), none when it holds none.
    WaterSurfaceView water_surface{};
    // The exposure the frame is shown at (frame/world_rt_exposure.h), 0
    // before one is known. Every radiance is traced times a power of two
    // near it, the pre-exposure, which SHaRC's cache holds its radiance
    // times from frame to frame: RTXPT's path state and the cache hold
    // radiance in half floats.
    float exposure = 1.0f;
    // The mid grey the exposure maps a scene's average to
    // (frame/world_rt_exposure.h, key), which the real-time firefly filter
    // scales its threshold by, as RTXPT's sample scales it by the tone
    // mapper's (Sample::FireflyFilterThreshold).
    float exposure_key = 0.18f;
    // Effective texture bias, including the render-to-output correction.
    float texture_lod_bias = 0.0f;
    // RTXPT's settings (rtxpt_settings.h). Real time takes them all;
    // reference mode only the bounces and the low-discrepancy sampler.
    RtxptSettings settings{};
    // The section table rows whose emitters NEE-AT draws.
    std::span<const EmitterRow> emitter_rows;
    // The scene's revision: a new one starts the mean over.
    std::uint64_t scene_revision = 0;
    // The renderer's history epoch (renderer_runtime.cpp, start_history_epoch):
    // a new one starts SHaRC's cache and NEE-AT's feedback over, which hold
    // the light the scene had before it.
    std::uint64_t history_epoch = 0;
    // The frame's GPU timestamps (frame/frame_gpu_timestamps.h): after the
    // build, after SHaRC's training with the clouds' march beside it and
    // the resolve, and after the fill (each after the reference pass in
    // reference mode), and once its passes end, with the next frame's sky
    // cube where record() makes it, beside the guides (a stamp between them
    // would serialise them); none without a pool.
    VkQueryPool timestamp_pool = VK_NULL_HANDLE;
    std::uint32_t pass_end_queries[3]{};
    // Before and after the water map's passes, in either mode, and after the
    // light the water scatters toward the camera under it (the water map's
    // end its start).
    std::uint32_t water_map_queries[2]{};
    std::uint32_t water_light_query = 0;
    std::uint32_t rain_queries[2]{};
    std::uint32_t rays_end_queries[2]{};
    // The renderer's frame-retire timeline, signalled on the bake's own
    // submission with bake_retire_value so an aborted frame before present()
    // still keeps section hit blobs alive until the GPU finishes the bake.
    // When non-null, *bake_retire_submitted is set true as soon as the bake
    // submits with that signal.
    VkSemaphore bake_retire_semaphore = VK_NULL_HANDLE;
    std::uint64_t bake_retire_value = 0;
    bool* bake_retire_submitted = nullptr;
    // The build queue's timelines (device/device_context.h) at the values the
    // frame's waits take too: the bake reads the emitters and textures they
    // wrote, from another queue. None where the semaphore is null.
    std::array<device::TimelineWait, 2> bake_waits{};
#if RADSER2_GPU_COST
    // Dev builds: the per-pixel cost cells the passes add to (diag/gpu_cost.h),
    // 0 for none.
    std::uint64_t gpu_cost = 0;
#endif
};

// The map of the water around the camera the last recorded frame surveyed
// (shaders/rtxpt/minecraft_water.hlsl): its device address, 0 for none, its
// columns along a side and its window's first column.
struct WaterMapView {
    std::uint64_t address = 0;
    std::uint32_t size = 0;
    std::int32_t window[2]{};
};

// One bake's GPU seconds on its own submission: the whole, and within it
// the environment's importance, the lights and their weights
// (LightsBaker::update_begin) and the local sampling (update_end).
struct RtxptBakeSeconds {
    float whole = 0.0f;
    float environment = 0.0f;
    float lights = 0.0f;
    float local = 0.0f;
};

struct RtxptFrameResult {
    bool traced = false;
    // The samples in the image the frame shows: the mean's in reference
    // mode, one in real time; none before the first sky cube.
    std::uint32_t samples = 0;
    // The frame's bake's CPU time, whole, its lights' and its submission's,
    // the queue's lock included (µs).
    std::uint64_t bake_micros = 0;
    std::uint64_t bake_lights_micros = 0;
    std::uint64_t bake_submit_micros = 0;
    // The bake's CPU time up to its submission step by step (µs): reading
    // the timers of an earlier bake, opening its commands, the constants
    // and clears, the lights' uploads, the environment's importance, the
    // lights' passes and closing the commands.
    std::array<std::uint32_t, 7> bake_steps_micros{};
};

// A mode's pipelines for RtxptFrame::create, compiled ahead on any thread:
// cold, after a new driver or new shaders, the driver takes up to a minute
// over the trace libraries, which a frame compiling them would stall the
// game for. The libraries compile side by side, each across the device's
// threads. What no frame has taken is destroyed with it.
class RtxptPipelines {
public:
    RtxptPipelines();
    ~RtxptPipelines();
    RtxptPipelines(const RtxptPipelines&) = delete;
    RtxptPipelines& operator=(const RtxptPipelines&) = delete;

    // The mode's pipelines over the texture store's layout; false, with why,
    // when one cannot be made. Throws only for a lost device.
    bool compile(VkDevice device, const RtxptPipelineFunctions& functions, VkDescriptorSetLayout texture_layout,
        RtxptMode mode, std::string& error);
    bool compiled() const;
    // A lost device's teardown: its objects are left to it, never destroyed.
    void abandon();

    // The implementation's (rtxpt_frame.cpp).
    struct Compiled;

private:
    friend class RtxptFrame;
    std::unique_ptr<Compiled> compiled_;
};

// RTXPT's path tracer (shaders/rtxpt/rtxpt_minecraft.hlsl) in the
// renderer's frame (GOAL.md, "Order" steps 3 and 4). Each frame NEE-AT's
// lights are baked by RTXPT's passes on NVRHI's queue, submitted before the
// frame's own command buffer, which then traces the path tracer's libraries
// through Vulkan pipelines of its own over the frame's TLAS, section table
// and texture store, and makes the next frame's sky cube
// (shaders/world_rt_sky_cube.comp), which the next bake and trace read.
// - Reference mode keeps the running mean of its samples in cd/m^2 while
//   the view and the scene hold, and the frame shows it.
// - Real time builds the denoising layers, fills them at the share of pixels
//   its settings give (three quarters by default), as RTXPT's sub-sampling
//   picks them, and sums them into the radiance DLSS-RR denoises, with its
//   guides (shaders/rtxpt/minecraft_denoising_guides.hlsl). Between the
//   build and the fill SHaRC's training leaves the light its paths meet in
//   RTXPT's radiance cache, which the fill's paths end on where it is fine
//   enough; with SHaRC off neither runs, and the cache starts empty when it
//   is back on. The motion is from the last frame submitted, none before
//   one.
class RtxptFrame {
public:
    RtxptFrame();
    ~RtxptFrame();
    RtxptFrame(const RtxptFrame&) = delete;
    RtxptFrame& operator=(const RtxptFrame&) = delete;

    // The mode's pipelines and the resources every extent shares; false,
    // with why, when one cannot be made. The pipelines are taken from
    // `precompiled` where it holds this mode's over this texture layout, and
    // compiled here otherwise. Not per frame.
    bool create(nvrhi::IDevice& device, device::GpuRuntimeContext& runtime, const RtxptPipelineFunctions& functions,
        VkDescriptorSetLayout texture_layout, RtxptMode mode, std::uint32_t slot_count, RtxptPipelines* precompiled,
        std::string& error);
    // After the queue is idle.
    void destroy(device::GpuRuntimeContext& runtime);
    // A lost device's teardown: its objects are left to it, never destroyed.
    void abandon();
    bool ready() const;
    // The images and the light baker for frames of `width` x `height`, which the
    // first frame at that extent would otherwise make. False when not ready or
    // they cannot be made (that frame then tries again).
    bool prepare_extent(device::GpuRuntimeContext& runtime, std::uint32_t width, std::uint32_t height);

    // The frame's bake, submitted now on the runtime's queue under its
    // submit mutex, then its passes and, unless input.sky_cube_later, the
    // next frame's sky cube, recorded into input.cmd, which must be
    // submitted after it. A frame whose input is incomplete, or whose
    // extent's resources cannot be made, is skipped and counted. Throws only
    // for a lost device.
    RtxptFrameResult record(device::GpuRuntimeContext& runtime, const RtxptFrameInput& input);
    // The next frame's sky cube the last record() left to the caller
    // (RtxptFrameInput::sky_cube_later), with the same input, into
    // input.cmd after a barrier that holds the frame's passes; nothing where
    // record() made it or skipped the frame.
    void record_sky_cube(const RtxptFrameInput& input);
    // The recorded frame's command buffer was submitted: the next frame
    // builds on it, its motion running to its view. Until then, and if it
    // never is, the next frame builds on the last submitted one.
    void commit();
    // The recorded frame will never be submitted: a later commit takes
    // nothing of it.
    void abort();

    // The water map, for the next frame's surface (rtxpt/water_surface.h).
    WaterMapView water_map() const;

    // What its frames counted since start.
    const diag::CountersSnapshot::RtxptCounters& counts() const;
    // The GPU seconds NEE-AT's bakes took on their own submissions, read
    // since the last call, oldest first.
    std::vector<RtxptBakeSeconds> take_bake_seconds();
    // The driver's statistics of the pipelines create() made, a line each,
    // where RtxptPipelineFunctions::capture_statistics: once.
    std::vector<std::string> take_pipeline_statistics();

    // The implementation's (rtxpt_frame.cpp).
    struct State;

private:
    std::unique_ptr<State> state_;
};

}  // namespace renderer::rtxpt
