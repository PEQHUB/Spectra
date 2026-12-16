#include "world_rt_frame_graph.h"

#include "world_rt_clouds.h"
#include "world_rt_weather.h"
#include "world_rt_pipeline_cache.h"
#include "world_rt_quad_blas.h"
#include "world_rt_tlas_builds.h"

#include "device/gpu_labels.h"

#include <algorithm>
#include <array>
#include <span>

namespace renderer::frame {
namespace {

// The launches' miss and hit records: none, as their raygens trace no ray
// (the overlay's and the glass callable's are ray queries).
constexpr VkStridedDeviceAddressRegionKHR kNoShaders{};

VkImageMemoryBarrier2 image_barrier(
    VkImage image, VkImageLayout before, VkImageLayout after,
    VkPipelineStageFlags2 source_stage, VkAccessFlags2 source_access,
    VkPipelineStageFlags2 destination_stage, VkAccessFlags2 destination_access,
    std::uint32_t base_mip = 0, std::uint32_t mip_count = 1) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = source_stage;
    barrier.srcAccessMask = source_access;
    barrier.dstStageMask = destination_stage;
    barrier.dstAccessMask = destination_access;
    barrier.oldLayout = before;
    barrier.newLayout = after;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, mip_count, 0, 1};
    return barrier;
}

// The images' barriers and any memory barriers of the launches beside them,
// as one dependency.
void image_barriers(VkCommandBuffer cmd, std::span<const VkImageMemoryBarrier2> barriers,
    std::span<const VkMemoryBarrier2> memory = {}) {
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = static_cast<std::uint32_t>(memory.size());
    dependency.pMemoryBarriers = memory.data();
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size());
    dependency.pImageMemoryBarriers = barriers.data();
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// The frame's sky constants (shaders/world_rt.rgen, SKY_CONSTANTS), written
// after the earlier frames' rays read theirs and before any of this frame's
// rays read them.
constexpr VkMemoryBarrier2 kSkyConstantsRead{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
constexpr VkMemoryBarrier2 kSkyConstantsWritten{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_STORAGE_READ_BIT};

// Their launch, one thread.
void launch_sky_constants(const WorldRtFrameGraphRecordInfo& info) {
    info.cmd_trace_rays(info.command_buffer, &info.sky_constants_raygen, &kNoShaders,
        &kNoShaders, &info.shader_table.callable, 1, 1, 1);
}

WorldRtFrameGraphImage graph_image(const WorldRtImageResource& resource) {
    return WorldRtFrameGraphImage{resource.image, resource.width, resource.height};
}

bool clouds_recordable(const WorldRtFrameGraphRecordInfo& info) {
    return info.cloud_noise != VK_NULL_HANDLE && info.cloud_high_noise != VK_NULL_HANDLE
        && info.cloud_shadow != VK_NULL_HANDLE
        && info.cloud_far_shadow != VK_NULL_HANDLE && info.cloud_map != VK_NULL_HANDLE
        && info.cloud_noise_raygen.deviceAddress != 0 && info.cloud_shadow_raygen.deviceAddress != 0;
}

// Whether the frame makes the cloud map, which the sky constants launch
// beside (record_cloud_map).
bool cloud_map_recorded(const WorldRtFrameGraphRecordInfo& info) {
    return clouds_recordable(info) && info.clouds;
}

// The clouds' first passes (frame/world_rt_clouds.h, shaders/world_rt.rgen):
// the noise once, then each frame with clouds the cloud map, and the sky
// constants beside it. The images stay in GENERAL; the trace samples them.
void record_cloud_map(const WorldRtFrameGraphRecordInfo& info) {
    constexpr auto ray_stage = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    if (!clouds_recordable(info)) {
        return;
    }
    if (info.cloud_noise_pending) {
        constexpr auto sample_stages =
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        const std::array barriers{
            image_barrier(info.cloud_noise, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            image_barrier(info.cloud_high_noise, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, ray_stage | VK_PIPELINE_STAGE_2_BLIT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                0, kWorldRtCloudHighNoiseMips),
            image_barrier(info.cloud_shadow, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            image_barrier(info.cloud_far_shadow, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            image_barrier(info.cloud_map, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)};
        image_barriers(info.command_buffer, barriers);
        info.cmd_trace_rays(info.command_buffer, &info.cloud_noise_raygen, &kNoShaders,
            &kNoShaders, &info.shader_table.callable,
            kWorldRtCloudNoiseSize, kWorldRtCloudNoiseSize, kWorldRtCloudNoiseSize);
        info.cmd_trace_rays(info.command_buffer, &info.cloud_noise_raygen, &kNoShaders,
            &kNoShaders, &info.shader_table.callable,
            kWorldRtCloudHighNoiseSize, kWorldRtCloudHighNoiseSize, 1);
        const std::array high_mip0{image_barrier(info.cloud_high_noise, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_GENERAL, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, 0, 1)};
        image_barriers(info.command_buffer, high_mip0);
        std::int32_t mip_size = static_cast<std::int32_t>(kWorldRtCloudHighNoiseSize);
        for (std::uint32_t level = 1; level < kWorldRtCloudHighNoiseMips; ++level) {
            const std::int32_t next_size = std::max(mip_size / 2, 1);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
            blit.srcOffsets[1] = {mip_size, mip_size, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
            blit.dstOffsets[1] = {next_size, next_size, 1};
            vkCmdBlitImage(info.command_buffer, info.cloud_high_noise, VK_IMAGE_LAYOUT_GENERAL,
                info.cloud_high_noise, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
            const std::array step_barrier{image_barrier(info.cloud_high_noise, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, level, 1)};
            image_barriers(info.command_buffer, step_barrier);
            mip_size = next_size;
        }
        const std::array made{
            image_barrier(info.cloud_noise, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, sample_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
            image_barrier(info.cloud_high_noise, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                ray_stage | VK_PIPELINE_STAGE_2_BLIT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                sample_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0, kWorldRtCloudHighNoiseMips)};
        image_barriers(info.command_buffer, made);
    }
    if (!info.clouds) {
        return;
    }
    // The cloud map, after the earlier frames' rays read it: the shadow
    // raygen launched one texel deep. The sky constants' one thread runs
    // beside it, within the same two barriers, which hold the constants' own
    // dependencies too: the map reads the clouds' parameters and the noise
    // alone (world_rt.rgen, cloudMakeMap), the constants' raygen neither
    // (SKY_CONSTANTS), so neither waits for the other. A barrier between them
    // would drain the GPU between the two launches (on NVIDIA, whatever its
    // stages).
    const std::size_t constants = info.sky_constants_raygen.deviceAddress != 0 ? 1 : 0;
    const bool quad_builds =
        info.quad_blas_builds != nullptr && world_rt_quad_blas_builds_pending(*info.quad_blas_builds);
    const bool quad_copied = quad_builds
        && record_world_rt_quad_blas_copies(*info.quad_blas_builds, info.command_buffer);
    std::array<VkMemoryBarrier2, 2> before_memory{};
    std::size_t before_memory_count = 0;
    if (constants != 0) {
        before_memory[before_memory_count++] = kSkyConstantsRead;
    }
    if (quad_copied) {
        before_memory[before_memory_count++] = kWorldRtQuadBlasCopied;
    }
    const std::array before{image_barrier(info.cloud_map, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
        ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)};
    image_barriers(info.command_buffer, before, std::span(before_memory.data(), before_memory_count));
    if (quad_builds) {
        const device::GpuLabel label(info.command_buffer, "Scene: entity and particle BLAS");
        record_world_rt_quad_blas_builds_beside(*info.quad_blas_builds, info.command_buffer);
    }
    if (constants != 0) {
        const device::GpuLabel label(info.command_buffer, "Sky: constants");
        launch_sky_constants(info);
    }
    // Whole, or the frame's part of its rows (plan_world_rt_cloud_shadow).
    if (info.cloud_shadow_parts.cumulus) {
        info.cmd_trace_rays(info.command_buffer, &info.cloud_shadow_raygen, &kNoShaders,
            &kNoShaders, &info.shader_table.callable, kWorldRtCloudMapSize,
            kWorldRtCloudMapSize / info.cloud_shadow_parts.map, 1);
    }
    std::array<VkMemoryBarrier2, 2> after_memory{};
    std::size_t after_memory_count = 0;
    if (constants != 0) {
        after_memory[after_memory_count++] = kSkyConstantsWritten;
    }
    if (quad_builds) {
        after_memory[after_memory_count++] = kWorldRtQuadBlasBuilt;
    }
    const std::array after{image_barrier(info.cloud_map, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
        ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)};
    image_barriers(info.command_buffer, after, std::span(after_memory.data(), after_memory_count));
}

// Each frame with clouds, the optical depth toward the sun or moon over the
// shadow volume and far shadow map, whole or the frame's part of them
// (plan_world_rt_cloud_shadow), after the earlier frames' rays read them.
// Both follow the camera a texel at a time, and are made whole when they
// move: a texel left from an earlier frame, read where the camera has since
// moved them, would put the clouds' shade and their shadows a texel (100 m,
// 512 m) off for a frame, which flickers as the camera crosses a texel's
// edge.
void record_cloud_shadow(const WorldRtFrameGraphRecordInfo& info) {
    constexpr auto ray_stage = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    if (!clouds_recordable(info) || !info.clouds) {
        return;
    }
    const std::array before{
        image_barrier(info.cloud_shadow, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
        image_barrier(info.cloud_far_shadow, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)};
    image_barriers(info.command_buffer, before);
    const std::uint32_t volume_parts = info.cloud_shadow_parts.volume;
    info.cmd_trace_rays(info.command_buffer, &info.cloud_shadow_raygen, &kNoShaders,
        &kNoShaders, &info.shader_table.callable,
        kWorldRtCloudShadowSize, kWorldRtCloudShadowSlices, kWorldRtCloudShadowSize / volume_parts);
    // The far map and the ground's beside it: the same raygen, launched one
    // texel high; for a part of the far map, as deep as its part's rows or the
    // ground's map, whichever is deeper.
    const std::uint32_t far_rows = info.cloud_shadow_parts.far > 1
        ? std::max(kWorldRtCloudFarShadowSize / kWorldRtCloudShadowParts, kWorldRtCloudGroundShadowSize)
        : kWorldRtCloudFarShadowSize;
    info.cmd_trace_rays(info.command_buffer, &info.cloud_shadow_raygen, &kNoShaders,
        &kNoShaders, &info.shader_table.callable,
        kWorldRtCloudFarShadowSize + kWorldRtCloudGroundShadowSize, 1, far_rows);
    const std::array after{
        image_barrier(info.cloud_shadow, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
        image_barrier(info.cloud_far_shadow, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)};
    image_barriers(info.command_buffer, after);
}

// The sky's map (frame/world_rt_clouds.h, shaders/world_rt.rgen CLOUD_ENV),
// the frame's part of its columns, clouds or not (plan_world_rt_cloud_shadow;
// the clouds' parameters say which): after the clouds' shadow and the
// earlier frames' reads, before this frame's rays, which read it. Made whole
// with the noise the first time and whenever the camera has no frame
// before, whose position the other parts would look out from
// (shaders/rtxpt/minecraft_clouds.hlsli, CloudEnvironment). The frame's
// TLAS builds run beside it.
void record_cloud_environment(const WorldRtFrameGraphRecordInfo& info) {
    constexpr auto ray_stage = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    if (info.cloud_environment == VK_NULL_HANDLE || info.cloud_environment_height == VK_NULL_HANDLE
        || info.cloud_environment_raygen.deviceAddress == 0) {
        return;
    }
    // Frames without clouds skip record_cloud_map; finish any pending quad BLAS
    // builds before recording TLAS builds beside the sky's map.
    if (info.quad_blas_builds != nullptr && world_rt_quad_blas_builds_pending(*info.quad_blas_builds)) {
        const device::GpuLabel label(info.command_buffer, "Scene: entity and particle BLAS");
        record_world_rt_quad_blas_builds(*info.quad_blas_builds, info.command_buffer);
    }
    const std::uint32_t parts = info.cloud_noise_pending || !info.camera_history ? 1 : info.cloud_shadow_parts.environment;
    const VkImageLayout old_layout = info.cloud_noise_pending ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
    const VkAccessFlags2 old_access = info.cloud_noise_pending ? 0 : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    const std::array before{
        image_barrier(info.cloud_environment, old_layout, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, old_access, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
        image_barrier(info.cloud_environment_height, old_layout, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, old_access, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)};
    image_barriers(info.command_buffer, before);
    // The frame's TLAS builds, within the map's two barriers; the barrier
    // after it holds their readers too (the particle light's shadow rays,
    // world_rt_shadow_glass.rcall, RTXPT's passes and the overlay). The
    // map's rays meet neither structure (CLOUD_ENV traces no ray, calls no
    // callable and loads no TLAS) and the builds touch nothing the map reads
    // or writes, so neither waits for the other; a barrier between them would
    // drain the GPU (on NVIDIA, whatever its stages). Recorded first, so that
    // should the driver drain between a build's own passes, at least the last
    // of them runs beside the map, a long launch that leaves most of the GPU
    // idle (0.35 ms at 5% occupancy, 12-10).
    const std::size_t builds = info.tlas_builds != nullptr && world_rt_tlas_builds_pending(*info.tlas_builds) ? 1 : 0;
    if (builds != 0) {
        const device::GpuLabel label(info.command_buffer, "Scene: TLAS");
        record_world_rt_tlas_builds_beside(*info.tlas_builds, info.command_buffer);
    }
    info.cmd_trace_rays(info.command_buffer, &info.cloud_environment_raygen, &kNoShaders,
        &kNoShaders, &info.shader_table.callable,
        kWorldRtCloudEnvironmentWidth / parts * kWorldRtCloudEnvironmentHeight * kWorldRtCloudEnvironmentLanes, 1, 1);
    const std::array after{
        image_barrier(info.cloud_environment, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
        image_barrier(info.cloud_environment_height, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)};
    image_barriers(info.command_buffer, after, std::span(&kWorldRtTlasBuilt, builds));
}

// The trace's pipeline, its sets and its push constants.
void bind_trace(const WorldRtFrameGraphRecordInfo& info) {
    vkCmdBindPipeline(info.command_buffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, info.pipeline);
    const std::array<VkDescriptorSet, 2> sets{info.descriptor_set, info.texture_set};
    vkCmdBindDescriptorSets(info.command_buffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
        info.pipeline_layout, 0, static_cast<std::uint32_t>(sets.size()), sets.data(), 0, nullptr);
    vkCmdPushConstants(info.command_buffer, info.pipeline_layout, info.push_constant_stages,
        0, info.push_constants_size, info.push_constants);
}

void stamp(const WorldRtFrameGraphRecordInfo& info, std::uint32_t query) {
    if (info.trace_timestamps.pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(info.command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            info.trace_timestamps.pool, query);
    }
}

// The frame's sky constants alone, behind their own barriers, on a frame
// without the cloud map to launch them beside (record_cloud_map).
void record_sky_constants(const WorldRtFrameGraphRecordInfo& info) {
    if (info.sky_constants_raygen.deviceAddress == 0) {
        return;
    }
    VkDependencyInfo before{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    before.memoryBarrierCount = 1;
    before.pMemoryBarriers = &kSkyConstantsRead;
    vkCmdPipelineBarrier2(info.command_buffer, &before);
    launch_sky_constants(info);
    VkDependencyInfo after{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    after.memoryBarrierCount = 1;
    after.pMemoryBarriers = &kSkyConstantsWritten;
    vkCmdPipelineBarrier2(info.command_buffer, &after);
}

// The clouds' volumes before every ray that reads them, each stamped as it
// ends: the cloud map, the shadows and the sky's map.
// The light at each particle sheet (shaders/world_rt.rgen, PARTICLE_LIGHT),
// a thread a sheet, which the trace or RTXPT's sheets pass reads where the
// camera sees it. False, and nothing recorded, for a frame without sheets.
bool record_particle_light(const WorldRtFrameGraphRecordInfo& info) {
    if (info.particle_sheets == 0 || info.particle_light.deviceAddress == 0) {
        return false;
    }
    info.cmd_trace_rays(info.command_buffer, &info.particle_light, &kNoShaders,
        &kNoShaders, &info.shader_table.callable, info.particle_sheets, 1, 1);
    VkMemoryBarrier2 lit{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    lit.srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    lit.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    lit.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    lit.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &lit;
    vkCmdPipelineBarrier2(info.command_buffer, &dependency);
    return true;
}

void record_clouds(const WorldRtFrameGraphRecordInfo& info) {
    // As profilers name them (device/gpu_labels.h).
    device::GpuLabelSequence labels(info.command_buffer);
    labels.next("Clouds: map");
    record_cloud_map(info);
    stamp(info, info.trace_timestamps.cloud_map_end_query);
    labels.next("Clouds: shadow");
    record_cloud_shadow(info);
    stamp(info, info.trace_timestamps.cloud_shadow_end_query);
    labels.next("Clouds: sky map");
    record_cloud_environment(info);
    stamp(info, info.trace_timestamps.clouds_end_query);
}

// At High cloud quality the view lays a quarter of the render's pixels,
// marched by twos in a compute pass (WorldRtCloudMarch), where the view's
// images and the march's pipeline are made and the view holds the render.
bool cloud_view_quarter(const WorldRtFrameGraphRecordInfo& info) {
    const WorldRtCloudViewImages& view = info.cloud_view;
    return view.quarter && view.samples != VK_NULL_HANDLE && view.sample_depths != VK_NULL_HANDLE
        && view.history != VK_NULL_HANDLE && view.history_depths != VK_NULL_HANDLE
        && view.resolved != VK_NULL_HANDLE && view.resolved_depths != VK_NULL_HANDLE
        && info.cloud_march_pipeline != VK_NULL_HANDLE && info.cloud_march_pipeline_layout != VK_NULL_HANDLE
        && info.radiance.width <= kWorldRtCloudViewWidth && info.radiance.height <= kWorldRtCloudViewHeight;
}

// What the camera sees before the paths' first hits (shaders/world_rt.rgen,
// OVERLAY), over the radiance the paths left: one launch over every render
// pixel, which marches each one's clouds and lays everything. At High cloud
// quality the frame's paths have marched one pixel of each 2 x 2 block
// beside SHaRC's training (world_rt_cloud_march), and the launch over every
// pixel lays them through the clouds' view, whose next state it writes, to
// be the next frame's history. First its barrier, after the paths' writes
// and the earlier frame's overlay's, and its clouds' stamp
// (overlay_clouds_end_query); then, after what the caller records beside
// it, the launch.
void record_overlay_barrier(const WorldRtFrameGraphRecordInfo& info) {
    constexpr auto ray_stage = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    constexpr auto compute_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const WorldRtCloudViewImages& view = info.cloud_view;
    const bool quarter = cloud_view_quarter(info);
    // The paths' writes, the march's samples among them, before the launch
    // reads them and writes over the radiance; and the paths' reads, before
    // the compute work recorded beside the launch writes what they read
    // (RTXPT's next sky cube: rtxpt/rtxpt_frame.h, RtxptFrame::record_sky_cube).
    const VkMemoryBarrier2 traced{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
        ray_stage | compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage | compute_stage,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
    // The view: the next state is rewritten whole, so the last frame's reads
    // need only to finish (the next state was the last frame's history); the
    // history waits for the last frame's writes, and is discarded before any
    // frame laid it out.
    const VkImageLayout history_layout = view.laid_out ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    const std::array view_barriers{
        image_barrier(view.resolved, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ray_stage,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
        image_barrier(view.resolved_depths, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ray_stage,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ray_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
        image_barrier(view.history, history_layout, VK_IMAGE_LAYOUT_GENERAL, ray_stage,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
        image_barrier(view.history_depths, history_layout, VK_IMAGE_LAYOUT_GENERAL, ray_stage,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ray_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)};
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &traced;
    if (quarter) {
        dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(view_barriers.size());
        dependency.pImageMemoryBarriers = view_barriers.data();
    }
    vkCmdPipelineBarrier2(info.command_buffer, &dependency);
    stamp(info, info.trace_timestamps.overlay_clouds_end_query);
}

void record_overlay(const WorldRtFrameGraphRecordInfo& info) {
    const device::GpuLabel label(info.command_buffer, "Clouds: over the view");
    info.cmd_trace_rays(info.command_buffer, &info.overlay_raygen, &kNoShaders,
        &kNoShaders, &info.shader_table.callable, info.radiance.width, info.radiance.height, 1);
}

}  // namespace

WorldRtFrameGraphRecordInfo build_world_rt_frame_graph_frame_record_info(
    const WorldRtFrameGraphFrameInput& input) noexcept {
    if (input.resources == nullptr || input.pipeline_frame == nullptr) {
        return {};
    }
    const auto& resources = *input.resources;
    const auto& pipeline = *input.pipeline_frame;
    WorldRtFrameGraphRecordInfo record{};
    record.command_buffer = input.command_buffer;
    record.command_buffer_already_begun = input.command_buffer_already_begun;
    record.leave_command_buffer_open = input.leave_command_buffer_open;
    record.pipeline = pipeline.pipeline;
    record.pipeline_layout = pipeline.pipeline_layout;
    record.descriptor_set = input.descriptor_set;
    record.texture_set = input.texture_set;
    record.cmd_trace_rays = input.cmd_trace_rays;
    record.trace_timestamps = input.trace_timestamps;
    record.shader_table =
        WorldRtFrameGraphShaderTable{.callable = pipeline.sbt_callable};
    record.radiance = graph_image(resources.radiance);
    record.storage_images_initialized = resources.storage_images_initialized;
    record.linear_depth = graph_image(resources.linear_depth);
    record.diffuse_albedo = graph_image(resources.diffuse_albedo);
    record.normal_roughness = graph_image(resources.normal_roughness);
    record.motion_vector = graph_image(resources.motion_vector);
    record.specular_albedo = graph_image(resources.specular_albedo);
    record.specular_hit_distance = graph_image(resources.specular_hit_distance);
    record.transparency = graph_image(resources.transparency);
    record.particle_sheets = input.particle_sheets;
    record.particle_light = pipeline.sbt_particle_light;
    record.cloud_noise = input.cloud_noise;
    record.cloud_high_noise = input.cloud_high_noise;
    record.cloud_shadow = input.cloud_shadow;
    record.cloud_far_shadow = input.cloud_far_shadow;
    record.cloud_map = input.cloud_map;
    record.cloud_noise_pending = input.cloud_noise_pending;
    record.camera_history = input.camera_history;
    record.clouds = input.clouds;
    record.cloud_shadow_parts = input.cloud_shadow_parts;
    record.cloud_noise_raygen = pipeline.sbt_cloud_noise;
    record.cloud_shadow_raygen = pipeline.sbt_cloud_shadow;
    record.cloud_environment = input.cloud_environment;
    record.cloud_environment_height = input.cloud_environment_height;
    record.cloud_environment_raygen = pipeline.sbt_cloud_environment;
    record.quad_blas_builds = input.quad_blas_builds;
    record.tlas_builds = input.tlas_builds;
    record.overlay_raygen = pipeline.sbt_overlay;
    record.cloud_view = input.cloud_view;
    record.cloud_march_pipeline = pipeline.cloud_march_pipeline;
    record.cloud_march_pipeline_layout = pipeline.cloud_march_pipeline_layout;
    record.sky_constants_raygen = pipeline.sbt_sky_constants;
    record.push_constants = input.push_constants;
    record.push_constants_size = input.push_constants_size;
    record.push_constant_stages = input.push_constant_stages;
    return record;
}

namespace {

bool trace_recordable(const WorldRtFrameGraphRecordInfo& info) {
    return info.command_buffer != VK_NULL_HANDLE && info.pipeline != VK_NULL_HANDLE
        && info.pipeline_layout != VK_NULL_HANDLE && info.descriptor_set != VK_NULL_HANDLE
        && info.cmd_trace_rays != nullptr && info.push_constants != nullptr && info.push_constants_size != 0
        && info.push_constant_stages != 0;
}

}  // namespace

bool world_rt_overlay_recordable(const WorldRtFrameGraphRecordInfo& info) noexcept {
    return trace_recordable(info) && info.overlay_raygen.deviceAddress != 0;
}

WorldRtCloudMarch world_rt_cloud_march(const WorldRtFrameGraphRecordInfo& info) noexcept {
    constexpr auto ray_stage = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    constexpr auto compute_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (!world_rt_overlay_recordable(info) || !cloud_view_quarter(info)) {
        return {};
    }
    WorldRtCloudMarch march{};
    march.pipeline = info.cloud_march_pipeline;
    march.layout = info.cloud_march_pipeline_layout;
    march.set = info.descriptor_set;
    march.push_constants = info.push_constants;
    march.push_constants_size = sizeof(WorldRtPushConstants);
    // Over the render's blocks by twos.
    march.groups[0] = ((info.radiance.width + 1) / 2 + 7) / 8;
    march.groups[1] = ((info.radiance.height + 1) / 2 + 7) / 8;
    march.barriers = {
        image_barrier(info.cloud_view.samples, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ray_stage,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT, compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
        image_barrier(info.cloud_view.sample_depths, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ray_stage,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT, compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)};
    return march;
}

bool record_world_rt_clouds(const WorldRtFrameGraphRecordInfo& info) noexcept {
    if (!trace_recordable(info)) {
        return false;
    }
    bind_trace(info);
    stamp(info, info.trace_timestamps.begin_query);
    if (!cloud_map_recorded(info)) {
        const device::GpuLabel label(info.command_buffer, "Sky: constants");
        record_sky_constants(info);
    }
    record_clouds(info);
    return true;
}

bool record_world_rt_overlay_barrier(const WorldRtFrameGraphRecordInfo& info) noexcept {
    if (!world_rt_overlay_recordable(info)) {
        return false;
    }
    record_overlay_barrier(info);
    return true;
}

void record_world_rt_overlay(const WorldRtFrameGraphRecordInfo& info) noexcept {
    if (!world_rt_overlay_recordable(info)) {
        return;
    }
    bind_trace(info);
    record_overlay(info);
}

bool record_world_rt_particle_light(const WorldRtFrameGraphRecordInfo& info) noexcept {
    if (!trace_recordable(info)) {
        return false;
    }
    bind_trace(info);
    const device::GpuLabel label(info.command_buffer, "Particles: light");
    return record_particle_light(info);
}

}  // namespace renderer::frame
