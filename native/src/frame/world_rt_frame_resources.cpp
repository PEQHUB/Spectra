#include "world_rt_frame_resources.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::frame {

WorldRtFrameResources::WorldRtFrameResources(
    WorldRtFrameResources&& other) noexcept {
    *this = std::move(other);
}

WorldRtFrameResources& WorldRtFrameResources::operator=(
    WorldRtFrameResources&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    radiance = std::exchange(other.radiance, {});
    linear_depth = std::exchange(other.linear_depth, {});
    diffuse_albedo = std::exchange(other.diffuse_albedo, {});
    normal_roughness = std::exchange(other.normal_roughness, {});
    motion_vector = std::exchange(other.motion_vector, {});
    specular_albedo = std::exchange(other.specular_albedo, {});
    specular_hit_distance = std::exchange(other.specular_hit_distance, {});
    specular_motion_vector = std::exchange(other.specular_motion_vector, {});
    transparency = std::exchange(other.transparency, {});
    transparency_motion = std::exchange(other.transparency_motion, {});
    responsivity = std::exchange(other.responsivity, {});
    sheet_tiles = std::exchange(other.sheet_tiles, {});
    sheet_tiles_ready = std::exchange(other.sheet_tiles_ready, false);
    weather_transparency_dirty = std::exchange(other.weather_transparency_dirty, false);
    rr_output = std::exchange(other.rr_output, {});
    camera_history = std::exchange(other.camera_history, {});
    storage_images_initialized =
        std::exchange(other.storage_images_initialized, false);
    return *this;
}

std::array<WorldRtImageResource*, 11> world_rt_frame_images(
    WorldRtFrameResources& frame) noexcept {
    return {&frame.radiance, &frame.linear_depth,
        &frame.diffuse_albedo, &frame.normal_roughness, &frame.motion_vector,
        &frame.specular_albedo, &frame.specular_hit_distance, &frame.transparency,
        &frame.specular_motion_vector, &frame.transparency_motion, &frame.responsivity};
}

std::array<const WorldRtImageResource*, 11> world_rt_frame_images(
    const WorldRtFrameResources& frame) noexcept {
    return {&frame.radiance, &frame.linear_depth,
        &frame.diffuse_albedo, &frame.normal_roughness, &frame.motion_vector,
        &frame.specular_albedo, &frame.specular_hit_distance, &frame.transparency,
        &frame.specular_motion_vector, &frame.transparency_motion, &frame.responsivity};
}

VkDeviceSize world_rt_sheet_tile_bytes(const std::uint32_t width, const std::uint32_t height) noexcept {
    return VkDeviceSize{(width + kWorldRtSheetTileSize - 1) / kWorldRtSheetTileSize}
        * ((height + kWorldRtSheetTileSize - 1) / kWorldRtSheetTileSize) * sizeof(std::uint32_t);
}

WorldRtFrameResources create_world_rt_frame_resources(
    renderer::device::GpuRuntimeContext& context,
    const WorldRtFrameResourceShape& shape) {
    const bool ray_reconstruction = shape.output_width > 0 && shape.output_height > 0;
    // PG §3.4: Ray Reconstruction reads its inputs as sampled images and
    // writes its output as a storage image. RTXPT's trace clears the guides
    // it leaves unwritten (renderer_runtime.cpp, record_rtxpt_frame).
    const VkImageUsageFlags input_usage = ray_reconstruction
        ? kWorldRtRrInputUsage
        : VkImageUsageFlags{VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    WorldRtFrameResources resources{};
    try {
        resources.radiance = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R32G32B32A32_SFLOAT,
            input_usage);
        resources.linear_depth = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R32_SFLOAT,
            input_usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        // RR §3.4.1, §3.4.2: any 3-channel format. RGBA16F, as linear 8-bit
        // channels would merge the darkest quarter of an sRGB texture's
        // levels (sRGB 0-63 into 14) where RTXPT's R11G11B10F keeps them;
        // the diffuse alpha carries the emitter mark (exposure meter).
        resources.diffuse_albedo = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            input_usage);
        // RR §3.4.3: signed normals; RGBA16F is the guide's default.
        resources.normal_roughness = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            input_usage);
        // RR §3.4.6: RG16F or RG32F.
        resources.motion_vector = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R32G32_SFLOAT,
            input_usage);
        resources.specular_albedo = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            input_usage);
        resources.specular_hit_distance = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R16_SFLOAT,
            input_usage);
        // RR §3.4.8: RG16F or RG32F; RG32F, as RTXPT's guides pass stores it.
        resources.specular_motion_vector = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R32G32_SFLOAT,
            input_usage);
        // RGBA32F, like the radiance: the unexposed overlay passes the
        // half-float maximum (65504 cd/m^2) in a bolt's channel and in fog's
        // glow around a low sun.
        resources.transparency = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R32G32B32A32_SFLOAT,
            input_usage);
        resources.transparency_motion = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R32G32_SFLOAT,
            input_usage);
        resources.responsivity = renderer::device::create_storage_image(
            context,
            shape.width,
            shape.height,
            VK_FORMAT_R16_SFLOAT,
            input_usage);
        resources.sheet_tiles = renderer::device::create_buffer(
            context,
            world_rt_sheet_tile_bytes(shape.width, shape.height) + VkDeviceSize{shape.width} * shape.height * 8,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (ray_reconstruction) {
            // RGBA32F, like the radiance, so the unexposed output meets no
            // half-float clamp before the present pass exposes it.
            resources.rr_output = renderer::device::create_storage_image(
                context,
                shape.output_width,
                shape.output_height,
                VK_FORMAT_R32G32B32A32_SFLOAT,
                kWorldRtRrOutputUsage);
        }
        resources.camera_history = renderer::device::create_buffer(
            context,
            shape.camera_history_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    } catch (const renderer::device::VulkanDeviceLostError&) {
        resources = {};
        throw;
    } catch (...) {
        destroy_world_rt_frame_resources(context, resources);
        throw;
    }
    return resources;
}

void destroy_world_rt_frame_resources(
    renderer::device::GpuRuntimeContext& context,
    WorldRtFrameResources& resources) {
    renderer::device::destroy_buffer(context, resources.camera_history);
    renderer::device::destroy_buffer(context, resources.sheet_tiles);
    for (WorldRtImageResource* image : world_rt_frame_images(resources)) {
        renderer::device::destroy_image(context, *image);
    }
    renderer::device::destroy_image(context, resources.rr_output);
    resources = {};
}

void destroy_world_rt_present_trace_resources(
    renderer::device::GpuRuntimeContext& context,
    WorldRtPresentTraceResources& resources) {
    WorldRtFrameResources frame = take_world_rt_present_trace_resources(resources);
    destroy_world_rt_frame_resources(context, frame);
    clear_world_rt_present_trace_resources(resources);
}

WorldRtFrameResources take_world_rt_present_trace_resources(
    WorldRtPresentTraceResources& resources) {
    resources.last_submitted_frame_retire_signal_value = 0;
    resources.active = false;
    return std::exchange(resources.frame, {});
}

void adopt_world_rt_frame_resources(
    WorldRtPresentTraceResources& destination,
    WorldRtFrameResources& source) {
    destination.frame = std::exchange(source, {});
    destination.last_submitted_frame_retire_signal_value = 0;
    destination.active = true;
}

void mark_world_rt_present_trace_resources_submitted(
    WorldRtPresentTraceResources& resources,
    std::uint64_t frame_retire_signal_value) {
    if (frame_retire_signal_value == 0) {
        throw std::invalid_argument("world-rt-frame-resource-retire-signal-missing");
    }
    if (resources.active) {
        resources.last_submitted_frame_retire_signal_value = frame_retire_signal_value;
    }
}

void clear_world_rt_present_trace_resources(
    WorldRtPresentTraceResources& resources) {
    resources = {};
}

}  // namespace renderer::frame
