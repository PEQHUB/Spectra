#include "scene_residency_proxy_batch_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <sstream>
#include <stdexcept>

namespace renderer::scene_async::detail {
namespace {

void log_proxy_batch_submit_failure(
    const SceneResidencyGpuLaneConfig& config,
    const SubmittedProxyBuildBatch& batch,
    const std::uint64_t signal_value,
    const char* stage,
    const char* detail) {
    if (config.log_line == nullptr) {
        return;
    }
    const SceneResidencyProxyBatchCostTelemetry cost = cost_telemetry_for(batch);
    std::ostringstream message;
    message << "NATIVE_SCENE_RESIDENCY_SUBMIT_FAILURE"
            << " stage=" << (stage == nullptr ? "unknown" : stage)
            << " signal=" << signal_value
            << " slots=" << cost.slot_count
            << " primitives=" << cost.primitive_count
            << " vertexUploadBytes=" << cost.vertex_upload_bytes
            << " blasStorageBytes=" << cost.blas_storage_bytes
            << " scratchBytes=" << cost.scratch_bytes
            << " detail=" << (detail == nullptr ? "unknown" : detail);
    config.log_line(config.callback_user, message.str().c_str());
}

void record_proxy_upload_copies(
    const VkCommandBuffer command_buffer,
    const renderer::device::BufferResource& staging,
    const renderer::device::BufferResource& scratch,
    const std::vector<PreparedProxyBuild>& prepared) {
    for (const PreparedProxyBuild& proxy : prepared) {
        VkBufferCopy copy{};
        copy.srcOffset = proxy.resources.vertex.staging_offset;
        copy.dstOffset = 0;
        copy.size = proxy.resources.vertex.size;
        vkCmdCopyBuffer(
            command_buffer,
            staging.buffer,
            proxy.resources.vertex.device.buffer,
            1,
            &copy);
        if (proxy.micromap_data_offset != 0) {
            const std::array<VkBufferCopy, 2> micromap{
                VkBufferCopy{proxy.resources.vertex.staging_offset + proxy.micromap_data_offset,
                    proxy.micromap_data_scratch_offset, static_cast<VkDeviceSize>(proxy.payload.opacity.data.size())},
                VkBufferCopy{proxy.resources.vertex.staging_offset + proxy.micromap_triangles_offset,
                    proxy.micromap_triangles_scratch_offset,
                    static_cast<VkDeviceSize>(proxy.payload.opacity.triangles.size() * sizeof(VkMicromapTriangleEXT))}};
            vkCmdCopyBuffer(command_buffer, staging.buffer, scratch.buffer, 2, micromap.data());
        }
    }
}

void record_vertex_upload_barriers(
    const VkCommandBuffer command_buffer,
    const renderer::device::BufferResource& scratch,
    const std::vector<PreparedProxyBuild>& prepared) {
    std::vector<VkBufferMemoryBarrier> barriers;
    barriers.reserve(prepared.size() + 1u);
    for (const PreparedProxyBuild& proxy : prepared) {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = proxy.resources.vertex.device.buffer;
        barrier.offset = 0;
        barrier.size = proxy.resources.vertex.size;
        barriers.push_back(barrier);
    }
    // The micromaps' inputs copied into scratch, which their builds read,
    // and the builds write as scratch around them.
    const bool opacity_copied = std::any_of(prepared.begin(), prepared.end(),
        [](const PreparedProxyBuild& proxy) { return proxy.micromap_data_offset != 0; });
    VkBufferMemoryBarrier opacity{};
    opacity.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    opacity.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    opacity.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
        | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    opacity.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    opacity.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    opacity.buffer = scratch.buffer;
    opacity.offset = 0;
    opacity.size = VK_WHOLE_SIZE;
    if (opacity_copied) {
        barriers.push_back(opacity);
    }
    vkCmdPipelineBarrier(
        command_buffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        0,
        0,
        nullptr,
        static_cast<std::uint32_t>(barriers.size()),
        barriers.data(),
        0,
        nullptr);
}

// The sections' micromaps, from the inputs the copies left in scratch,
// ahead of the BLAS builds that read them.
void record_micromap_builds(
    const SceneResidencyGpuLaneConfig& config,
    const VkCommandBuffer command_buffer,
    const std::vector<PreparedProxyBuild>& prepared) {
    std::vector<VkMicromapBuildInfoEXT> builds;
    for (const PreparedProxyBuild& proxy : prepared) {
        if (proxy.micromap_data_offset != 0) {
            builds.push_back(proxy.micromap_build);
        }
    }
    if (builds.empty()) {
        return;
    }
    VkMemoryBarrier2 inputs{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    inputs.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    inputs.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    inputs.dstStageMask = VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT;
    inputs.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_MICROMAP_READ_BIT_EXT
        | VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT;
    VkDependencyInfo before{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    before.memoryBarrierCount = 1;
    before.pMemoryBarriers = &inputs;
    vkCmdPipelineBarrier2(command_buffer, &before);
    config.cmd_build_micromaps(command_buffer, static_cast<std::uint32_t>(builds.size()), builds.data());
    VkMemoryBarrier2 built{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    built.srcStageMask = VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT;
    built.srcAccessMask = VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT;
    built.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    built.dstAccessMask = VK_ACCESS_2_MICROMAP_READ_BIT_EXT;
    VkDependencyInfo after{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    after.memoryBarrierCount = 1;
    after.pMemoryBarriers = &built;
    vkCmdPipelineBarrier2(command_buffer, &after);
}

void record_final_visibility_barrier(const VkCommandBuffer command_buffer) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask =
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(
        command_buffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
            | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        0,
        1,
        &barrier,
        0,
        nullptr,
        0,
        nullptr);
}

}  // namespace

SceneResidencyProxyBatchCostTelemetry cost_telemetry_for(
    const SubmittedProxyBuildBatch& batch) {
    SceneResidencyProxyBatchCostTelemetry cost{};
    cost.slot_count = static_cast<std::uint64_t>(batch.prepared.size());
    cost.timeline_signal_value = batch.timeline_signal_value;
    for (const PreparedProxyBuild& proxy : batch.prepared) {
        cost.primitive_count += proxy.primitive_count;
        cost.vertex_upload_bytes +=
            static_cast<std::uint64_t>(proxy.resources.vertex.size);
        cost.blas_storage_bytes +=
            static_cast<std::uint64_t>(proxy.resources.blas_storage.allocation_size);
        cost.scratch_bytes +=
            static_cast<std::uint64_t>(proxy.resources.scratch_bytes);
    }
    return cost;
}

SubmittedProxyBuildBatch submit_prepared_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyGpuPool& gpu_pool,
    const renderer::device::TimelineSemaphore& timeline,
    const std::uint64_t signal_value,
    std::vector<PreparedProxyBuild> prepared,
    const std::chrono::steady_clock::time_point started,
    const renderer::device::TimelineWait textures) {
    SubmittedProxyBuildBatch batch{};
    batch.prepared = std::move(prepared);
    batch.timeline = timeline;
    batch.timeline_signal_value = signal_value;
    batch.started = started;
    try {
        const auto arena_started = std::chrono::steady_clock::now();
        (void)prepare_proxy_batch_arena(
            config,
            runtime,
            gpu_pool,
            batch.prepared,
            batch.pool_lease);
        add_proxy_batch_arena_micros(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - arena_started).count()));
        const VkCommandBuffer command_buffer = batch.pool_lease.command_buffer();
        batch.upload_scope = renderer::device::begin_gpu_timestamp_scope(
            runtime,
            command_buffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
        record_proxy_upload_copies(
            command_buffer,
            batch.pool_lease.staging_buffer(),
            batch.pool_lease.scratch_buffer(),
            batch.prepared);
        renderer::device::end_gpu_timestamp_scope(
            command_buffer,
            batch.upload_scope,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
        record_vertex_upload_barriers(command_buffer, batch.pool_lease.scratch_buffer(), batch.prepared);
        record_micromap_builds(config, command_buffer, batch.prepared);

        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> build_infos;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> range_ptrs;
        build_infos.reserve(batch.prepared.size());
        range_ptrs.reserve(batch.prepared.size());
        for (PreparedProxyBuild& proxy : batch.prepared) {
            renderer::device::require_acceleration_structure_scratch_address_alignment(
                proxy.build_info.scratchData.deviceAddress,
                config.acceleration_structure_scratch_alignment);
            build_infos.push_back(proxy.build_info);
            range_ptrs.push_back(&proxy.range);
        }

        batch.build_scope = renderer::device::begin_gpu_timestamp_scope(
            runtime,
            command_buffer,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
        config.cmd_build_acceleration_structures(
            command_buffer,
            static_cast<std::uint32_t>(build_infos.size()),
            build_infos.data(),
            range_ptrs.data());
        renderer::device::end_gpu_timestamp_scope(
            command_buffer,
            batch.build_scope,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
        record_final_visibility_barrier(command_buffer);
        // The batch waits for its sections' textures, so a section published
        // after its batch passed samples them whole.
        batch.pool_lease.mark_submitted(batch.timeline, signal_value);
        renderer::device::submit_reusable_command_buffer_timeline(
            runtime,
            command_buffer,
            batch.timeline,
            signal_value,
            "vkQueueSubmit scene residency pooled multi-batch",
            textures);
        return batch;
    } catch (const renderer::device::VulkanDeviceLostError& error) {
        log_proxy_batch_submit_failure(
            config,
            batch,
            signal_value,
            "device-lost",
            error.what());
        batch.pool_lease.abandon();
        throw;
    } catch (const std::exception& error) {
        log_proxy_batch_submit_failure(
            config,
            batch,
            signal_value,
            "exception",
            error.what());
        batch.pool_lease.abandon();
        renderer::device::destroy_gpu_timestamp_scope(runtime, batch.upload_scope);
        renderer::device::destroy_gpu_timestamp_scope(runtime, batch.build_scope);
        destroy_prepared_proxy_resources(
            runtime,
            config.destroy_context,
            batch.prepared);
        throw;
    } catch (...) {
        log_proxy_batch_submit_failure(
            config,
            batch,
            signal_value,
            "unknown-exception",
            "unknown exception");
        batch.pool_lease.abandon();
        renderer::device::destroy_gpu_timestamp_scope(runtime, batch.upload_scope);
        renderer::device::destroy_gpu_timestamp_scope(runtime, batch.build_scope);
        destroy_prepared_proxy_resources(
            runtime,
            config.destroy_context,
            batch.prepared);
        throw;
    }
}

}  // namespace renderer::scene_async::detail
