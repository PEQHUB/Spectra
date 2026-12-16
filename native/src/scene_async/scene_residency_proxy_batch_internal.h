#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_PROXY_BATCH_INTERNAL_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_PROXY_BATCH_INTERNAL_H

#include <chrono>
#include <cstdint>
#include <vector>

#include "../scene/section_proxy_resources.h"
#include "scene_residency_proxy_batch.h"

namespace renderer::scene_async::detail {

struct UploadTarget {
    renderer::device::BufferResource device{};
    VkDeviceSize size = 0;
    VkDeviceSize staging_offset = 0;
};

struct OwnedProxyResources {
    UploadTarget vertex{};
    renderer::device::BufferResource blas_storage{};
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkDeviceAddress blas_address = 0;
    VkDeviceSize scratch_bytes = 0;
    // The BLAS's opacity micromap, which it references while it lives.
    renderer::device::BufferResource micromap_storage{};
    VkMicromapEXT micromap = VK_NULL_HANDLE;
    VkDeviceSize micromap_scratch_bytes = 0;
};

struct PreparedProxyBuild {
    renderer::scene::NativeSectionProxySlot* slot = nullptr;
    renderer::scene::SectionProxyResourcePayload payload{};
    OwnedProxyResources resources{};
    VkAccelerationStructureGeometryTrianglesDataKHR triangles{};
    // The triangles' micromap indices (SectionProxyResourcePayload::opacity):
    // at opacity_offset in the section's staging slice and in its vertex
    // buffer, past the hit records, where the build reads them and a BLAS
    // made of the section's triangles later does (rtxpt/relief_surface.h).
    // 0 when the BLAS has none.
    VkAccelerationStructureTrianglesOpacityMicromapEXT opacity{};
    VkDeviceSize opacity_offset = 0;
    // The micromap's data and triangles, staged after the indices and copied
    // into scratch after the BLAS's own, where its build, ahead of the
    // BLAS's, reads them. Offsets are 0 when the BLAS has no micromap.
    VkMicromapBuildInfoEXT micromap_build{};
    VkDeviceSize micromap_data_offset = 0;
    VkDeviceSize micromap_triangles_offset = 0;
    VkDeviceSize micromap_data_scratch_offset = 0;
    VkDeviceSize micromap_triangles_scratch_offset = 0;
    VkAccelerationStructureGeometryKHR geometry{};
    VkAccelerationStructureBuildGeometryInfoKHR build_info{};
    VkAccelerationStructureBuildRangeInfoKHR range{};
    std::uint32_t vertex_count = 0;
    std::uint32_t primitive_count = 0;
};

struct SubmittedProxyBuildBatch {
    std::vector<PreparedProxyBuild> prepared;
    renderer::device::TimelineSemaphore timeline{};
    std::uint64_t timeline_signal_value = 0;
    SceneResidencyGpuPoolLease pool_lease{};
    renderer::device::GpuTimestampScope upload_scope{};
    renderer::device::GpuTimestampScope build_scope{};
    std::chrono::steady_clock::time_point started{};
};

PreparedProxyBuild prepare_proxy_build(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    renderer::scene::NativeSectionProxySlot& slot,
    renderer::scene::SectionProxyResourcePayload payload);

// The arena's share of SceneResidencyProxyBatchPrepMicros.
void add_proxy_batch_arena_micros(std::uint64_t micros) noexcept;

SceneResidencyGpuArenaPlan prepare_proxy_batch_arena(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyGpuPool& gpu_pool,
    std::vector<PreparedProxyBuild>& prepared,
    SceneResidencyGpuPoolLease& lease);

void destroy_owned_proxy_resources(
    renderer::device::GpuRuntimeContext& runtime,
    const renderer::scene::SectionGpuDestroyContext& destroy_context,
    OwnedProxyResources& resources);

void destroy_prepared_proxy_resources(
    renderer::device::GpuRuntimeContext& runtime,
    const renderer::scene::SectionGpuDestroyContext& destroy_context,
    std::vector<PreparedProxyBuild>& prepared);

SceneResidencyProxyBatchCostTelemetry cost_telemetry_for(
    const SubmittedProxyBuildBatch& batch);

// `textures`: the texture upload the batch's sections draw, which the batch
// waits for before its first command.
SubmittedProxyBuildBatch submit_prepared_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyGpuPool& gpu_pool,
    const renderer::device::TimelineSemaphore& timeline,
    std::uint64_t signal_value,
    std::vector<PreparedProxyBuild> prepared,
    std::chrono::steady_clock::time_point started,
    renderer::device::TimelineWait textures = {});

void wait_submitted_proxy_batch(
    renderer::device::GpuRuntimeContext& runtime,
    SubmittedProxyBuildBatch& batch);

void commit_submitted_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SubmittedProxyBuildBatch& batch,
    std::vector<std::uint64_t>& build_micros);

void destroy_submitted_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SubmittedProxyBuildBatch& batch);

}  // namespace renderer::scene_async::detail

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_PROXY_BATCH_INTERNAL_H
