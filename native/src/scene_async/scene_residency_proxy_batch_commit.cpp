#include "scene_async/scene_residency_proxy_batch_internal.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <utility>
#include <vector>

#include "scene/section_proxy_resources.h"

namespace renderer::scene_async {
namespace {

std::atomic<std::uint64_t> g_build_gpu_micros{0};
std::atomic<std::uint64_t> g_upload_gpu_micros{0};

}  // namespace

std::uint64_t scene_residency_build_gpu_micros() {
    return g_build_gpu_micros.load(std::memory_order_relaxed);
}

std::uint64_t scene_residency_upload_gpu_micros() {
    return g_upload_gpu_micros.load(std::memory_order_relaxed);
}

}  // namespace renderer::scene_async

namespace renderer::scene_async::detail {
namespace {

std::uint64_t elapsed_micros(const std::chrono::steady_clock::time_point started) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started)
            .count());
}

renderer::scene::SectionProxyBuiltResources built_resources_for(
    const PreparedProxyBuild& proxy,
    const std::uint64_t build_gpu_micros,
    const std::uint64_t upload_gpu_micros) {
    renderer::scene::SectionProxyBuiltResources resources{
        renderer::scene::SectionProxyBlasResources{
            proxy.resources.blas,
            proxy.resources.blas_storage.buffer,
            proxy.resources.blas_storage.memory,
            proxy.resources.blas_storage.size,
            proxy.resources.blas_address,
            proxy.resources.vertex.device.buffer,
            proxy.resources.vertex.device.memory,
            proxy.resources.vertex.device.size,
            build_gpu_micros,
            upload_gpu_micros,
            static_cast<std::uint64_t>(proxy.resources.scratch_bytes),
            static_cast<int>(proxy.primitive_count),
            proxy.resources.blas_storage.allocation_size,
            proxy.resources.vertex.device.allocation_size},
        renderer::scene::SectionProxyHitDataResources{
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            0,
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            0,
            0,
            static_cast<int>(proxy.payload.materials.size()),
            static_cast<int>(proxy.payload.uvs.size())}};
    resources.blas.hit_blob_address =
        proxy.triangles.vertexData.deviceAddress
        + renderer::scene::section_hit_blob_offset(
            proxy.payload.triangle_vertices.size() * sizeof(float));
    resources.blas.hit_blob = proxy.payload.hit_blob.layout;
    resources.blas.micromap = proxy.resources.micromap;
    resources.blas.micromap_buffer = proxy.resources.micromap_storage.buffer;
    resources.blas.micromap_memory = proxy.resources.micromap_storage.memory;
    resources.blas.micromap_size = proxy.resources.micromap_storage.size;
    resources.blas.micromap_allocation_size = proxy.resources.micromap_storage.allocation_size;
    if (proxy.opacity_offset != 0) {
        renderer::scene::SectionOpacityReference& opacity = resources.blas.opacity;
        const std::vector<VkMicromapUsageEXT>& usage = proxy.payload.opacity.reference_usage;
        if (usage.size() > opacity.usage.size()) {
            throw std::logic_error("scene residency micromap usage has more levels than a section's micromap takes");
        }
        opacity.indices = proxy.opacity.indexBuffer.deviceAddress;
        opacity.micromap = proxy.resources.micromap;
        std::copy(usage.begin(), usage.end(), opacity.usage.begin());
        opacity.usage_count = proxy.resources.micromap != VK_NULL_HANDLE ? static_cast<std::uint32_t>(usage.size()) : 0u;
    }
    return resources;
}

renderer::scene::PreparedSectionProxyResourceCommit prepare_publication(
    PreparedProxyBuild& proxy,
    const std::uint64_t build_gpu_micros,
    const std::uint64_t upload_gpu_micros) {
    if (proxy.slot == nullptr) {
        throw std::logic_error("scene residency proxy publication slot is null");
    }
    return renderer::scene::prepare_section_proxy_resource_commit(
        *proxy.slot,
        built_resources_for(proxy, build_gpu_micros, upload_gpu_micros),
        proxy.slot->generation,
        proxy.slot->last_use_generation);
}

}  // namespace

void wait_submitted_proxy_batch(
    renderer::device::GpuRuntimeContext& runtime,
    SubmittedProxyBuildBatch& batch) {
    renderer::device::wait_timeline_semaphore(
        runtime,
        batch.timeline,
        batch.timeline_signal_value,
        "vkWaitSemaphores scene residency pooled multi-batch");
}

void commit_submitted_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SubmittedProxyBuildBatch& batch,
    std::vector<std::uint64_t>& build_micros) {
    const std::uint64_t upload_gpu_micros =
        renderer::device::collect_gpu_timestamp_scope(
            runtime,
            batch.upload_scope,
            "scene-residency-proxy-upload-pooled-multi-batch");
    const std::uint64_t build_gpu_micros =
        renderer::device::collect_gpu_timestamp_scope(
            runtime,
            batch.build_scope,
            "scene-residency-proxy-blas-pooled-multi-build");
    g_build_gpu_micros.fetch_add(build_gpu_micros, std::memory_order_relaxed);
    g_upload_gpu_micros.fetch_add(upload_gpu_micros, std::memory_order_relaxed);
    const std::uint64_t count =
        static_cast<std::uint64_t>(std::max<std::size_t>(1, batch.prepared.size()));
    const std::uint64_t per_proxy_upload_micros = upload_gpu_micros / count;
    const std::uint64_t per_proxy_build_micros = build_gpu_micros / count;
    const std::uint64_t per_proxy_cpu_micros = elapsed_micros(batch.started) / count;

    std::vector<renderer::scene::PreparedSectionProxyResourceCommit> publications;
    publications.reserve(batch.prepared.size());
    for (PreparedProxyBuild& proxy : batch.prepared) {
        VkAccelerationStructureDeviceAddressInfoKHR address_info{};
        address_info.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        address_info.accelerationStructure = proxy.resources.blas;
        proxy.resources.blas_address =
            config.get_acceleration_structure_device_address(
                config.device,
                &address_info);
        if (proxy.resources.blas_address == 0) {
            throw std::runtime_error("scene-residency-proxy-blas-address-missing");
        }
        publications.push_back(prepare_publication(
            proxy,
            per_proxy_build_micros,
            per_proxy_upload_micros));
    }

    const std::size_t old_build_micros_size = build_micros.size();
    build_micros.resize(
        old_build_micros_size + batch.prepared.size(),
        per_proxy_cpu_micros);
    batch.pool_lease.release_completed(runtime);

    for (std::size_t index = 0; index < batch.prepared.size(); ++index) {
        PreparedProxyBuild& proxy = batch.prepared[index];
        std::uint64_t committed_generation = 0;
        std::uint64_t committed_access_generation = 0;
        renderer::scene::commit_prepared_section_proxy_resources(
            *proxy.slot,
            std::move(publications[index]),
            committed_generation,
            committed_access_generation);
        renderer::scene::release_native_section_proxy_cpu_build_payload(*proxy.slot);
        proxy.resources.blas = VK_NULL_HANDLE;
        proxy.resources.blas_storage = {};
        proxy.resources.micromap = VK_NULL_HANDLE;
        proxy.resources.micromap_storage = {};
        proxy.resources.vertex.device = {};
        proxy.resources.vertex = {};
    }
}

void destroy_submitted_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SubmittedProxyBuildBatch& batch) {
    if (batch.pool_lease.valid()) {
        batch.pool_lease.release_completed(runtime);
    }
    renderer::device::destroy_gpu_timestamp_scope(runtime, batch.upload_scope);
    renderer::device::destroy_gpu_timestamp_scope(runtime, batch.build_scope);
    destroy_prepared_proxy_resources(
        runtime,
        config.destroy_context,
        batch.prepared);
}

}  // namespace renderer::scene_async::detail
