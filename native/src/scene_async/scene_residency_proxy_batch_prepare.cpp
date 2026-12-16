#include "scene_residency_proxy_batch_internal.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../scene/section_proxy_resources.h"

namespace renderer::scene_async::detail {
namespace {

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw renderer::device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

UploadTarget create_upload_target(
    renderer::device::GpuRuntimeContext& runtime,
    const VkDeviceSize size,
    const VkBufferUsageFlags usage) {
    if (size == 0) {
        throw std::invalid_argument("scene residency upload target is empty");
    }
    UploadTarget result{};
    result.size = size;
    result.device = renderer::device::create_buffer(
        runtime,
        size,
        usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        renderer::device::GpuMemoryPool::section);
    return result;
}

std::uint32_t checked_u32(const std::size_t value, const char* where) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(where);
    }
    return static_cast<std::uint32_t>(value);
}

// What a micromap build reads, and its scratch, start on these boundaries.
constexpr VkDeviceSize kMicromapAlignment = 256;

VkDeviceSize round_up(const VkDeviceSize value, const VkDeviceSize alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

VkDeviceSize opacity_index_bytes(const PreparedProxyBuild& proxy) {
    return proxy.opacity_offset != 0
        ? static_cast<VkDeviceSize>(proxy.payload.opacity.triangle_index.size() * sizeof(std::int32_t))
        : 0;
}

VkDeviceSize micromap_data_bytes(const PreparedProxyBuild& proxy) {
    return static_cast<VkDeviceSize>(proxy.payload.opacity.data.size());
}

VkDeviceSize micromap_triangle_bytes(const PreparedProxyBuild& proxy) {
    return static_cast<VkDeviceSize>(proxy.payload.opacity.triangles.size() * sizeof(VkMicromapTriangleEXT));
}

// The bytes the section's staging slice holds.
VkDeviceSize staged_bytes(const PreparedProxyBuild& proxy) {
    if (proxy.micromap_data_offset != 0) {
        return proxy.micromap_triangles_offset + micromap_triangle_bytes(proxy);
    }
    return proxy.resources.vertex.size;
}

// The micromap's inputs and scratch in the section's scratch slice: its
// data, its triangles, then its scratch, each on kMicromapAlignment, after
// the BLAS's scratch; room for the alignment included.
VkDeviceSize micromap_scratch_region_bytes(const PreparedProxyBuild& proxy) {
    if (proxy.micromap_data_offset == 0) {
        return 0;
    }
    return kMicromapAlignment - 1u + round_up(micromap_data_bytes(proxy), kMicromapAlignment)
        + round_up(micromap_triangle_bytes(proxy), kMicromapAlignment)
        + round_up(proxy.resources.micromap_scratch_bytes, kMicromapAlignment);
}

void refresh_prepared_proxy_pointers(PreparedProxyBuild& proxy) {
    proxy.opacity.pUsageCounts = proxy.payload.opacity.reference_usage.empty()
        ? nullptr
        : proxy.payload.opacity.reference_usage.data();
    proxy.micromap_build.pUsageCounts = proxy.payload.opacity.triangle_usage.empty()
        ? nullptr
        : proxy.payload.opacity.triangle_usage.data();
    proxy.triangles.pNext = proxy.opacity_offset != 0 ? &proxy.opacity : nullptr;
    proxy.geometry.geometry.triangles = proxy.triangles;
    proxy.build_info.pGeometries = &proxy.geometry;
}

void destroy_micromap_resources(
    renderer::device::GpuRuntimeContext& runtime,
    const renderer::scene::SectionGpuDestroyContext& destroy_context,
    OwnedProxyResources& resources) {
    if (resources.micromap != VK_NULL_HANDLE
        && destroy_context.device != VK_NULL_HANDLE
        && destroy_context.destroy_micromap != nullptr) {
        destroy_context.destroy_micromap(destroy_context.device, resources.micromap, nullptr);
        resources.micromap = VK_NULL_HANDLE;
    }
    renderer::device::destroy_buffer(runtime, resources.micromap_storage);
    resources.micromap_scratch_bytes = 0;
}

}  // namespace

void destroy_owned_proxy_resources(
    renderer::device::GpuRuntimeContext& runtime,
    const renderer::scene::SectionGpuDestroyContext& destroy_context,
    OwnedProxyResources& resources) {
    if (resources.blas != VK_NULL_HANDLE
        && destroy_context.device != VK_NULL_HANDLE
        && destroy_context.destroy_acceleration_structure != nullptr) {
        destroy_context.destroy_acceleration_structure(
            destroy_context.device,
            resources.blas,
            nullptr);
        resources.blas = VK_NULL_HANDLE;
    }
    destroy_micromap_resources(runtime, destroy_context, resources);
    renderer::device::destroy_buffer(runtime, resources.blas_storage);
    renderer::device::destroy_buffer(runtime, resources.vertex.device);
    resources.vertex = {};
    resources.blas_address = 0;
    resources.scratch_bytes = 0;
}

void destroy_prepared_proxy_resources(
    renderer::device::GpuRuntimeContext& runtime,
    const renderer::scene::SectionGpuDestroyContext& destroy_context,
    std::vector<PreparedProxyBuild>& prepared) {
    for (PreparedProxyBuild& proxy : prepared) {
        destroy_owned_proxy_resources(runtime, destroy_context, proxy.resources);
    }
}

PreparedProxyBuild prepare_proxy_build(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    renderer::scene::NativeSectionProxySlot& slot,
    renderer::scene::SectionProxyResourcePayload payload) {
    PreparedProxyBuild proxy{};
    proxy.slot = &slot;
    proxy.payload = std::move(payload);
    try {
        if (proxy.payload.triangle_vertices.size() % 3 != 0) {
            throw std::runtime_error(
                "scene residency proxy triangle payload is malformed");
        }
        proxy.vertex_count = checked_u32(
            proxy.payload.triangle_vertices.size() / 3,
            "scene residency vertex count overflow");
        if (slot.quad_count <= 0
            || static_cast<std::uint64_t>(slot.quad_count)
                > std::numeric_limits<std::uint32_t>::max() / 2u) {
            throw std::overflow_error("scene residency primitive count overflow");
        }
        proxy.primitive_count = static_cast<std::uint32_t>(slot.quad_count) * 2u;
        if (proxy.vertex_count == 0 || proxy.primitive_count == 0) {
            throw std::runtime_error("scene residency proxy resource has no triangles");
        }

        const VkDeviceSize vertex_bytes = static_cast<VkDeviceSize>(
            proxy.payload.triangle_vertices.size() * sizeof(float));
        const VkDeviceSize hit_blob_end = renderer::scene::section_hit_blob_offset(vertex_bytes)
            + static_cast<VkDeviceSize>(proxy.payload.hit_blob.bytes.size());
        // Where the device has opacity micromaps and a triangle needs the
        // any-hit shader, every triangle's opacity follows the hit records,
        // in the staging slice and in the vertex buffer, where the build
        // reads it and it stays for a BLAS made of the section's triangles
        // later (rtxpt/relief_surface.h).
        const bool opacity = config.opacity_micromap && !proxy.payload.opacity.triangle_index.empty();
        if (opacity && proxy.payload.opacity.triangle_index.size() != proxy.primitive_count) {
            throw std::runtime_error("scene residency triangle opacity count changed");
        }
        bool micromap = opacity && !proxy.payload.opacity.triangles.empty();
        if (micromap && (config.create_micromap == nullptr || config.get_micromap_build_sizes == nullptr
            || config.cmd_build_micromaps == nullptr)) {
            throw std::logic_error("scene residency micromap without its commands");
        }
        proxy.opacity_offset = opacity ? (hit_blob_end + 3u) & ~VkDeviceSize{3u} : 0;
        if (micromap) {
            proxy.micromap_data_offset = round_up(proxy.opacity_offset + opacity_index_bytes(proxy), 4u);
            proxy.micromap_triangles_offset = round_up(proxy.micromap_data_offset + micromap_data_bytes(proxy), 4u);
        }
        // Positions, then the section's hit records (section_hit_blob.h),
        // then its triangles' opacity.
        proxy.resources.vertex = create_upload_target(
            runtime,
            opacity ? proxy.opacity_offset + opacity_index_bytes(proxy) : hit_blob_end,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

        proxy.triangles.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        proxy.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        proxy.triangles.vertexData.deviceAddress =
            renderer::device::buffer_address(runtime, proxy.resources.vertex.device);
        proxy.triangles.vertexStride = sizeof(float) * 3;
        proxy.triangles.maxVertex = proxy.vertex_count - 1;
        proxy.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
        if (opacity) {
            // Special indices only, so no micromap: fully opaque triangles
            // never leave traversal for the any-hit shader. The size query
            // below gets the indices' address: with a null one the driver
            // sized the BLAS without its opacity and the build lost the
            // device.
            proxy.opacity.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT;
            proxy.opacity.indexType = VK_INDEX_TYPE_UINT32;
            proxy.opacity.indexBuffer.deviceAddress = proxy.triangles.vertexData.deviceAddress + proxy.opacity_offset;
            proxy.opacity.indexStride = sizeof(std::int32_t);
            proxy.opacity.micromap = VK_NULL_HANDLE;
            proxy.triangles.pNext = &proxy.opacity;
        }
        if (micromap) try {
            proxy.micromap_build.sType = VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT;
            proxy.micromap_build.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
            proxy.micromap_build.flags = VK_BUILD_MICROMAP_PREFER_FAST_TRACE_BIT_EXT;
            proxy.micromap_build.mode = VK_BUILD_MICROMAP_MODE_BUILD_EXT;
            proxy.micromap_build.usageCountsCount =
                checked_u32(proxy.payload.opacity.triangle_usage.size(), "scene residency micromap usage overflow");
            proxy.micromap_build.pUsageCounts = proxy.payload.opacity.triangle_usage.data();
            proxy.micromap_build.triangleArrayStride = sizeof(VkMicromapTriangleEXT);
            VkMicromapBuildSizesInfoEXT micromap_sizes{};
            micromap_sizes.sType = VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT;
            config.get_micromap_build_sizes(
                config.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &proxy.micromap_build, &micromap_sizes);
            if (micromap_sizes.micromapSize == 0) {
                throw std::runtime_error("scene residency micromap size query returned an empty allocation");
            }
            proxy.resources.micromap_scratch_bytes = std::max<VkDeviceSize>(micromap_sizes.buildScratchSize, 4u);
            proxy.resources.micromap_storage = renderer::device::create_buffer(
                runtime,
                micromap_sizes.micromapSize,
                VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                renderer::device::GpuMemoryPool::section);
            VkMicromapCreateInfoEXT micromap_info{};
            micromap_info.sType = VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT;
            micromap_info.buffer = proxy.resources.micromap_storage.buffer;
            micromap_info.size = micromap_sizes.micromapSize;
            micromap_info.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
            check(
                config.create_micromap(config.device, &micromap_info, nullptr, &proxy.resources.micromap),
                "vkCreateMicromapEXT scene residency micromap");
            proxy.micromap_build.dstMicromap = proxy.resources.micromap;
            proxy.opacity.micromap = proxy.resources.micromap;
            proxy.opacity.usageCountsCount =
                checked_u32(proxy.payload.opacity.reference_usage.size(), "scene residency micromap usage overflow");
            proxy.opacity.pUsageCounts = proxy.payload.opacity.reference_usage.data();
        } catch (const renderer::device::VulkanDeviceLostError&) {
            throw;
        } catch (...) {
            // No memory for the map: its triangles go to the shaders, as
            // every cut-out did before micromaps, and the section keeps its
            // place in the batch.
            destroy_micromap_resources(runtime, config.destroy_context, proxy.resources);
            renderer::scene::leave_section_opacity_to_shaders(proxy.payload.opacity);
            micromap = false;
            proxy.micromap_data_offset = 0;
            proxy.micromap_triangles_offset = 0;
            proxy.micromap_build = {};
            proxy.opacity.micromap = VK_NULL_HANDLE;
            proxy.opacity.usageCountsCount = 0;
            proxy.opacity.pUsageCounts = nullptr;
        }

        proxy.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        proxy.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        // A shadow ray multiplies its transmittance by each translucent
        // triangle it crosses (shaders/world_rt_shadow_hits.glsl), so there
        // its query must report each triangle once; cut-outs alone leave the
        // builder free to reference a triangle twice.
        proxy.geometry.flags = proxy.payload.opacity.triangle_index.empty()
            ? VK_GEOMETRY_OPAQUE_BIT_KHR
            : (proxy.payload.translucent ? VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR : 0u);
        proxy.geometry.geometry.triangles = proxy.triangles;

        proxy.build_info.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        proxy.build_info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        proxy.build_info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        proxy.build_info.geometryCount = 1;
        proxy.build_info.pGeometries = &proxy.geometry;

        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        config.get_acceleration_structure_build_sizes(
            config.device,
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &proxy.build_info,
            &proxy.primitive_count,
            &sizes);
        if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
            throw std::runtime_error(
                "scene residency BLAS size query returned an empty allocation");
        }
        proxy.resources.scratch_bytes = sizes.buildScratchSize;
        proxy.resources.blas_storage = renderer::device::create_buffer(
            runtime,
            sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            renderer::device::GpuMemoryPool::section);

        VkAccelerationStructureCreateInfoKHR create_info{};
        create_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        create_info.buffer = proxy.resources.blas_storage.buffer;
        create_info.size = sizes.accelerationStructureSize;
        create_info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(
            config.create_acceleration_structure(
                config.device,
                &create_info,
                nullptr,
                &proxy.resources.blas),
            "vkCreateAccelerationStructureKHR scene residency BLAS");
        proxy.build_info.dstAccelerationStructure = proxy.resources.blas;
        proxy.range.primitiveCount = proxy.primitive_count;
        return proxy;
    } catch (const renderer::device::VulkanDeviceLostError&) {
        throw;
    } catch (...) {
        destroy_owned_proxy_resources(runtime, config.destroy_context, proxy.resources);
        throw;
    }
}

SceneResidencyGpuArenaPlan prepare_proxy_batch_arena(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyGpuPool& gpu_pool,
    std::vector<PreparedProxyBuild>& prepared,
    SceneResidencyGpuPoolLease& lease) {
    std::vector<SceneResidencyGpuArenaRequest> requests;
    requests.reserve(prepared.size());
    for (PreparedProxyBuild& proxy : prepared) {
        refresh_prepared_proxy_pointers(proxy);
        requests.push_back(SceneResidencyGpuArenaRequest{
            staged_bytes(proxy), proxy.resources.scratch_bytes + micromap_scratch_region_bytes(proxy)});
    }
    SceneResidencyGpuArenaPlan plan = plan_scene_residency_gpu_arena(
        requests,
        config.acceleration_structure_scratch_alignment);
    lease = gpu_pool.acquire(
        runtime,
        plan.staging_bytes,
        plan.scratch_allocation_bytes);

    renderer::device::BufferResource& staging = lease.staging_buffer();
    renderer::device::BufferResource& scratch = lease.scratch_buffer();
    if (staging.mapped == nullptr || staging.size < plan.staging_bytes) {
        throw std::runtime_error("scene residency pooled staging buffer is not writable");
    }
    const VkDeviceAddress scratch_base =
        renderer::device::buffer_address(runtime, scratch);
    const VkDeviceAddress aligned_scratch_base =
        renderer::device::aligned_acceleration_structure_scratch_address(
            scratch_base,
            config.acceleration_structure_scratch_alignment);
    const VkDeviceSize scratch_base_padding =
        static_cast<VkDeviceSize>(aligned_scratch_base - scratch_base);
    if (scratch_base_padding > scratch.size
        || plan.scratch_payload_bytes > scratch.size - scratch_base_padding) {
        throw std::runtime_error("scene residency pooled scratch layout exceeds capacity");
    }

    for (std::size_t index = 0; index < prepared.size(); ++index) {
        PreparedProxyBuild& proxy = prepared[index];
        const SceneResidencyGpuArenaSlice& slice = plan.slices[index];
        proxy.resources.vertex.staging_offset = slice.staging_offset;
        std::byte* const staged =
            static_cast<std::byte*>(staging.mapped) + slice.staging_offset;
        const std::size_t vertex_bytes =
            proxy.payload.triangle_vertices.size() * sizeof(float);
        const std::size_t hit_blob_offset = static_cast<std::size_t>(
            renderer::scene::section_hit_blob_offset(vertex_bytes));
        const std::size_t hit_blob_end = hit_blob_offset + proxy.payload.hit_blob.bytes.size();
        const std::size_t opacity_offset = static_cast<std::size_t>(proxy.opacity_offset);
        const std::size_t opacity_bytes = static_cast<std::size_t>(opacity_index_bytes(proxy));
        if (static_cast<std::size_t>(staged_bytes(proxy)) != static_cast<std::size_t>(slice.staging_bytes)
            || (opacity_offset == 0 ? hit_blob_end : opacity_offset + opacity_bytes)
                != static_cast<std::size_t>(proxy.resources.vertex.size)) {
            throw std::runtime_error("scene residency staged section size changed");
        }
        std::memcpy(staged, proxy.payload.triangle_vertices.data(), vertex_bytes);
        std::memset(staged + vertex_bytes, 0, hit_blob_offset - vertex_bytes);
        std::memcpy(
            staged + hit_blob_offset,
            proxy.payload.hit_blob.bytes.data(),
            proxy.payload.hit_blob.bytes.size());
        if (opacity_offset != 0) {
            std::memset(staged + hit_blob_end, 0, opacity_offset - hit_blob_end);
            std::memcpy(staged + opacity_offset, proxy.payload.opacity.triangle_index.data(), opacity_bytes);
        }
        if (proxy.micromap_data_offset != 0) {
            const std::size_t data_offset = static_cast<std::size_t>(proxy.micromap_data_offset);
            const std::size_t triangles_offset = static_cast<std::size_t>(proxy.micromap_triangles_offset);
            const std::size_t indices_end = opacity_offset + opacity_bytes;
            std::memset(staged + indices_end, 0, data_offset - indices_end);
            std::memcpy(staged + data_offset, proxy.payload.opacity.data.data(), proxy.payload.opacity.data.size());
            const std::size_t data_end = data_offset + proxy.payload.opacity.data.size();
            std::memset(staged + data_end, 0, triangles_offset - data_end);
            std::memcpy(staged + triangles_offset, proxy.payload.opacity.triangles.data(),
                static_cast<std::size_t>(micromap_triangle_bytes(proxy)));
            const VkDeviceAddress region = (scratch_base + scratch_base_padding + slice.scratch_offset
                + proxy.resources.scratch_bytes + kMicromapAlignment - 1u) / kMicromapAlignment * kMicromapAlignment;
            proxy.micromap_data_scratch_offset = region - scratch_base;
            proxy.micromap_triangles_scratch_offset =
                proxy.micromap_data_scratch_offset + round_up(micromap_data_bytes(proxy), kMicromapAlignment);
            const VkDeviceSize micromap_scratch_offset = proxy.micromap_triangles_scratch_offset
                + round_up(micromap_triangle_bytes(proxy), kMicromapAlignment);
            if (micromap_scratch_offset + proxy.resources.micromap_scratch_bytes
                > scratch_base_padding + slice.scratch_offset + slice.scratch_bytes) {
                throw std::runtime_error("scene residency micromap scratch exceeds its slice");
            }
            proxy.micromap_build.data.deviceAddress = scratch_base + proxy.micromap_data_scratch_offset;
            proxy.micromap_build.triangleArray.deviceAddress = scratch_base + proxy.micromap_triangles_scratch_offset;
            proxy.micromap_build.scratchData.deviceAddress = scratch_base + micromap_scratch_offset;
        }
        if (slice.scratch_offset
            > std::numeric_limits<VkDeviceAddress>::max() - aligned_scratch_base) {
            throw std::overflow_error("scene residency scratch address overflow");
        }
        proxy.build_info.scratchData.deviceAddress =
            aligned_scratch_base + slice.scratch_offset;
        renderer::device::require_acceleration_structure_scratch_address_alignment(
            proxy.build_info.scratchData.deviceAddress,
            config.acceleration_structure_scratch_alignment);
    }
    return plan;
}

}  // namespace renderer::scene_async::detail

namespace renderer::scene_async {

#if defined(NATIVE_RENDERER_TESTING)
SceneResidencyProxyScratchPreparation
prepare_scene_residency_proxy_scratch_for_test(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    renderer::scene::NativeSectionProxySlot& slot) {
    detail::PreparedProxyBuild prepared = detail::prepare_proxy_build(
        config, runtime, slot, renderer::scene::build_section_proxy_resource_payload(slot));
    renderer::device::BufferResource scratch{};
    try {
        scratch = renderer::device::create_buffer(
            runtime,
            renderer::device::acceleration_structure_scratch_allocation_size(
                prepared.resources.scratch_bytes,
                config.acceleration_structure_scratch_alignment),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            renderer::device::GpuMemoryPool::build_scratch);
        const VkDeviceAddress address =
            renderer::device::aligned_acceleration_structure_scratch_address(
                renderer::device::buffer_address(runtime, scratch),
                config.acceleration_structure_scratch_alignment);
        const SceneResidencyProxyScratchPreparation result{
            scratch.size,
            address};
        renderer::device::destroy_buffer(runtime, scratch);
        detail::destroy_owned_proxy_resources(
            runtime,
            config.destroy_context,
            prepared.resources);
        return result;
    } catch (...) {
        renderer::device::destroy_buffer(runtime, scratch);
        detail::destroy_owned_proxy_resources(
            runtime,
            config.destroy_context,
            prepared.resources);
        throw;
    }
}
#endif

}  // namespace renderer::scene_async
