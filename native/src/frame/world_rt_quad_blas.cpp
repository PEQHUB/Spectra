#include "world_rt_quad_blas.h"

#include <stdexcept>
#include <string>

#include "../device/gpu_allocator.h"
#include "../scene/gpu_hit_data.h"

namespace renderer::frame {
namespace {

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

// Whether the host writes most of video memory (resizable BAR): a memory type
// it writes that the shaders read on the device, from a heap larger than the
// 256 MB window a PC without it gives, whose room the driver and the game
// need.
bool host_writes_video_memory(const VkPhysicalDevice physical_device) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical_device, &memory);
    constexpr VkMemoryPropertyFlags kWritten = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (std::uint32_t type = 0; type < memory.memoryTypeCount; ++type) {
        if ((memory.memoryTypes[type].propertyFlags & kWritten) == kWritten
            && memory.memoryHeaps[memory.memoryTypes[type].heapIndex].size > (VkDeviceSize{512} << 20)) {
            return true;
        }
    }
    return false;
}

}  // namespace

WorldRtQuadBlasLayout world_rt_quad_blas_layout(
    const std::uint32_t capacity,
    const VkDeviceSize extra_bytes_per_quad) {
    WorldRtQuadBlasLayout layout{};
    layout.materials = capacity * kWorldRtQuadPositionBytes;
    layout.uvs = layout.materials + capacity * sizeof(scene::GpuPackedMaterial);
    layout.extras = layout.uvs + capacity * sizeof(scene::GpuPackedQuadUv);
    layout.bytes = layout.extras + capacity * extra_bytes_per_quad;
    return layout;
}

void destroy_world_rt_quad_blas(const WorldRtTlasDevice& device, WorldRtQuadBlas& blas) {
    device::GpuRuntimeContext runtime = device.runtime;
    if (blas.blas != VK_NULL_HANDLE
        && runtime.device != VK_NULL_HANDLE
        && device.destroy_acceleration_structure != nullptr) {
        device.destroy_acceleration_structure(runtime.device, blas.blas, nullptr);
    }
    device::destroy_buffer(runtime, blas.blas_storage);
    device::destroy_buffer(runtime, blas.scratch);
    device::destroy_buffer(runtime, blas.geometry);
    device::destroy_buffer(runtime, blas.staging);
    blas = {};
}

void create_world_rt_quad_blas(
    const WorldRtTlasDevice& device,
    WorldRtQuadBlas& blas,
    const std::uint32_t capacity,
    const VkDeviceSize extra_bytes_per_quad) {
    if (device.scratch_alignment == 0
        || device.create_acceleration_structure == nullptr
        || device.destroy_acceleration_structure == nullptr
        || device.get_build_sizes == nullptr
        || device.cmd_build_acceleration_structures == nullptr
        || device.get_acceleration_structure_address == nullptr) {
        throw std::invalid_argument("world-rt-quad-blas-device-incomplete");
    }
    destroy_world_rt_quad_blas(device, blas);
    try {
        device::GpuRuntimeContext runtime = device.runtime;
        blas.layout = world_rt_quad_blas_layout(capacity, extra_bytes_per_quad);
        constexpr VkBufferUsageFlags geometry_usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        // Where the host writes video memory (resizable BAR), the frame writes
        // its quads straight into the geometry the builds and the shaders
        // read: no copy, and no barrier after one, on the frame's path. Else,
        // or where the allocator put it in system memory, which the shaders
        // would read across the bus, the frame stages them there and copies
        // them over.
        if (host_writes_video_memory(runtime.physical_device)) {
            blas.geometry = device::create_buffer(runtime, blas.layout.bytes, geometry_usage,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                device::GpuMemoryPool::general, 16);
            if ((blas.geometry.memory_properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) {
                device::destroy_buffer(runtime, blas.geometry);
                blas.geometry = {};
            }
        }
        if (blas.geometry.buffer == VK_NULL_HANDLE) {
            blas.staging = device::create_buffer(
                runtime,
                blas.layout.bytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                device::GpuMemoryPool::general,
                16);
            if (blas.staging.mapped == nullptr) {
                throw std::runtime_error("world-rt-quad-blas-staging-not-mapped");
            }
            blas.geometry = device::create_buffer(runtime, blas.layout.bytes,
                geometry_usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                device::GpuMemoryPool::general, 16);
        }
        blas.geometry_address = device::buffer_address(runtime, blas.geometry);

        VkAccelerationStructureGeometryKHR geometry{};
        VkAccelerationStructureBuildGeometryInfoKHR info{};
        describe_world_rt_quad_blas(geometry, info, blas.geometry_address, capacity);
        const std::uint32_t primitives = capacity * 2u;
        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        device.get_build_sizes(
            runtime.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &primitives, &sizes);
        if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
            throw std::runtime_error("world-rt-quad-blas-build-sizes-empty");
        }
        blas.blas_storage = device::create_buffer(
            runtime,
            sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::general,
            256);
        blas.scratch = device::create_buffer(
            runtime,
            device::acceleration_structure_scratch_allocation_size(sizes.buildScratchSize, device.scratch_alignment),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::build_scratch);
        blas.scratch_address = device::aligned_acceleration_structure_scratch_address(
            device::buffer_address(runtime, blas.scratch),
            device.scratch_alignment);
        VkAccelerationStructureCreateInfoKHR create_info{};
        create_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        create_info.buffer = blas.blas_storage.buffer;
        create_info.size = sizes.accelerationStructureSize;
        create_info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(
            device.create_acceleration_structure(runtime.device, &create_info, nullptr, &blas.blas),
            "vkCreateAccelerationStructureKHR quad BLAS");
        VkAccelerationStructureDeviceAddressInfoKHR address_info{};
        address_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        address_info.accelerationStructure = blas.blas;
        blas.blas_address = device.get_acceleration_structure_address(runtime.device, &address_info);
        blas.capacity = capacity;
    } catch (...) {
        destroy_world_rt_quad_blas(device, blas);
        throw;
    }
}

std::uint8_t* world_rt_quad_blas_staging(const WorldRtQuadBlas& blas) {
    return static_cast<std::uint8_t*>(blas.staging.buffer != VK_NULL_HANDLE ? blas.staging.mapped : blas.geometry.mapped);
}

void add_world_rt_quad_blas_build(WorldRtQuadBlasBuilds& builds, WorldRtQuadBlas& blas, const std::uint32_t quads) {
    if (builds.recorded || quads == 0 || quads > blas.capacity || builds.count == builds.blases.size()) {
        return;
    }
    builds.blases[builds.count] = &blas;
    builds.quads[builds.count] = quads;
    ++builds.count;
}

VkAccelerationStructureInstanceKHR world_rt_quad_blas_instance(
    const WorldRtQuadBlas& blas,
    const std::int32_t origin[3],
    const std::uint32_t custom_index,
    const std::uint8_t mask) {
    VkAccelerationStructureInstanceKHR instance{};
    instance.transform.matrix[0][0] = 1.0f;
    instance.transform.matrix[1][1] = 1.0f;
    instance.transform.matrix[2][2] = 1.0f;
    instance.transform.matrix[0][3] = static_cast<float>(origin[0]);
    instance.transform.matrix[1][3] = static_cast<float>(origin[1]);
    instance.transform.matrix[2][3] = static_cast<float>(origin[2]);
    instance.instanceCustomIndex = custom_index;
    instance.mask = mask;
    instance.instanceShaderBindingTableRecordOffset = 0;
    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    instance.accelerationStructureReference = blas.blas_address;
    return instance;
}

scene::GpuSectionHitEntry world_rt_quad_blas_row(
    const WorldRtQuadBlas& blas,
    const std::uint32_t quads,
    const WorldRtFrameTexturePool& pool) {
    scene::GpuSectionHitEntry row{};
    row.materials = blas.geometry_address + blas.layout.materials;
    row.uvs = blas.geometry_address + blas.layout.uvs;
    row.sprite_records = pool.sprite_records;
    row.sprite_pixels = pool.sprite_pixels;
    row.pbr_records = pool.pbr_records;
    row.pbr_pixels = pool.pbr_records != 0 ? pool.sprite_pixels : 0;
    row.quad_count = static_cast<std::int32_t>(quads);
    row.sprite_record_count = pool.sprite_record_count;
    row.sprite_pixel_count = pool.sprite_pixel_count;
    row.pbr_record_count = pool.pbr_record_count;
    row.pbr_pixel_count = pool.pbr_records != 0 ? pool.sprite_pixel_count : 0;
    row.positions_offset = static_cast<std::uint32_t>(blas.layout.materials);
    return row;
}

}  // namespace renderer::frame
