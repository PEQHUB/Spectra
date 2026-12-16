#include "world_rt_tlas.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace renderer::frame {
namespace {

constexpr std::uint32_t kMinimumCapacity = 64;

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

std::uint32_t capacity_for(const std::uint32_t count) {
    return std::bit_ceil(std::max(count, kMinimumCapacity));
}

struct BuildGeometry {
    VkAccelerationStructureGeometryKHR geometry{};
    VkAccelerationStructureBuildGeometryInfoKHR info{};
};

void describe_build(
    BuildGeometry& build,
    const VkDeviceAddress instance_address) {
    build.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    build.geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    build.geometry.geometry.instances.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    build.geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    build.geometry.geometry.instances.data.deviceAddress = instance_address;
    build.info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.info.geometryCount = 1;
    build.info.pGeometries = &build.geometry;
}

void destroy_acceleration_structure(const WorldRtTlasDevice& device, WorldRtTlas& tlas) {
    if (tlas.handle != VK_NULL_HANDLE
        && device.runtime.device != VK_NULL_HANDLE
        && device.destroy_acceleration_structure != nullptr) {
        device.destroy_acceleration_structure(device.runtime.device, tlas.handle, nullptr);
    }
    tlas.handle = VK_NULL_HANDLE;
    tlas.address = 0;
    tlas.storage_capacity = 0;
    tlas.build_scratch_size = 0;
    tlas.built_revision = 0;
    tlas.built_count = 0;
    tlas.built_frame_key = 0;
    tlas.recorded_revision = 0;
    tlas.recorded_count = 0;
    tlas.recorded_frame_key = 0;
}

// Writes the instances the slot's buffer misses: all of them after a
// reallocation or when the selection's change log no longer reaches back to
// the buffer's revision, otherwise only the changed positions; then the
// frame's own instances after the selection's.
std::uint32_t write_instances(
    const WorldRtTlasDevice& device,
    WorldRtTlas& tlas,
    const WorldRtSceneSelection& selection,
    const WorldRtFrameInstances& frame) {
    device::GpuRuntimeContext runtime = device.runtime;
    const std::uint32_t selected = selection.instance_count();
    const std::uint32_t count = selected + frame.count;
    bool write_all = !selection.changes_since(
        tlas.instances_revision,
        tlas.changed_rows,
        tlas.changed_positions);
    if (tlas.instances.buffer == VK_NULL_HANDLE || tlas.instance_capacity < count) {
        device::destroy_buffer(runtime, tlas.instances);
        const std::uint32_t capacity = capacity_for(count);
        tlas.instances = device::create_buffer(
            runtime,
            static_cast<VkDeviceSize>(capacity) * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            device::GpuMemoryPool::general,
            16);
        if (tlas.instances.mapped == nullptr) {
            throw std::runtime_error("world-rt-tlas-instances-not-mapped");
        }
        tlas.instance_capacity = capacity;
        write_all = true;
    }

    auto* const mapped = static_cast<VkAccelerationStructureInstanceKHR*>(tlas.instances.mapped);
    const std::span<const VkAccelerationStructureInstanceKHR> source = selection.instances();
    std::uint32_t written = 0;
    if (write_all) {
        if (selected > 0) {
            std::memcpy(mapped, source.data(), source.size_bytes());
        }
        written = selected;
    } else {
        for (const std::uint32_t position : tlas.changed_positions) {
            if (position < selected) {
                mapped[position] = source[position];
                ++written;
            }
        }
        // The selection grew into the positions the frame's instances held.
        for (std::uint32_t position = tlas.frame_position;
             position < tlas.frame_position + tlas.frame_count && position < selected;
             ++position) {
            mapped[position] = source[position];
            ++written;
        }
    }
    for (std::uint32_t index = 0; index < frame.count; ++index) {
        mapped[selected + index] = frame.instances[index];
        ++written;
    }
    tlas.frame_position = selected;
    tlas.frame_count = frame.count;
    tlas.instances_revision = selection.revision();
    return written;
}

}  // namespace

WorldRtTlasRecord prepare_world_rt_tlas(
    const WorldRtTlasDevice& device,
    WorldRtTlas& tlas,
    const WorldRtSceneSelection& selection,
    const WorldRtFrameInstances& frame,
    WorldRtTlasBuilds& builds,
    std::uint64_t& next_allocation_generation) {
    const std::uint32_t count = selection.instance_count() + frame.count;
    const std::uint64_t frame_key = frame.count > 0 ? frame.key : 0;
    // VK_KHR_acceleration_structure, VkAccelerationStructureBuildRangeInfoKHR:
    // primitiveCount is the number of instances. Build even at zero so all
    // rays miss and a recycled slot cannot keep its previous terrain.
    if (device.scratch_alignment == 0
        || device.create_acceleration_structure == nullptr
        || device.destroy_acceleration_structure == nullptr
        || device.get_build_sizes == nullptr
        || device.cmd_build_acceleration_structures == nullptr
        || device.get_acceleration_structure_address == nullptr) {
        throw std::invalid_argument("world-rt-tlas-device-incomplete");
    }

    WorldRtTlasRecord record{};
    tlas.recorded_revision = 0;
    tlas.recorded_count = 0;
    tlas.recorded_frame_key = 0;
    record.instances_written = write_instances(device, tlas, selection, frame);
    // A TLAS built with the frame's instances is never reused without them,
    // nor with other builds of theirs: their BLASes changed under it.
    if (tlas.handle != VK_NULL_HANDLE
        && tlas.built_revision == selection.revision()
        && tlas.built_count == count
        && tlas.built_frame_key == frame_key) {
        return record;
    }

    device::GpuRuntimeContext runtime = device.runtime;
    BuildGeometry build{};
    describe_build(build, device::buffer_address(runtime, tlas.instances));
    if (tlas.handle == VK_NULL_HANDLE || tlas.storage_capacity < count) {
        destroy_acceleration_structure(device, tlas);
        device::destroy_buffer(runtime, tlas.storage);
        const std::uint32_t capacity = capacity_for(count);
        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        device.get_build_sizes(
            runtime.device,
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &build.info,
            &capacity,
            &sizes);
        if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
            throw std::runtime_error("world-rt-tlas-build-sizes-empty");
        }
        tlas.storage = device::create_buffer(
            runtime,
            sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::general,
            256);
        VkAccelerationStructureCreateInfoKHR create_info{};
        create_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        create_info.buffer = tlas.storage.buffer;
        create_info.size = sizes.accelerationStructureSize;
        create_info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        check(
            device.create_acceleration_structure(runtime.device, &create_info, nullptr, &tlas.handle),
            "vkCreateAccelerationStructureKHR TLAS");
        VkAccelerationStructureDeviceAddressInfoKHR address_info{};
        address_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        address_info.accelerationStructure = tlas.handle;
        tlas.address = device.get_acceleration_structure_address(runtime.device, &address_info);
        tlas.storage_capacity = capacity;
        tlas.build_scratch_size = sizes.buildScratchSize;
        tlas.allocation_generation = ++next_allocation_generation;
    }
    const VkDeviceSize scratch_bytes = device::acceleration_structure_scratch_allocation_size(
        tlas.build_scratch_size,
        device.scratch_alignment);
    if (tlas.scratch.size < scratch_bytes) {
        device::destroy_buffer(runtime, tlas.scratch);
        tlas.scratch = device::create_buffer(
            runtime,
            scratch_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::build_scratch);
    }

    build.info.dstAccelerationStructure = tlas.handle;
    build.info.scratchData.deviceAddress = device::aligned_acceleration_structure_scratch_address(
        device::buffer_address(runtime, tlas.scratch),
        device.scratch_alignment);
    device::require_acceleration_structure_scratch_address_alignment(
        build.info.scratchData.deviceAddress,
        device.scratch_alignment);
    // The frame's first build, which the frame records before it is
    // submitted (WorldRtTlasBuilds).
    add_world_rt_tlas_build(builds, device.cmd_build_acceleration_structures, build.geometry, build.info, count);
    tlas.recorded_revision = selection.revision();
    tlas.recorded_count = count;
    tlas.recorded_frame_key = frame_key;
    record.built = true;
    record.storage_bytes = tlas.storage.size;
    record.build_scratch_bytes = tlas.build_scratch_size;
    return record;
}

void commit_world_rt_tlas(WorldRtTlas& tlas) noexcept {
    if (tlas.recorded_revision != 0) {
        tlas.built_revision = tlas.recorded_revision;
        tlas.built_count = tlas.recorded_count;
        tlas.built_frame_key = tlas.recorded_frame_key;
    }
    tlas.recorded_revision = 0;
    tlas.recorded_count = 0;
    tlas.recorded_frame_key = 0;
}

void abort_world_rt_tlas(WorldRtTlas& tlas) noexcept {
    tlas.recorded_revision = 0;
    tlas.recorded_count = 0;
    tlas.recorded_frame_key = 0;
}

void destroy_world_rt_tlas(const WorldRtTlasDevice& device, WorldRtTlas& tlas) {
    device::GpuRuntimeContext runtime = device.runtime;
    destroy_acceleration_structure(device, tlas);
    device::destroy_buffer(runtime, tlas.storage);
    device::destroy_buffer(runtime, tlas.scratch);
    device::destroy_buffer(runtime, tlas.instances);
    tlas = {};
}

}  // namespace renderer::frame
