#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

#include <vulkan/vulkan.h>

namespace renderer::device {

// The GPU allocator's handle for the memory behind one buffer or image
// (gpu_allocator.h). Only the allocator that created it can release it.
using GpuAllocation = struct GpuAllocation_T*;

struct BufferResource {
    VkBuffer buffer = VK_NULL_HANDLE;
    GpuAllocation memory = nullptr;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    VkMemoryPropertyFlags memory_properties = 0;
    // The bytes the allocation occupies (VkMemoryRequirements), which can
    // exceed the requested size.
    VkDeviceSize allocation_size = 0;
};

struct ImageResource {
    VkImage image = VK_NULL_HANDLE;
    GpuAllocation memory = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
};

struct AccelerationResource {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    BufferResource storage{};
    VkDeviceAddress address = 0;
};

struct AccelerationBuildMetrics {
    VkDeviceSize acceleration_structure_size = 0;
    VkDeviceSize build_scratch_size = 0;
    VkDeviceSize update_scratch_size = 0;
    std::uint64_t build_gpu_micros = 0;
};

struct GpuTimingAccum {
    std::uint64_t total_micros = 0;
    std::uint64_t sample_count = 0;
};

inline VkDeviceSize acceleration_structure_scratch_allocation_size(
    const VkDeviceSize required_size,
    const VkDeviceSize alignment) {
    if (required_size == 0) {
        throw std::invalid_argument("Acceleration-structure scratch size is zero");
    }
    if (alignment == 0) {
        throw std::invalid_argument("Acceleration-structure scratch alignment is zero");
    }
    const VkDeviceSize padding = alignment - 1;
    if (required_size > std::numeric_limits<VkDeviceSize>::max() - padding) {
        throw std::overflow_error("Acceleration-structure scratch allocation size overflow");
    }
    return required_size + padding;
}

inline VkDeviceAddress aligned_acceleration_structure_scratch_address(
    const VkDeviceAddress base_address,
    const VkDeviceSize alignment) {
    if (base_address == 0) {
        throw std::invalid_argument("Acceleration-structure scratch buffer address is zero");
    }
    if (alignment == 0) {
        throw std::invalid_argument("Acceleration-structure scratch alignment is zero");
    }
    const VkDeviceAddress remainder = base_address % alignment;
    const VkDeviceAddress padding = remainder == 0 ? 0 : alignment - remainder;
    if (base_address > std::numeric_limits<VkDeviceAddress>::max() - padding) {
        throw std::overflow_error("Acceleration-structure scratch address overflow");
    }
    return base_address + padding;
}

inline void require_acceleration_structure_scratch_address_alignment(
    const VkDeviceAddress address,
    const VkDeviceSize alignment) {
    if (address == 0 || alignment == 0 || address % alignment != 0) {
        throw std::runtime_error("Acceleration-structure scratch address is not aligned");
    }
}

}  // namespace renderer::device
