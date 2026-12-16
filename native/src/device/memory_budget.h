#pragma once

#include <cstdint>
#include <span>

#include <vulkan/vulkan.h>

namespace renderer::device {

// One memory heap: what the driver reports for this process
// (VK_EXT_memory_budget) and what the GPU allocator holds in it.
struct GpuHeapBudget {
    bool device_local = false;
    VkDeviceSize size_bytes = 0;
    VkDeviceSize usage_bytes = 0;
    VkDeviceSize budget_bytes = 0;
    std::uint32_t block_count = 0;
    std::uint32_t allocation_count = 0;
    VkDeviceSize block_bytes = 0;
    VkDeviceSize allocation_bytes = 0;
};

struct DeviceLocalMemoryBudget {
    bool valid = false;
    bool extension_available = false;
    std::uint32_t device_local_heap_count = 0;
    std::uint64_t device_local_heap_size_bytes = 0;
    std::uint64_t device_local_budget_bytes = 0;
    std::uint64_t device_local_usage_bytes = 0;
};

// Sums the device-local heaps. Without a usable driver budget the usage is
// unknown (zero) and the budget is the heap size.
DeviceLocalMemoryBudget summarize_device_local_memory_budget(
    std::span<const GpuHeapBudget> heaps,
    bool budget_extension_available) noexcept;

}  // namespace renderer::device
