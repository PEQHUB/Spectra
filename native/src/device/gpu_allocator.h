#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <vulkan/vulkan.h>

#include "gpu_resources.h"
#include "memory_budget.h"

namespace renderer::device {

// A pool's byte limit, or the device's memory, refused a pooled allocation.
// Callers omit the resource and count it; it is never fatal.
class GpuMemoryBudgetExhaustedError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class GpuMemoryPool : std::uint8_t {
    // The allocator's shared blocks for everything else.
    general = 0,
    // Per-section data in large shared blocks: BLAS storage, vertices with
    // their hit records, materials, uvs, sprite records and pixels. The pool
    // refuses allocations past its byte limit.
    section = 1,
    // Acceleration-structure build scratch.
    build_scratch = 2,
    count = 3,
};

struct GpuBufferDesc {
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    // DEVICE_LOCAL, or HOST_VISIBLE | HOST_COHERENT for a buffer the host
    // writes; the latter comes back mapped for its whole lifetime, in system
    // memory, or in video memory where possible when DEVICE_LOCAL is added
    // (for buffers the shaders read; never read them on the host).
    VkMemoryPropertyFlags properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    GpuMemoryPool pool = GpuMemoryPool::general;
    // Minimum alignment of the buffer's device address beyond what Vulkan
    // reports for its usage (a power of two, or 0).
    VkDeviceSize alignment = 0;
};

// The renderer's one GPU memory allocator. Every buffer and image the
// renderer owns is created and destroyed here; nothing else allocates device
// memory. Buffers with SHADER_DEVICE_ADDRESS usage get device-addressable
// memory. Every call may come from any thread.
class GpuAllocator {
public:
    GpuAllocator() = default;
    GpuAllocator(const GpuAllocator&) = delete;
    GpuAllocator& operator=(const GpuAllocator&) = delete;
    virtual ~GpuAllocator() = default;

    // Throws GpuMemoryBudgetExhaustedError when a budget refuses it.
    virtual BufferResource create_buffer(const GpuBufferDesc& desc) = 0;
    virtual void destroy_buffer(VkBuffer buffer, GpuAllocation allocation) noexcept = 0;
    // A device-local image; the caller creates its views.
    virtual ImageResource create_image(const VkImageCreateInfo& info) = 0;
    virtual void destroy_image(VkImage image, GpuAllocation allocation) noexcept = 0;

    // Bytes allocated from the pool, and the limit past which it refuses
    // (0: no limit).
    virtual VkDeviceSize pool_bytes(GpuMemoryPool pool) const = 0;
    virtual VkDeviceSize pool_byte_limit(GpuMemoryPool pool) const noexcept = 0;
    virtual void set_pool_byte_limit(GpuMemoryPool pool, VkDeviceSize bytes) noexcept = 0;

    // Fresh driver numbers and allocator statistics for every memory heap.
    virtual std::vector<GpuHeapBudget> heap_budgets() = 0;
};

struct GpuAllocatorCreateInfo {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    // The instance's API version; the device is at least 1.3.
    std::uint32_t api_version = 0;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
    // VK_EXT_memory_budget is enabled on the device.
    bool memory_budget_extension = false;
    // minAccelerationStructureScratchOffsetAlignment.
    VkDeviceSize scratch_alignment = 0;
    // The share of the section pool's device-local heap whose blocks are
    // allocated with the pool and kept for the allocator's life
    // (VmaPoolCreateInfo::minBlockCount): sections then stream into memory
    // the driver already gave, and a world's retired sections leave their
    // blocks to the next world's sections. 0 keeps none; a reserve the
    // driver cannot give is dropped, not an error.
    float section_reserve_share = 0.0f;
};

// The VMA-backed allocator (gpu_allocator.cpp). The device must outlive it,
// and every allocation must be destroyed before it is.
std::unique_ptr<GpuAllocator> create_gpu_allocator(const GpuAllocatorCreateInfo& info);

}  // namespace renderer::device
