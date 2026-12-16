// The VMA backend of GpuAllocator, and the only translation unit that
// includes vk_mem_alloc.h. VMA compiles with its warnings suppressed; the rest
// of this file is held to the project's warning level.
#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#include "vma/vk_mem_alloc.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include "gpu_allocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <string>

#include "gpu_runtime.h"

namespace renderer::device {
namespace {

constexpr VkMemoryPropertyFlags k_host_write_properties =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

// Sections share blocks this large; a block holds hundreds of sections. A
// section allocation larger than half a block goes to the general blocks.
constexpr VkDeviceSize k_section_block_bytes = 64ull * 1024ull * 1024ull;
constexpr VkDeviceSize k_section_max_pooled_bytes = k_section_block_bytes / 2u;
// Acceleration-structure storage offsets are multiples of 256 bytes.
constexpr VkDeviceSize k_section_min_alignment = 256;

// Every usage a pooled buffer may carry. A pool's memory type is chosen for
// the union, which Vulkan's memory-requirement rules make valid for every
// subset of it; a buffer outside the union goes to the general blocks.
constexpr VkBufferUsageFlags k_section_pool_usage =
    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
    | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
    | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkBufferUsageFlags k_scratch_pool_usage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
    | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

VmaAllocation vma_allocation(const GpuAllocation allocation) noexcept {
    return reinterpret_cast<VmaAllocation>(allocation);
}

GpuAllocation gpu_allocation(const VmaAllocation allocation) noexcept {
    return reinterpret_cast<GpuAllocation>(allocation);
}

std::size_t pool_index(const GpuMemoryPool pool) noexcept {
    return static_cast<std::size_t>(pool);
}

[[noreturn]] void throw_vk_failure(const char* where, const VkResult result) {
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

bool power_of_two_or_zero(const VkDeviceSize value) noexcept {
    return (value & (value - 1u)) == 0;
}

class VmaGpuAllocator final : public GpuAllocator {
public:
    explicit VmaGpuAllocator(const GpuAllocatorCreateInfo& info);
    ~VmaGpuAllocator() override;

    BufferResource create_buffer(const GpuBufferDesc& desc) override;
    void destroy_buffer(VkBuffer buffer, GpuAllocation allocation) noexcept override;
    ImageResource create_image(const VkImageCreateInfo& info) override;
    void destroy_image(VkImage image, GpuAllocation allocation) noexcept override;
    VkDeviceSize pool_bytes(GpuMemoryPool pool) const override;
    VkDeviceSize pool_byte_limit(GpuMemoryPool pool) const noexcept override;
    void set_pool_byte_limit(GpuMemoryPool pool, VkDeviceSize bytes) noexcept override;
    std::vector<GpuHeapBudget> heap_budgets() override;

private:
    VmaPool create_pool(
        const char* name,
        VkBufferUsageFlags usage,
        VkDeviceSize block_bytes,
        VkDeviceSize min_alignment,
        float reserve_share = 0.0f);
    VmaPool pool_handle(GpuMemoryPool pool) const noexcept;
    VmaPool placement_pool(const GpuBufferDesc& desc) const noexcept;
    void release() noexcept;

    VmaAllocator allocator_ = VK_NULL_HANDLE;
    VmaPool section_pool_ = VK_NULL_HANDLE;
    VmaPool scratch_pool_ = VK_NULL_HANDLE;
    VkDeviceSize scratch_alignment_ = 0;
    std::atomic<std::uint32_t> budget_frame_{0};
    std::array<std::atomic<VkDeviceSize>, static_cast<std::size_t>(GpuMemoryPool::count)>
        limits_{};
};

VmaGpuAllocator::VmaGpuAllocator(const GpuAllocatorCreateInfo& info)
    : scratch_alignment_(info.scratch_alignment) {
    if (info.instance == VK_NULL_HANDLE
        || info.physical_device == VK_NULL_HANDLE
        || info.device == VK_NULL_HANDLE
        || info.get_instance_proc_addr == nullptr
        || info.get_device_proc_addr == nullptr) {
        throw std::invalid_argument("gpu-allocator-create-info-incomplete");
    }
    if (!power_of_two_or_zero(scratch_alignment_)) {
        throw std::invalid_argument("gpu-allocator-scratch-alignment-not-power-of-two");
    }

    VmaVulkanFunctions functions{};
    functions.vkGetInstanceProcAddr = info.get_instance_proc_addr;
    functions.vkGetDeviceProcAddr = info.get_device_proc_addr;

    VmaAllocatorCreateInfo create{};
    // Internally synchronized: the render, residency and frame-retire
    // threads allocate and free concurrently.
    create.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (info.memory_budget_extension) {
        create.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    }
    create.physicalDevice = info.physical_device;
    create.device = info.device;
    create.instance = info.instance;
    // VMA may use no newer core API than the instance's; the device is at
    // least 1.3.
    const std::uint32_t instance_version = VK_MAKE_API_VERSION(
        0,
        VK_API_VERSION_MAJOR(info.api_version),
        VK_API_VERSION_MINOR(info.api_version),
        0);
    create.vulkanApiVersion = std::clamp<std::uint32_t>(
        instance_version,
        VK_API_VERSION_1_0,
        VK_API_VERSION_1_3);
    create.pVulkanFunctions = &functions;
    const VkResult created = vmaCreateAllocator(&create, &allocator_);
    if (created != VK_SUCCESS) {
        allocator_ = VK_NULL_HANDLE;
        throw_vk_failure("vmaCreateAllocator", created);
    }
    try {
        section_pool_ = create_pool(
            "renderer-section",
            k_section_pool_usage,
            k_section_block_bytes,
            k_section_min_alignment,
            info.section_reserve_share);
        // Default block sizes: scratch is reused per build slot, and a large
        // one gets its own allocation inside the pool.
        scratch_pool_ = create_pool(
            "renderer-build-scratch",
            k_scratch_pool_usage,
            0,
            scratch_alignment_);
    } catch (...) {
        release();
        throw;
    }
}

VmaGpuAllocator::~VmaGpuAllocator() {
    release();
}

void VmaGpuAllocator::release() noexcept {
    if (allocator_ == VK_NULL_HANDLE) {
        return;
    }
    if (section_pool_ != VK_NULL_HANDLE) {
        vmaDestroyPool(allocator_, section_pool_);
        section_pool_ = VK_NULL_HANDLE;
    }
    if (scratch_pool_ != VK_NULL_HANDLE) {
        vmaDestroyPool(allocator_, scratch_pool_);
        scratch_pool_ = VK_NULL_HANDLE;
    }
    vmaDestroyAllocator(allocator_);
    allocator_ = VK_NULL_HANDLE;
}

VmaPool VmaGpuAllocator::create_pool(
    const char* name,
    const VkBufferUsageFlags usage,
    const VkDeviceSize block_bytes,
    const VkDeviceSize min_alignment,
    const float reserve_share) {
    VkBufferCreateInfo sample{};
    sample.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    sample.size = 64u * 1024u;
    sample.usage = usage;
    sample.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo placement{};
    placement.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    placement.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    std::uint32_t memory_type = 0;
    const VkResult found = vmaFindMemoryTypeIndexForBufferInfo(
        allocator_,
        &sample,
        &placement,
        &memory_type);
    if (found != VK_SUCCESS) {
        throw_vk_failure("vmaFindMemoryTypeIndexForBufferInfo", found);
    }
    VmaPoolCreateInfo pool_info{};
    pool_info.memoryTypeIndex = memory_type;
    pool_info.blockSize = block_bytes;
    pool_info.minAllocationAlignment = min_alignment;
    // The reserve: whole blocks of the heap's share, made now and never
    // freed (VMA frees a pool's empty blocks down to minBlockCount, keeping
    // one). Without it a world's first load and every world change made and
    // freed gigabytes of blocks while the frame recorded, and the render
    // thread's own driver calls stalled 7-106 ms meanwhile (owner's session,
    // 11-06 15:40: 26 -> 104 blocks in 15 s at the load, 106 -> 88 -> 143
    // over a world change).
    if (reserve_share > 0.0f && block_bytes > 0) {
        const VkPhysicalDeviceMemoryProperties* memory = nullptr;
        vmaGetMemoryProperties(allocator_, &memory);
        const VkDeviceSize heap_bytes = memory->memoryHeaps[memory->memoryTypes[memory_type].heapIndex].size;
        pool_info.minBlockCount = static_cast<std::size_t>(
            static_cast<double>(heap_bytes) * std::clamp(reserve_share, 0.0f, 0.5f) / static_cast<double>(block_bytes));
    }
    VmaPool pool = VK_NULL_HANDLE;
    VkResult created = vmaCreatePool(allocator_, &pool_info, &pool);
    if (created != VK_SUCCESS && pool_info.minBlockCount > 0) {
        pool_info.minBlockCount = 0;
        created = vmaCreatePool(allocator_, &pool_info, &pool);
    }
    if (created != VK_SUCCESS) {
        throw_vk_failure("vmaCreatePool", created);
    }
    vmaSetPoolName(allocator_, pool, name);
    return pool;
}

VmaPool VmaGpuAllocator::pool_handle(const GpuMemoryPool pool) const noexcept {
    switch (pool) {
        case GpuMemoryPool::section:
            return section_pool_;
        case GpuMemoryPool::build_scratch:
            return scratch_pool_;
        case GpuMemoryPool::general:
        case GpuMemoryPool::count:
            return VK_NULL_HANDLE;
    }
    return VK_NULL_HANDLE;
}

VmaPool VmaGpuAllocator::placement_pool(const GpuBufferDesc& desc) const noexcept {
    if ((desc.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
        return VK_NULL_HANDLE;
    }
    switch (desc.pool) {
        case GpuMemoryPool::section:
            return (desc.usage & ~k_section_pool_usage) == 0
                    && desc.size <= k_section_max_pooled_bytes
                ? section_pool_
                : VK_NULL_HANDLE;
        case GpuMemoryPool::build_scratch:
            return (desc.usage & ~k_scratch_pool_usage) == 0
                ? scratch_pool_
                : VK_NULL_HANDLE;
        case GpuMemoryPool::general:
        case GpuMemoryPool::count:
            return VK_NULL_HANDLE;
    }
    return VK_NULL_HANDLE;
}

BufferResource VmaGpuAllocator::create_buffer(const GpuBufferDesc& desc) {
    if (desc.size == 0
        || desc.pool == GpuMemoryPool::count
        || !power_of_two_or_zero(desc.alignment)) {
        throw std::invalid_argument("gpu-buffer-desc-invalid");
    }
    const VkDeviceSize limit = pool_byte_limit(desc.pool);
    if (limit != 0) {
        const VkDeviceSize held = pool_bytes(desc.pool);
        if (desc.size > limit || held > limit - desc.size) {
            throw GpuMemoryBudgetExhaustedError(
                "gpu-memory-pool-limit pool=" + std::to_string(pool_index(desc.pool))
                + " bytes=" + std::to_string(desc.size)
                + " held=" + std::to_string(held)
                + " limit=" + std::to_string(limit));
        }
    }

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = desc.size;
    buffer_info.usage = desc.usage;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo placement{};
    placement.requiredFlags = desc.properties;
    const bool host_write = (desc.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    if (host_write) {
        // Coherent and mapped for life: nothing is flushed. Asked for
        // device-local too, it goes where the host writes video memory
        // (resizable BAR, or the 256 MB window without it), so the shaders
        // that read it do not cross the bus, and to system memory where that
        // is full or missing; otherwise to system memory.
        const bool device_read = (desc.properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        placement.usage = device_read ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        placement.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
            | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        placement.requiredFlags = (desc.properties & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            | k_host_write_properties;
        placement.preferredFlags = desc.properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    } else {
        placement.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    }
    placement.minAlignment = desc.alignment;
    if (desc.pool == GpuMemoryPool::build_scratch) {
        placement.minAlignment = std::max(placement.minAlignment, scratch_alignment_);
    }
    placement.pool = placement_pool(desc);

    BufferResource result{};
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocation_info{};
    const VkResult created = vmaCreateBuffer(
        allocator_,
        &buffer_info,
        &placement,
        &result.buffer,
        &allocation,
        &allocation_info);
    if (created == VK_ERROR_OUT_OF_DEVICE_MEMORY && desc.pool != GpuMemoryPool::general) {
        throw GpuMemoryBudgetExhaustedError(
            "gpu-memory-out-of-device-memory pool=" + std::to_string(pool_index(desc.pool))
            + " bytes=" + std::to_string(desc.size));
    }
    if (created != VK_SUCCESS) {
        throw_vk_failure("vmaCreateBuffer", created);
    }
    result.memory = gpu_allocation(allocation);
    result.size = desc.size;
    result.mapped = allocation_info.pMappedData;
    result.allocation_size = allocation_info.size;
    vmaGetAllocationMemoryProperties(allocator_, allocation, &result.memory_properties);
    if (host_write && result.mapped == nullptr) {
        vmaDestroyBuffer(allocator_, result.buffer, allocation);
        throw std::runtime_error("gpu-host-buffer-not-mapped");
    }
    return result;
}

void VmaGpuAllocator::destroy_buffer(
    const VkBuffer buffer,
    const GpuAllocation allocation) noexcept {
    if (buffer == VK_NULL_HANDLE && allocation == nullptr) {
        return;
    }
    vmaDestroyBuffer(allocator_, buffer, vma_allocation(allocation));
}

ImageResource VmaGpuAllocator::create_image(const VkImageCreateInfo& info) {
    VmaAllocationCreateInfo placement{};
    placement.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    placement.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    ImageResource image{};
    VmaAllocation allocation = VK_NULL_HANDLE;
    const VkResult created = vmaCreateImage(
        allocator_,
        &info,
        &placement,
        &image.image,
        &allocation,
        nullptr);
    if (created != VK_SUCCESS) {
        throw_vk_failure("vmaCreateImage", created);
    }
    image.memory = gpu_allocation(allocation);
    image.width = info.extent.width;
    image.height = info.extent.height;
    image.format = info.format;
    return image;
}

void VmaGpuAllocator::destroy_image(
    const VkImage image,
    const GpuAllocation allocation) noexcept {
    if (image == VK_NULL_HANDLE && allocation == nullptr) {
        return;
    }
    vmaDestroyImage(allocator_, image, vma_allocation(allocation));
}

VkDeviceSize VmaGpuAllocator::pool_bytes(const GpuMemoryPool pool) const {
    const VmaPool handle = pool_handle(pool);
    if (handle == VK_NULL_HANDLE) {
        return 0;
    }
    VmaStatistics statistics{};
    vmaGetPoolStatistics(allocator_, handle, &statistics);
    return statistics.allocationBytes;
}

VkDeviceSize VmaGpuAllocator::pool_byte_limit(const GpuMemoryPool pool) const noexcept {
    return pool_handle(pool) == VK_NULL_HANDLE
        ? 0
        : limits_[pool_index(pool)].load(std::memory_order_relaxed);
}

void VmaGpuAllocator::set_pool_byte_limit(
    const GpuMemoryPool pool,
    const VkDeviceSize bytes) noexcept {
    if (pool_handle(pool) != VK_NULL_HANDLE) {
        limits_[pool_index(pool)].store(bytes, std::memory_order_relaxed);
    }
}

std::vector<GpuHeapBudget> VmaGpuAllocator::heap_budgets() {
    // A new frame index makes VMA fetch the driver's budget now.
    vmaSetCurrentFrameIndex(
        allocator_,
        budget_frame_.fetch_add(1, std::memory_order_relaxed) + 1u);
    const VkPhysicalDeviceMemoryProperties* memory = nullptr;
    vmaGetMemoryProperties(allocator_, &memory);
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(allocator_, budgets.data());
    std::vector<GpuHeapBudget> heaps;
    heaps.reserve(memory->memoryHeapCount);
    for (std::uint32_t index = 0; index < memory->memoryHeapCount; ++index) {
        const VmaBudget& budget = budgets[index];
        GpuHeapBudget heap{};
        heap.device_local =
            (memory->memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        heap.size_bytes = memory->memoryHeaps[index].size;
        heap.usage_bytes = budget.usage;
        heap.budget_bytes = budget.budget;
        heap.block_count = budget.statistics.blockCount;
        heap.allocation_count = budget.statistics.allocationCount;
        heap.block_bytes = budget.statistics.blockBytes;
        heap.allocation_bytes = budget.statistics.allocationBytes;
        heaps.push_back(heap);
    }
    return heaps;
}

}  // namespace

std::unique_ptr<GpuAllocator> create_gpu_allocator(const GpuAllocatorCreateInfo& info) {
    return std::make_unique<VmaGpuAllocator>(info);
}

}  // namespace renderer::device
