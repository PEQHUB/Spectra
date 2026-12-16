#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <vulkan/vulkan.h>

#include "../device/gpu_resources.h"

namespace renderer::scene {

// Immutable projection of one bottom-level acceleration-structure allocation.
// Committed scene records carry it into the TLAS instances a frame records.
struct BlasGpuBindingSnapshot {
    std::uint64_t allocation_generation = 0;
    std::uint64_t resource_generation = 0;
    std::string dimension;
    std::string identity_key;
    std::string payload_hash;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkBuffer storage_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation storage_memory = VK_NULL_HANDLE;
    VkDeviceSize storage_size = 0;
    VkDeviceAddress address = 0;
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation vertex_memory = VK_NULL_HANDLE;
    VkDeviceSize vertex_size = 0;
};

struct BlasGenerationPublication {
    std::shared_ptr<const BlasGpuBindingSnapshot> binding;

    bool valid() const noexcept {
        return binding != nullptr;
    }
};

struct BlasGenerationPublishInfo {
    std::uint64_t allocation_generation = 0;
    std::uint64_t resource_generation = 0;
    std::string_view dimension;
    std::string_view identity_key;
    std::string_view payload_hash;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkBuffer storage_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation storage_memory = VK_NULL_HANDLE;
    VkDeviceSize storage_size = 0;
    VkDeviceAddress address = 0;
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation vertex_memory = VK_NULL_HANDLE;
    VkDeviceSize vertex_size = 0;
};

inline bool blas_binding_physical_view_valid(
    const BlasGpuBindingSnapshot& binding) noexcept {
    return binding.allocation_generation != 0
        && !binding.identity_key.empty()
        && !binding.payload_hash.empty()
        && binding.handle != VK_NULL_HANDLE
        && binding.storage_buffer != VK_NULL_HANDLE
        && binding.storage_memory != VK_NULL_HANDLE
        && binding.storage_size != 0
        && binding.address != 0
        && binding.vertex_buffer != VK_NULL_HANDLE
        && binding.vertex_memory != VK_NULL_HANDLE
        && binding.vertex_size != 0;
}

inline BlasGenerationPublication publish_blas_generation(
    const BlasGenerationPublishInfo& info) {
    auto binding = std::make_shared<BlasGpuBindingSnapshot>();
    binding->allocation_generation = info.allocation_generation;
    binding->resource_generation = info.resource_generation;
    binding->dimension = info.dimension;
    binding->identity_key = info.identity_key;
    binding->payload_hash = info.payload_hash;
    binding->handle = info.handle;
    binding->storage_buffer = info.storage_buffer;
    binding->storage_memory = info.storage_memory;
    binding->storage_size = info.storage_size;
    binding->address = info.address;
    binding->vertex_buffer = info.vertex_buffer;
    binding->vertex_memory = info.vertex_memory;
    binding->vertex_size = info.vertex_size;
    if (!blas_binding_physical_view_valid(*binding)) {
        throw std::invalid_argument("blas-generation-physical-view-invalid");
    }
    return BlasGenerationPublication{std::move(binding)};
}

}  // namespace renderer::scene
