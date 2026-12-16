#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>

namespace renderer::frame {

// The TLAS one WORLD command buffer traces: its submit slot's allocation, as
// built from one selection revision.
struct WorldRtTlasGpuBindingSnapshot {
    std::uint64_t allocation_generation = 0;
    // The selection revision the TLAS was built from.
    std::uint64_t content_generation = 0;
    std::uint64_t world_generation = 0;
    std::uint64_t dimension_id_hash = 0;
    std::uint64_t resource_generation = 0;
    // The selection revision the frame records.
    std::uint64_t selection_revision = 0;
    std::uint32_t instance_count = 0;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
};

}  // namespace renderer::frame
