#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>

namespace renderer::frame {

// The light tree top one WORLD command buffer binds
// (shaders/world_rt_emitters.glsl binding 10): its submit slot's, written for
// that frame's selection (frame/world_rt_lights_pass.h).
struct WorldRtLightingGpuBindingSnapshot {
    std::uint64_t allocation_generation = 0;
    std::uint64_t world_generation = 0;
    std::uint64_t dimension_id_hash = 0;
    std::uint64_t resource_generation = 0;
    // The selection revision the frame records.
    std::uint64_t selection_revision = 0;
    VkBuffer light_tree = VK_NULL_HANDLE;
};

}  // namespace renderer::frame
