#pragma once

#include <cstdint>
#include <memory>

#include <vulkan/vulkan.h>

#include "world_rt_lighting_binding_snapshot.h"
#include "world_rt_tlas_binding_snapshot.h"

namespace renderer::frame {

// Identity of every immutable physical generation from which one WORLD
// descriptor set is projected. Raw Vulkan handle equality is deliberately not
// an identity: handles may be numerically reused after destruction.
struct WorldRtDescriptorRootIdentity {
    std::uint64_t world_generation = 0;
    std::uint64_t dimension_id_hash = 0;
    std::uint64_t resource_generation = 0;
    std::uint64_t static_scene_generation = 0;
    std::uint64_t section_table_generation = 0;
    std::uint64_t lighting_allocation_generation = 0;
    std::uint64_t tlas_allocation_generation = 0;
    std::uint64_t tlas_content_generation = 0;
    std::uint32_t blas_instance_count = 0;

    bool valid() const noexcept {
        return world_generation != 0
            && dimension_id_hash != 0
            && resource_generation != 0
            && static_scene_generation != 0
            && section_table_generation != 0
            && lighting_allocation_generation != 0
            && tlas_allocation_generation != 0
            && tlas_content_generation != 0;
    }

    bool operator==(const WorldRtDescriptorRootIdentity&) const = default;
};

// Immutable descriptor-facing projection of one recorded frame. The picked
// lights, the TLAS and the section table belong to the frame's submit slot and
// are only replaced or rewritten after that slot's frame retired, so a
// displaced allocation is destroyed at once.
struct WorldRtDescriptorRootSnapshot {
    WorldRtDescriptorRootIdentity identity{};
    VkBuffer section_table = VK_NULL_HANDLE;
    VkDeviceSize section_table_range = 0;
    std::shared_ptr<const WorldRtLightingGpuBindingSnapshot> lighting;
    std::shared_ptr<const WorldRtTlasGpuBindingSnapshot> tlas;

    bool valid() const noexcept {
        if (!identity.valid()
            || section_table == VK_NULL_HANDLE
            || section_table_range == 0
            || lighting == nullptr
            || tlas == nullptr || tlas->handle == VK_NULL_HANDLE) {
            return false;
        }
        return lighting->allocation_generation
                == identity.lighting_allocation_generation
            && lighting->world_generation == identity.world_generation
            && lighting->dimension_id_hash == identity.dimension_id_hash
            && lighting->resource_generation == identity.resource_generation
            && lighting->selection_revision != 0
            && tlas->allocation_generation
                == identity.tlas_allocation_generation
            && tlas->content_generation == identity.tlas_content_generation
            && tlas->world_generation == identity.world_generation
            && tlas->dimension_id_hash == identity.dimension_id_hash
            && tlas->resource_generation == identity.resource_generation
            && tlas->selection_revision == lighting->selection_revision
            && tlas->instance_count == identity.blas_instance_count;
    }
};

}  // namespace renderer::frame
