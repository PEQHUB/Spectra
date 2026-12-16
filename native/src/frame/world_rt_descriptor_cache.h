#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>

#include "world_rt_descriptor_root_snapshot.h"

namespace renderer::frame {

// Bindings 0, 1, 6 through 9 and 10 through 37, including the rain buffer.
constexpr std::uint32_t kWorldRtDescriptorWriteCount = 34;

// Descriptor-relevant physical identity. Transaction and publication epochs
// are intentionally absent: they protect queue-submit commit choreography but
// do not change a descriptor while allocation/content generations are stable.
// This lets a recycled submit slot skip writes across frame transactions.
struct WorldRtDescriptorPhysicalIdentity {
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

    bool operator==(const WorldRtDescriptorPhysicalIdentity&) const = default;
};

WorldRtDescriptorPhysicalIdentity world_rt_descriptor_physical_identity(
    const WorldRtDescriptorRootIdentity& root) noexcept;

// Exact immutable identities are the descriptor cache contract. Vulkan handle
// equality is deliberately absent: handles can be numerically reused after an
// allocation dies, while every identity below is generation-owned.
struct WorldRtDescriptorCacheKey {
    WorldRtDescriptorPhysicalIdentity physical_root{};
    std::uint32_t resource_slot_index = 0;
    std::uint64_t resource_slot_generation = 0;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDeviceSize camera_history_range = 0;
    // The clouds' volumes (WorldRtDescriptorVolumes::generation), and which
    // of the view's two states the history is (view_latest).
    std::uint64_t volumes_generation = 0;
    std::uint32_t view_latest = 0;

    bool valid() const noexcept {
        return physical_root.valid()
            && resource_slot_generation != 0
            && set != VK_NULL_HANDLE
            && layout != VK_NULL_HANDLE
            && camera_history_range != 0;
    }

    bool operator==(const WorldRtDescriptorCacheKey&) const = default;
};

struct WorldRtDescriptorCache {
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    WorldRtDescriptorCacheKey key{};
    bool key_valid = false;
};

bool world_rt_descriptor_cache_matches(
    const WorldRtDescriptorCache& cache,
    const WorldRtDescriptorCacheKey& key) noexcept;

void remember_world_rt_descriptor_cache_key(
    WorldRtDescriptorCache& cache,
    const WorldRtDescriptorCacheKey& key) noexcept;

void clear_world_rt_descriptor_cache_key(
    WorldRtDescriptorCache& cache) noexcept;

void destroy_world_rt_descriptor_cache(
    WorldRtDescriptorCache& cache,
    VkDevice device);

}  // namespace renderer::frame
