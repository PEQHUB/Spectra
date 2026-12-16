#include "world_rt_descriptor_cache.h"

namespace renderer::frame {

WorldRtDescriptorPhysicalIdentity world_rt_descriptor_physical_identity(
    const WorldRtDescriptorRootIdentity& root) noexcept {
    return WorldRtDescriptorPhysicalIdentity{
        root.world_generation,
        root.dimension_id_hash,
        root.resource_generation,
        root.static_scene_generation,
        root.section_table_generation,
        root.lighting_allocation_generation,
        root.tlas_allocation_generation,
        root.tlas_content_generation,
        root.blas_instance_count};
}

bool world_rt_descriptor_cache_matches(
    const WorldRtDescriptorCache& cache,
    const WorldRtDescriptorCacheKey& key) noexcept {
    return cache.key_valid && key.valid() && cache.key == key;
}

void remember_world_rt_descriptor_cache_key(
    WorldRtDescriptorCache& cache,
    const WorldRtDescriptorCacheKey& key) noexcept {
    cache.key = key;
    cache.key_valid = key.valid();
}

void clear_world_rt_descriptor_cache_key(
    WorldRtDescriptorCache& cache) noexcept {
    cache.key = {};
    cache.key_valid = false;
}

void destroy_world_rt_descriptor_cache(
    WorldRtDescriptorCache& cache,
    const VkDevice device) {
    if (device != VK_NULL_HANDLE && cache.pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, cache.pool, nullptr);
    }
    cache = {};
}

}  // namespace renderer::frame
