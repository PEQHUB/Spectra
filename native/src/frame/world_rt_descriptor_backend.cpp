#include "world_rt_descriptor_backend.h"

#include <array>
#include <span>
#include <stdexcept>
#include <string>

#include "../device/gpu_runtime.h"

namespace renderer::frame {
namespace {

struct WorldRtDescriptorProjection {
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    std::array<VkImageView, 9> images{};
    VkBuffer section_table = VK_NULL_HANDLE;
    VkDeviceSize section_table_range = 0;
    VkBuffer light_tree = VK_NULL_HANDLE;
    VkBuffer camera_history = VK_NULL_HANDLE;
    VkBuffer sheet_tiles = VK_NULL_HANDLE;
    WorldRtDescriptorVolumes volumes{};
};

struct WorldRtDescriptorWriteStorage {
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkWriteDescriptorSetAccelerationStructureKHR acceleration_structure{};
    std::array<VkDescriptorImageInfo, 9> images{};
    std::array<VkDescriptorImageInfo, 20> volumes{};
    std::array<VkDescriptorBufferInfo, 4> buffers{};
    std::array<VkWriteDescriptorSet, kWorldRtDescriptorWriteCount> writes{};
};

void check(const VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        const std::string message = std::string(where) + " failed with VkResult "
            + std::to_string(static_cast<int>(result));
        if (result == VK_ERROR_DEVICE_LOST) {
            throw device::VulkanDeviceLostError(message);
        }
        throw std::runtime_error(message);
    }
}

void validate_backend_context(const WorldRtDescriptorBackendContext context) {
    if (context.device == VK_NULL_HANDLE
        || context.update_descriptor_sets == nullptr) {
        throw std::runtime_error("WORLD descriptor backend is incomplete");
    }
}

WorldRtDescriptorCacheKey make_descriptor_cache_key(
    const WorldRtDescriptorRootSnapshot& root,
    const WorldRtFrameResourceToken& resource_token,
    const VkDescriptorSet set,
    const VkDescriptorSetLayout layout,
    const VkDeviceSize camera_history_range,
    const WorldRtDescriptorVolumes& volumes) {
    WorldRtDescriptorCacheKey key{};
    key.volumes_generation = volumes.generation;
    key.view_latest = volumes.view_latest;
    key.physical_root = world_rt_descriptor_physical_identity(root.identity);
    key.resource_slot_index = resource_token.slot_index;
    key.resource_slot_generation = resource_token.slot_generation;
    key.set = set;
    key.layout = layout;
    key.camera_history_range = camera_history_range;
    if (!key.valid()) {
        throw std::runtime_error("WORLD descriptor cache key is incomplete");
    }
    return key;
}

WorldRtDescriptorProjection project_world_rt_descriptors(
    const WorldRtDescriptorRootSnapshot& root,
    const WorldRtFrameResources& resources,
    const WorldRtDescriptorVolumes& volumes,
    const VkDescriptorSet set,
    const VkDeviceSize camera_history_range) {
    if (!volumes.valid()) {
        throw std::runtime_error("WORLD descriptor frame has no cloud volumes");
    }
    if (!root.valid()) {
        throw std::runtime_error(
            "WORLD descriptor frame has no complete physical root");
    }
    if (set == VK_NULL_HANDLE) {
        throw std::runtime_error("WORLD descriptor frame has no descriptor set");
    }
    if (camera_history_range == 0
        || resources.camera_history.buffer == VK_NULL_HANDLE
        || resources.camera_history.size < camera_history_range) {
        throw std::runtime_error(
            "WORLD descriptor frame has no complete camera history buffer");
    }

    const WorldRtLightingGpuBindingSnapshot& lighting = *root.lighting;
    const WorldRtTlasGpuBindingSnapshot& tlas = *root.tlas;

    if (tlas.handle == VK_NULL_HANDLE) {
        throw std::runtime_error("WORLD descriptor root has no TLAS");
    }
    if (lighting.light_tree == VK_NULL_HANDLE) {
        throw std::runtime_error(
            "WORLD descriptor root has no light tree");
    }
    if (resources.radiance.view == VK_NULL_HANDLE
        || resources.linear_depth.view == VK_NULL_HANDLE
        || resources.diffuse_albedo.view == VK_NULL_HANDLE
        || resources.normal_roughness.view == VK_NULL_HANDLE
        || resources.motion_vector.view == VK_NULL_HANDLE
        || resources.specular_albedo.view == VK_NULL_HANDLE
        || resources.specular_hit_distance.view == VK_NULL_HANDLE
        || resources.transparency.view == VK_NULL_HANDLE
        || resources.transparency_motion.view == VK_NULL_HANDLE) {
        throw std::runtime_error(
            "WORLD descriptor frame has incomplete storage image resources");
    }

    WorldRtDescriptorProjection projection{};
    projection.set = set;
    projection.tlas = tlas.handle;
    projection.images = {
        resources.radiance.view,
        resources.linear_depth.view,
        resources.diffuse_albedo.view,
        resources.normal_roughness.view,
        resources.motion_vector.view,
        resources.specular_albedo.view,
        resources.specular_hit_distance.view,
        resources.transparency.view,
        resources.transparency_motion.view};
    projection.section_table = root.section_table;
    projection.section_table_range = root.section_table_range;
    projection.light_tree = lighting.light_tree;
    projection.camera_history = resources.camera_history.buffer;
    projection.sheet_tiles = resources.sheet_tiles.buffer;
    projection.volumes = volumes;
    return projection;
}

void build_world_rt_descriptor_writes(
    WorldRtDescriptorWriteStorage& update,
    const WorldRtDescriptorProjection& bindings,
    const VkDeviceSize camera_history_range) noexcept {
    update = {};
    update.tlas = bindings.tlas;
    update.acceleration_structure.sType =
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    update.acceleration_structure.accelerationStructureCount = 1;
    update.acceleration_structure.pAccelerationStructures = &update.tlas;

    for (std::size_t index = 0; index < update.images.size(); ++index) {
        update.images[index] = VkDescriptorImageInfo{
            VK_NULL_HANDLE,
            bindings.images[index],
            VK_IMAGE_LAYOUT_GENERAL};
    }
    update.buffers[0] = VkDescriptorBufferInfo{
        bindings.section_table, 0, bindings.section_table_range};
    update.buffers[1] = VkDescriptorBufferInfo{
        bindings.light_tree, 0, VK_WHOLE_SIZE};
    update.buffers[2] = VkDescriptorBufferInfo{
        bindings.camera_history, 0, camera_history_range};

    auto storage_image = [&](const std::size_t write_index,
                             const std::uint32_t binding,
                             const std::size_t image_index) {
        VkWriteDescriptorSet& write = update.writes[write_index];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = bindings.set;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        write.pImageInfo = &update.images[image_index];
    };
    auto storage_buffer = [&](const std::size_t write_index,
                              const std::uint32_t binding,
                              const std::size_t buffer_index) {
        VkWriteDescriptorSet& write = update.writes[write_index];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = bindings.set;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &update.buffers[buffer_index];
    };

    update.writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    update.writes[0].pNext = &update.acceleration_structure;
    update.writes[0].dstSet = bindings.set;
    update.writes[0].dstBinding = 0;
    update.writes[0].descriptorCount = 1;
    update.writes[0].descriptorType =
        VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    storage_image(1, 1, 0);
    storage_buffer(2, 6, 0);
    storage_image(3, 7, 1);
    storage_image(4, 8, 2);
    storage_image(5, 9, 3);
    storage_buffer(6, 10, 1);
    storage_image(7, 11, 4);
    storage_buffer(8, 12, 2);
    storage_image(9, 13, 5);
    storage_image(10, 14, 6);
    storage_image(11, 15, 7);
    storage_image(32, 36, 8);
    update.buffers[3] = VkDescriptorBufferInfo{bindings.sheet_tiles, 0, VK_WHOLE_SIZE};
    storage_buffer(33, 37, 3);
    update.volumes[0] = VkDescriptorImageInfo{bindings.volumes.repeat_sampler, bindings.volumes.noise, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[1] = VkDescriptorImageInfo{bindings.volumes.clamp_sampler, bindings.volumes.shadow, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[2] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.noise, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[3] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.shadow, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[4] = VkDescriptorImageInfo{
        bindings.volumes.environment_sampler, bindings.volumes.environment, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[5] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.environment, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[6] = VkDescriptorImageInfo{
        bindings.volumes.clamp_sampler, bindings.volumes.far_shadow, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[7] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.far_shadow, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[8] = VkDescriptorImageInfo{
        bindings.volumes.environment_sampler, bindings.volumes.environment_height, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[9] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.environment_height, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[10] =
        VkDescriptorImageInfo{bindings.volumes.clamp_sampler, bindings.volumes.map, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[11] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.map, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[12] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.view_samples, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[13] =
        VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.view_sample_depths, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[14] =
        VkDescriptorImageInfo{bindings.volumes.clamp_sampler, bindings.volumes.view_history, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[15] = VkDescriptorImageInfo{
        bindings.volumes.clamp_sampler, bindings.volumes.view_history_depths, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[16] = VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.view_resolved, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[17] =
        VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.view_resolved_depths, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[18] = VkDescriptorImageInfo{
        bindings.volumes.high_noise_sampler, bindings.volumes.high_noise, VK_IMAGE_LAYOUT_GENERAL};
    update.volumes[19] =
        VkDescriptorImageInfo{VK_NULL_HANDLE, bindings.volumes.high_noise_base, VK_IMAGE_LAYOUT_GENERAL};
    for (std::uint32_t volume = 0; volume < 20; ++volume) {
        VkWriteDescriptorSet& write = update.writes[12 + volume];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = bindings.set;
        write.dstBinding = 16 + volume;
        write.descriptorCount = 1;
        write.descriptorType = volume < 2 || volume == 4 || volume == 6 || volume == 8 || volume == 10
                || volume == 14 || volume == 15 || volume == 18
            ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        write.pImageInfo = &update.volumes[volume];
    }
}

WorldRtDescriptorUpdateResult update_world_rt_descriptors(
    const WorldRtDescriptorBackendContext context,
    WorldRtDescriptorCache& cache,
    const WorldRtDescriptorCacheKey& key,
    const WorldRtDescriptorProjection& bindings,
    const VkDeviceSize camera_history_range) {
    WorldRtDescriptorWriteStorage update{};
    build_world_rt_descriptor_writes(
        update,
        bindings,
        camera_history_range);
    std::array<VkWriteDescriptorSet, kWorldRtDescriptorWriteCount>
        active_writes{};
    std::uint32_t write_count = 0;
    for (const VkWriteDescriptorSet& write : update.writes) {
        if (write.sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET) {
            active_writes[write_count++] = write;
        }
    }
    context.update_descriptor_sets(
        context.device,
        write_count,
        active_writes.data(),
        0,
        nullptr);
    remember_world_rt_descriptor_cache_key(cache, key);
    return WorldRtDescriptorUpdateResult{true, false};
}

}  // namespace

WorldRtDescriptorSetAcquireResult acquire_world_rt_descriptor_set(
    const WorldRtDescriptorBackendContext context,
    WorldRtDescriptorCache& cache,
    const VkDescriptorSetLayout layout) {
    validate_backend_context(context);
    WorldRtDescriptorSetAcquireResult result{};
    if (cache.pool != VK_NULL_HANDLE
        && cache.set != VK_NULL_HANDLE
        && cache.layout == layout) {
        result.set = cache.set;
        result.cache_hit = true;
        return result;
    }

    destroy_world_rt_descriptor_cache(cache, context.device);

    std::array<VkDescriptorPoolSize, 4> pool_sizes{};
    pool_sizes[0] = VkDescriptorPoolSize{
        VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1};
    pool_sizes[1] = VkDescriptorPoolSize{
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 20};
    pool_sizes[2] = VkDescriptorPoolSize{
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    pool_sizes[3] = VkDescriptorPoolSize{
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 9};

    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount =
        static_cast<std::uint32_t>(pool_sizes.size());
    pool_info.pPoolSizes = pool_sizes.data();
    check(
        vkCreateDescriptorPool(
            context.device,
            &pool_info,
            nullptr,
            &cache.pool),
        "vkCreateDescriptorPool world rt");

    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = cache.pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &layout;
    check(
        vkAllocateDescriptorSets(
            context.device,
            &alloc_info,
            &cache.set),
        "vkAllocateDescriptorSets world rt");

    cache.layout = layout;
    result.set = cache.set;
    result.created = true;
    return result;
}

WorldRtDescriptorSetAcquireResult acquire_prewarmed_world_rt_descriptor_set(
    const WorldRtDescriptorCache& cache,
    const VkDescriptorSetLayout layout) {
    WorldRtDescriptorSetAcquireResult result{};
    if (layout == VK_NULL_HANDLE
        || cache.pool == VK_NULL_HANDLE
        || cache.set == VK_NULL_HANDLE
        || cache.layout != layout) {
        throw std::runtime_error(
            "WORLD descriptor set cache was not prewarmed before frame record");
    }
    result.set = cache.set;
    result.cache_hit = true;
    return result;
}

WorldRtDescriptorFrameResult resolve_world_rt_descriptor_frame(
    const WorldRtDescriptorFrameRequest& request) {
    validate_backend_context(request.backend);
    if (request.cache == nullptr) {
        throw std::runtime_error("WORLD descriptor frame has no cache");
    }
    if (request.descriptor_root == nullptr || !request.descriptor_root->valid()) {
        throw std::runtime_error("WORLD descriptor frame has no descriptor root");
    }
    if (request.frame_resource_lease == nullptr
        || !request.frame_resource_lease->valid()) {
        throw std::runtime_error("WORLD descriptor frame has no frame-resource lease");
    }
    const WorldRtFrameResourceToken& resource_token =
        request.frame_resource_lease->token();
    if (resource_token.slot_generation == 0) {
        throw std::runtime_error(
            "WORLD descriptor frame has no resource generation token");
    }

    const WorldRtDescriptorRootSnapshot& root = *request.descriptor_root;
    WorldRtDescriptorFrameResult result{};
    result.acquire = acquire_prewarmed_world_rt_descriptor_set(
        *request.cache,
        request.layout);
    result.set = result.acquire.set;
    result.root_identity = root.identity;
    result.resource_token = resource_token;

    const WorldRtDescriptorCacheKey key = make_descriptor_cache_key(
        root,
        resource_token,
        result.set,
        request.layout,
        request.camera_history_range,
        request.volumes);
    if (world_rt_descriptor_cache_matches(*request.cache, key)) {
        result.update.skipped = true;
        return result;
    }

    const WorldRtDescriptorProjection projection =
        project_world_rt_descriptors(
            root,
            request.frame_resource_lease->resources(),
            request.volumes,
            result.set,
            request.camera_history_range);
    result.update = update_world_rt_descriptors(
        request.backend,
        *request.cache,
        key,
        projection,
        request.camera_history_range);
    return result;
}

}  // namespace renderer::frame
