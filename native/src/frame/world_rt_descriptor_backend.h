#pragma once

#include "world_rt_descriptor_cache.h"
#include "world_rt_descriptor_root_snapshot.h"
#include "world_rt_frame_resources.h"

#include <vulkan/vulkan.h>

namespace renderer::frame {

struct WorldRtDescriptorBackendContext {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkUpdateDescriptorSets update_descriptor_sets = vkUpdateDescriptorSets;
};

struct WorldRtDescriptorSetAcquireResult {
    VkDescriptorSet set = VK_NULL_HANDLE;
    bool cache_hit = false;
    bool created = false;
};

struct WorldRtDescriptorUpdateResult {
    bool updated = false;
    bool skipped = false;
};

// The clouds' volumes (frame/world_rt_clouds.h): sampled at bindings 16 and
// 17, written at 18 and 19; the sky's map, sampled at 20 and written at 21;
// the far shadow map, sampled at 22 and written at 23; the sky's map's
// heights, sampled at 24 and written at 25; the cloud map, sampled at 26 and
// written at 27; the clouds' view, its samples and their depths at 28 and 29,
// its history and depths sampled at 30 and 31, their next state written at
// 32 and 33; the high-cloud/wave mipped 2D noise sampled at 34 and its mip 0
// written at 35. Made with the renderer, not per frame; the generation names
// them. The history and its next state are the view's two states in turn: the
// descriptors follow view_latest, the one that is the history.
struct WorldRtDescriptorVolumes {
    VkImageView noise = VK_NULL_HANDLE;
    VkImageView high_noise = VK_NULL_HANDLE;
    VkImageView high_noise_base = VK_NULL_HANDLE;
    VkImageView shadow = VK_NULL_HANDLE;
    VkImageView environment = VK_NULL_HANDLE;
    VkImageView far_shadow = VK_NULL_HANDLE;
    VkImageView environment_height = VK_NULL_HANDLE;
    VkImageView map = VK_NULL_HANDLE;
    VkImageView view_samples = VK_NULL_HANDLE;
    VkImageView view_sample_depths = VK_NULL_HANDLE;
    VkImageView view_history = VK_NULL_HANDLE;
    VkImageView view_history_depths = VK_NULL_HANDLE;
    VkImageView view_resolved = VK_NULL_HANDLE;
    VkImageView view_resolved_depths = VK_NULL_HANDLE;
    VkSampler repeat_sampler = VK_NULL_HANDLE;
    VkSampler clamp_sampler = VK_NULL_HANDLE;
    VkSampler environment_sampler = VK_NULL_HANDLE;
    VkSampler high_noise_sampler = VK_NULL_HANDLE;
    std::uint64_t generation = 0;
    std::uint32_t view_latest = 0;

    bool valid() const noexcept {
        return noise != VK_NULL_HANDLE && high_noise != VK_NULL_HANDLE && high_noise_base != VK_NULL_HANDLE
            && shadow != VK_NULL_HANDLE && environment != VK_NULL_HANDLE
            && far_shadow != VK_NULL_HANDLE && environment_height != VK_NULL_HANDLE && map != VK_NULL_HANDLE
            && view_samples != VK_NULL_HANDLE && view_sample_depths != VK_NULL_HANDLE
            && view_history != VK_NULL_HANDLE && view_history_depths != VK_NULL_HANDLE
            && view_resolved != VK_NULL_HANDLE && view_resolved_depths != VK_NULL_HANDLE
            && repeat_sampler != VK_NULL_HANDLE && clamp_sampler != VK_NULL_HANDLE
            && environment_sampler != VK_NULL_HANDLE && high_noise_sampler != VK_NULL_HANDLE && generation != 0;
    }
};

struct WorldRtDescriptorFrameRequest {
    WorldRtDescriptorBackendContext backend{};
    WorldRtDescriptorCache* cache = nullptr;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    const WorldRtDescriptorRootSnapshot* descriptor_root = nullptr;
    const WorldRtFrameResourceLease* frame_resource_lease = nullptr;
    VkDeviceSize camera_history_range = 0;
    WorldRtDescriptorVolumes volumes{};
};

struct WorldRtDescriptorFrameResult {
    VkDescriptorSet set = VK_NULL_HANDLE;
    WorldRtDescriptorRootIdentity root_identity{};
    WorldRtFrameResourceToken resource_token{};
    WorldRtDescriptorSetAcquireResult acquire{};
    WorldRtDescriptorUpdateResult update{};
};

WorldRtDescriptorSetAcquireResult acquire_world_rt_descriptor_set(
    WorldRtDescriptorBackendContext context,
    WorldRtDescriptorCache& cache,
    VkDescriptorSetLayout layout);

WorldRtDescriptorSetAcquireResult acquire_prewarmed_world_rt_descriptor_set(
    const WorldRtDescriptorCache& cache,
    VkDescriptorSetLayout layout);

WorldRtDescriptorFrameResult resolve_world_rt_descriptor_frame(
    const WorldRtDescriptorFrameRequest& request);

}  // namespace renderer::frame
