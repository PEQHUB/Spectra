#include "texture_heap.h"

#include <array>

namespace renderer::texture {
namespace {

// The compute passes read the pages too: the water's survey tests cut-outs,
// and the relief surface (rtxpt/relief_surface.h) reads the normal maps' heights,
// as a carved block's intersection does.
constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR
    | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR
    | VK_SHADER_STAGE_COMPUTE_BIT;

}  // namespace

TextureHeap::~TextureHeap() {
    destroy();
}

void TextureHeap::abandon() {
    device_ = VK_NULL_HANDLE;
    for (VkSampler& sampler : samplers_) {
        sampler = VK_NULL_HANDLE;
    }
    layout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    set_ = VK_NULL_HANDLE;
}

bool TextureHeap::create(const VkDevice device, const float max_anisotropy) {
    destroy();
    device_ = device;

    VkSamplerCreateInfo sampler{};
    sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    // Every level of the chain: a zero maxLod would sample level 0 alone.
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    // LevelRenderer's chunk sampler: linear filtering and linear mip
    // interpolation, anisotropic as the filtering option sets it.
    sampler.magFilter = VK_FILTER_LINEAR;
    sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler.anisotropyEnable = max_anisotropy > 1.0f ? VK_TRUE : VK_FALSE;
    sampler.maxAnisotropy = max_anisotropy > 1.0f ? max_anisotropy : 1.0f;
    if (vkCreateSampler(device, &sampler, nullptr, &samplers_[0]) != VK_SUCCESS) {
        destroy();
        return false;
    }
    sampler.magFilter = VK_FILTER_NEAREST;
    sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.anisotropyEnable = VK_FALSE;
    sampler.maxAnisotropy = 1.0f;
    if (vkCreateSampler(device, &sampler, nullptr, &samplers_[1]) != VK_SUCCESS) {
        destroy();
        return false;
    }
    sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler.magFilter = VK_FILTER_LINEAR;
    sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler.anisotropyEnable = max_anisotropy > 1.0f ? VK_TRUE : VK_FALSE;
    sampler.maxAnisotropy = max_anisotropy > 1.0f ? max_anisotropy : 1.0f;
    if (vkCreateSampler(device, &sampler, nullptr, &samplers_[2]) != VK_SUCCESS) {
        destroy();
        return false;
    }

    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[0].descriptorCount = 3;
    bindings[0].stageFlags = kStages;
    bindings[0].pImmutableSamplers = samplers_;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[1].descriptorCount = kMaxTexturePages;
    bindings[1].stageFlags = kStages;
    const std::array<VkDescriptorBindingFlags, 2> binding_flags{
        0,
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT
            | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
    };
    VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    flags_info.bindingCount = static_cast<std::uint32_t>(binding_flags.size());
    flags_info.pBindingFlags = binding_flags.data();
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.pNext = &flags_info;
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
    layout_info.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &layout_) != VK_SUCCESS) {
        destroy();
        return false;
    }

    const std::array<VkDescriptorPoolSize, 2> sizes{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLER, 3},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTexturePages},
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
    pool_info.pPoolSizes = sizes.data();
    if (vkCreateDescriptorPool(device, &pool_info, nullptr, &pool_) != VK_SUCCESS) {
        destroy();
        return false;
    }
    VkDescriptorSetAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate.descriptorPool = pool_;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &layout_;
    if (vkAllocateDescriptorSets(device, &allocate, &set_) != VK_SUCCESS) {
        destroy();
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    free_slots_.clear();
    for (std::uint32_t slot = kMaxTexturePages; slot-- > 0;) {
        free_slots_.push_back(slot);
    }
    return true;
}

void TextureHeap::destroy() {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    if (pool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, pool_, nullptr);
    }
    if (layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
    }
    for (VkSampler& sampler : samplers_) {
        if (sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device_, sampler, nullptr);
            sampler = VK_NULL_HANDLE;
        }
    }
    pool_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    set_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lock(mutex_);
    free_slots_.clear();
}

std::uint32_t TextureHeap::acquire(const VkImageView view) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (set_ == VK_NULL_HANDLE || free_slots_.empty()) {
        return kNoTexturePage;
    }
    const std::uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    // UPDATE_UNUSED_WHILE_PENDING: no frame in flight reads a free slot, so
    // it is written while the set is bound; one writer at a time.
    VkDescriptorImageInfo image{};
    image.imageView = view;
    // A page stays in GENERAL from its creation (texture_store.cpp): later
    // uploads write its free layers while frames sample the others, and every
    // layer the view reaches must be in the layout the descriptor names.
    image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set_;
    write.dstBinding = 1;
    write.dstArrayElement = slot;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    return slot;
}

void TextureHeap::release(const std::uint32_t slot) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (slot < kMaxTexturePages && set_ != VK_NULL_HANDLE) {
        free_slots_.push_back(slot);
    }
}

}  // namespace renderer::texture
