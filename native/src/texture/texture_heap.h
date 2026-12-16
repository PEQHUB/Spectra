#pragma once

#include <cstdint>
#include <mutex>
#include <vector>

#include <vulkan/vulkan.h>

// The ray-tracing pipeline's descriptor set 1: every texture page of every
// live texture store (texture_store.h), sampled by index from the hit and
// raygen shaders (shaders/world_rt_textures.glsl).
//
//   binding 0: sampler[3], immutable. 0 filters linearly, with mip maps and
//              anisotropy, for colour and normals, which shaders sample as
//              Minecraft 26.4's sampleNearest does; 1 takes the nearest texel
//              of the nearest level, for maps whose bytes are codes (LabPBR
//              specular) and exact alpha cut-outs; 2 filters as 0 does but
//              repeats past the edges, for the relief a ray marches across a
//              texture's edge (a texture tiles across blocks).
//   binding 1: texture2DArray[kMaxTexturePages], partially bound and updated
//              after bind; the highest binding, as variable counts would
//              need (VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-
//              pBindingFlags-03004), though the count is fixed.
//
// A page slot is written once, when its page is made, and freed once no
// submitted frame can read it. The set lives as long as the renderer.

namespace renderer::texture {

constexpr std::uint32_t kMaxTexturePages = 4096;
constexpr std::uint32_t kNoTexturePage = 0xFFFFFFFFu;

class TextureHeap {
public:
    TextureHeap() = default;
    TextureHeap(const TextureHeap&) = delete;
    TextureHeap& operator=(const TextureHeap&) = delete;
    ~TextureHeap();

    // False when the device cannot hold the set; textures are then omitted
    // and counted.
    bool create(VkDevice device, float max_anisotropy);
    void destroy();
    // The device is lost: forgets every handle without destroying it.
    void abandon();

    VkDescriptorSetLayout layout() const { return layout_; }
    VkDescriptorSet set() const { return set_; }

    // A free page slot written with the view, or kNoTexturePage when every
    // slot is taken.
    std::uint32_t acquire(VkImageView view);
    // The slot can be written again: no frame that reads it is in flight.
    void release(std::uint32_t slot);

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkSampler samplers_[3]{};
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    std::mutex mutex_;
    std::vector<std::uint32_t> free_slots_;
};

}  // namespace renderer::texture
