#pragma once

// Draws the frame's lightning (world_rt_lightning.h) into the picture it
// shows, after Ray Reconstruction (shaders/world_rt_bolt.comp): one dispatch
// of the screen tiles the channels reach, and nothing without a lit one.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "world_rt_lightning.h"

namespace renderer::frame {

struct WorldRtBoltPass {
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    // A frame submit slot's set and its pieces, tiles and indices, written
    // only after the slot's previous frame retired.
    struct Slot {
        VkDescriptorSet set = VK_NULL_HANDLE;
        device::BufferResource buffer{};
        VkDeviceAddress address = 0;
    };
    std::vector<Slot> slots;
    WorldRtBoltDraw draw;
    // Pieces the caps left out, over all frames.
    std::uint64_t dropped = 0;
};

// Throws where it cannot be made; not per frame.
void create_world_rt_bolt_pass(device::GpuRuntimeContext& runtime, WorldRtBoltPass& pass, std::size_t slot_count);

// After the device is idle.
void destroy_world_rt_bolt_pass(device::GpuRuntimeContext& runtime, WorldRtBoltPass& pass);

struct WorldRtBoltPassInput {
    WorldRtBoltView view;
    std::span<const WorldRtBoltStrike> strikes;
    float intensity_per_metre = 0.0f;
    float colour[3]{1.0f, 1.0f, 1.0f};
    // The picture, RGBA32F in GENERAL, unexposed (cd/m^2), at the view's
    // extent.
    VkImageView target = VK_NULL_HANDLE;
    // The frame's view depth, R32F in GENERAL; its extent and its rays'
    // jitter (render px).
    VkImageView depth = VK_NULL_HANDLE;
    VkExtent2D depth_extent{};
    float jitter[2]{};
};

// After the frame's writes to both images; what it writes, compute reads
// after it see. False where there was nothing to draw.
bool record_world_rt_bolt(device::GpuRuntimeContext& runtime, WorldRtBoltPass& pass, std::uint32_t slot,
    VkCommandBuffer cmd, const WorldRtBoltPassInput& input);

}  // namespace renderer::frame
