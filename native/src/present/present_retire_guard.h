#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>

#include "frame_submit_context.h"

namespace renderer::present {

struct PresentContext;

struct SwapchainCommandBufferRetireGuardStatus {
    VkResult result = VK_SUCCESS;
    std::uint32_t image_index = 0;
    std::uint64_t required_value = 0;
    std::uint64_t completed_value = 0;
    bool ready = true;
};

void note_swapchain_command_buffer_retire_skip(
    PresentContext& present,
    const SwapchainCommandBufferRetireGuardStatus& status);
void clear_swapchain_command_buffer_retire_blocker(PresentContext& present);
SwapchainCommandBufferRetireGuardStatus swapchain_retire_backpressure_status(
    const PresentContext& present,
    const FrameSubmitContext& submit,
    VkDevice device);
SwapchainCommandBufferRetireGuardStatus swapchain_all_images_retired_status(
    const PresentContext& present,
    const FrameSubmitContext& submit,
    VkDevice device);

}  // namespace renderer::present
