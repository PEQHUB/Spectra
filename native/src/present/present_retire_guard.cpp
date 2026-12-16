#include "present_retire_guard.h"

#include <stdexcept>

#include "frame_submit_context.h"
#include "present_context.h"

namespace renderer::present {

SwapchainCommandBufferRetireGuardStatus swapchain_retire_backpressure_status(
    const PresentContext& present,
    const FrameSubmitContext& submit,
    VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        throw std::invalid_argument("swapchain_retire_backpressure_status has no Vulkan device");
    }

    SwapchainCommandBufferRetireGuardStatus status{};
    if (present.swapchain_images.empty() || submit.frame_retire_timeline == VK_NULL_HANDLE) {
        return status;
    }

    status.result = vkGetSemaphoreCounterValue(
        device,
        submit.frame_retire_timeline,
        &status.completed_value);
    if (status.result != VK_SUCCESS) {
        status.ready = false;
        return status;
    }

    bool saw_in_flight_image = false;
    for (std::uint32_t image_index = 0;
         image_index < static_cast<std::uint32_t>(present.swapchain_images.size());
         ++image_index) {
        const std::uint64_t required_value =
            present.swapchain_images[image_index].last_submitted_frame_retire_signal_value;
        if (required_value == 0 || required_value <= status.completed_value) {
            status.ready = true;
            return status;
        }

        saw_in_flight_image = true;
        if (status.required_value == 0 || required_value < status.required_value) {
            status.image_index = image_index;
            status.required_value = required_value;
        }
    }

    status.ready = !saw_in_flight_image;
    return status;
}

SwapchainCommandBufferRetireGuardStatus swapchain_all_images_retired_status(
    const PresentContext& present,
    const FrameSubmitContext& submit,
    VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        throw std::invalid_argument("swapchain_all_images_retired_status has no Vulkan device");
    }

    SwapchainCommandBufferRetireGuardStatus status{};
    if (present.swapchain_images.empty() || submit.frame_retire_timeline == VK_NULL_HANDLE) {
        return status;
    }

    status.result = vkGetSemaphoreCounterValue(
        device,
        submit.frame_retire_timeline,
        &status.completed_value);
    if (status.result != VK_SUCCESS) {
        status.ready = false;
        return status;
    }

    status.ready = true;
    for (std::uint32_t image_index = 0;
         image_index < static_cast<std::uint32_t>(present.swapchain_images.size());
         ++image_index) {
        const std::uint64_t required_value =
            present.swapchain_images[image_index].last_submitted_frame_retire_signal_value;
        if (required_value == 0 || required_value <= status.completed_value) {
            continue;
        }
        status.ready = false;
        if (status.required_value == 0 || required_value < status.required_value) {
            status.image_index = image_index;
            status.required_value = required_value;
        }
    }
    return status;
}

void note_swapchain_command_buffer_retire_skip(
    PresentContext& present,
    const SwapchainCommandBufferRetireGuardStatus& status) {
    present.command_buffer_retire_blocked = true;
    ++present.command_buffer_retire_skip_count;
    present.command_buffer_retire_blocked_image_index = status.image_index;
    present.command_buffer_retire_required_value = status.required_value;
    present.command_buffer_retire_completed_value = status.completed_value;
}

void clear_swapchain_command_buffer_retire_blocker(PresentContext& present) {
    present.command_buffer_retire_blocked = false;
    present.command_buffer_retire_blocked_image_index = 0;
    present.command_buffer_retire_required_value = 0;
    present.command_buffer_retire_completed_value = 0;
}

}  // namespace renderer::present
