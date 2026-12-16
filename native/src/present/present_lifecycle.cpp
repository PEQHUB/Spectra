#include "present_lifecycle.h"

#include <cstdint>
#include <stdexcept>
#include <utility>

#include "../device/gpu_runtime.h"

namespace renderer::present {

bool recreate_swapchain_after_frame_idle(const PresentLifecycleRecreateInfo& info) {
    if (info.present == nullptr || info.commands == nullptr || info.allocator == nullptr) {
        throw std::invalid_argument("PresentLifecycleRecreateInfo is missing required context");
    }
    if (info.device == VK_NULL_HANDLE) {
        return false;
    }

    // Keep the active image ring intact until the replacement has acquired all
    // of its images and command buffers.  PresentContext is a value
    // type, but its Vulkan handles are owned by the instance that contains
    // them, so clear the staged resource fields before creating anything.
    PresentContext staged = *info.present;
    staged.swapchain_format = VK_FORMAT_UNDEFINED;
    staged.swapchain_format_name.clear();
    staged.swapchain_extent = VkExtent2D{0, 0};
    staged.swapchain_images.clear();
    staged.command_buffer_retire_blocked = false;
    staged.command_buffer_retire_skip_count = 0;
    staged.command_buffer_retire_blocked_image_index = 0;
    staged.command_buffer_retire_required_value = 0;
    staged.command_buffer_retire_completed_value = 0;

    try {
        create_swapchain(staged, info.device, *info.allocator);
        allocate_swapchain_command_buffers(staged, info.device, *info.commands);
    } catch (const renderer::device::VulkanDeviceLostError& error) {
        // A device-loss result makes every candidate handle's ownership
        // uncertain, including resources created earlier in this function.
        // Do not call Vulkan destruction on the terminal device; discard only
        // host bookkeeping and let process teardown own the abandoned driver
        // state.
        if (info.callbacks.mark_device_blocked != nullptr) {
            info.callbacks.mark_device_blocked(info.user, error.what());
        }
        throw;
    } catch (...) {
        // The active context was never modified.  Only tear down resources
        // owned by the failed candidate, then preserve the original failure.
        free_swapchain_command_buffers(staged, info.device, *info.commands);
        destroy_swapchain(staged, info.device, info.allocator);
        throw;
    }

    // Publish is a single context move.  The old context remains locally
    // owned until its command buffers and swapchain resources are retired.
    PresentContext retired = std::move(*info.present);
    *info.present = std::move(staged);

    if (info.callbacks.reset_temporal_frame_history != nullptr) {
        info.callbacks.reset_temporal_frame_history(info.user);
    }

    free_swapchain_command_buffers(retired, info.device, *info.commands);
    destroy_swapchain(retired, info.device, info.allocator);
    clear_swapchain_recreate_request(*info.present);
    if (info.callbacks.after_swapchain_recreate != nullptr) {
        info.callbacks.after_swapchain_recreate(info.user);
    }
    return true;
}

}  // namespace renderer::present
