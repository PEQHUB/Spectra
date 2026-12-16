#include "present_frame.h"

#include <cstdint>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../device/gpu_runtime.h"
#include "present_lifecycle.h"
#include "present_retire_guard.h"

namespace renderer::present {
namespace {

constexpr const char* k_present_device_lost_skip_reason = "present-device-lost";
constexpr const char* k_present_all_images_frame_retire_in_flight_skip_reason =
    "present-all-images-frame-retire-in-flight";
constexpr const char* k_present_acquired_image_frame_retire_in_flight_skip_reason =
    "present-acquired-image-frame-retire-in-flight";

std::string vk_result_message(const char* where, VkResult result) {
    std::ostringstream out;
    out << where << " failed VkResult=" << static_cast<int>(result);
    return out.str();
}

void check(VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(vk_result_message(where, result));
    }
}

void mark_blocked(const PresentFrameCallbacks& callbacks, void* user, const std::string& reason) {
    if (callbacks.mark_device_blocked != nullptr) {
        callbacks.mark_device_blocked(user, reason.c_str());
    }
}

void signal_blocked(
    const PresentFrameCallbacks& callbacks,
    void* user,
    const std::string& reason) {
    if (callbacks.signal_device_blocked != nullptr) {
        callbacks.signal_device_blocked(user, reason.c_str());
    }
}

bool terminal_device_blocked(const PresentFrameCallbacks& callbacks, void* user) {
    return callbacks.terminal_device_blocked != nullptr
        && callbacks.terminal_device_blocked(user);
}

std::string device_lost_reason(const char* where) {
    std::ostringstream out;
    out << "present-device-lost: " << where << " returned VK_ERROR_DEVICE_LOST";
    return out.str();
}

void mark_device_lost(
    const PresentFrameCallbacks& callbacks,
    void* user,
    const char* where) {
    mark_blocked(callbacks, user, device_lost_reason(where));
}

bool begin_skip_if_device_lost(
    const PresentFrameBeginInfo& info,
    PresentFrameBeginResult& frame,
    VkResult result,
    const char* where) {
    if (result != VK_ERROR_DEVICE_LOST) {
        return false;
    }
    mark_device_lost(info.callbacks, info.user, where);
    frame.skipped = true;
    frame.skip_reason = k_present_device_lost_skip_reason;
    return true;
}

void check_with_device_lost_block(
    const PresentFrameCallbacks& callbacks,
    void* user,
    VkResult result,
    const char* where) {
    if (result == VK_ERROR_DEVICE_LOST) {
        mark_device_lost(callbacks, user, where);
    }
    check(result, where);
}

void apply_command_buffer_retire_skip(
    PresentContext& present,
    PresentFrameBeginResult& frame,
    const SwapchainCommandBufferRetireGuardStatus& status,
    const char* skip_reason) {
    note_swapchain_command_buffer_retire_skip(present, status);
    frame.skipped = true;
    frame.skip_reason = skip_reason;
    frame.command_buffer_retire_skip_count = present.command_buffer_retire_skip_count;
    frame.command_buffer_retire_blocked_image_index = status.image_index;
    frame.command_buffer_retire_required_value = status.required_value;
    frame.command_buffer_retire_completed_value = status.completed_value;
}

void validate_common(
    const PresentContext* present,
    const FrameSubmitContext* submit,
    VkDevice device,
    const char* where) {
    if (present == nullptr || submit == nullptr) {
        std::ostringstream out;
        out << where << " is missing required present context";
        throw std::invalid_argument(out.str());
    }
    if (device == VK_NULL_HANDLE) {
        std::ostringstream out;
        out << where << " has no Vulkan device";
        throw std::invalid_argument(out.str());
    }
}

VkResult acquire_present_image(const PresentFrameBeginInfo& info) {
    FrameSubmitSlot& slot = active_frame_submit_slot(*info.submit);
    return acquire_next_image(*info.present, info.device, &slot.image_index);
}

bool recreate_requested_swapchain(const PresentFrameBeginInfo& info) {
    PresentLifecycleRecreateInfo recreate{};
    recreate.present = info.present;
    recreate.commands = info.commands;
    recreate.device = info.device;
    recreate.allocator = info.allocator;
    recreate.callbacks.mark_device_blocked = info.callbacks.mark_device_blocked;
    recreate.callbacks.reset_temporal_frame_history = info.callbacks.reset_temporal_frame_history;
    recreate.callbacks.after_swapchain_recreate = info.callbacks.after_swapchain_recreate;
    recreate.user = info.user;
    return recreate_swapchain_after_frame_idle(recreate);
}

}  // namespace

PresentFrameBeginResult begin_present_frame_after_idle(const PresentFrameBeginInfo& info) {
    validate_common(info.present, info.submit, info.device, "begin_present_frame_after_idle");
    if (info.commands == nullptr) {
        throw std::invalid_argument("begin_present_frame_after_idle is missing command context");
    }
    if (present_frame_recorded(*info.submit)) {
        const std::string message = "present-frame-already-recorded";
        throw std::runtime_error(message);
    }

    PresentFrameBeginResult frame{};
    if (terminal_device_blocked(info.callbacks, info.user)) {
        frame.skipped = true;
        frame.skip_reason = k_present_device_lost_skip_reason;
        return frame;
    }
    VkResult fence_status = frame_fence_status(*info.submit, info.device);
    if (fence_status == VK_NOT_READY) {
        frame.skipped = true;
        frame.skip_reason = "present-frame-slot-busy";
        return frame;
    }
    if (begin_skip_if_device_lost(info, frame, fence_status, "vkGetFenceStatus frame")) {
        return frame;
    }
    check(fence_status, "vkGetFenceStatus frame");

    if (info.callbacks.after_frame_idle != nullptr) {
        info.callbacks.after_frame_idle(info.user);
    }

    if (swapchain_recreate_requested(*info.present)) {
        VkResult composite_status = VK_SUCCESS;
        if (!host_composite_images_released(*info.present, info.device, &composite_status)) {
            if (begin_skip_if_device_lost(
                    info,
                    frame,
                    composite_status,
                    "vkGetSemaphoreCounterValue host composite")) {
                return frame;
            }
            frame.skipped = true;
            frame.skip_reason = "host-composite-images-in-use";
            return frame;
        }
        if (info.callbacks.host_copies_done != nullptr && !info.callbacks.host_copies_done(info.user)) {
            frame.skipped = true;
            frame.skip_reason = terminal_device_blocked(info.callbacks, info.user)
                ? k_present_device_lost_skip_reason
                : "host-presenter-copies-in-use";
            return frame;
        }
        const SwapchainCommandBufferRetireGuardStatus recreate_retire_status =
            swapchain_all_images_retired_status(*info.present, *info.submit, info.device);
        if (begin_skip_if_device_lost(
                info,
                frame,
                recreate_retire_status.result,
                "vkGetSemaphoreCounterValue swapchain recreate retire")) {
            return frame;
        }
        check(
            recreate_retire_status.result,
            "vkGetSemaphoreCounterValue swapchain recreate retire");
        if (!recreate_retire_status.ready) {
            apply_command_buffer_retire_skip(
                *info.present,
                frame,
                recreate_retire_status,
                k_present_all_images_frame_retire_in_flight_skip_reason);
            return frame;
        }
        clear_swapchain_command_buffer_retire_blocker(*info.present);
        frame.swapchain_recreated = recreate_requested_swapchain(info);
    }

    const SwapchainCommandBufferRetireGuardStatus pre_acquire_retire_status =
        swapchain_retire_backpressure_status(*info.present, *info.submit, info.device);
    if (begin_skip_if_device_lost(
            info,
            frame,
            pre_acquire_retire_status.result,
            "vkGetSemaphoreCounterValue swapchain retire backpressure")) {
        return frame;
    }
    check(
        pre_acquire_retire_status.result,
        "vkGetSemaphoreCounterValue swapchain retire backpressure");
    if (!pre_acquire_retire_status.ready) {
        apply_command_buffer_retire_skip(
            *info.present,
            frame,
            pre_acquire_retire_status,
            k_present_all_images_frame_retire_in_flight_skip_reason);
        return frame;
    }
    clear_swapchain_command_buffer_retire_blocker(*info.present);

    VkResult acquire = acquire_present_image(info);
    if (begin_skip_if_device_lost(info, frame, acquire, "vkGetSemaphoreCounterValue host composite acquire")) {
        return frame;
    }
    if (acquire == VK_NOT_READY) {
        frame.skipped = true;
        frame.skip_reason = "present-image-acquire-timeout";
        return frame;
    }
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        request_swapchain_recreate(*info.present, "acquire-out-of-date");
        frame.skipped = true;
        frame.skip_reason = "present-image-acquire-out-of-date";
        return frame;
    }
    check(acquire, "vkGetSemaphoreCounterValue host composite acquire");

    AcquiredImageFrameRetireStatus image_retire_status{};
    try {
        image_retire_status = acquired_image_frame_retire_status(
            *info.present,
            *info.submit,
            info.device);
        if (begin_skip_if_device_lost(
                info,
                frame,
                image_retire_status.result,
                "vkGetSemaphoreCounterValue acquired image retire")) {
            clear_present_frame_recorded(*info.submit);
            return frame;
        }
        check_with_device_lost_block(
            info.callbacks,
            info.user,
            image_retire_status.result,
            "vkGetSemaphoreCounterValue acquired image retire");
    } catch (...) {
        clear_present_frame_recorded(*info.submit);
        throw;
    }
    if (!image_retire_status.ready) {
        SwapchainCommandBufferRetireGuardStatus acquired_retire_status{};
        acquired_retire_status.ready = false;
        acquired_retire_status.image_index = active_frame_submit_slot(*info.submit).image_index;
        acquired_retire_status.required_value = image_retire_status.required_value;
        acquired_retire_status.completed_value = image_retire_status.completed_value;
        apply_command_buffer_retire_skip(
            *info.present,
            frame,
            acquired_retire_status,
            k_present_acquired_image_frame_retire_in_flight_skip_reason);
        return frame;
    }
    clear_swapchain_command_buffer_retire_blocker(*info.present);

    try {
        const VkResult reset = reset_acquired_command_buffer(*info.present, *info.submit);
        if (begin_skip_if_device_lost(
                info,
                frame,
                reset,
                "vkResetCommandBuffer acquired image")) {
            clear_present_frame_recorded(*info.submit);
            return frame;
        }
        check_with_device_lost_block(
            info.callbacks,
            info.user,
            reset,
            "vkResetCommandBuffer acquired image");
        FrameSubmitSlot& slot = active_frame_submit_slot(*info.submit);
        slot.frame_prepared = false;
        info.submit->prepared_frame = {};
        frame.image_index = slot.image_index;
        frame.command_buffer = acquired_command_buffer(*info.present, *info.submit);
    } catch (...) {
        clear_present_frame_recorded(*info.submit);
        throw;
    }
    return frame;
}

void mark_present_frame_recorded(FrameSubmitContext& submit) {
    FrameSubmitSlot& slot = active_frame_submit_slot(submit);
    slot.frame_prepared = true;
    submit.prepared_frame = PreparedFrameToken{
        submit.active_frame_slot_index,
        slot.image_index,
        submit.next_prepared_frame_sequence++,
        true};
}

void clear_present_frame_recorded(FrameSubmitContext& submit) {
    const PreparedFrameToken token = submit.prepared_frame;
    submit.prepared_frame = {};
    if (!token.valid || token.slot_index >= submit.frame_slots.size()) {
        return;
    }
    FrameSubmitSlot& slot = submit.frame_slots[token.slot_index];
    if (slot.image_index == token.image_index) {
        slot.frame_prepared = false;
    }
}

bool present_frame_recorded(const FrameSubmitContext& submit) {
    if (!submit.prepared_frame.valid
        || submit.prepared_frame.slot_index >= submit.frame_slots.size()) {
        return false;
    }
    const FrameSubmitSlot& slot = submit.frame_slots[submit.prepared_frame.slot_index];
    return slot.frame_prepared && slot.image_index == submit.prepared_frame.image_index;
}

PresentFrameSubmitResult submit_present_frame(const PresentFrameSubmitInfo& info) {
    validate_common(info.present, info.submit, info.device, "submit_present_frame");
    PresentFrameSubmitResult result{};
    if (!present_frame_recorded(*info.submit)) {
        return result;
    }

    std::unique_lock<std::recursive_mutex> submit_lock;
    if (info.queue_submit_mutex != nullptr) {
        submit_lock = std::unique_lock<std::recursive_mutex>(*info.queue_submit_mutex);
    }
    if (terminal_device_blocked(info.callbacks, info.user)) {
        clear_present_frame_recorded(*info.submit);
        throw renderer::device::VulkanDeviceLostError(
            "present frame submit blocked by terminal Vulkan device state");
    }

    const VkResult reset_result = reset_prepared_frame_fence(*info.submit, info.device);
    if (reset_result != VK_SUCCESS) {
        const std::string message = reset_result == VK_ERROR_DEVICE_LOST
            ? device_lost_reason("vkResetFences prepared frame")
            : vk_result_message("vkResetFences prepared frame", reset_result);
        if (reset_result == VK_ERROR_DEVICE_LOST) {
            signal_blocked(info.callbacks, info.user, message);
        }
        // The fence/token pair is no longer a submit candidate. Clear only
        // host bookkeeping here; uncertain Vulkan owners remain abandoned on
        // the terminal path and must not be destructively reclaimed.
        clear_present_frame_recorded(*info.submit);
        if (submit_lock.owns_lock()) {
            submit_lock.unlock();
        }
        if (reset_result == VK_ERROR_DEVICE_LOST) {
            if (info.callbacks.signal_device_blocked == nullptr) {
                mark_blocked(info.callbacks, info.user, message);
            }
            throw renderer::device::VulkanDeviceLostError(message);
        }
        mark_blocked(info.callbacks, info.user, message);
        throw std::runtime_error(message);
    }
    FrameSubmitResult submit_result =
        submit_frame(
            *info.present,
            *info.submit,
            info.queue,
            &info.timeline_sync,
            info.queue_submit_mutex);
    if (submit_result.result != VK_SUCCESS) {
        const std::string message = submit_result.result == VK_ERROR_DEVICE_LOST
            ? device_lost_reason("vkQueueSubmit frame")
            : vk_result_message("vkQueueSubmit", submit_result.result);
        if (submit_result.result == VK_ERROR_DEVICE_LOST) {
            signal_blocked(info.callbacks, info.user, message);
        }
        // Queue submission did not produce a retire signal. Do not leave the
        // prepared token armed for a second submission attempt.
        clear_present_frame_recorded(*info.submit);
        if (submit_lock.owns_lock()) {
            submit_lock.unlock();
        }
        if (submit_result.result == VK_ERROR_DEVICE_LOST) {
            if (info.callbacks.signal_device_blocked == nullptr) {
                mark_blocked(info.callbacks, info.user, message);
            }
            throw renderer::device::VulkanDeviceLostError(message);
        }
        mark_blocked(info.callbacks, info.user, message);
        throw std::runtime_error(message);
    }

    result.queue_submitted = true;
    result.frame_retire_signal_value = submit_result.frame_retire_signal_value;

    if (terminal_device_blocked(info.callbacks, info.user)) {
        // Queue submission already succeeded. Advance the host slot exactly
        // once, preserve the retire signal for runtime ownership handoff, and
        // abandon presentation without retrying the submitted command.
        advance_frame_submit_slot_after_submit(*info.submit);
        clear_present_frame_recorded(*info.submit);
        if (submit_lock.owns_lock()) {
            submit_lock.unlock();
        }
        return result;
    }

    FrameSubmitSlot& slot = prepared_frame_submit_slot(*info.submit);
    present_image(*info.present, slot.image_index);
    if (submit_lock.owns_lock()) {
        submit_lock.unlock();
    }
    record_present_timing(*info.present, info.frame_index, info.present_seconds);
    slot.frame_prepared = false;
    advance_frame_submit_slot_after_submit(*info.submit);
    info.submit->prepared_frame = {};
    result.submitted = true;
    return result;
}

}  // namespace renderer::present
