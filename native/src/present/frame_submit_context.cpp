#include "frame_submit_context.h"

#include <array>
#include <mutex>
#include <sstream>
#include <stdexcept>

#include "../device/gpu_runtime.h"
#include "present_context.h"

namespace renderer::present {
namespace {

constexpr std::size_t k_max_frame_submit_timeline_waits = 8;
constexpr std::size_t k_max_frame_submit_timeline_signals = 8;
// At most two frames in flight (GOAL.md, Lifetime).
constexpr std::size_t k_frame_submit_slot_count = 2;

void check(VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        std::ostringstream out;
        out << where << " failed VkResult=" << static_cast<int>(result);
        if (result == VK_ERROR_DEVICE_LOST) {
            throw renderer::device::VulkanDeviceLostError(out.str());
        }
        throw std::runtime_error(out.str());
    }
}

bool has_frame_retire_timeline(const FrameSubmitContext& context) {
    return context.frame_retire_timeline != VK_NULL_HANDLE;
}

VkPipelineStageFlags normalized_wait_stage(VkPipelineStageFlags stage) {
    return stage == 0 ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : stage;
}

void validate_timeline_sync(const FrameSubmitTimelineSync& sync) {
    if (sync.waits.size() > k_max_frame_submit_timeline_waits) {
        throw std::runtime_error("too many frame timeline wait semaphores");
    }
    if (sync.signals.size() > k_max_frame_submit_timeline_signals) {
        throw std::runtime_error("too many frame timeline signal semaphores");
    }
}

void append_timeline_waits(
    const FrameSubmitTimelineSync& timeline_sync,
    std::array<VkSemaphore, k_max_frame_submit_timeline_waits>& semaphores,
    std::array<VkPipelineStageFlags, k_max_frame_submit_timeline_waits>& stages,
    std::array<std::uint64_t, k_max_frame_submit_timeline_waits>& values,
    std::uint32_t& semaphore_count) {
    for (const FrameSubmitTimelineWait& wait : timeline_sync.waits) {
        if (wait.semaphore == VK_NULL_HANDLE) {
            throw std::runtime_error("frame timeline wait semaphore is null");
        }
        semaphores[semaphore_count] = wait.semaphore;
        stages[semaphore_count] = normalized_wait_stage(wait.stage_mask);
        values[semaphore_count] = wait.value;
        ++semaphore_count;
    }
}

void append_timeline_signals(
    const FrameSubmitTimelineSync& timeline_sync,
    std::array<VkSemaphore, 1 + k_max_frame_submit_timeline_signals>& semaphores,
    std::array<std::uint64_t, 1 + k_max_frame_submit_timeline_signals>& values,
    std::uint32_t& semaphore_count) {
    for (const FrameSubmitTimelineSignal& signal : timeline_sync.signals) {
        if (signal.semaphore == VK_NULL_HANDLE) {
            throw std::runtime_error("frame timeline signal semaphore is null");
        }
        semaphores[semaphore_count] = signal.semaphore;
        values[semaphore_count] = signal.value;
        ++semaphore_count;
    }
}

void create_frame_submit_slot(VkDevice device, FrameSubmitSlot& slot) {
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    check(vkCreateFence(device, &fence_info, nullptr, &slot.frame_fence), "vkCreateFence");
}

void destroy_frame_submit_slot(VkDevice device, FrameSubmitSlot& slot) {
    if (slot.frame_fence != VK_NULL_HANDLE) {
        vkDestroyFence(device, slot.frame_fence, nullptr);
        slot.frame_fence = VK_NULL_HANDLE;
    }
    slot.submitted_frame_retire_signal_value = 0;
    slot.image_index = 0;
    slot.frame_prepared = false;
}

}  // namespace

void create_frame_submit_context(FrameSubmitContext& context, VkDevice device) {
    context = {};
    context.frame_slots.resize(k_frame_submit_slot_count);
    for (FrameSubmitSlot& slot : context.frame_slots) {
        create_frame_submit_slot(device, slot);
    }

    VkSemaphoreTypeCreateInfo timeline_type_info{};
    timeline_type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    timeline_type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    timeline_type_info.initialValue = 0;
    VkSemaphoreCreateInfo timeline_sem_info{};
    timeline_sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    timeline_sem_info.pNext = &timeline_type_info;
    check(
        vkCreateSemaphore(
            device,
            &timeline_sem_info,
            nullptr,
            &context.frame_retire_timeline),
        "vkCreateSemaphore frame retire timeline");
    context.next_frame_retire_signal_value = 0;
    context.last_submitted_frame_retire_signal_value = 0;
    context.next_prepared_frame_sequence = 1;
    context.prepared_frame = {};
    context.active_frame_slot_index = 0;
}

void destroy_frame_submit_context(FrameSubmitContext& context, VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        context = {};
        return;
    }

    for (FrameSubmitSlot& slot : context.frame_slots) {
        destroy_frame_submit_slot(device, slot);
    }
    context.frame_slots.clear();
    if (context.frame_retire_timeline != VK_NULL_HANDLE) {
        vkDestroySemaphore(device, context.frame_retire_timeline, nullptr);
        context.frame_retire_timeline = VK_NULL_HANDLE;
    }
    context.next_frame_retire_signal_value = 0;
    context.last_submitted_frame_retire_signal_value = 0;
    context.next_prepared_frame_sequence = 1;
    context.prepared_frame = {};
    context.active_frame_slot_index = 0;
}

FrameSubmitSlot& active_frame_submit_slot(FrameSubmitContext& context) {
    if (context.frame_slots.empty() || context.active_frame_slot_index >= context.frame_slots.size()) {
        throw std::runtime_error("active frame submit slot is unavailable");
    }
    return context.frame_slots[context.active_frame_slot_index];
}

const FrameSubmitSlot& active_frame_submit_slot(const FrameSubmitContext& context) {
    if (context.frame_slots.empty() || context.active_frame_slot_index >= context.frame_slots.size()) {
        throw std::runtime_error("active frame submit slot is unavailable");
    }
    return context.frame_slots[context.active_frame_slot_index];
}

void advance_frame_submit_slot_after_submit(FrameSubmitContext& context) {
    const PreparedFrameToken& token = context.prepared_frame;
    if (!token.valid || token.slot_index >= context.frame_slots.size()) {
        throw std::runtime_error("submitted prepared frame token is unavailable");
    }
    context.active_frame_slot_index =
        static_cast<std::uint32_t>((static_cast<std::size_t>(token.slot_index) + 1)
            % context.frame_slots.size());
}

FrameSubmitSlot& prepared_frame_submit_slot(FrameSubmitContext& context) {
    const PreparedFrameToken& token = context.prepared_frame;
    if (!token.valid) {
        throw std::runtime_error("prepared frame token is unavailable");
    }
    if (token.slot_index >= context.frame_slots.size()) {
        throw std::runtime_error("prepared frame slot is unavailable");
    }
    FrameSubmitSlot& slot = context.frame_slots[token.slot_index];
    if (!slot.frame_prepared || slot.image_index != token.image_index) {
        throw std::runtime_error("prepared frame slot does not match prepared token");
    }
    return slot;
}

const FrameSubmitSlot& prepared_frame_submit_slot(const FrameSubmitContext& context) {
    const PreparedFrameToken& token = context.prepared_frame;
    if (!token.valid) {
        throw std::runtime_error("prepared frame token is unavailable");
    }
    if (token.slot_index >= context.frame_slots.size()) {
        throw std::runtime_error("prepared frame slot is unavailable");
    }
    const FrameSubmitSlot& slot = context.frame_slots[token.slot_index];
    if (!slot.frame_prepared || slot.image_index != token.image_index) {
        throw std::runtime_error("prepared frame slot does not match prepared token");
    }
    return slot;
}

VkResult frame_fence_status(FrameSubmitContext& context, VkDevice device) {
    VkFence frame_fence = active_frame_submit_slot(context).frame_fence;
    return vkGetFenceStatus(device, frame_fence);
}

VkResult reset_prepared_frame_fence(FrameSubmitContext& context, VkDevice device) {
    VkFence frame_fence = prepared_frame_submit_slot(context).frame_fence;
    return vkResetFences(device, 1, &frame_fence);
}

SwapchainImageState& acquired_swapchain_image(PresentContext& present, FrameSubmitContext& context) {
    FrameSubmitSlot& slot = active_frame_submit_slot(context);
    if (slot.image_index >= present.swapchain_images.size()) {
        throw std::runtime_error("acquired swapchain image has no state");
    }
    return present.swapchain_images[slot.image_index];
}

const SwapchainImageState& acquired_swapchain_image(
    const PresentContext& present,
    const FrameSubmitContext& context) {
    const FrameSubmitSlot& slot = active_frame_submit_slot(context);
    if (slot.image_index >= present.swapchain_images.size()) {
        throw std::runtime_error("acquired swapchain image has no state");
    }
    return present.swapchain_images[slot.image_index];
}

SwapchainImageState& prepared_frame_swapchain_image(PresentContext& present, FrameSubmitContext& context) {
    const FrameSubmitSlot& slot = prepared_frame_submit_slot(context);
    if (slot.image_index >= present.swapchain_images.size()) {
        throw std::runtime_error("prepared frame swapchain image has no state");
    }
    return present.swapchain_images[slot.image_index];
}

const SwapchainImageState& prepared_frame_swapchain_image(
    const PresentContext& present,
    const FrameSubmitContext& context) {
    const FrameSubmitSlot& slot = prepared_frame_submit_slot(context);
    if (slot.image_index >= present.swapchain_images.size()) {
        throw std::runtime_error("prepared frame swapchain image has no state");
    }
    return present.swapchain_images[slot.image_index];
}

VkCommandBuffer acquired_command_buffer(
    const PresentContext& present,
    const FrameSubmitContext& context) {
    VkCommandBuffer command_buffer = acquired_swapchain_image(present, context).command_buffer;
    if (command_buffer == VK_NULL_HANDLE) {
        throw std::runtime_error("acquired swapchain image has no command buffer");
    }
    return command_buffer;
}

VkResult reset_acquired_command_buffer(PresentContext& present, FrameSubmitContext& context) {
    return vkResetCommandBuffer(acquired_command_buffer(present, context), 0);
}

AcquiredImageFrameRetireStatus acquired_image_frame_retire_status(
    PresentContext& present,
    FrameSubmitContext& context,
    VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        throw std::invalid_argument("acquired_image_frame_retire_status has no Vulkan device");
    }
    AcquiredImageFrameRetireStatus status{};
    const SwapchainImageState& image = acquired_swapchain_image(present, context);
    status.required_value = image.last_submitted_frame_retire_signal_value;
    if (status.required_value == 0 || context.frame_retire_timeline == VK_NULL_HANDLE) {
        status.completed_value = status.required_value;
        status.ready = true;
    } else {
        status.result = vkGetSemaphoreCounterValue(
            device,
            context.frame_retire_timeline,
            &status.completed_value);
        status.ready = status.result == VK_SUCCESS
            && status.completed_value >= status.required_value;
    }
    return status;
}

FrameSubmitResult submit_frame(
    PresentContext& present,
    FrameSubmitContext& context,
    VkQueue queue,
    const FrameSubmitTimelineSync* timeline_sync,
    std::recursive_mutex* queue_submit_mutex) {
    FrameSubmitResult result{};
    FrameSubmitSlot& slot = prepared_frame_submit_slot(context);
    SwapchainImageState& image = prepared_frame_swapchain_image(present, context);
    VkCommandBuffer cmd = image.command_buffer;
    if (cmd == VK_NULL_HANDLE) {
        throw std::runtime_error("acquired swapchain image has no command buffer");
    }
    if (!has_frame_retire_timeline(context)) {
        throw std::runtime_error("host composite frames require the frame-retire timeline");
    }
    std::array<VkSemaphore, k_max_frame_submit_timeline_waits> wait_semaphores{};
    std::array<VkPipelineStageFlags, k_max_frame_submit_timeline_waits> wait_stages{};
    std::array<VkSemaphore, 1 + k_max_frame_submit_timeline_signals> signal_semaphores{};
    std::array<std::uint64_t, k_max_frame_submit_timeline_waits> wait_values{};
    std::array<std::uint64_t, 1 + k_max_frame_submit_timeline_signals> signal_values{};
    std::uint32_t wait_count = 0;
    std::uint32_t signal_count = 0;

    if (timeline_sync != nullptr) {
        validate_timeline_sync(*timeline_sync);
        append_timeline_waits(*timeline_sync, wait_semaphores, wait_stages, wait_values, wait_count);
        append_timeline_signals(*timeline_sync, signal_semaphores, signal_values, signal_count);
    }
    const std::uint64_t frame_retire_signal_value = context.next_frame_retire_signal_value + 1;
    signal_semaphores[signal_count] = context.frame_retire_timeline;
    signal_values[signal_count] = frame_retire_signal_value;
    ++signal_count;

    VkTimelineSemaphoreSubmitInfo timeline_info{};
    timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timeline_info.waitSemaphoreValueCount = wait_count;
    timeline_info.pWaitSemaphoreValues = wait_values.data();
    timeline_info.signalSemaphoreValueCount = signal_count;
    timeline_info.pSignalSemaphoreValues = signal_values.data();

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.pNext = &timeline_info;
    submit_info.waitSemaphoreCount = wait_count;
    submit_info.pWaitSemaphores = wait_semaphores.data();
    submit_info.pWaitDstStageMask = wait_stages.data();
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;
    submit_info.signalSemaphoreCount = signal_count;
    submit_info.pSignalSemaphores = signal_semaphores.data();
    std::unique_lock<std::recursive_mutex> submit_lock;
    if (queue_submit_mutex != nullptr) {
        submit_lock = std::unique_lock<std::recursive_mutex>(*queue_submit_mutex);
    }
    result.result = vkQueueSubmit(queue, 1, &submit_info, slot.frame_fence);
    if (result.result == VK_SUCCESS) {
        context.next_frame_retire_signal_value = frame_retire_signal_value;
        context.last_submitted_frame_retire_signal_value = frame_retire_signal_value;
        slot.submitted_frame_retire_signal_value = frame_retire_signal_value;
        image.last_submitted_frame_retire_signal_value = frame_retire_signal_value;
        result.frame_retire_signal_value = frame_retire_signal_value;
    }
    return result;
}

std::uint64_t frame_retire_timeline_value(
    const FrameSubmitContext& context,
    VkDevice device) {
    if (context.frame_retire_timeline == VK_NULL_HANDLE) {
        return 0;
    }
    std::uint64_t value = 0;
    check(
        vkGetSemaphoreCounterValue(device, context.frame_retire_timeline, &value),
        "vkGetSemaphoreCounterValue frame retire timeline");
    return value;
}

}  // namespace renderer::present
