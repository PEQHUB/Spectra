#include "gpu_runtime.h"

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace renderer::device {
namespace {

void check(VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        const std::string message =
            std::string(where) + " failed with VkResult "
            + std::to_string(static_cast<int>(result));
        if (result == VK_ERROR_DEVICE_LOST) {
            throw VulkanDeviceLostError(message);
        }
        throw std::runtime_error(message);
    }
}

std::string timeout_message(const char* where, std::uint64_t timeout_ns) {
    std::ostringstream message;
    message << where << " timed out after " << timeout_ns << " ns";
    return message.str();
}

void notify(DeviceStatusCallback callback, void* user, const std::string& message) {
    if (callback != nullptr) {
        callback(user, message);
    }
}

bool terminal_blocked(const GpuRuntimeContext& context) {
    return context.terminal_blocked != nullptr
        && context.terminal_blocked(context.callback_user);
}

std::string terminal_blocked_message(const char* where) {
    return std::string(where) + " blocked by terminal Vulkan device state";
}

std::string vk_result_message(const char* where, const VkResult result) {
    return std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
}

void defer_one_time_command_timeout(
    OneTimeCommandRetireQueue& queue,
    VkCommandBuffer command_buffer,
    VkFence fence,
    std::vector<BufferResource> retained_buffers) {
    queue.pending.push_back(
        OneTimeCommandRetireRecord{command_buffer, fence, std::move(retained_buffers)});
}

void ensure_one_time_retire_queue(const GpuRuntimeContext& context) {
    if (context.one_time_command_retire_queue == nullptr) {
        throw std::runtime_error("GPU runtime context has no one-time command retire queue");
    }
}

struct UnsubmittedCommandBufferGuard {
    GpuRuntimeContext& context;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;

    ~UnsubmittedCommandBufferGuard() {
        if (command_buffer != VK_NULL_HANDLE
            && context.device != VK_NULL_HANDLE
            && context.command_pool != nullptr
            && *context.command_pool != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(context.device, *context.command_pool, 1, &command_buffer);
        }
    }

    void release() {
        command_buffer = VK_NULL_HANDLE;
    }

    void abandon() {
        release();
    }
};

struct UnsubmittedFenceGuard {
    GpuRuntimeContext& context;
    VkFence fence = VK_NULL_HANDLE;

    ~UnsubmittedFenceGuard() {
        if (fence != VK_NULL_HANDLE && context.device != VK_NULL_HANDLE) {
            vkDestroyFence(context.device, fence, nullptr);
        }
    }

    void release() {
        fence = VK_NULL_HANDLE;
    }

    void abandon() {
        release();
    }
};

void destroy_retained_buffers(
    GpuRuntimeContext& context,
    std::vector<BufferResource>& retained_buffers) {
    for (BufferResource& buffer : retained_buffers) {
        destroy_buffer(context, buffer);
    }
    retained_buffers.clear();
}

void record_transfer_upload_visibility_barrier(
    VkCommandBuffer cmd,
    const BufferResource& destination,
    VkDeviceSize destination_offset,
    VkDeviceSize size,
    VkAccessFlags dst_access_mask,
    VkPipelineStageFlags dst_stage_mask) {
    if (destination.buffer == VK_NULL_HANDLE || size == 0) {
        return;
    }
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = dst_access_mask;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = destination.buffer;
    barrier.offset = destination_offset;
    barrier.size = size;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        dst_stage_mask,
        0,
        0,
        nullptr,
        1,
        &barrier,
        0,
        nullptr);
}

}  // namespace

void upload_host_visible(
    GpuRuntimeContext& context,
    const BufferResource& buffer,
    const void* data,
    VkDeviceSize size) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "host-visible upload blocked by terminal Vulkan device state");
    }
    if (size == 0) {
        return;
    }
    if (data == nullptr) {
        throw std::runtime_error("Host-visible upload payload is null");
    }
    if (buffer.mapped == nullptr || buffer.size < size) {
        throw std::runtime_error("Host-visible upload target is unmapped or too small");
    }
    // Host-coherent memory, mapped for the buffer's lifetime: no flush.
    std::memcpy(buffer.mapped, data, static_cast<std::size_t>(size));
}

VkCommandBuffer begin_one_time_commands(GpuRuntimeContext& context) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "one-time command allocation blocked by terminal Vulkan device state");
    }
    ensure_command_pool(context);
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = *context.command_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    check(vkAllocateCommandBuffers(context.device, &alloc_info, &cmd), "vkAllocateCommandBuffers one-shot");
    UnsubmittedCommandBufferGuard guard{context, cmd};

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &begin_info), "vkBeginCommandBuffer one-shot");
    guard.release();
    return cmd;
}

VkCommandBuffer allocate_reusable_command_buffer(GpuRuntimeContext& context) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "reusable command allocation blocked by terminal Vulkan device state");
    }
    ensure_command_pool(context);
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = *context.command_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    check(
        vkAllocateCommandBuffers(context.device, &alloc_info, &command_buffer),
        "vkAllocateCommandBuffers reusable");
    return command_buffer;
}

void reset_and_begin_reusable_command_buffer(
    GpuRuntimeContext& context,
    const VkCommandBuffer command_buffer) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "reusable command begin blocked by terminal Vulkan device state");
    }
    if (command_buffer == VK_NULL_HANDLE) {
        throw std::invalid_argument("reusable command buffer is null");
    }
    check(
        vkResetCommandBuffer(command_buffer, 0),
        "vkResetCommandBuffer reusable");
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(
        vkBeginCommandBuffer(command_buffer, &begin_info),
        "vkBeginCommandBuffer reusable");
}

std::size_t pending_one_time_commands(const OneTimeCommandRetireQueue& queue) {
    return queue.pending.size();
}

void cleanup_one_time_command_retire_queue(
    GpuRuntimeContext& context,
    OneTimeCommandRetireQueue& queue,
    bool force_after_idle) {
    if (queue.pending.empty()) {
        return;
    }
    if (terminal_blocked(context)) {
        return;
    }
    if (context.device == VK_NULL_HANDLE
        || context.command_pool == nullptr
        || *context.command_pool == VK_NULL_HANDLE) {
        notify(
            context.log_line,
            context.callback_user,
            "ONE_TIME_COMMAND_DEFERRED_CLEANUP_ABANDONED pending="
                + std::to_string(queue.pending.size()));
        queue.pending.clear();
        return;
    }

    std::vector<bool> ready_by_index(queue.pending.size(), force_after_idle);
    if (!force_after_idle) {
        for (std::size_t i = 0; i < queue.pending.size(); ++i) {
            const OneTimeCommandRetireRecord& cleanup = queue.pending[i];
            if (cleanup.fence == VK_NULL_HANDLE) {
                continue;
            }
            const VkResult status = vkGetFenceStatus(context.device, cleanup.fence);
            if (status == VK_ERROR_DEVICE_LOST) {
                check(status, "vkGetFenceStatus one-time cleanup");
            }
            if (status == VK_SUCCESS) {
                ready_by_index[i] = true;
            } else if (status != VK_NOT_READY) {
                check(status, "vkGetFenceStatus one-time cleanup");
            }
        }
    }

    std::vector<OneTimeCommandRetireRecord> still_pending;
    still_pending.reserve(queue.pending.size());
    for (std::size_t i = 0; i < queue.pending.size(); ++i) {
        OneTimeCommandRetireRecord& cleanup = queue.pending[i];
        if (!ready_by_index[i]) {
            still_pending.push_back(std::move(cleanup));
            continue;
        }

        destroy_retained_buffers(context, cleanup.retained_buffers);
        if (cleanup.fence != VK_NULL_HANDLE) {
            vkDestroyFence(context.device, cleanup.fence, nullptr);
            cleanup.fence = VK_NULL_HANDLE;
        }
        if (cleanup.command_buffer != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(context.device, *context.command_pool, 1, &cleanup.command_buffer);
            cleanup.command_buffer = VK_NULL_HANDLE;
        }
    }
    if (still_pending.size() != queue.pending.size()) {
        notify(
            context.log_line,
            context.callback_user,
            "ONE_TIME_COMMAND_DEFERRED_CLEANUP retired="
                + std::to_string(queue.pending.size() - still_pending.size())
                + " pending=" + std::to_string(still_pending.size()));
    }
    queue.pending = std::move(still_pending);
}

void end_one_time_commands(
    GpuRuntimeContext& context,
    VkCommandBuffer cmd,
    const char* where) {
    ensure_one_time_retire_queue(context);
    DeferredOneTimeCommand submitted = submit_one_time_commands(context, cmd, where);
    wait_deferred_one_time_command(context, submitted, "vkWaitForFences one-shot");
    retire_deferred_one_time_command(context, submitted);
}

void wait_deferred_one_time_command(
    GpuRuntimeContext& context,
    DeferredOneTimeCommand& submitted,
    const char* where) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(terminal_blocked_message(where));
    }
    ensure_one_time_retire_queue(context);
    if (submitted.fence == VK_NULL_HANDLE) {
        return;
    }
    const VkResult wait = vkWaitForFences(
        context.device,
        1,
        &submitted.fence,
        VK_TRUE,
        context.one_time_command_wait_timeout_ns);
    if (wait == VK_TIMEOUT) {
        const std::string message =
            timeout_message(where, context.one_time_command_wait_timeout_ns);
        notify(context.mark_device_blocked, context.callback_user, message);
        defer_one_time_command_timeout(
            *context.one_time_command_retire_queue,
            submitted.command_buffer,
            submitted.fence,
            std::move(submitted.retained_buffers));
        submitted.command_buffer = VK_NULL_HANDLE;
        submitted.fence = VK_NULL_HANDLE;
        notify(
            context.log_line,
            context.callback_user,
            "ONE_TIME_COMMAND_TIMEOUT_DEFERRED_CLEANUP reason=" + message
                + " pending="
                + std::to_string(pending_one_time_commands(*context.one_time_command_retire_queue)));
        throw VulkanDeviceLostError(message);
    }
    if (wait == VK_ERROR_DEVICE_LOST) {
        check(wait, where);
    }
    if (wait != VK_SUCCESS) {
        check(wait, where);
    }
}

DeferredOneTimeCommand submit_one_time_commands(
    GpuRuntimeContext& context,
    VkCommandBuffer& cmd,
    const char* where) {
    VkCommandBuffer owned_cmd = std::exchange(cmd, VK_NULL_HANDLE);
    UnsubmittedCommandBufferGuard command_guard{context, owned_cmd};
    if (owned_cmd == VK_NULL_HANDLE) {
        throw std::runtime_error("one-shot command buffer is null");
    }
    if (terminal_blocked(context)) {
        command_guard.abandon();
        throw VulkanDeviceLostError(terminal_blocked_message(where));
    }
    check(vkEndCommandBuffer(owned_cmd), "vkEndCommandBuffer one-shot");
    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &owned_cmd;

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    check(vkCreateFence(context.device, &fence_info, nullptr, &fence), "vkCreateFence one-shot");
    UnsubmittedFenceGuard fence_guard{context, fence};
    std::unique_lock<std::recursive_mutex> submit_lock;
    if (context.queue_submit_mutex != nullptr) {
        submit_lock = std::unique_lock<std::recursive_mutex>(*context.queue_submit_mutex);
    }
    if (terminal_blocked(context)) {
        command_guard.abandon();
        fence_guard.abandon();
        throw VulkanDeviceLostError(terminal_blocked_message(where));
    }
    const VkResult submit = vkQueueSubmit(context.queue, 1, &submit_info, fence);
    if (queue_submit_result_may_be_pending(submit)) {
        command_guard.release();
        fence_guard.release();
    }
    if (submit == VK_ERROR_DEVICE_LOST) {
        notify(context.mark_device_blocked, context.callback_user, vk_result_message(where, submit));
    }
    if (submit_lock.owns_lock()) {
        submit_lock.unlock();
    }
    check(submit, where);
    return DeferredOneTimeCommand{owned_cmd, fence};
}

TimelineSemaphore create_timeline_semaphore(
    GpuRuntimeContext& context,
    std::uint64_t initial_value) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "timeline semaphore creation blocked by terminal Vulkan device state");
    }
    VkSemaphoreTypeCreateInfo type_info{};
    type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_info.initialValue = initial_value;

    VkSemaphoreCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    create_info.pNext = &type_info;

    TimelineSemaphore result{};
    check(
        vkCreateSemaphore(context.device, &create_info, nullptr, &result.semaphore),
        "vkCreateSemaphore timeline");
    return result;
}

void destroy_timeline_semaphore(
    GpuRuntimeContext& context,
    TimelineSemaphore& semaphore) {
    if (terminal_blocked(context)) {
        return;
    }
    if (semaphore.semaphore != VK_NULL_HANDLE) {
        vkDestroySemaphore(context.device, semaphore.semaphore, nullptr);
        semaphore.semaphore = VK_NULL_HANDLE;
    }
}

std::uint64_t timeline_semaphore_value(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "timeline semaphore query blocked by terminal Vulkan device state");
    }
    if (semaphore.semaphore == VK_NULL_HANDLE) {
        throw std::runtime_error("timeline semaphore is null");
    }
    std::uint64_t value = 0;
    check(
        vkGetSemaphoreCounterValue(context.device, semaphore.semaphore, &value),
        "vkGetSemaphoreCounterValue");
    return value;
}

bool timeline_semaphore_reached(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore,
    std::uint64_t value) {
    return timeline_semaphore_value(context, semaphore) >= value;
}

bool wait_timeline_semaphore_for(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore,
    std::uint64_t value,
    std::uint64_t timeout_ns,
    const char* where) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(terminal_blocked_message(where));
    }
    if (semaphore.semaphore == VK_NULL_HANDLE) {
        throw std::runtime_error("timeline semaphore is null");
    }
    VkSemaphoreWaitInfo wait_info{};
    wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait_info.semaphoreCount = 1;
    wait_info.pSemaphores = &semaphore.semaphore;
    wait_info.pValues = &value;
    const VkResult wait = vkWaitSemaphores(context.device, &wait_info, timeout_ns);
    if (wait == VK_TIMEOUT) {
        return false;
    }
    check(wait, where);
    return true;
}

void wait_timeline_semaphore(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore,
    std::uint64_t value,
    const char* where) {
    if (!wait_timeline_semaphore_for(
            context,
            semaphore,
            value,
            context.one_time_command_wait_timeout_ns,
            where)) {
        const std::string message =
            timeout_message(where, context.one_time_command_wait_timeout_ns);
        notify(context.mark_device_blocked, context.callback_user, message);
        throw VulkanDeviceLostError(message);
    }
}

void submit_reusable_command_buffer_timeline(
    GpuRuntimeContext& context,
    const VkCommandBuffer command_buffer,
    const TimelineSemaphore& semaphore,
    const std::uint64_t signal_value,
    const char* where,
    const TimelineWait wait) {
    if (command_buffer == VK_NULL_HANDLE) {
        throw std::invalid_argument("reusable timeline command buffer is null");
    }
    if (semaphore.semaphore == VK_NULL_HANDLE || signal_value == 0) {
        throw std::invalid_argument("reusable timeline submission identity is invalid");
    }
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(terminal_blocked_message(where));
    }
    check(
        vkEndCommandBuffer(command_buffer),
        "vkEndCommandBuffer reusable timeline");

    VkTimelineSemaphoreSubmitInfo timeline_info{};
    timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timeline_info.signalSemaphoreValueCount = 1;
    timeline_info.pSignalSemaphoreValues = &signal_value;

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.pNext = &timeline_info;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    submit_info.signalSemaphoreCount = 1;
    submit_info.pSignalSemaphores = &semaphore.semaphore;
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (wait.semaphore != VK_NULL_HANDLE && wait.value != 0) {
        timeline_info.waitSemaphoreValueCount = 1;
        timeline_info.pWaitSemaphoreValues = &wait.value;
        submit_info.waitSemaphoreCount = 1;
        submit_info.pWaitSemaphores = &wait.semaphore;
        submit_info.pWaitDstStageMask = &wait_stage;
    }

    std::unique_lock<std::recursive_mutex> submit_lock;
    if (context.queue_submit_mutex != nullptr) {
        submit_lock = std::unique_lock<std::recursive_mutex>(*context.queue_submit_mutex);
    }
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(terminal_blocked_message(where));
    }
    const VkResult submit = vkQueueSubmit(context.queue, 1, &submit_info, VK_NULL_HANDLE);
    if (submit == VK_ERROR_DEVICE_LOST) {
        notify(context.mark_device_blocked, context.callback_user, vk_result_message(where, submit));
    }
    if (submit_lock.owns_lock()) {
        submit_lock.unlock();
    }
    check(submit, where);
}

void retire_deferred_one_time_command(
    GpuRuntimeContext& context,
    DeferredOneTimeCommand& command) {
    if (terminal_blocked(context)) {
        return;
    }
    destroy_retained_buffers(context, command.retained_buffers);
    if (command.fence != VK_NULL_HANDLE) {
        vkDestroyFence(context.device, command.fence, nullptr);
        command.fence = VK_NULL_HANDLE;
    }
    if (command.command_buffer != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(
            context.device,
            *context.command_pool,
            1,
            &command.command_buffer);
        command.command_buffer = VK_NULL_HANDLE;
    }
}

void copy_buffer(
    GpuRuntimeContext& context,
    const BufferResource& source,
    const BufferResource& destination,
    VkDeviceSize size,
    GpuTimingAccum* timing,
    VkDeviceSize source_offset,
    VkDeviceSize destination_offset) {
    VkCommandBuffer cmd = begin_one_time_commands(context);
    GpuTimestampScope gpu_scope =
        begin_gpu_timestamp_scope(context, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferCopy copy{};
    copy.srcOffset = source_offset;
    copy.dstOffset = destination_offset;
    copy.size = size;
    vkCmdCopyBuffer(cmd, source.buffer, destination.buffer, 1, &copy);
    record_transfer_upload_visibility_barrier(
        cmd,
        destination,
        destination_offset,
        size,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
            | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR);
    end_gpu_timestamp_scope(cmd, gpu_scope, VK_PIPELINE_STAGE_TRANSFER_BIT);
    end_one_time_commands(context, cmd, "vkQueueSubmit copy_buffer");
    add_gpu_timing(timing, collect_gpu_timestamp_scope(context, gpu_scope, "copy-buffer"));
}

void upload_device_buffer_data(
    GpuRuntimeContext& context,
    const BufferResource& device,
    const void* data,
    VkDeviceSize size,
    GpuTimingAccum* upload_timing,
    VkDeviceSize destination_offset) {
    if (size == 0) {
        return;
    }
    if (device.buffer == VK_NULL_HANDLE
        || device.memory == VK_NULL_HANDLE
        || destination_offset > device.size
        || device.size - destination_offset < size) {
        throw std::runtime_error("Device buffer is not large enough for upload");
    }
    BufferResource staging = create_buffer(
        context,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    upload_host_visible(context, staging, data, size);
    copy_buffer(context, staging, device, size, upload_timing, 0, destination_offset);
    destroy_buffer(context, staging);
}

}  // namespace renderer::device
