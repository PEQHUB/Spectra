#pragma once

#include "gpu_allocator.h"
#include "gpu_resources.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::device {

struct GpuTimestampScope {
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool active = false;
};

using DeviceStatusCallback = void (*)(void* user, const std::string& message);
using DeviceBlockedQueryCallback = bool (*)(void* user);

class VulkanDeviceLostError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline bool queue_submit_result_may_be_pending(const VkResult result) noexcept {
    return result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST;
}

struct OneTimeCommandRetireRecord {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<BufferResource> retained_buffers;
};

struct OneTimeCommandRetireQueue {
    std::vector<OneTimeCommandRetireRecord> pending;
};

struct DeferredOneTimeCommand {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<BufferResource> retained_buffers;
};

struct TimelineSemaphore {
    VkSemaphore semaphore = VK_NULL_HANDLE;
};

struct GpuRuntimeContext {
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool* command_pool = nullptr;
    std::uint32_t queue_family = UINT32_MAX;
    bool gpu_timestamps_available = false;
    float gpu_timestamp_period_ns = 0.0f;
    std::uint64_t one_time_command_wait_timeout_ns = 0;
    DeviceStatusCallback mark_device_blocked = nullptr;
    DeviceStatusCallback log_line = nullptr;
    DeviceBlockedQueryCallback terminal_blocked = nullptr;
    GpuAllocator* allocator = nullptr;
    OneTimeCommandRetireQueue* one_time_command_retire_queue = nullptr;
    std::recursive_mutex* queue_submit_mutex = nullptr;
    void* callback_user = nullptr;
};

void ensure_command_pool(GpuRuntimeContext& context);

BufferResource create_buffer(
    GpuRuntimeContext& context,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags properties,
    GpuMemoryPool pool = GpuMemoryPool::general,
    VkDeviceSize alignment = 0);

void destroy_buffer(GpuRuntimeContext& context, BufferResource& buffer);

// A width x height x depth storage volume (VK_IMAGE_TYPE_3D), viewed whole.
ImageResource create_storage_volume(
    GpuRuntimeContext& context,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t depth,
    VkFormat format,
    VkImageUsageFlags usage);

ImageResource create_storage_image(
    GpuRuntimeContext& context,
    std::uint32_t width,
    std::uint32_t height,
    VkFormat format,
    VkImageUsageFlags usage);

void destroy_image(GpuRuntimeContext& context, ImageResource& image);

void upload_host_visible(
    GpuRuntimeContext& context,
    const BufferResource& buffer,
    const void* data,
    VkDeviceSize size);

GpuTimestampScope begin_gpu_timestamp_scope(
    GpuRuntimeContext& context,
    VkCommandBuffer cmd,
    VkPipelineStageFlagBits stage);

void end_gpu_timestamp_scope(
    VkCommandBuffer cmd,
    GpuTimestampScope& scope,
    VkPipelineStageFlagBits stage);

void destroy_gpu_timestamp_scope(
    GpuRuntimeContext& context,
    GpuTimestampScope& scope);

std::uint64_t collect_gpu_timestamp_scope(
    GpuRuntimeContext& context,
    GpuTimestampScope& scope,
    const char* label);

void add_gpu_timing(GpuTimingAccum* accum, std::uint64_t elapsed_micros);

VkCommandBuffer begin_one_time_commands(GpuRuntimeContext& context);

VkCommandBuffer allocate_reusable_command_buffer(GpuRuntimeContext& context);

void reset_and_begin_reusable_command_buffer(
    GpuRuntimeContext& context,
    VkCommandBuffer command_buffer);

DeferredOneTimeCommand submit_one_time_commands(
    GpuRuntimeContext& context,
    VkCommandBuffer& cmd,
    const char* where);

TimelineSemaphore create_timeline_semaphore(
    GpuRuntimeContext& context,
    std::uint64_t initial_value = 0);

void destroy_timeline_semaphore(
    GpuRuntimeContext& context,
    TimelineSemaphore& semaphore);

std::uint64_t timeline_semaphore_value(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore);

bool timeline_semaphore_reached(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore,
    std::uint64_t value);

// Waits up to timeout_ns for the semaphore to reach value; false on timeout.
bool wait_timeline_semaphore_for(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore,
    std::uint64_t value,
    std::uint64_t timeout_ns,
    const char* where);

void wait_timeline_semaphore(
    GpuRuntimeContext& context,
    const TimelineSemaphore& semaphore,
    std::uint64_t value,
    const char* where);

// A timeline value a submission waits for before any of its commands run;
// none when the semaphore is null or the value 0.
struct TimelineWait {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    std::uint64_t value = 0;
};

void submit_reusable_command_buffer_timeline(
    GpuRuntimeContext& context,
    VkCommandBuffer command_buffer,
    const TimelineSemaphore& semaphore,
    std::uint64_t signal_value,
    const char* where,
    TimelineWait wait = {});

void wait_deferred_one_time_command(
    GpuRuntimeContext& context,
    DeferredOneTimeCommand& command,
    const char* where);

void retire_deferred_one_time_command(
    GpuRuntimeContext& context,
    DeferredOneTimeCommand& command);

void end_one_time_commands(
    GpuRuntimeContext& context,
    VkCommandBuffer cmd,
    const char* where);

std::size_t pending_one_time_commands(const OneTimeCommandRetireQueue& queue);

void cleanup_one_time_command_retire_queue(
    GpuRuntimeContext& context,
    OneTimeCommandRetireQueue& queue,
    bool force_after_idle);

void copy_buffer(
    GpuRuntimeContext& context,
    const BufferResource& source,
    const BufferResource& destination,
    VkDeviceSize size,
    GpuTimingAccum* timing = nullptr,
    VkDeviceSize source_offset = 0,
    VkDeviceSize destination_offset = 0);

void upload_device_buffer_data(
    GpuRuntimeContext& context,
    const BufferResource& device,
    const void* data,
    VkDeviceSize size,
    GpuTimingAccum* upload_timing = nullptr,
    VkDeviceSize destination_offset = 0);

VkDeviceAddress buffer_address(
    const GpuRuntimeContext& context,
    const BufferResource& buffer);

}  // namespace renderer::device
