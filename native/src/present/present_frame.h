#pragma once

#include <cstdint>
#include <mutex>

#include <vulkan/vulkan.h>

#include "frame_submit_context.h"
#include "present_context.h"

namespace renderer::device {
struct CommandContext;
}

namespace renderer::present {

struct PresentFrameCallbacks {
    void (*after_frame_idle)(void* user) = nullptr;
    void (*mark_device_blocked)(void* user, const char* reason) = nullptr;
    void (*signal_device_blocked)(void* user, const char* reason) = nullptr;
    bool (*terminal_device_blocked)(void* user) = nullptr;
    void (*reset_temporal_frame_history)(void* user) = nullptr;
    void (*after_swapchain_recreate)(void* user) = nullptr;
    // True once Minecraft's reads of the ring after its composite (the DXGI
    // presenter's copies of frame generation's depth and motion) are done.
    bool (*host_copies_done)(void* user) = nullptr;
};

struct PresentFrameBeginInfo {
    PresentContext* present = nullptr;
    FrameSubmitContext* submit = nullptr;
    renderer::device::CommandContext* commands = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    renderer::device::GpuAllocator* allocator = nullptr;
    PresentFrameCallbacks callbacks{};
    void* user = nullptr;
};

struct PresentFrameBeginResult {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    std::uint32_t image_index = 0;
    const char* skip_reason = nullptr;
    std::uint64_t command_buffer_retire_skip_count = 0;
    std::uint32_t command_buffer_retire_blocked_image_index = 0;
    std::uint64_t command_buffer_retire_required_value = 0;
    std::uint64_t command_buffer_retire_completed_value = 0;
    bool swapchain_recreated = false;
    bool skipped = false;
};

struct PresentFrameSubmitInfo {
    PresentContext* present = nullptr;
    FrameSubmitContext* submit = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::recursive_mutex* queue_submit_mutex = nullptr;
    std::uint64_t frame_index = 0;
    double present_seconds = 0.0;
    FrameSubmitTimelineSync timeline_sync;
    PresentFrameCallbacks callbacks{};
    void* user = nullptr;
};

struct PresentFrameSubmitResult {
    // queue_submitted means vkQueueSubmit returned VK_SUCCESS and the frame's
    // retire signal owns the submitted GPU work. submitted means the image was
    // also published for the host composite.
    bool queue_submitted = false;
    bool submitted = false;
    std::uint64_t frame_retire_signal_value = 0;
};

PresentFrameBeginResult begin_present_frame_after_idle(const PresentFrameBeginInfo& info);
void mark_present_frame_recorded(FrameSubmitContext& submit);
void clear_present_frame_recorded(FrameSubmitContext& submit);
bool present_frame_recorded(const FrameSubmitContext& submit);
PresentFrameSubmitResult submit_present_frame(const PresentFrameSubmitInfo& info);

}  // namespace renderer::present
