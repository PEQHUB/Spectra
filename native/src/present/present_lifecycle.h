#pragma once

#include <vulkan/vulkan.h>

#include "present_context.h"

namespace renderer::device {
struct CommandContext;
}

namespace renderer::present {

struct PresentLifecycleCallbacks {
    void (*mark_device_blocked)(void* user, const char* reason) = nullptr;
    void (*reset_temporal_frame_history)(void* user) = nullptr;
    void (*after_swapchain_recreate)(void* user) = nullptr;
};

struct PresentLifecycleRecreateInfo {
    PresentContext* present = nullptr;
    renderer::device::CommandContext* commands = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    renderer::device::GpuAllocator* allocator = nullptr;
    PresentLifecycleCallbacks callbacks{};
    void* user = nullptr;
};

// The caller must have already proved old image work retired without blocking.
// This function stages replacement ring images, publishes them only after
// creation and command-buffer allocation succeed, and then retires the old
// resources. It never waits for a queue or device to become idle.
bool recreate_swapchain_after_frame_idle(const PresentLifecycleRecreateInfo& info);

}  // namespace renderer::present
