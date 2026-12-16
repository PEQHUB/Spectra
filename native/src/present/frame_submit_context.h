#pragma once

#include <cstdint>
#include <mutex>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::present {

struct PresentContext;
struct SwapchainImageState;

struct FrameSubmitSlot {
    VkFence frame_fence = VK_NULL_HANDLE;
    std::uint64_t submitted_frame_retire_signal_value = 0;
    std::uint32_t image_index = 0;
    bool frame_prepared = false;
};

struct PreparedFrameToken {
    std::uint32_t slot_index = 0;
    std::uint32_t image_index = 0;
    std::uint64_t sequence = 0;
    bool valid = false;
};

struct FrameSubmitContext {
    std::vector<FrameSubmitSlot> frame_slots;
    VkSemaphore frame_retire_timeline = VK_NULL_HANDLE;
    std::uint64_t next_frame_retire_signal_value = 0;
    std::uint64_t last_submitted_frame_retire_signal_value = 0;
    std::uint64_t next_prepared_frame_sequence = 1;
    PreparedFrameToken prepared_frame;
    std::uint32_t active_frame_slot_index = 0;
};

struct FrameSubmitTimelineWait {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    std::uint64_t value = 0;
    VkPipelineStageFlags stage_mask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
};

struct FrameSubmitTimelineSignal {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    std::uint64_t value = 0;
};

struct FrameSubmitTimelineSync {
    std::vector<FrameSubmitTimelineWait> waits;
    std::vector<FrameSubmitTimelineSignal> signals;
};

struct FrameSubmitResult {
    VkResult result = VK_SUCCESS;
    std::uint64_t frame_retire_signal_value = 0;
};

struct AcquiredImageFrameRetireStatus {
    VkResult result = VK_SUCCESS;
    std::uint64_t required_value = 0;
    std::uint64_t completed_value = 0;
    bool ready = true;
};

void create_frame_submit_context(FrameSubmitContext& context, VkDevice device);
void destroy_frame_submit_context(FrameSubmitContext& context, VkDevice device);

FrameSubmitSlot& active_frame_submit_slot(FrameSubmitContext& context);
const FrameSubmitSlot& active_frame_submit_slot(const FrameSubmitContext& context);
void advance_frame_submit_slot_after_submit(FrameSubmitContext& context);
FrameSubmitSlot& prepared_frame_submit_slot(FrameSubmitContext& context);
const FrameSubmitSlot& prepared_frame_submit_slot(const FrameSubmitContext& context);
SwapchainImageState& acquired_swapchain_image(PresentContext& present, FrameSubmitContext& context);
const SwapchainImageState& acquired_swapchain_image(
    const PresentContext& present,
    const FrameSubmitContext& context);
SwapchainImageState& prepared_frame_swapchain_image(PresentContext& present, FrameSubmitContext& context);
const SwapchainImageState& prepared_frame_swapchain_image(
    const PresentContext& present,
    const FrameSubmitContext& context);
VkResult frame_fence_status(FrameSubmitContext& context, VkDevice device);
VkResult reset_prepared_frame_fence(FrameSubmitContext& context, VkDevice device);
VkCommandBuffer acquired_command_buffer(
    const PresentContext& present,
    const FrameSubmitContext& context);
VkResult reset_acquired_command_buffer(PresentContext& present, FrameSubmitContext& context);
AcquiredImageFrameRetireStatus acquired_image_frame_retire_status(
    PresentContext& present,
    FrameSubmitContext& context,
    VkDevice device);
FrameSubmitResult submit_frame(
    PresentContext& present,
    FrameSubmitContext& context,
    VkQueue queue,
    const FrameSubmitTimelineSync* timeline_sync = nullptr,
    std::recursive_mutex* queue_submit_mutex = nullptr);
std::uint64_t frame_retire_timeline_value(
    const FrameSubmitContext& context,
    VkDevice device);

}  // namespace renderer::present
