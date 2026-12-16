#pragma once

#include "gpu_runtime.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::device {

struct CommandContext {
    VkCommandPool command_pool = VK_NULL_HANDLE;
    OneTimeCommandRetireQueue one_time_command_retire_queue;
};

VkCommandPool command_pool(const CommandContext& context);
VkCommandPool* command_pool_slot(CommandContext& context);
OneTimeCommandRetireQueue& one_time_command_retire_queue(CommandContext& context);
const OneTimeCommandRetireQueue& one_time_command_retire_queue(const CommandContext& context);
std::size_t pending_one_time_commands(const CommandContext& context);

void free_command_buffers(
    VkDevice device,
    CommandContext& context,
    std::vector<VkCommandBuffer>& command_buffers);

void destroy_command_context(VkDevice device, CommandContext& context);

}  // namespace renderer::device
