#include "command_context.h"

namespace renderer::device {

VkCommandPool command_pool(const CommandContext& context) {
    return context.command_pool;
}

VkCommandPool* command_pool_slot(CommandContext& context) {
    return &context.command_pool;
}

OneTimeCommandRetireQueue& one_time_command_retire_queue(CommandContext& context) {
    return context.one_time_command_retire_queue;
}

const OneTimeCommandRetireQueue& one_time_command_retire_queue(const CommandContext& context) {
    return context.one_time_command_retire_queue;
}

std::size_t pending_one_time_commands(const CommandContext& context) {
    return pending_one_time_commands(context.one_time_command_retire_queue);
}

void free_command_buffers(
    VkDevice device,
    CommandContext& context,
    std::vector<VkCommandBuffer>& command_buffers) {
    if (device != VK_NULL_HANDLE
        && context.command_pool != VK_NULL_HANDLE
        && !command_buffers.empty()) {
        vkFreeCommandBuffers(
            device,
            context.command_pool,
            static_cast<std::uint32_t>(command_buffers.size()),
            command_buffers.data());
    }
    command_buffers.clear();
}

void destroy_command_context(VkDevice device, CommandContext& context) {
    if (device != VK_NULL_HANDLE && context.command_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device, context.command_pool, nullptr);
    }
    context.command_pool = VK_NULL_HANDLE;
    context.one_time_command_retire_queue.pending.clear();
}

}  // namespace renderer::device
