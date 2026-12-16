#include "gpu_runtime.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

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

void notify(DeviceStatusCallback callback, void* user, const std::string& message) {
    if (callback != nullptr) {
        callback(user, message);
    }
}

bool terminal_blocked(const GpuRuntimeContext& context) {
    return context.terminal_blocked != nullptr
        && context.terminal_blocked(context.callback_user);
}

}  // namespace

GpuTimestampScope begin_gpu_timestamp_scope(
    GpuRuntimeContext& context,
    VkCommandBuffer cmd,
    VkPipelineStageFlagBits stage) {
    GpuTimestampScope scope{};
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "GPU timestamp begin blocked by terminal Vulkan device state");
    }
    if (!context.gpu_timestamps_available) {
        return scope;
    }
    VkQueryPoolCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    create_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    create_info.queryCount = 2;
    check(vkCreateQueryPool(context.device, &create_info, nullptr, &scope.query_pool), "vkCreateQueryPool timestamp");
    vkCmdResetQueryPool(cmd, scope.query_pool, 0, 2);
    vkCmdWriteTimestamp(cmd, stage, scope.query_pool, 0);
    scope.active = true;
    return scope;
}

void end_gpu_timestamp_scope(
    VkCommandBuffer cmd,
    GpuTimestampScope& scope,
    VkPipelineStageFlagBits stage) {
    if (!scope.active || scope.query_pool == VK_NULL_HANDLE) {
        return;
    }
    vkCmdWriteTimestamp(cmd, stage, scope.query_pool, 1);
}

void destroy_gpu_timestamp_scope(
    GpuRuntimeContext& context,
    GpuTimestampScope& scope) {
    if (terminal_blocked(context)) {
        return;
    }
    if (scope.query_pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(context.device, scope.query_pool, nullptr);
    }
    scope = {};
}

std::uint64_t collect_gpu_timestamp_scope(
    GpuRuntimeContext& context,
    GpuTimestampScope& scope,
    const char* label) {
    if (!scope.active || scope.query_pool == VK_NULL_HANDLE) {
        return 0;
    }
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            "GPU timestamp collection blocked by terminal Vulkan device state");
    }
    std::uint64_t timestamps[2]{};
    const VkResult result = vkGetQueryPoolResults(
        context.device,
        scope.query_pool,
        0,
        2,
        sizeof(timestamps),
        timestamps,
        sizeof(std::uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (result == VK_ERROR_DEVICE_LOST) {
        check(result, "vkGetQueryPoolResults timestamp");
    }
    vkDestroyQueryPool(context.device, scope.query_pool, nullptr);
    scope.query_pool = VK_NULL_HANDLE;
    scope.active = false;
    if (result != VK_SUCCESS) {
        notify(
            context.log_line,
            context.callback_user,
            std::string("GPU_TIMESTAMP_QUERY_FAILED label=") + label
                + " result=" + std::to_string(static_cast<int>(result)));
        return 0;
    }
    if (timestamps[1] <= timestamps[0]) {
        return 0;
    }
    const double elapsed_ns =
        static_cast<double>(timestamps[1] - timestamps[0]) * static_cast<double>(context.gpu_timestamp_period_ns);
    return static_cast<std::uint64_t>(std::ceil(std::max(0.0, elapsed_ns) / 1000.0));
}

void add_gpu_timing(GpuTimingAccum* accum, std::uint64_t elapsed_micros) {
    if (accum == nullptr) {
        return;
    }
    accum->total_micros += elapsed_micros;
    accum->sample_count++;
}

}  // namespace renderer::device
