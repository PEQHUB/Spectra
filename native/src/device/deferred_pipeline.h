#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

namespace renderer::device {

// The ray tracing pipeline `info` describes, built as a deferred operation that
// every hardware thread joins (VK_KHR_deferred_host_operations), so that the
// driver compiles its stages side by side rather than one after another on the
// calling thread. `info` and what it points to outlive the build. The
// creation's result, with `pipeline` set on success; an operation that could
// not be finished is left to the device, which cannot destroy it.
inline VkResult create_ray_tracing_pipeline_joined(const VkDevice device,
    const PFN_vkCreateRayTracingPipelinesKHR create, const VkRayTracingPipelineCreateInfoKHR& info,
    VkPipeline& pipeline) {
    const auto create_operation = reinterpret_cast<PFN_vkCreateDeferredOperationKHR>(
        vkGetDeviceProcAddr(device, "vkCreateDeferredOperationKHR"));
    const auto destroy_operation = reinterpret_cast<PFN_vkDestroyDeferredOperationKHR>(
        vkGetDeviceProcAddr(device, "vkDestroyDeferredOperationKHR"));
    const auto max_concurrency = reinterpret_cast<PFN_vkGetDeferredOperationMaxConcurrencyKHR>(
        vkGetDeviceProcAddr(device, "vkGetDeferredOperationMaxConcurrencyKHR"));
    const auto operation_result = reinterpret_cast<PFN_vkGetDeferredOperationResultKHR>(
        vkGetDeviceProcAddr(device, "vkGetDeferredOperationResultKHR"));
    const auto join_operation = reinterpret_cast<PFN_vkDeferredOperationJoinKHR>(
        vkGetDeviceProcAddr(device, "vkDeferredOperationJoinKHR"));
    pipeline = VK_NULL_HANDLE;
    if (create_operation == nullptr || destroy_operation == nullptr || max_concurrency == nullptr
        || operation_result == nullptr || join_operation == nullptr) {
        return create(device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    }
    VkDeferredOperationKHR operation = VK_NULL_HANDLE;
    VkResult result = create_operation(device, nullptr, &operation);
    if (result != VK_SUCCESS) {
        return result;
    }
    result = create(device, operation, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    if (result == VK_OPERATION_DEFERRED_KHR) {
        // A thread joins until the operation has no more work for it.
        const auto join = [&] {
            while (join_operation(device, operation) == VK_THREAD_IDLE_KHR) {
                std::this_thread::yield();
            }
        };
        const std::uint32_t threads = std::min(
            max_concurrency(device, operation), std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> helpers;
        try {
            helpers.reserve(threads > 1 ? threads - 1 : 0);
            for (std::uint32_t index = 1; index < threads; ++index) {
                helpers.emplace_back(join);
            }
        } catch (...) {
            // Fewer helpers: this thread still joins.
        }
        join();
        for (std::thread& helper : helpers) {
            helper.join();
        }
        // An operation whose threads all left early is finished here.
        while ((result = operation_result(device, operation)) == VK_NOT_READY) {
            const VkResult joined = join_operation(device, operation);
            if (joined != VK_SUCCESS && joined != VK_THREAD_DONE_KHR && joined != VK_THREAD_IDLE_KHR) {
                return joined;
            }
            std::this_thread::yield();
        }
    } else if (result == VK_OPERATION_NOT_DEFERRED_KHR) {
        result = VK_SUCCESS;
    }
    destroy_operation(device, operation, nullptr);
    return result;
}

}  // namespace renderer::device
