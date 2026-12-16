#pragma once

#include <nvrhi/nvrhi.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::rtxpt {

// What NVRHI's device over the shared device is made from (GOAL.md,
// "Architecture"): the host's instance and device, the host's queue, which
// the render thread's work goes on (device/device_context.h), and the
// extensions the merged create infos enabled, from which NVRHI reads its
// features.
struct RtxptDeviceInfo {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = UINT32_MAX;
    std::vector<std::string> instance_extensions;
    std::vector<std::string> device_extensions;
    // Where NVRHI's warnings and errors go: one line each.
    void (*log_line)(std::string_view line) = nullptr;
};

struct RtxptDevice {
    nvrhi::DeviceHandle device;
    // Why `device` is null.
    std::string error;
};

// NVRHI's Vulkan device over `info`'s. It submits on `info.queue`, which the
// caller serializes with its own submissions. Never throws.
RtxptDevice create_rtxpt_device(const RtxptDeviceInfo& info);

// Releases the device once the caller has proven the queue idle. The host
// still owns and destroys the VkDevice.
void destroy_rtxpt_device(RtxptDevice& device);

}  // namespace renderer::rtxpt
