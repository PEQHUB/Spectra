#pragma once

#include "rtxpt/rtxpt_device.h"

#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::tests {

// A Vulkan 1.3 device of an RTXPT test's own, wrapped by NVRHI through
// renderer::rtxpt::create_rtxpt_device as the renderer wraps the shared
// device. Every device gets what NVRHI and RTXPT's 16-bit types need:
// timeline semaphores and synchronization2, 16-bit floats, ints and storage,
// and buffer device addresses. With ray tracing it also gets acceleration
// structures, ray tracing pipelines and ray queries, the pipeline libraries
// NVRHI names in its pipelines, the descriptor indexing and 64-bit integers
// RTXPT's path tracer reads its scene with, and anisotropic sampling.
struct RtxptTestDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = UINT32_MAX;
    std::string name;
    std::vector<std::string> device_extensions;
    renderer::rtxpt::RtxptDevice rtxpt;

    RtxptTestDevice() = default;
    RtxptTestDevice(const RtxptTestDevice&) = delete;
    RtxptTestDevice& operator=(const RtxptTestDevice&) = delete;
    ~RtxptTestDevice();

    nvrhi::IDevice* nvrhi() const { return rtxpt.device.Get(); }
};

// The first discrete Vulkan 1.3 device with a compute queue (else the first
// such device) and NVRHI over it. Throws when there is none.
void create_rtxpt_test_device(RtxptTestDevice& out, const char* application, bool ray_tracing);

// A file's bytes; throws, naming `what`, when it cannot be read.
std::vector<char> read_file(const std::string& path, const char* what);

}  // namespace renderer::tests
