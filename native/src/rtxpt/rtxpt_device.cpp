#include "rtxpt/rtxpt_device.h"

// NVRHI's Vulkan back end calls Vulkan through Vulkan-Hpp's dynamic dispatcher
// (nvrhi/src/vulkan/vulkan-backend.h). A static NVRHI leaves the dispatcher's
// storage, and its initialization, to the program: this file has both.
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#include <vulkan/vulkan.hpp>
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

#include <nvrhi/vulkan.h>

#include <atomic>
#include <exception>

namespace renderer::rtxpt {
namespace {

// NVRHI keeps the callback for the device's life: one for the process, whose
// sink is the latest device's.
class LogCallback final : public nvrhi::IMessageCallback {
public:
    void message(nvrhi::MessageSeverity severity, const char* text) override {
        void (*log_line)(std::string_view) = sink.load(std::memory_order_acquire);
        if (log_line == nullptr || severity == nvrhi::MessageSeverity::Info || text == nullptr) {
            return;
        }
        const char* level = severity == nvrhi::MessageSeverity::Warning ? "warning" : "error";
        std::string line = "RTXPT_NVRHI_MESSAGE level=";
        line += level;
        line += " text=";
        line += text;
        log_line(line);
    }

    std::atomic<void (*)(std::string_view)> sink{nullptr};
};

LogCallback g_log_callback;

std::vector<const char*> name_pointers(const std::vector<std::string>& names) {
    std::vector<const char*> pointers;
    pointers.reserve(names.size());
    for (const std::string& name : names) {
        pointers.push_back(name.c_str());
    }
    return pointers;
}

}  // namespace

RtxptDevice create_rtxpt_device(const RtxptDeviceInfo& info) {
    RtxptDevice result;
    if (info.instance == VK_NULL_HANDLE || info.physical_device == VK_NULL_HANDLE
        || info.device == VK_NULL_HANDLE || info.queue == VK_NULL_HANDLE
        || info.queue_family == UINT32_MAX) {
        result.error = "shared-device-incomplete";
        return result;
    }
    try {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(info.instance, &vkGetInstanceProcAddr, info.device);
        g_log_callback.sink.store(info.log_line, std::memory_order_release);

        std::vector<const char*> instance_extensions = name_pointers(info.instance_extensions);
        std::vector<const char*> device_extensions = name_pointers(info.device_extensions);
        nvrhi::vulkan::DeviceDesc desc;
        desc.errorCB = &g_log_callback;
        desc.instance = info.instance;
        desc.physicalDevice = info.physical_device;
        desc.device = info.device;
        desc.graphicsQueue = info.queue;
        desc.graphicsQueueIndex = static_cast<int>(info.queue_family);
        desc.instanceExtensions = instance_extensions.data();
        desc.numInstanceExtensions = instance_extensions.size();
        desc.deviceExtensions = device_extensions.data();
        desc.numDeviceExtensions = device_extensions.size();
        // The shared device always enables it: the renderer's ray tracing
        // needs it (device/shared_device.h).
        desc.bufferDeviceAddressSupported = true;
        result.device = nvrhi::vulkan::createDevice(desc);
        if (!result.device) {
            result.error = "nvrhi-create-device-failed";
        }
    } catch (const std::exception& error) {
        result.device = nullptr;
        result.error = std::string("nvrhi-create-device-threw: ") + error.what();
    } catch (...) {
        result.device = nullptr;
        result.error = "nvrhi-create-device-threw";
    }
    return result;
}

// NVRHI's waitForIdle is vkDeviceWaitIdle, which would need every queue of
// the device synchronized, OpenRR's too: the caller proves its queue idle with
// its own fences instead, whose signals follow every earlier submission on
// it, NVRHI's included.
void destroy_rtxpt_device(RtxptDevice& device) {
    if (device.device) {
        try {
            device.device->runGarbageCollection();
        } catch (...) {
            // The device is released below either way.
        }
    }
    device.device = nullptr;
    device.error.clear();
}

}  // namespace renderer::rtxpt
