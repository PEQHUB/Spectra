#include "rtxpt_test_device.h"

#include "test_support.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace renderer::tests {

namespace {

void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed: VkResult " + std::to_string(int(result)));
    }
}

void log_nvrhi(std::string_view line) {
    std::cerr << line << "\n";
}

const char* const kRayTracingExtensions[] = {
    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
    VK_KHR_RAY_QUERY_EXTENSION_NAME,
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    // NVRHI chains a pipeline library info, with no libraries, into every
    // ray tracing pipeline it creates (vulkan-raytracing.cpp).
    VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
};

}  // namespace

RtxptTestDevice::~RtxptTestDevice() {
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
    }
    renderer::rtxpt::destroy_rtxpt_device(rtxpt);
    if (device != VK_NULL_HANDLE) {
        vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, nullptr);
    }
}

void create_rtxpt_test_device(RtxptTestDevice& out, const char* application, bool ray_tracing) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = application;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    check(vkCreateInstance(&instance_info, nullptr, &out.instance), "vkCreateInstance");

    std::uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(out.instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(out.instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
    bool discrete_found = false;
    for (VkPhysicalDevice candidate : devices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        const bool discrete = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        if (properties.apiVersion < VK_API_VERSION_1_3 || (out.physical_device != VK_NULL_HANDLE && !discrete)) {
            continue;
        }
        std::uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
        for (std::uint32_t family = 0; family < family_count; ++family) {
            if ((families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                out.physical_device = candidate;
                out.queue_family = family;
                out.name = properties.deviceName;
                discrete_found = discrete;
                break;
            }
        }
        if (discrete_found) {
            break;
        }
    }
    require(out.physical_device != VK_NULL_HANDLE, "no Vulkan 1.3 device with a compute queue");

    VkPhysicalDeviceRayQueryFeaturesKHR ray_query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    ray_query.rayQuery = VK_TRUE;
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR ray_tracing_pipeline{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    ray_tracing_pipeline.pNext = &ray_query;
    ray_tracing_pipeline.rayTracingPipeline = VK_TRUE;
    // As the game's device enables it (device/shared_device.cpp).
    ray_tracing_pipeline.rayTraversalPrimitiveCulling = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration_structure{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    acceleration_structure.pNext = &ray_tracing_pipeline;
    acceleration_structure.accelerationStructure = VK_TRUE;

    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.pNext = ray_tracing ? &acceleration_structure : nullptr;
    features13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features12.pNext = &features13;
    features12.timelineSemaphore = VK_TRUE;
    features12.bufferDeviceAddress = VK_TRUE;
    features12.shaderFloat16 = VK_TRUE;
    if (ray_tracing) {
        // The texture store's pages, a bindless array NVRHI updates while
        // it is bound (vulkan-resource-bindings.cpp).
        features12.descriptorIndexing = VK_TRUE;
        features12.runtimeDescriptorArray = VK_TRUE;
        features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        features12.descriptorBindingPartiallyBound = VK_TRUE;
        features12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        features12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
        // SHaRC's hash entries, which its training inserts with 64-bit
        // atomics (HashGridCommon.h), as the game's device enables them
        // (device/shared_device.cpp).
        features12.shaderBufferInt64Atomics = VK_TRUE;
    }
    VkPhysicalDeviceVulkan11Features features11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    features11.pNext = &features12;
    features11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &features11;
    features.features.shaderInt16 = VK_TRUE;
    features.features.shaderInt64 = ray_tracing ? VK_TRUE : VK_FALSE;
    // The texture store's anisotropic sampler (texture/texture_heap.h).
    features.features.samplerAnisotropy = ray_tracing ? VK_TRUE : VK_FALSE;

    std::vector<const char*> extensions;
    if (ray_tracing) {
        extensions.assign(std::begin(kRayTracingExtensions), std::end(kRayTracingExtensions));
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = out.queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.pNext = &features;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    device_info.ppEnabledExtensionNames = extensions.data();
    check(vkCreateDevice(out.physical_device, &device_info, nullptr, &out.device), "vkCreateDevice");
    vkGetDeviceQueue(out.device, out.queue_family, 0, &out.queue);
    out.device_extensions.assign(extensions.begin(), extensions.end());

    renderer::rtxpt::RtxptDeviceInfo info{};
    info.instance = out.instance;
    info.physical_device = out.physical_device;
    info.device = out.device;
    info.queue = out.queue;
    info.queue_family = out.queue_family;
    info.device_extensions = out.device_extensions;
    info.log_line = &log_nvrhi;
    out.rtxpt = renderer::rtxpt::create_rtxpt_device(info);
    require(static_cast<bool>(out.rtxpt.device), ("create_rtxpt_device: " + out.rtxpt.error).c_str());
}

std::vector<char> read_file(const std::string& path, const char* what) {
    std::ifstream file(path, std::ios::binary);
    if (!file.good()) {
        throw std::runtime_error(std::string("cannot open ") + what + ": " + path);
    }
    return std::vector<char>(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

}  // namespace renderer::tests
