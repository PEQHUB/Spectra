#include "device_context.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace renderer::device {
namespace {

void check(VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        std::ostringstream out;
        out << where << " failed VkResult=" << static_cast<int>(result);
        throw std::runtime_error(out.str());
    }
}

std::string vendor_name(std::uint32_t vendor_id) {
    if (vendor_id == 0x10DE) {
        return "NVIDIA";
    }
    if (vendor_id == 0x1002 || vendor_id == 0x1022) {
        return "AMD";
    }
    if (vendor_id == 0x8086) {
        return "Intel";
    }
    std::ostringstream out;
    out << "0x" << std::hex << vendor_id;
    return out.str();
}

std::string api_version_string(std::uint32_t version) {
    std::ostringstream out;
    out << VK_VERSION_MAJOR(version) << "."
        << VK_VERSION_MINOR(version) << "."
        << VK_VERSION_PATCH(version);
    return out.str();
}

std::vector<VkExtensionProperties> device_extensions(VkPhysicalDevice device) {
    std::uint32_t count = 0;
    check(
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr),
        "vkEnumerateDeviceExtensionProperties count");
    std::vector<VkExtensionProperties> props(count);
    check(
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, props.data()),
        "vkEnumerateDeviceExtensionProperties");
    return props;
}

bool extension_present(const std::vector<VkExtensionProperties>& props, const char* name) {
    return std::any_of(props.begin(), props.end(), [name](const VkExtensionProperties& prop) {
        return std::strcmp(prop.extensionName, name) == 0;
    });
}

void configure_gpu_timestamp_support(
    DeviceContext& context,
    DeviceInitResult& result,
    VkPhysicalDevice device,
    std::uint32_t queue_family,
    const VkPhysicalDeviceProperties& props) {
    context.gpu_timestamps_available = false;
    context.queue_timestamp_valid_bits = 0;
    context.gpu_timestamp_period_ns = props.limits.timestampPeriod;
    result.gpu_timestamp_unavailable_reason.clear();

    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    if (queue_family >= count) {
        result.gpu_timestamp_unavailable_reason =
            "Selected queue family is out of range for timestamp support query";
        return;
    }
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    context.queue_timestamp_valid_bits = families[queue_family].timestampValidBits;
    if (context.queue_timestamp_valid_bits == 0) {
        result.gpu_timestamp_unavailable_reason = "Selected queue family reports timestampValidBits=0";
        return;
    }
    if (context.gpu_timestamp_period_ns <= 0.0f) {
        result.gpu_timestamp_unavailable_reason = "Physical device reports invalid timestampPeriod";
        return;
    }
    context.gpu_timestamps_available = true;
}

void query_rt_support(DeviceContext& context, DeviceInitResult& result) {
    result.rt_extensions_available = false;
    result.rt_feature_ready = false;
    result.rt_unavailable_reason.clear();

    const auto props = device_extensions(context.physical_device);
    VkPhysicalDeviceProperties device_properties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &device_properties);
    if (VK_VERSION_MAJOR(device_properties.apiVersion) < 1
        || (VK_VERSION_MAJOR(device_properties.apiVersion) == 1
            && VK_VERSION_MINOR(device_properties.apiVersion) < 3)) {
        result.rt_unavailable_reason = "Vulkan 1.3 device support is required";
        return;
    }

    const std::array<const char*, 3> required_extensions{
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
    };
    for (const char* extension : required_extensions) {
        if (!extension_present(props, extension)) {
            result.rt_unavailable_reason = std::string("Missing device extension ") + extension;
            return;
        }
    }
    result.rt_extensions_available = true;

    context.accel_features = {};
    context.accel_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    context.rt_pipeline_features = {};
    context.rt_pipeline_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    context.bda_features = {};
    context.bda_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    context.sync2_features = {};
    context.sync2_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    context.timeline_semaphore_features = {};
    context.timeline_semaphore_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;

    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &context.bda_features;
    context.bda_features.pNext = &context.sync2_features;
    context.sync2_features.pNext = &context.timeline_semaphore_features;
    context.timeline_semaphore_features.pNext = &context.accel_features;
    context.accel_features.pNext = &context.rt_pipeline_features;
    vkGetPhysicalDeviceFeatures2(context.physical_device, &features2);

    if (context.accel_features.accelerationStructure != VK_TRUE) {
        result.rt_unavailable_reason = "Acceleration structure feature is unavailable";
        return;
    }
    if (context.rt_pipeline_features.rayTracingPipeline != VK_TRUE) {
        result.rt_unavailable_reason = "Ray tracing pipeline feature is unavailable";
        return;
    }
    if (context.bda_features.bufferDeviceAddress != VK_TRUE) {
        result.rt_unavailable_reason = "Buffer device address feature is unavailable";
        return;
    }
    if (context.sync2_features.synchronization2 != VK_TRUE) {
        result.rt_unavailable_reason = "Synchronization2 feature is unavailable";
        return;
    }
    if (context.timeline_semaphore_features.timelineSemaphore != VK_TRUE) {
        result.rt_unavailable_reason = "Timeline semaphore feature is unavailable";
        return;
    }

    result.rt_feature_ready = true;
}

RayTracingFunctionTable load_rt_functions(DeviceContext& context, bool rt_feature_ready) {
    RayTracingFunctionTable table{};
    if (!rt_feature_ready) {
        return table;
    }
    auto load = [&context](const char* name) {
        PFN_vkVoidFunction ptr = vkGetDeviceProcAddr(context.device, name);
        if (ptr == nullptr) {
            throw std::runtime_error(std::string("Failed to load Vulkan RT function ") + name);
        }
        return ptr;
    };
    table.create_acceleration_structure =
        reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(load("vkCreateAccelerationStructureKHR"));
    table.destroy_acceleration_structure =
        reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(load("vkDestroyAccelerationStructureKHR"));
    table.get_acceleration_structure_build_sizes =
        reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(load("vkGetAccelerationStructureBuildSizesKHR"));
    table.cmd_build_acceleration_structures =
        reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(load("vkCmdBuildAccelerationStructuresKHR"));
    table.get_acceleration_structure_device_address =
        reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(load("vkGetAccelerationStructureDeviceAddressKHR"));
    table.create_ray_tracing_pipelines =
        reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(load("vkCreateRayTracingPipelinesKHR"));
    table.get_ray_tracing_shader_group_handles =
        reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(load("vkGetRayTracingShaderGroupHandlesKHR"));
    table.get_ray_tracing_shader_group_stack_size =
        reinterpret_cast<PFN_vkGetRayTracingShaderGroupStackSizeKHR>(load("vkGetRayTracingShaderGroupStackSizeKHR"));
    table.cmd_trace_rays = reinterpret_cast<PFN_vkCmdTraceRaysKHR>(load("vkCmdTraceRaysKHR"));

    context.accel_properties = {};
    context.accel_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    context.rt_pipeline_properties = {};
    context.rt_pipeline_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
    context.accel_properties.pNext = &context.rt_pipeline_properties;
    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &context.accel_properties;
    vkGetPhysicalDeviceProperties2(context.physical_device, &properties2);
    if (context.accel_properties.minAccelerationStructureScratchOffsetAlignment == 0) {
        throw std::runtime_error(
            "Vulkan device reported zero acceleration-structure scratch alignment");
    }
    return table;
}

}  // namespace

DeviceInitResult adopt_shared_device_context(
    DeviceContext& context,
    const SharedDeviceRecord& shared) {
    if (shared.device == VK_NULL_HANDLE || shared.physical_device == VK_NULL_HANDLE) {
        throw std::runtime_error(
            shared.error.empty() ? "shared-device-missing" : "shared-device-missing: " + shared.error);
    }

    reset_device_context(context);
    DeviceInitResult result{};
    context.physical_device = shared.physical_device;
    context.queue_family = shared.renderer_queue_family;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(shared.physical_device, &props);
    context.device_name = props.deviceName;
    result.vendor = vendor_name(props.vendorID);
    result.vulkan_api = api_version_string(props.apiVersion);
    configure_gpu_timestamp_support(
        context, result, shared.physical_device, shared.renderer_queue_family, props);
    result.memory_budget_extension_available = shared.memory_budget;
    result.capabilities = detect_renderer_capabilities(shared.physical_device);
    query_rt_support(context, result);
    if (!result.rt_feature_ready) {
        throw std::runtime_error("shared-device-ray-tracing-unavailable: " + result.rt_unavailable_reason);
    }

    context.device = shared.device;
    vkGetDeviceQueue(context.device, shared.renderer_queue_family, 0, &context.queue);
    vkGetDeviceQueue(
        context.device, shared.renderer_queue_family, shared.renderer_queue_index, &context.build_queue);
    if (shared.device_fault) {
        context.get_device_fault_info = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
            vkGetDeviceProcAddr(context.device, "vkGetDeviceFaultInfoEXT"));
        result.device_fault_available = context.get_device_fault_info != nullptr;
    }
    if (shared.buffer_marker) {
        context.cmd_write_buffer_marker = reinterpret_cast<PFN_vkCmdWriteBufferMarkerAMD>(
            vkGetDeviceProcAddr(context.device, "vkCmdWriteBufferMarkerAMD"));
    }
    result.ray_tracing = load_rt_functions(context, true);
    if (shared.opacity_micromap) {
        const auto load = [&context](const char* name) { return vkGetDeviceProcAddr(context.device, name); };
        context.create_micromap = reinterpret_cast<PFN_vkCreateMicromapEXT>(load("vkCreateMicromapEXT"));
        context.destroy_micromap = reinterpret_cast<PFN_vkDestroyMicromapEXT>(load("vkDestroyMicromapEXT"));
        context.get_micromap_build_sizes =
            reinterpret_cast<PFN_vkGetMicromapBuildSizesEXT>(load("vkGetMicromapBuildSizesEXT"));
        context.cmd_build_micromaps = reinterpret_cast<PFN_vkCmdBuildMicromapsEXT>(load("vkCmdBuildMicromapsEXT"));
        if (context.create_micromap == nullptr || context.destroy_micromap == nullptr
            || context.get_micromap_build_sizes == nullptr || context.cmd_build_micromaps == nullptr) {
            context.create_micromap = nullptr;
            context.destroy_micromap = nullptr;
            context.get_micromap_build_sizes = nullptr;
            context.cmd_build_micromaps = nullptr;
        } else {
            VkPhysicalDeviceOpacityMicromapPropertiesEXT micromap{};
            micromap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 properties{};
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            properties.pNext = &micromap;
            vkGetPhysicalDeviceProperties2(context.physical_device, &properties);
            context.opacity_micromap_max_level = micromap.maxOpacity4StateSubdivisionLevel;
        }
    }
    return result;
}

GpuRuntimeContext gpu_runtime_context(
    DeviceContext& context,
    std::uint64_t one_time_command_wait_timeout_ns,
    DeviceStatusCallback mark_device_blocked,
    DeviceStatusCallback log_line,
    void* callback_user) {
    GpuRuntimeContext runtime{};
    runtime.physical_device = context.physical_device;
    runtime.device = context.device;
    runtime.queue = context.queue;
    runtime.command_pool = command_pool_slot(context.commands);
    runtime.queue_family = context.queue_family;
    runtime.gpu_timestamps_available = context.gpu_timestamps_available;
    runtime.gpu_timestamp_period_ns = context.gpu_timestamp_period_ns;
    runtime.allocator = context.allocator;
    runtime.one_time_command_wait_timeout_ns = one_time_command_wait_timeout_ns;
    runtime.mark_device_blocked = mark_device_blocked;
    runtime.log_line = log_line;
    runtime.one_time_command_retire_queue = &one_time_command_retire_queue(context.commands);
    runtime.callback_user = callback_user;
    return runtime;
}

void reset_device_context(DeviceContext& context) {
    context.physical_device = VK_NULL_HANDLE;
    context.device = VK_NULL_HANDLE;
    context.queue = VK_NULL_HANDLE;
    context.build_queue = VK_NULL_HANDLE;
    context.queue_family = UINT32_MAX;
    context.accel_features = {};
    context.rt_pipeline_features = {};
    context.bda_features = {};
    context.sync2_features = {};
    context.timeline_semaphore_features = {};
    context.get_device_fault_info = nullptr;
    context.cmd_write_buffer_marker = nullptr;
    context.accel_properties = {};
    context.rt_pipeline_properties = {};
    context.memory_budget = {};
    context.allocator = nullptr;
    context.gpu_timestamps_available = false;
    context.queue_timestamp_valid_bits = 0;
    context.gpu_timestamp_period_ns = 0.0f;
    context.device_name.clear();
    context.commands = {};
}

}  // namespace renderer::device
