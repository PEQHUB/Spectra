#pragma once

#include "command_context.h"
#include "memory_budget.h"
#include "gpu_runtime.h"
#include "renderer_capabilities.h"
#include "shared_device.h"

#include <cstdint>
#include <string>

#include <vulkan/vulkan.h>

namespace renderer::device {

struct DeviceContext {
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    // Minecraft's own queue, the first of its graphics family (renderpearl's
    // VulkanPhysicalDevice takes it first): the render thread's work, the
    // bake and the frame, which then run in plain order with the host's
    // composite of them instead of switching between two queues of the one
    // engine. Every submit, present and idle on it, Minecraft's too, holds
    // the renderer's queue-submit mutex (shared_device.h).
    VkQueue queue = VK_NULL_HANDLE;
    // The renderer's own queue (shared_device.h): the section builds and
    // texture uploads, which worker threads submit; `queue` itself where the
    // family had no spare one.
    VkQueue build_queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = UINT32_MAX;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR accel_features{};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_pipeline_features{};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_features{};
    VkPhysicalDeviceSynchronization2Features sync2_features{};
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_semaphore_features{};
    PFN_vkGetDeviceFaultInfoEXT get_device_fault_info = nullptr;
    PFN_vkCmdWriteBufferMarkerAMD cmd_write_buffer_marker = nullptr;
    // VK_EXT_opacity_micromap's commands, all null unless the shared device
    // enabled it and the driver gave every one; and the finest subdivision
    // level its 4-state micromaps take.
    PFN_vkCreateMicromapEXT create_micromap = nullptr;
    PFN_vkDestroyMicromapEXT destroy_micromap = nullptr;
    PFN_vkGetMicromapBuildSizesEXT get_micromap_build_sizes = nullptr;
    PFN_vkCmdBuildMicromapsEXT cmd_build_micromaps = nullptr;
    std::uint32_t opacity_micromap_max_level = 0;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR accel_properties{};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_pipeline_properties{};
    // Driver budget over the device-local heaps, refreshed once a second.
    DeviceLocalMemoryBudget memory_budget{};
    // The renderer's allocator; the runtime owns it.
    GpuAllocator* allocator = nullptr;

    bool gpu_timestamps_available = false;
    std::uint32_t queue_timestamp_valid_bits = 0;
    float gpu_timestamp_period_ns = 0.0f;

    std::string device_name;
    CommandContext commands;
};

struct RayTracingFunctionTable {
    PFN_vkCreateAccelerationStructureKHR create_acceleration_structure = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroy_acceleration_structure = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR get_acceleration_structure_build_sizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_acceleration_structures = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR get_acceleration_structure_device_address = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR create_ray_tracing_pipelines = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR get_ray_tracing_shader_group_handles = nullptr;
    PFN_vkGetRayTracingShaderGroupStackSizeKHR get_ray_tracing_shader_group_stack_size = nullptr;
    PFN_vkCmdTraceRaysKHR cmd_trace_rays = nullptr;
};

struct DeviceInitResult {
    std::string vendor;
    std::string vulkan_api;
    bool rt_extensions_available = false;
    bool rt_feature_ready = false;
    bool device_fault_available = false;
    bool memory_budget_extension_available = false;
    std::string rt_unavailable_reason;
    std::string gpu_timestamp_unavailable_reason;
    RayTracingFunctionTable ray_tracing;
    RendererCapabilities capabilities;
};

// Adopts the host-created shared device (shared_device.h), its graphics queue
// and the renderer's own, instead of creating a device. The host destroys the
// device.
DeviceInitResult adopt_shared_device_context(
    DeviceContext& context,
    const SharedDeviceRecord& shared);

GpuRuntimeContext gpu_runtime_context(
    DeviceContext& context,
    std::uint64_t one_time_command_wait_timeout_ns,
    DeviceStatusCallback mark_device_blocked,
    DeviceStatusCallback log_line,
    void* callback_user = nullptr);

void reset_device_context(DeviceContext& context);

}  // namespace renderer::device
