#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_CONFIG_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_CONFIG_H

#include <cstddef>
#include <cstdint>
#include <mutex>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "../scene/scene.h"

namespace renderer::scene_async {

using SceneResidencyGpuTerminalBlockedCallback = bool (*)(void* user);

struct SceneResidencyGpuLaneConfig {
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = UINT32_MAX;
    std::size_t max_batch_size = 0;
    // SceneResidencyContext's even spread of builds.
    std::size_t batch_backlog_share = 0;
    std::size_t smallest_batch_size = 1;
    std::uint64_t batch_interval_micros = 0;
    std::size_t max_in_flight_batches = 0;
    // Each batch slot's staging (host-visible) and build scratch, made as the
    // lane starts: what a world's load grows them to, so that no slot frees
    // and allocates them again while the load runs. 0 leaves them to grow.
    VkDeviceSize slot_staging_bytes = 0;
    VkDeviceSize slot_scratch_bytes = 0;
    std::size_t max_in_flight_slots = 0;
    std::uint64_t max_batch_primitive_count = 0;
    std::uint64_t max_batch_vertex_upload_bytes = 0;
    std::uint64_t max_in_flight_primitive_count = 0;
    std::uint64_t max_in_flight_vertex_upload_bytes = 0;
    bool gpu_timestamps_available = false;
    float gpu_timestamp_period_ns = 0.0f;
    VkDeviceSize acceleration_structure_scratch_alignment = 0;
    // Section BLASes give each triangle its opacity (VK_EXT_opacity_micromap;
    // SectionProxyResourcePayload::opacity): special indices, and with the
    // micromap commands, micromaps of up to opacity_micromap_max_level.
    bool opacity_micromap = false;
    PFN_vkCreateMicromapEXT create_micromap = nullptr;
    PFN_vkGetMicromapBuildSizesEXT get_micromap_build_sizes = nullptr;
    PFN_vkCmdBuildMicromapsEXT cmd_build_micromaps = nullptr;
    std::uint32_t opacity_micromap_max_level = 0;
    std::uint64_t one_time_command_wait_timeout_ns = 0;
    renderer::device::DeviceStatusCallback mark_device_blocked = nullptr;
    renderer::device::DeviceStatusCallback log_line = nullptr;
    SceneResidencyGpuTerminalBlockedCallback terminal_blocked = nullptr;
    std::recursive_mutex* queue_submit_mutex = nullptr;
    std::recursive_mutex* device_terminal_mutex = nullptr;
    void* callback_user = nullptr;
    PFN_vkCreateAccelerationStructureKHR create_acceleration_structure = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR get_acceleration_structure_build_sizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_acceleration_structures = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR get_acceleration_structure_device_address = nullptr;
    // Also names the allocator every lane buffer comes from.
    renderer::scene::SectionGpuDestroyContext destroy_context{};
};

}  // namespace renderer::scene_async

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_CONFIG_H
