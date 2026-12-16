#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::device {

// Shared device (GOAL.md): Minecraft's renderpearl Vulkan backend creates
// the only VkInstance and VkDevice. Its create infos are merged with the
// renderer's requirements immediately before the real vkCreate* call:
// - renderer extensions are appended to the host list,
// - renderer feature bits are OR'd into feature structs the host already
//   chains (a struct type may appear only once in a pNext chain),
// - extension feature structs the host lacks are appended,
// - one extra queue in the host graphics family, when it has a spare one, is
//   the renderer's own: the section builds and texture uploads, which worker
//   threads submit. The render thread's bake and frame go on the host's
//   queue, in plain order with the host's composite of them. Every submit,
//   present and idle there, Minecraft's too (renderer.mixin.*LockMixin),
//   holds the renderer's queue-submit mutex, its external synchronization;
//   without a spare queue the builds take the host's as well.
// The extensions NGX lists for DLSS Ray Reconstruction (ngx/dlss_rr.h) are
// appended all or nothing: only when every one is supported, never twice, and
// never at the cost of the host's object.

// The calibrated-timestamps extension the device was made with, which puts
// GPU timestamps on the CPU's clock for frame pacing (present/frame_pacer.h):
// VK_KHR_calibrated_timestamps, else its EXT original. Optional.
enum class CalibratedTimestamps : std::uint8_t { none, khr, ext };

// Physical-device facts the merge depends on. Production gathers them from
// Vulkan (query_shared_device_support); tests supply them directly.
struct SharedDeviceSupport {
    std::uint32_t api_version = 0;
    std::vector<std::string> extensions;
    std::vector<VkQueueFamilyProperties> queue_families;
    bool acceleration_structure = false;
    bool ray_tracing_pipeline = false;
    // rayTraversalPrimitiveCulling, with which the particle sheets' ray query
    // skips procedural geometry. Optional: every RTX GPU has it.
    bool primitive_culling = false;
    bool ray_query = false;
    bool buffer_device_address = false;
    bool timeline_semaphore = false;
    bool synchronization2 = false;
    bool bindless = false;
    bool device_fault = false;
    // VK_EXT_opacity_micromap's micromap feature: section BLASes give each
    // triangle its opacity, so only those the any-hit shader can reject run
    // it. Optional: without it a section with one cutout runs it on all.
    bool opacity_micromap = false;
    // VK_EXT_ray_tracing_invocation_reorder's feature, which the paths'
    // shaders declare (shaders/world_rt_integrator.glsl,
    // traceScatteredSurface). Required; RTX 20 and 30 GPUs take it without
    // regrouping.
    bool invocation_reorder = false;
    // shaderInt64, shaderFloat16, storageBuffer16BitAccess and
    // shaderBufferInt64Atomics, which the SHaRC radiance cache's 64-bit hash
    // map and f16 records need. Optional: without them the cache is skipped.
    bool radiance_cache = false;
    // samplerAnisotropy, for texture pages (texture/texture_heap.h).
    bool sampler_anisotropy = false;
    // VK_KHR_pipeline_executable_properties' pipelineExecutableInfo: the
    // driver's statistics of a pipeline it compiled (registers, spills,
    // sizes). Asked for only with RADSER2_PIPELINE_STATISTICS=1.
    bool pipeline_executable_info = false;
};

// A merged create info and everything it points to. Self-referential: it is
// only handed out behind a unique_ptr and must not be moved.
struct SharedDeviceMerge {
    VkDeviceCreateInfo create_info{};
    std::vector<const char*> extensions;
    std::vector<VkDeviceQueueCreateInfo> queues;
    std::vector<std::vector<float>> priorities;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration_structure{};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR ray_tracing_pipeline{};
    VkPhysicalDeviceRayQueryFeaturesKHR ray_query{};
    VkPhysicalDeviceFaultFeaturesEXT device_fault{};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT opacity_micromap{};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT invocation_reorder{};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeline_executable{};
#if RADSER2_GPU_COST
    // Dev builds that time each pixel's work (diag/gpu_cost.h).
    VkPhysicalDeviceShaderClockFeaturesKHR shader_clock{};
    bool shader_clock_enabled = false;
#endif
    VkPhysicalDeviceSynchronization2Features synchronization2{};
    VkPhysicalDeviceDynamicRenderingFeatures dynamic_rendering{};
    // Used only when the host does not chain VkPhysicalDeviceVulkan12Features.
    VkPhysicalDeviceBufferDeviceAddressFeatures buffer_device_address{};
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_semaphore{};
    VkPhysicalDeviceDescriptorIndexingFeatures descriptor_indexing{};
    VkPhysicalDeviceShaderFloat16Int8Features shader_float16{};
    VkPhysicalDeviceShaderAtomicInt64Features shader_atomic_int64{};
    // Used only when the host does not chain VkPhysicalDeviceVulkan11Features.
    VkPhysicalDevice16BitStorageFeatures storage_16bit{};
    // The host's pEnabledFeatures with the renderer's core features set, when
    // the host does not chain VkPhysicalDeviceFeatures2.
    VkPhysicalDeviceFeatures core_features{};

    // The host's graphics family, and in it the renderer's own queue: the one
    // added, or the host's (index 0) where the family had no spare one.
    std::uint32_t renderer_queue_family = UINT32_MAX;
    std::uint32_t renderer_queue_index = 0;

    bool ray_query_enabled = false;
    bool bindless_enabled = false;
    bool device_fault_enabled = false;
    bool buffer_marker_enabled = false;
    bool opacity_micromap_enabled = false;
    bool pipeline_statistics_enabled = false;
    bool memory_budget_enabled = false;
    CalibratedTimestamps calibrated_timestamps = CalibratedTimestamps::none;
    bool radiance_cache_enabled = false;
    bool sampler_anisotropy_enabled = false;
    // Both win32 external memory and semaphore extensions are enabled: DXGI
    // presentation can import D3D12 textures and fences.
    bool win32_interop_enabled = false;
    // Every device extension NGX listed for Ray Reconstruction is enabled.
    bool dlss_rr_extensions_enabled = false;

    // Non-empty when the device cannot host the renderer; the caller must fail
    // explicitly rather than create a partial device.
    std::string error;

    SharedDeviceMerge() = default;
    SharedDeviceMerge(const SharedDeviceMerge&) = delete;
    SharedDeviceMerge& operator=(const SharedDeviceMerge&) = delete;
};

// Builds the merged create info. Host feature structs reachable from
// host.pNext are modified in place (bits are only ever set, never cleared).
// The merged extension list points into `dlss_rr_extensions`, which must
// outlive the vkCreateDevice call.
std::unique_ptr<SharedDeviceMerge> merge_shared_device_create_info(
    VkDeviceCreateInfo& host,
    const SharedDeviceSupport& support,
    const std::optional<std::vector<std::string>>& dlss_rr_extensions = std::nullopt);

SharedDeviceSupport query_shared_device_support(VkPhysicalDevice physical_device);

// Why `physical_device` cannot host the renderer ("shared-device-requires-..."),
// or empty when it can: the check create_shared_device fails on.
std::string shared_device_unsupported(VkPhysicalDevice physical_device);

// Minecraft's device, created exactly as it asked, on a device that cannot host
// the renderer (`why`): the game starts on the device it picked, as vanilla, and
// the renderer, finding no shared device, does not.
VkResult create_declined_device(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& host,
    const VkAllocationCallbacks* allocator,
    VkDevice* device,
    const std::string& why);

// A merged instance create info and the extension list it points to.
// Self-referential like SharedDeviceMerge.
struct SharedInstanceMerge {
    VkInstanceCreateInfo create_info{};
    std::vector<const char*> extensions;
    // Every instance extension NGX listed for Ray Reconstruction is enabled.
    bool dlss_rr_extensions_enabled = false;

    SharedInstanceMerge() = default;
    SharedInstanceMerge(const SharedInstanceMerge&) = delete;
    SharedInstanceMerge& operator=(const SharedInstanceMerge&) = delete;
};

// Raises the host API version to the renderer baseline (1.3) when the loader
// supports it, modifying the host VkApplicationInfo in place, and returns the
// host create info with the Ray Reconstruction extensions appended when the
// loader exposes all of them, and VK_EXT_debug_utils, for the renderer's GPU
// labels (gpu_labels.h), when it exposes that. The merged list points into
// `dlss_rr_extensions`, which must outlive the vkCreateInstance call.
std::unique_ptr<SharedInstanceMerge> merge_shared_instance_create_info(
    VkInstanceCreateInfo& host,
    std::uint32_t loader_api_version,
    const std::vector<std::string>& loader_extensions = {},
    const std::optional<std::vector<std::string>>& dlss_rr_extensions = std::nullopt);

// What the host created through the merge; the renderer adopts it instead of
// creating its own instance/device. The host owns and destroys both handles.
struct SharedDeviceRecord {
    VkInstance instance = VK_NULL_HANDLE;
    // VkApplicationInfo::apiVersion the instance was created with.
    std::uint32_t instance_api_version = VK_API_VERSION_1_0;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    // SharedDeviceMerge's.
    std::uint32_t renderer_queue_family = UINT32_MAX;
    std::uint32_t renderer_queue_index = 0;
    bool ray_query = false;
    bool bindless = false;
    bool device_fault = false;
    // VK_AMD_buffer_marker is enabled: passes mark their place in host memory
    // (gpu_labels.h), which a device loss leaves readable.
    bool buffer_marker = false;
    // VK_EXT_opacity_micromap is enabled (SharedDeviceSupport::opacity_micromap).
    bool opacity_micromap = false;
    // Pipelines may capture their statistics
    // (SharedDeviceSupport::pipeline_executable_info).
    bool pipeline_statistics = false;
    bool memory_budget = false;
    CalibratedTimestamps calibrated_timestamps = CalibratedTimestamps::none;
    // The radiance cache's device features are enabled.
    bool radiance_cache = false;
    bool sampler_anisotropy = false;
    bool win32_interop = false;
    // The instance was created with NGX's Ray Reconstruction extensions.
    bool dlss_rr_instance_extensions = false;
    // Both the instance and the device were created with them: NGX may be
    // initialized on this device.
    bool dlss_rr_extensions = false;
    // The extensions the merged create infos enabled, which NVRHI's device
    // over this one reads its features from (rtxpt/rtxpt_device.h).
    std::vector<std::string> instance_extensions;
    std::vector<std::string> device_extensions;
    std::string error;
};

// A module's addition to the merged device create info, OpenRR's
// (ngx/openrr.h): `prepare` returns the create info to create the device
// with, or null to keep the merge's, and may change the merge's structures
// until `finish`, which follows every create `prepare` answered, with the
// device or null.
struct SharedDeviceAddition {
    const VkDeviceCreateInfo* (*prepare)(VkPhysicalDevice, const VkDeviceCreateInfo&) noexcept = nullptr;
    bool (*finish)(VkDevice) noexcept = nullptr;
};

// Host-call replacements for vkCreateInstance/vkCreateDevice. They merge the
// host create info, create the object and record it for adoption. A Ray
// Reconstruction request (nullopt: none) never fails the host: a merge that
// throws or a create call that fails with the request appended falls back to
// the baseline merge. Nor does an addition: a create that fails with it is
// made again without.
VkResult create_shared_instance(
    VkInstanceCreateInfo& host,
    const VkAllocationCallbacks* allocator,
    VkInstance* instance,
    const std::optional<std::vector<std::string>>& dlss_rr_extensions);
VkResult create_shared_device(
    VkPhysicalDevice physical_device,
    VkDeviceCreateInfo& host,
    const VkAllocationCallbacks* allocator,
    VkDevice* device,
    const std::optional<std::vector<std::string>>& dlss_rr_extensions,
    const SharedDeviceAddition* addition = nullptr);

SharedDeviceRecord shared_device_record();

}  // namespace renderer::device
