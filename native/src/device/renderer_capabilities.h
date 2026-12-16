#pragma once

#include <cstdint>
#include <string>

#include <vulkan/vulkan.h>

namespace renderer::device {

// Portable product capability profile. Correctness depends only on KhrBaseline;
// optional cross-vendor and vendor-specific features may accelerate that path.
enum class RtCapabilityProfile {
    KhrBaseline,
    KhrExtended,
    VendorAccelerated,
};

const char* rt_capability_profile_name(RtCapabilityProfile profile);

// Read-only snapshot of the required portable product baseline and optional
// vendor capabilities. Populated by detect_renderer_capabilities(); it never
// creates a device or enables state.
struct RendererCapabilities {
    std::string device_name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t api_version = 0;
    bool is_nvidia = false;
    bool is_amd = false;
    bool is_intel = false;

    // Portable product baseline.
    bool acceleration_structure = false;
    bool ray_tracing_pipeline = false;
    bool deferred_host_operations = false;
    bool buffer_device_address = false;
    bool synchronization2 = false;
    bool timeline_semaphore = false;
    // The executable product baseline: Vulkan 1.3, KHR RT, and the descriptor
    // indexing features required by the material/scene shader ABI.
    bool product_rt_baseline_ready = false;

    // Stack extensions.
    bool ray_query = false;                      // VK_KHR_ray_query
    bool ray_tracing_maintenance1 = false;       // VK_KHR_ray_tracing_maintenance1
    bool ray_tracing_position_fetch = false;     // VK_KHR_ray_tracing_position_fetch
    bool opacity_micromap = false;               // VK_EXT_opacity_micromap (OMM)
    bool invocation_reorder = false;             // VK_EXT_ray_tracing_invocation_reorder (SER)
    bool cooperative_vector = false;             // VK_NV_cooperative_vector (NTC on-sample)
    bool cluster_acceleration_structure = false; // VK_NV_cluster_acceleration_structure (Blackwell signal)
    bool sparse_residency_image_2d = false;      // tile/virtual texture streaming

    // Bindless (descriptor indexing) sub-features.
    bool descriptor_indexing = false;
    bool runtime_descriptor_array = false;
    bool descriptor_binding_partially_bound = false;
    bool descriptor_binding_variable_descriptor_count = false;
    bool shader_sampled_image_non_uniform_indexing = false;
    bool shader_storage_buffer_non_uniform_indexing = false;
    bool shader_storage_image_non_uniform_indexing = false;
    bool sampled_image_update_after_bind = false;
    bool bindless_ready = false;  // all of the bindless sub-features true
    // Every stage can see every page of the texture store
    // (texture/texture_heap.h) beside the frame's own images.
    bool texture_page_descriptor_capacity_ready = false;
    std::uint32_t max_per_stage_update_after_bind_sampled_images = 0;
    std::uint32_t max_descriptor_set_update_after_bind_sampled_images = 0;

    RtCapabilityProfile profile = RtCapabilityProfile::KhrBaseline;
};

// Pure, read-only: enumerates device extensions + queries feature structs on the
// given physical device. Does NOT create a device or enable any feature.
RendererCapabilities detect_renderer_capabilities(VkPhysicalDevice physical_device);

// One-line human-readable summary for the boot log.
std::string renderer_capabilities_summary(const RendererCapabilities& caps);

}  // namespace renderer::device
