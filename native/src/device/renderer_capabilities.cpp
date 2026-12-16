#include "renderer_capabilities.h"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <vector>

#include "texture/texture_heap.h"

namespace renderer::device {
namespace {

std::vector<VkExtensionProperties> enumerate_extensions(VkPhysicalDevice device) {
    std::uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr) != VK_SUCCESS) {
        return {};
    }
    std::vector<VkExtensionProperties> props(count);
    if (count > 0 &&
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, props.data()) != VK_SUCCESS) {
        return {};
    }
    return props;
}

bool has_extension(const std::vector<VkExtensionProperties>& props, const char* name) {
    return std::any_of(props.begin(), props.end(), [name](const VkExtensionProperties& prop) {
        return std::strcmp(prop.extensionName, name) == 0;
    });
}

const char* yn(bool value) {
    return value ? "Y" : "n";
}

}  // namespace

const char* rt_capability_profile_name(RtCapabilityProfile profile) {
    switch (profile) {
        case RtCapabilityProfile::KhrBaseline:
            return "khr-baseline";
        case RtCapabilityProfile::KhrExtended:
            return "khr-extended";
        case RtCapabilityProfile::VendorAccelerated:
            return "vendor-accelerated";
    }
    return "unknown";
}

RendererCapabilities detect_renderer_capabilities(VkPhysicalDevice physical_device) {
    RendererCapabilities caps{};
    if (physical_device == VK_NULL_HANDLE) {
        return caps;
    }

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device, &props);
    caps.device_name = props.deviceName;
    caps.vendor_id = props.vendorID;
    caps.device_id = props.deviceID;
    caps.api_version = props.apiVersion;
    caps.is_nvidia = props.vendorID == 0x10DE;
    caps.is_amd = props.vendorID == 0x1002 || props.vendorID == 0x1022;
    caps.is_intel = props.vendorID == 0x8086;
    // The texture store's pages are an update-after-bind binding, so the
    // update-after-bind limits govern a pipeline layout that holds them,
    // counting every image it holds, per stage and in all
    // (VkPipelineLayoutCreateInfo's valid usage): the pages and the frame's
    // own few images, for which 16 leaves room.
    if (caps.api_version >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan12Properties v12_properties{};
        v12_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &v12_properties;
        vkGetPhysicalDeviceProperties2(physical_device, &properties2);
        caps.max_per_stage_update_after_bind_sampled_images =
            v12_properties.maxPerStageDescriptorUpdateAfterBindSampledImages;
        caps.max_descriptor_set_update_after_bind_sampled_images =
            v12_properties.maxDescriptorSetUpdateAfterBindSampledImages;
    }
    constexpr std::uint32_t texture_store_images = renderer::texture::kMaxTexturePages + 16;
    caps.texture_page_descriptor_capacity_ready =
        caps.max_per_stage_update_after_bind_sampled_images >= texture_store_images
        && caps.max_descriptor_set_update_after_bind_sampled_images >= texture_store_images;

    const auto exts = enumerate_extensions(physical_device);
    const bool acceleration_structure_extension =
        has_extension(exts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    const bool ray_tracing_pipeline_extension =
        has_extension(exts, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    caps.deferred_host_operations =
        has_extension(exts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    const bool ray_query_extension =
        has_extension(exts, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    caps.ray_tracing_maintenance1 =
        has_extension(exts, VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
    caps.ray_tracing_position_fetch =
        has_extension(exts, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
    caps.opacity_micromap = has_extension(exts, VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    caps.invocation_reorder =
        has_extension(exts, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    // Newest NV extensions: string literals (the name macros may be absent in
    // older Vulkan headers; presence is what we report).
    caps.cooperative_vector = has_extension(exts, "VK_NV_cooperative_vector");
    caps.cluster_acceleration_structure = has_extension(exts, "VK_NV_cluster_acceleration_structure");

    VkPhysicalDeviceFeatures base_features{};
    vkGetPhysicalDeviceFeatures(physical_device, &base_features);
    caps.sparse_residency_image_2d = base_features.sparseResidencyImage2D == VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration_structure{};
    acceleration_structure.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR ray_tracing_pipeline{};
    ray_tracing_pipeline.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    VkPhysicalDeviceRayQueryFeaturesKHR ray_query{};
    ray_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.pNext = &v13;
    v13.pNext = &acceleration_structure;
    acceleration_structure.pNext = &ray_tracing_pipeline;
    ray_tracing_pipeline.pNext = ray_query_extension ? &ray_query : nullptr;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &v12;
    vkGetPhysicalDeviceFeatures2(physical_device, &features2);

    caps.acceleration_structure =
        acceleration_structure_extension
        && acceleration_structure.accelerationStructure == VK_TRUE;
    caps.ray_tracing_pipeline =
        ray_tracing_pipeline_extension
        && ray_tracing_pipeline.rayTracingPipeline == VK_TRUE;
    caps.ray_query = ray_query_extension && ray_query.rayQuery == VK_TRUE;
    caps.buffer_device_address = v12.bufferDeviceAddress == VK_TRUE;
    caps.timeline_semaphore = v12.timelineSemaphore == VK_TRUE;
    caps.synchronization2 = v13.synchronization2 == VK_TRUE;
    caps.descriptor_indexing = v12.descriptorIndexing == VK_TRUE;
    caps.runtime_descriptor_array = v12.runtimeDescriptorArray == VK_TRUE;
    caps.descriptor_binding_partially_bound = v12.descriptorBindingPartiallyBound == VK_TRUE;
    caps.descriptor_binding_variable_descriptor_count =
        v12.descriptorBindingVariableDescriptorCount == VK_TRUE;
    caps.shader_sampled_image_non_uniform_indexing =
        v12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE;
    caps.shader_storage_buffer_non_uniform_indexing =
        v12.shaderStorageBufferArrayNonUniformIndexing == VK_TRUE;
    caps.shader_storage_image_non_uniform_indexing =
        v12.shaderStorageImageArrayNonUniformIndexing == VK_TRUE;
    caps.sampled_image_update_after_bind =
        v12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE;
    caps.bindless_ready = caps.descriptor_indexing && caps.runtime_descriptor_array &&
                          caps.descriptor_binding_partially_bound &&
                          caps.descriptor_binding_variable_descriptor_count &&
                          caps.shader_sampled_image_non_uniform_indexing &&
                          caps.shader_storage_buffer_non_uniform_indexing &&
                          caps.shader_storage_image_non_uniform_indexing &&
                          caps.sampled_image_update_after_bind;
    caps.product_rt_baseline_ready =
        VK_VERSION_MAJOR(caps.api_version) > 1
        || (VK_VERSION_MAJOR(caps.api_version) == 1
            && VK_VERSION_MINOR(caps.api_version) >= 3);
    caps.product_rt_baseline_ready =
        caps.product_rt_baseline_ready
        && caps.acceleration_structure
        && caps.ray_tracing_pipeline
        && caps.deferred_host_operations
        && caps.buffer_device_address
        && caps.synchronization2
        && caps.timeline_semaphore
        && caps.bindless_ready
        && caps.texture_page_descriptor_capacity_ready;

    if (caps.invocation_reorder
        || caps.cooperative_vector
        || caps.cluster_acceleration_structure) {
        caps.profile = RtCapabilityProfile::VendorAccelerated;
    } else if (caps.ray_query
        || caps.ray_tracing_maintenance1
        || caps.ray_tracing_position_fetch
        || caps.opacity_micromap
        || caps.sparse_residency_image_2d) {
        caps.profile = RtCapabilityProfile::KhrExtended;
    }

    return caps;
}

std::string renderer_capabilities_summary(const RendererCapabilities& caps) {
    std::ostringstream out;
    out << "RendererCapabilities profile=" << rt_capability_profile_name(caps.profile)
        << " gpu=\"" << caps.device_name
        << "\" productRtBaseline=" << yn(caps.product_rt_baseline_ready)
        << " bindless=" << yn(caps.bindless_ready)
        << " texturePageDescriptors="
        << yn(caps.texture_page_descriptor_capacity_ready)
        << " updateAfterBindSampledImagesPerStage=" << caps.max_per_stage_update_after_bind_sampled_images
        << " rayQuery=" << yn(caps.ray_query)
        << " omm=" << yn(caps.opacity_micromap) << " ser=" << yn(caps.invocation_reorder)
        << " coopVec=" << yn(caps.cooperative_vector)
        << " clusterAS=" << yn(caps.cluster_acceleration_structure)
        << " posFetch=" << yn(caps.ray_tracing_position_fetch)
        << " rtMaint1=" << yn(caps.ray_tracing_maintenance1)
        << " sparse2D=" << yn(caps.sparse_residency_image_2d);
    return out.str();
}

}  // namespace renderer::device
