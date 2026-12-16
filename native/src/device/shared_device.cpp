#include "shared_device.h"

#include "gpu_labels.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace renderer::device {
namespace {

bool contains(const std::vector<std::string>& names, const char* name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

bool contains(const std::vector<const char*>& names, const char* name) {
    return std::any_of(names.begin(), names.end(), [name](const char* existing) {
        return std::strcmp(existing, name) == 0;
    });
}

void enable_extension(std::vector<const char*>& names, const char* name) {
    if (!contains(names, name)) {
        names.push_back(name);
    }
}

// Appends every requested name `enabled` lacks, but only when `available`
// holds all of them: a partial set would enable extensions for a feature that
// still cannot run. The appended pointers point into `request`.
bool append_extension_request(
    std::vector<const char*>& enabled,
    const std::vector<std::string>& request,
    const std::vector<std::string>& available) {
    for (const std::string& name : request) {
        if (!contains(available, name.c_str())) {
            return false;
        }
    }
    for (const std::string& name : request) {
        enable_extension(enabled, name.c_str());
    }
    return true;
}

bool at_least_1_3(std::uint32_t version) {
    return VK_API_VERSION_MAJOR(version) > 1
        || (VK_API_VERSION_MAJOR(version) == 1 && VK_API_VERSION_MINOR(version) >= 3);
}

VkBaseOutStructure* find_struct(void* chain, VkStructureType type) {
    for (auto* node = static_cast<VkBaseOutStructure*>(chain); node != nullptr; node = node->pNext) {
        if (node->sType == type) {
            return node;
        }
    }
    return nullptr;
}

// Returns the feature struct of `type` already present in `chain`, or links
// `owned` at the head of the chain and returns it.
template <typename Feature>
Feature& feature_in_chain(void*& chain, Feature& owned, VkStructureType type) {
    if (VkBaseOutStructure* existing = find_struct(chain, type)) {
        return *reinterpret_cast<Feature*>(existing);
    }
    owned.sType = type;
    owned.pNext = chain;
    chain = &owned;
    return owned;
}

std::string missing_baseline(const SharedDeviceSupport& support) {
    if (!at_least_1_3(support.api_version)) {
        return "shared-device-requires-vulkan-1.3";
    }
    if (!support.acceleration_structure || !support.ray_tracing_pipeline
        || !contains(support.extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
        || !contains(support.extensions, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)
        || !contains(support.extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
        return "shared-device-requires-khr-ray-tracing";
    }
    if (!support.buffer_device_address) {
        return "shared-device-requires-buffer-device-address";
    }
    if (!support.timeline_semaphore) {
        return "shared-device-requires-timeline-semaphore";
    }
    if (!support.synchronization2) {
        return "shared-device-requires-synchronization2";
    }
    if (!support.invocation_reorder
        || !contains(support.extensions, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME)) {
        return "shared-device-requires-invocation-reorder";
    }
    return {};
}

void merge_queues(
    const VkDeviceCreateInfo& host,
    const SharedDeviceSupport& support,
    SharedDeviceMerge& merge) {
    const std::uint32_t count = host.queueCreateInfoCount;
    merge.queues.assign(host.pQueueCreateInfos, host.pQueueCreateInfos + count);
    merge.priorities.resize(count);
    std::uint32_t graphics = UINT32_MAX;
    for (std::uint32_t i = 0; i < count; ++i) {
        const VkDeviceQueueCreateInfo& queue = merge.queues[i];
        merge.priorities[i].assign(
            queue.pQueuePriorities, queue.pQueuePriorities + queue.queueCount);
        if (graphics == UINT32_MAX && queue.queueFamilyIndex < support.queue_families.size()
            && (support.queue_families[queue.queueFamilyIndex].queueFlags
                & VK_QUEUE_GRAPHICS_BIT) != 0) {
            graphics = i;
        }
    }
    if (graphics == UINT32_MAX) {
        merge.error = "shared-device-host-graphics-queue-missing";
        return;
    }
    VkDeviceQueueCreateInfo& queue = merge.queues[graphics];
    std::vector<float>& priorities = merge.priorities[graphics];
    merge.renderer_queue_family = queue.queueFamilyIndex;
    const std::uint32_t family_queues = support.queue_families[queue.queueFamilyIndex].queueCount;
    // The bake and the frame go on the host's queue (device_context.h). The
    // section builds and texture uploads, which worker threads submit, keep
    // a queue of their own where the family has one: in the host's order a
    // batch could land between a frame and the host's composite of it, which
    // would then wait for the whole batch. Beside the host's queue the builds
    // time-slice the one engine with whatever it runs instead. When they last
    // ran there, the frame on a queue of its own, they slowed the trace (p99
    // 6.34 ms against 4.28) and held the host's frame (the composite, the GUI
    // and the present draw) 2-3 ms behind them in 37% of the flight frames,
    // against 0.7% with the builds in order between the frames (progress log,
    // 2026-10-04; f1655145). The host's queue now carries the trace as well.
    if (family_queues > queue.queueCount) {
        merge.renderer_queue_index = queue.queueCount;
        priorities.push_back(priorities.empty() ? 1.0f : priorities.front());
        queue.queueCount += 1;
    } else {
        merge.renderer_queue_index = 0;
    }
    for (std::uint32_t i = 0; i < count; ++i) {
        merge.queues[i].pQueuePriorities = merge.priorities[i].data();
    }
}

// The core features to set: the host's VkPhysicalDeviceFeatures2, else a
// copy of its pEnabledFeatures (VUID-VkDeviceCreateInfo-pNext-00373 forbids
// both), made once.
VkPhysicalDeviceFeatures& core_features(const VkDeviceCreateInfo& host, void* chain, SharedDeviceMerge& merge) {
    if (auto* features2 = reinterpret_cast<VkPhysicalDeviceFeatures2*>(
            find_struct(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2))) {
        return features2->features;
    }
    if (merge.create_info.pEnabledFeatures != &merge.core_features) {
        if (host.pEnabledFeatures != nullptr) {
            merge.core_features = *host.pEnabledFeatures;
        }
        merge.create_info.pEnabledFeatures = &merge.core_features;
    }
    return merge.core_features;
}

// The radiance cache's features. Each goes into the aggregate struct the host
// chains (VkPhysicalDeviceFeatures2, Vulkan11Features, Vulkan12Features),
// else into the struct of its own (VUID-VkDeviceCreateInfo-pNext-02829,
// -02830 forbid both).
void merge_radiance_cache_features(
    const VkDeviceCreateInfo& host,
    void*& chain,
    VkPhysicalDeviceVulkan12Features* vk12,
    SharedDeviceMerge& merge) {
    core_features(host, chain, merge).shaderInt64 = VK_TRUE;
    if (auto* vk11 = reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(
            find_struct(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES))) {
        vk11->storageBuffer16BitAccess = VK_TRUE;
    } else {
        feature_in_chain(chain, merge.storage_16bit,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES)
            .storageBuffer16BitAccess = VK_TRUE;
    }
    if (vk12 != nullptr) {
        vk12->shaderFloat16 = VK_TRUE;
        vk12->shaderBufferInt64Atomics = VK_TRUE;
    } else {
        feature_in_chain(chain, merge.shader_float16,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES)
            .shaderFloat16 = VK_TRUE;
        feature_in_chain(chain, merge.shader_atomic_int64,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES)
            .shaderBufferInt64Atomics = VK_TRUE;
    }
}

// RADSER2_PIPELINE_STATISTICS=1: pipelines capture the driver's statistics
// of what it compiled, which RTXPT's log at creation (rtxpt/rtxpt_frame.cpp).
bool pipeline_statistics_requested() {
    char* value = nullptr;
    std::size_t length = 0;
    const bool set = _dupenv_s(&value, &length, "RADSER2_PIPELINE_STATISTICS") == 0 && value != nullptr
        && std::strcmp(value, "1") == 0;
    std::free(value);
    return set;
}

void merge_features(VkDeviceCreateInfo& host, const SharedDeviceSupport& support, SharedDeviceMerge& merge) {
    void* chain = const_cast<void*>(host.pNext);
    auto* vk12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(
        find_struct(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES));
    auto* vk13 = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(
        find_struct(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES));

    merge.bindless_enabled = support.bindless;
    if (vk12 != nullptr) {
        // The host aggregates 1.2 features; the individual structs must not
        // also appear in the chain (VUID-VkDeviceCreateInfo-pNext-02830).
        vk12->bufferDeviceAddress = VK_TRUE;
        vk12->timelineSemaphore = VK_TRUE;
        if (support.bindless) {
            vk12->runtimeDescriptorArray = VK_TRUE;
            vk12->shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
            vk12->shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
            vk12->shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
            vk12->descriptorBindingPartiallyBound = VK_TRUE;
            vk12->descriptorBindingVariableDescriptorCount = VK_TRUE;
            vk12->descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
            vk12->descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
        }
    } else {
        feature_in_chain(chain, merge.buffer_device_address,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES)
            .bufferDeviceAddress = VK_TRUE;
        feature_in_chain(chain, merge.timeline_semaphore,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)
            .timelineSemaphore = VK_TRUE;
        if (support.bindless) {
            auto& indexing = feature_in_chain(chain, merge.descriptor_indexing,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES);
            indexing.runtimeDescriptorArray = VK_TRUE;
            indexing.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
            indexing.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
            indexing.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
            indexing.descriptorBindingPartiallyBound = VK_TRUE;
            indexing.descriptorBindingVariableDescriptorCount = VK_TRUE;
            indexing.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
            indexing.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
        }
    }

    if (vk13 != nullptr) {
        vk13->synchronization2 = VK_TRUE;
        vk13->dynamicRendering = VK_TRUE;
    } else {
        feature_in_chain(chain, merge.synchronization2,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES)
            .synchronization2 = VK_TRUE;
        // Dynamic rendering is a Vulkan 1.3 feature used by the SDR composite.
        feature_in_chain(chain, merge.dynamic_rendering,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES)
            .dynamicRendering = VK_TRUE;
    }

    feature_in_chain(chain, merge.acceleration_structure,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR)
        .accelerationStructure = VK_TRUE;
    auto& ray_tracing_pipeline = feature_in_chain(chain, merge.ray_tracing_pipeline,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR);
    ray_tracing_pipeline.rayTracingPipeline = VK_TRUE;
    if (support.primitive_culling) {
        ray_tracing_pipeline.rayTraversalPrimitiveCulling = VK_TRUE;
    }
    feature_in_chain(chain, merge.invocation_reorder,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT)
        .rayTracingInvocationReorder = VK_TRUE;
    if (merge.ray_query_enabled) {
        feature_in_chain(chain, merge.ray_query,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)
            .rayQuery = VK_TRUE;
    }
    if (merge.device_fault_enabled) {
        feature_in_chain(chain, merge.device_fault,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT)
            .deviceFault = VK_TRUE;
    }
    if (merge.opacity_micromap_enabled) {
        feature_in_chain(chain, merge.opacity_micromap,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT)
            .micromap = VK_TRUE;
    }
    if (merge.pipeline_statistics_enabled) {
        feature_in_chain(chain, merge.pipeline_executable,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR)
            .pipelineExecutableInfo = VK_TRUE;
    }
#if RADSER2_GPU_COST
    if (merge.shader_clock_enabled) {
        // The device's clock, one for every SM (diag/gpu_cost.h).
        auto& clock = feature_in_chain(chain, merge.shader_clock,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR);
        clock.shaderSubgroupClock = VK_TRUE;
        clock.shaderDeviceClock = VK_TRUE;
    }
#endif
    merge.radiance_cache_enabled = support.radiance_cache;
    if (merge.radiance_cache_enabled) {
        merge_radiance_cache_features(host, chain, vk12, merge);
    }
    // Texture pages filter anisotropically where the device can
    // (texture/texture_heap.h); Minecraft's own chunk sampler does too.
    merge.sampler_anisotropy_enabled = support.sampler_anisotropy;
    if (merge.sampler_anisotropy_enabled) {
        core_features(host, chain, merge).samplerAnisotropy = VK_TRUE;
    }
    merge.create_info.pNext = chain;
}

}  // namespace

std::unique_ptr<SharedDeviceMerge> merge_shared_device_create_info(
    VkDeviceCreateInfo& host,
    const SharedDeviceSupport& support,
    const std::optional<std::vector<std::string>>& dlss_rr_extensions) {
    auto merge = std::make_unique<SharedDeviceMerge>();
    merge->error = missing_baseline(support);
    if (!merge->error.empty()) {
        return merge;
    }

    merge->extensions.assign(
        host.ppEnabledExtensionNames,
        host.ppEnabledExtensionNames + host.enabledExtensionCount);
    enable_extension(merge->extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    enable_extension(merge->extensions, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    enable_extension(merge->extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    enable_extension(merge->extensions, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    if (support.ray_query && contains(support.extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME);
        merge->ray_query_enabled = true;
    }
    if (support.device_fault && contains(support.extensions, VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        merge->device_fault_enabled = true;
    }
    if (contains(support.extensions, VK_AMD_BUFFER_MARKER_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        merge->buffer_marker_enabled = true;
    }
    if (support.opacity_micromap && contains(support.extensions, VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
        merge->opacity_micromap_enabled = true;
    }
    // Dev runs only: the device the player gets is the same without it.
    if (pipeline_statistics_requested() && support.pipeline_executable_info
        && contains(support.extensions, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        merge->pipeline_statistics_enabled = true;
    }
#if RADSER2_GPU_COST
    // Dev builds that time each pixel's work (diag/gpu_cost.h): the SM's clock
    // in the shaders. A player's DLL never builds this.
    if (contains(support.extensions, VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
        merge->shader_clock_enabled = true;
    }
#endif
    if (contains(support.extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        merge->memory_budget_enabled = true;
    }
    if (contains(support.extensions, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
        merge->calibrated_timestamps = CalibratedTimestamps::khr;
    } else if (contains(support.extensions, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
        merge->calibrated_timestamps = CalibratedTimestamps::ext;
    }
    // DXGI presentation (present/dxgi_presenter.h) imports D3D12 textures and
    // fences. The names live in vulkan_win32.h, which this file does not use.
    constexpr const char* external_memory_win32 = "VK_KHR_external_memory_win32";
    constexpr const char* external_semaphore_win32 = "VK_KHR_external_semaphore_win32";
    for (const char* name : {external_memory_win32, external_semaphore_win32}) {
        if (contains(support.extensions, name)) {
            enable_extension(merge->extensions, name);
        }
    }
    merge->win32_interop_enabled = contains(merge->extensions, external_memory_win32)
        && contains(merge->extensions, external_semaphore_win32);
    // The merge always enables core bufferDeviceAddress, which forbids the EXT
    // extension next to Vulkan12Features (VUID-VkDeviceCreateInfo-pNext-04748)
    // and next to VK_KHR_buffer_device_address (VUID-VkDeviceCreateInfo-
    // ppEnabledExtensionNames-03328): a request holding it is refused whole.
    if (dlss_rr_extensions
        && std::find(dlss_rr_extensions->begin(), dlss_rr_extensions->end(),
               VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) == dlss_rr_extensions->end()) {
        merge->dlss_rr_extensions_enabled =
            append_extension_request(merge->extensions, *dlss_rr_extensions, support.extensions);
    }

    merge_queues(host, support, *merge);
    if (!merge->error.empty()) {
        return merge;
    }
    merge->create_info = host;
    merge_features(host, support, *merge);
    merge->create_info.queueCreateInfoCount = static_cast<std::uint32_t>(merge->queues.size());
    merge->create_info.pQueueCreateInfos = merge->queues.data();
    merge->create_info.enabledExtensionCount = static_cast<std::uint32_t>(merge->extensions.size());
    merge->create_info.ppEnabledExtensionNames = merge->extensions.data();
    return merge;
}

std::string shared_device_unsupported(VkPhysicalDevice physical_device) {
    return missing_baseline(query_shared_device_support(physical_device));
}

SharedDeviceSupport query_shared_device_support(VkPhysicalDevice physical_device) {
    SharedDeviceSupport support{};
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physical_device, &properties);
    support.api_version = properties.apiVersion;

    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, extensions.data());
    for (const VkExtensionProperties& extension : extensions) {
        support.extensions.emplace_back(extension.extensionName);
    }

    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, nullptr);
    support.queue_families.resize(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(
        physical_device, &family_count, support.queue_families.data());

    if (!at_least_1_3(support.api_version)) {
        return support;
    }
    VkPhysicalDeviceVulkan11Features vk11{};
    vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features vk12{};
    vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features vk13{};
    vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk11.pNext = &vk12;
    vk12.pNext = &vk13;
    void** tail = &vk13.pNext;
    auto append = [&tail](auto& feature, VkStructureType type) {
        feature.sType = type;
        *tail = &feature;
        tail = &feature.pNext;
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration{};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR pipeline{};
    VkPhysicalDeviceRayQueryFeaturesKHR ray_query{};
    VkPhysicalDeviceFaultFeaturesEXT fault{};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT micromap{};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT reorder{};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable{};
    const bool has_acceleration =
        contains(support.extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    const bool has_pipeline =
        contains(support.extensions, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    const bool has_ray_query = contains(support.extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    const bool has_fault = contains(support.extensions, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    const bool has_micromap = contains(support.extensions, VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    const bool has_reorder =
        contains(support.extensions, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    const bool has_executable =
        contains(support.extensions, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    if (has_acceleration) {
        append(acceleration, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR);
    }
    if (has_pipeline) {
        append(pipeline, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR);
    }
    if (has_ray_query) {
        append(ray_query, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR);
    }
    if (has_fault) {
        append(fault, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT);
    }
    if (has_micromap) {
        append(micromap, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT);
    }
    if (has_reorder) {
        append(reorder, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT);
    }
    if (has_executable) {
        append(executable, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR);
    }
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &vk11;
    vkGetPhysicalDeviceFeatures2(physical_device, &features);

    support.acceleration_structure = has_acceleration && acceleration.accelerationStructure;
    support.ray_tracing_pipeline = has_pipeline && pipeline.rayTracingPipeline;
    support.primitive_culling = has_pipeline && pipeline.rayTraversalPrimitiveCulling;
    support.ray_query = has_ray_query && ray_query.rayQuery;
    support.buffer_device_address = vk12.bufferDeviceAddress;
    support.timeline_semaphore = vk12.timelineSemaphore;
    support.synchronization2 = vk13.synchronization2;
    support.bindless = vk12.runtimeDescriptorArray
        && vk12.shaderSampledImageArrayNonUniformIndexing
        && vk12.shaderStorageBufferArrayNonUniformIndexing
        && vk12.shaderStorageImageArrayNonUniformIndexing
        && vk12.descriptorBindingPartiallyBound
        && vk12.descriptorBindingVariableDescriptorCount
        && vk12.descriptorBindingSampledImageUpdateAfterBind
        && vk12.descriptorBindingUpdateUnusedWhilePending;
    support.sampler_anisotropy = features.features.samplerAnisotropy;
    support.device_fault = has_fault && fault.deviceFault;
    support.opacity_micromap = has_micromap && micromap.micromap;
    support.invocation_reorder = has_reorder && reorder.rayTracingInvocationReorder;
    support.pipeline_executable_info = has_executable && executable.pipelineExecutableInfo;
    support.radiance_cache = features.features.shaderInt64 && vk12.shaderFloat16
        && vk11.storageBuffer16BitAccess && vk12.shaderBufferInt64Atomics;
    return support;
}

std::unique_ptr<SharedInstanceMerge> merge_shared_instance_create_info(
    VkInstanceCreateInfo& host,
    std::uint32_t loader_api_version,
    const std::vector<std::string>& loader_extensions,
    const std::optional<std::vector<std::string>>& dlss_rr_extensions) {
    if (host.pApplicationInfo != nullptr && at_least_1_3(loader_api_version)
        && !at_least_1_3(host.pApplicationInfo->apiVersion)) {
        const_cast<VkApplicationInfo*>(host.pApplicationInfo)->apiVersion = VK_API_VERSION_1_3;
    }
    auto merge = std::make_unique<SharedInstanceMerge>();
    merge->extensions.assign(
        host.ppEnabledExtensionNames,
        host.ppEnabledExtensionNames + host.enabledExtensionCount);
    if (dlss_rr_extensions) {
        merge->dlss_rr_extensions_enabled =
            append_extension_request(merge->extensions, *dlss_rr_extensions, loader_extensions);
    }
    // The renderer's GPU labels (gpu_labels.h), which the loader provides.
    if (contains(loader_extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        enable_extension(merge->extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    merge->create_info = host;
    merge->create_info.enabledExtensionCount = static_cast<std::uint32_t>(merge->extensions.size());
    merge->create_info.ppEnabledExtensionNames = merge->extensions.data();
    return merge;
}

namespace {

std::mutex g_shared_mutex;
SharedDeviceRecord g_shared_record;

// The instance extensions the loader and its implicit layers expose; empty
// when the loader cannot list them.
std::vector<std::string> loader_instance_extensions() {
    std::uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS) {
        return {};
    }
    std::vector<VkExtensionProperties> properties(count);
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, properties.data()) < VK_SUCCESS) {
        return {};
    }
    properties.resize(count);
    std::vector<std::string> names;
    names.reserve(properties.size());
    for (const VkExtensionProperties& extension : properties) {
        names.emplace_back(extension.extensionName);
    }
    return names;
}

template <typename CreateInfo>
std::vector<std::string> enabled_extension_names(const CreateInfo& info) {
    std::vector<std::string> names;
    names.reserve(info.enabledExtensionCount);
    for (std::uint32_t i = 0; i < info.enabledExtensionCount; ++i) {
        names.emplace_back(info.ppEnabledExtensionNames[i]);
    }
    return names;
}

// Creates the device from `info`, with the addition's create info first when
// it offers one; `enabled` receives the extensions of the create that
// succeeded.
VkResult create_with_addition(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& info,
    const VkAllocationCallbacks* allocator,
    VkDevice* device,
    const SharedDeviceAddition* addition,
    std::vector<std::string>& enabled) {
    if (addition != nullptr && addition->prepare != nullptr && addition->finish != nullptr) {
        if (const VkDeviceCreateInfo* added = addition->prepare(physical_device, info)) {
            const VkResult result = vkCreateDevice(physical_device, added, allocator, device);
            if (result == VK_SUCCESS) {
                enabled = enabled_extension_names(*added);
            }
            (void)addition->finish(result == VK_SUCCESS ? *device : VK_NULL_HANDLE);
            if (result == VK_SUCCESS) {
                return result;
            }
        }
    }
    const VkResult result = vkCreateDevice(physical_device, &info, allocator, device);
    if (result == VK_SUCCESS) {
        enabled = enabled_extension_names(info);
    }
    return result;
}

// Minecraft's own device, when the merged one cannot be made: the game runs as
// vanilla on it, and initRenderer reports `why` ("shared-device-missing").
// Minecraft's extensions and queues; its own feature structs keep the features
// the merge turned on in them, all of which the device has. Under
// g_shared_mutex.
VkResult create_host_device(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& host,
    const VkAllocationCallbacks* allocator,
    VkDevice* device,
    std::string why) {
    g_shared_record.error = std::move(why);
    return vkCreateDevice(physical_device, &host, allocator, device);
}

}  // namespace

VkResult create_shared_instance(
    VkInstanceCreateInfo& host,
    const VkAllocationCallbacks* allocator,
    VkInstance* instance,
    const std::optional<std::vector<std::string>>& dlss_rr_extensions) {
    std::uint32_t loader_version = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion(&loader_version) != VK_SUCCESS) {
        loader_version = VK_API_VERSION_1_0;
    }

    const std::scoped_lock lock(g_shared_mutex);
    VkResult result = VK_ERROR_INITIALIZATION_FAILED;
    bool dlss_rr = false;
    std::vector<std::string> enabled;
    if (dlss_rr_extensions) {
        try {
            const std::unique_ptr<SharedInstanceMerge> merge = merge_shared_instance_create_info(
                host, loader_version, loader_instance_extensions(), dlss_rr_extensions);
            if (merge->dlss_rr_extensions_enabled) {
                result = vkCreateInstance(&merge->create_info, allocator, instance);
                dlss_rr = result == VK_SUCCESS;
                if (dlss_rr) {
                    enabled = enabled_extension_names(merge->create_info);
                }
            }
        } catch (...) {
            // The baseline merge below still creates the host's object.
        }
    }
    if (!dlss_rr) {
        const std::unique_ptr<SharedInstanceMerge> merge =
            merge_shared_instance_create_info(host, loader_version);
        result = vkCreateInstance(&merge->create_info, allocator, instance);
        if (result == VK_SUCCESS) {
            enabled = enabled_extension_names(merge->create_info);
        }
    }
    if (result != VK_SUCCESS) {
        // Minecraft's own instance (at the merge's API version, which the
        // loader has): the game runs as vanilla on it, and the device made on
        // it is declined (shared_device_jni.cpp), as no instance is recorded.
        g_shared_record = {};
        g_shared_record.error =
            "shared-instance-vkCreateInstance-failed VkResult=" + std::to_string(static_cast<int>(result));
        return vkCreateInstance(&host, allocator, instance);
    }
    if (result == VK_SUCCESS) {
        if (contains(enabled, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
            load_gpu_labels(*instance);
        }
        g_shared_record = {};
        g_shared_record.instance = *instance;
        g_shared_record.instance_extensions = std::move(enabled);
        g_shared_record.dlss_rr_instance_extensions = dlss_rr;
        if (host.pApplicationInfo != nullptr && host.pApplicationInfo->apiVersion != 0) {
            g_shared_record.instance_api_version = host.pApplicationInfo->apiVersion;
        }
    }
    return result;
}

VkResult create_shared_device(
    VkPhysicalDevice physical_device,
    VkDeviceCreateInfo& host,
    const VkAllocationCallbacks* allocator,
    VkDevice* device,
    const std::optional<std::vector<std::string>>& dlss_rr_extensions,
    const SharedDeviceAddition* addition) {
    const SharedDeviceSupport support = query_shared_device_support(physical_device);
    const std::scoped_lock lock(g_shared_mutex);
    std::unique_ptr<SharedDeviceMerge> merge;
    VkResult result = VK_ERROR_INITIALIZATION_FAILED;
    bool dlss_rr = false;
    std::vector<std::string> enabled;
    if (dlss_rr_extensions && g_shared_record.dlss_rr_instance_extensions) {
        try {
            merge = merge_shared_device_create_info(host, support, dlss_rr_extensions);
            if (merge->error.empty() && merge->dlss_rr_extensions_enabled) {
                result = create_with_addition(physical_device, merge->create_info, allocator, device, addition, enabled);
                dlss_rr = result == VK_SUCCESS;
            }
        } catch (...) {
            // The baseline merge below still creates the host's object.
        }
    }
    if (!dlss_rr) {
        merge = merge_shared_device_create_info(host, support);
        if (!merge->error.empty()) {
            return create_host_device(physical_device, host, allocator, device, merge->error);
        }
        result = create_with_addition(physical_device, merge->create_info, allocator, device, addition, enabled);
    }
    if (result != VK_SUCCESS) {
        return create_host_device(physical_device, host, allocator, device,
            "shared-device-vkCreateDevice-failed VkResult=" + std::to_string(static_cast<int>(result)));
    }
    g_shared_record.physical_device = physical_device;
    g_shared_record.device = *device;
    g_shared_record.renderer_queue_family = merge->renderer_queue_family;
    g_shared_record.renderer_queue_index = merge->renderer_queue_index;
    g_shared_record.ray_query = merge->ray_query_enabled;
    g_shared_record.bindless = merge->bindless_enabled;
    g_shared_record.device_fault = merge->device_fault_enabled;
    g_shared_record.buffer_marker = merge->buffer_marker_enabled;
    g_shared_record.opacity_micromap = merge->opacity_micromap_enabled;
    g_shared_record.pipeline_statistics = merge->pipeline_statistics_enabled;
    g_shared_record.memory_budget = merge->memory_budget_enabled;
    g_shared_record.calibrated_timestamps = merge->calibrated_timestamps;
    g_shared_record.radiance_cache = merge->radiance_cache_enabled;
    g_shared_record.sampler_anisotropy = merge->sampler_anisotropy_enabled;
    g_shared_record.win32_interop = merge->win32_interop_enabled;
    g_shared_record.dlss_rr_extensions = dlss_rr;
    g_shared_record.device_extensions = std::move(enabled);
    g_shared_record.error.clear();
    return result;
}

VkResult create_declined_device(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& host,
    const VkAllocationCallbacks* allocator,
    VkDevice* device,
    const std::string& why) {
    const VkResult result = vkCreateDevice(physical_device, &host, allocator, device);
    const std::scoped_lock lock(g_shared_mutex);
    // initRenderer reports it: "shared-device-missing: <why>".
    g_shared_record.error = why;
    return result;
}

SharedDeviceRecord shared_device_record() {
    const std::scoped_lock lock(g_shared_mutex);
    return g_shared_record;
}

}  // namespace renderer::device
