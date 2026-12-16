#include "device/shared_device.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using renderer::device::SharedDeviceSupport;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

SharedDeviceSupport rtx_support(std::uint32_t graphics_queue_count = 16) {
    SharedDeviceSupport support{};
    support.api_version = VK_API_VERSION_1_3;
    support.extensions = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,
        VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME,
    };
    VkQueueFamilyProperties graphics{};
    graphics.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    graphics.queueCount = graphics_queue_count;
    VkQueueFamilyProperties transfer{};
    transfer.queueFlags = VK_QUEUE_TRANSFER_BIT;
    transfer.queueCount = 2;
    VkQueueFamilyProperties compute{};
    compute.queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    compute.queueCount = 8;
    support.queue_families = {graphics, transfer, compute};
    support.acceleration_structure = true;
    support.ray_tracing_pipeline = true;
    support.ray_query = true;
    support.buffer_device_address = true;
    support.timeline_semaphore = true;
    support.synchronization2 = true;
    support.bindless = true;
    support.invocation_reorder = true;
    return support;
}

// Mirrors renderpearl VulkanBackend.createDevice: Vulkan11 -> Vulkan12 ->
// Synchronization2 feature chain, one queue per used family, host extensions.
struct MojangHostDevice {
    VkPhysicalDeviceVulkan11Features vk11{};
    VkPhysicalDeviceVulkan12Features vk12{};
    VkPhysicalDeviceSynchronization2Features sync2{};
    std::vector<float> priorities{0.0f};
    std::vector<VkDeviceQueueCreateInfo> queues;
    std::vector<const char*> extensions{
        VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME};
    VkDeviceCreateInfo info{};

    explicit MojangHostDevice(bool aggregate_vk12 = true) {
        vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        sync2.synchronization2 = VK_TRUE;
        vk12.timelineSemaphore = VK_TRUE;
        vk11.pNext = aggregate_vk12 ? static_cast<void*>(&vk12) : static_cast<void*>(&sync2);
        vk12.pNext = &sync2;
        for (std::uint32_t family : {0u, 1u, 2u}) {
            VkDeviceQueueCreateInfo queue{};
            queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queue.queueFamilyIndex = family;
            queue.queueCount = 1;
            queue.pQueuePriorities = priorities.data();
            queues.push_back(queue);
        }
        info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        info.pNext = &vk11;
        info.queueCreateInfoCount = static_cast<std::uint32_t>(queues.size());
        info.pQueueCreateInfos = queues.data();
        info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();
    }
};

std::vector<VkStructureType> chain_types(const void* chain) {
    std::vector<VkStructureType> types;
    for (auto* node = static_cast<const VkBaseInStructure*>(chain); node != nullptr;
         node = node->pNext) {
        types.push_back(node->sType);
    }
    return types;
}

bool has_extension(const renderer::device::SharedDeviceMerge& merge, const char* name) {
    for (const char* extension : merge.extensions) {
        if (std::strcmp(extension, name) == 0) {
            return true;
        }
    }
    return false;
}

void test_merges_into_mojang_chain_without_duplicates() {
    MojangHostDevice host;
    const auto merge = renderer::device::merge_shared_device_create_info(host.info, rtx_support());
    require(merge->error.empty(), "RTX device merges");

    const std::vector<VkStructureType> types = chain_types(merge->create_info.pNext);
    const std::set<VkStructureType> unique(types.begin(), types.end());
    require(unique.size() == types.size(), "no structure type appears twice in the chain");
    require(unique.count(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) == 0
            && unique.count(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) == 0
            && unique.count(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES) == 0,
        "1.2 features are never chained individually next to Vulkan12Features");
    require(unique.count(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR) == 1
            && unique.count(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR) == 1
            && unique.count(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR) == 1,
        "ray tracing feature structs are appended once");
    require(merge->acceleration_structure.accelerationStructure == VK_TRUE
            && merge->ray_tracing_pipeline.rayTracingPipeline == VK_TRUE,
        "ray tracing features are enabled");

    require(host.vk12.bufferDeviceAddress == VK_TRUE && host.vk12.timelineSemaphore == VK_TRUE,
        "BDA and timeline are OR'd into the host Vulkan12Features");
    require(host.vk12.runtimeDescriptorArray == VK_TRUE
            && host.vk12.descriptorBindingPartiallyBound == VK_TRUE
            && host.vk12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE,
        "bindless features are OR'd into the host Vulkan12Features");
    require(host.sync2.synchronization2 == VK_TRUE, "host sync2 struct stays the only one");

    require(has_extension(*merge, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
            && has_extension(*merge, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)
            && has_extension(*merge, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)
            && has_extension(*merge, VK_KHR_RAY_QUERY_EXTENSION_NAME)
            && has_extension(*merge, VK_KHR_SWAPCHAIN_EXTENSION_NAME),
        "renderer extensions are appended to the host list");
    require(merge->extensions.size()
            == std::set<std::string>(merge->extensions.begin(), merge->extensions.end()).size(),
        "no extension is enabled twice");
    require(host.info.enabledExtensionCount == 2, "host extension list itself is untouched");
    require(merge->memory_budget_enabled, "optional supported extensions are enabled");
}

void test_reserves_a_renderer_queue_in_the_graphics_family() {
    MojangHostDevice host;
    const auto merge = renderer::device::merge_shared_device_create_info(host.info, rtx_support());
    require(merge->renderer_queue_family == 0, "renderer queue lives in the host graphics family");
    require(merge->renderer_queue_index == 1, "renderer gets the next queue index");
    require(merge->queues[0].queueCount == 2 && merge->queues[0].pQueuePriorities[1] == 0.0f,
        "graphics family requests one extra queue at the host priority");
    require(merge->queues[1].queueCount == 1 && merge->queues[2].queueCount == 1,
        "other host queues are unchanged");
    require(host.queues[0].queueCount == 1, "host queue create infos are untouched");

    MojangHostDevice two;
    const auto one_spare = renderer::device::merge_shared_device_create_info(two.info, rtx_support(2));
    require(one_spare->renderer_queue_index == 1 && one_spare->queues[0].queueCount == 2,
        "one spare queue is enough");

    MojangHostDevice single;
    const auto shared = renderer::device::merge_shared_device_create_info(single.info, rtx_support(1));
    require(shared->error.empty() && shared->renderer_queue_index == 0 && shared->queues[0].queueCount == 1,
        "a family without a spare queue shares the host's");
}

void test_rejects_devices_without_the_baseline() {
    MojangHostDevice host;
    SharedDeviceSupport support = rtx_support();
    support.ray_tracing_pipeline = false;
    require(!renderer::device::merge_shared_device_create_info(host.info, support)->error.empty(),
        "missing ray tracing pipeline is an explicit error");
    support = rtx_support();
    support.api_version = VK_API_VERSION_1_2;
    require(!renderer::device::merge_shared_device_create_info(host.info, support)->error.empty(),
        "a 1.2 device is an explicit error");
}

void test_without_host_vk12_appends_individual_structs() {
    MojangHostDevice host(false);
    const auto merge = renderer::device::merge_shared_device_create_info(host.info, rtx_support());
    const std::vector<VkStructureType> types = chain_types(merge->create_info.pNext);
    const std::set<VkStructureType> unique(types.begin(), types.end());
    require(unique.size() == types.size(), "no duplicate structures without Vulkan12Features");
    require(merge->buffer_device_address.bufferDeviceAddress == VK_TRUE
            && merge->timeline_semaphore.timelineSemaphore == VK_TRUE
            && merge->descriptor_indexing.runtimeDescriptorArray == VK_TRUE,
        "1.2 features are appended individually when the host does not aggregate them");
}

void test_instance_merge_raises_api_version() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_2;
    std::vector<const char*> host_extensions{"VK_KHR_surface", "VK_KHR_win32_surface"};
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    info.enabledExtensionCount = static_cast<std::uint32_t>(host_extensions.size());
    info.ppEnabledExtensionNames = host_extensions.data();
    renderer::device::merge_shared_instance_create_info(info, VK_API_VERSION_1_4);
    require(app.apiVersion == VK_API_VERSION_1_3, "instance API version is raised to 1.3");
    require(info.enabledExtensionCount == 2
            && info.ppEnabledExtensionNames == host_extensions.data(),
        "host instance extensions are untouched");

    app.apiVersion = VK_API_VERSION_1_2;
    renderer::device::merge_shared_instance_create_info(info, VK_API_VERSION_1_2);
    require(app.apiVersion == VK_API_VERSION_1_2,
        "a 1.2 loader keeps the host instance unchanged");
}

void test_ray_reconstruction_extensions_are_appended_all_or_nothing() {
    SharedDeviceSupport support = rtx_support();
    support.extensions.insert(support.extensions.end(),
        {"VK_NVX_binary_import", "VK_NVX_image_view_handle",
            VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME});
    // NGX's list may repeat an extension the host already enables.
    const std::optional<std::vector<std::string>> request = std::vector<std::string>{
        "VK_NVX_binary_import", "VK_NVX_image_view_handle",
        VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    MojangHostDevice host;
    const auto merge =
        renderer::device::merge_shared_device_create_info(host.info, support, request);
    require(merge->error.empty() && merge->dlss_rr_extensions_enabled,
        "a supported Ray Reconstruction list is enabled");
    require(std::equal(host.extensions.begin(), host.extensions.end(), merge->extensions.begin()),
        "host extensions stay first");
    require(has_extension(*merge, "VK_NVX_binary_import")
            && has_extension(*merge, "VK_NVX_image_view_handle")
            && has_extension(*merge, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME),
        "every requested extension is enabled");
    require(merge->extensions.size()
            == std::set<std::string>(merge->extensions.begin(), merge->extensions.end()).size(),
        "a requested extension the host enables is not enabled twice");

    // An unsupported name, or the EXT buffer-device-address extension that
    // the core feature forbids, refuses the whole list.
    for (const char* refused : {"VK_NVX_not_exposed", VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME}) {
        std::optional<std::vector<std::string>> partial = request;
        partial->emplace_back(refused);
        MojangHostDevice other;
        const auto refusal =
            renderer::device::merge_shared_device_create_info(other.info, support, partial);
        require(refusal->error.empty() && !refusal->dlss_rr_extensions_enabled
                && !has_extension(*refusal, "VK_NVX_binary_import")
                && !has_extension(*refusal, refused),
            "a list with an unavailable name enables none of it");
    }
}

}  // namespace

int main() {
    try {
        test_merges_into_mojang_chain_without_duplicates();
        test_reserves_a_renderer_queue_in_the_graphics_family();
        test_rejects_devices_without_the_baseline();
        test_without_host_vk12_appends_individual_structs();
        test_instance_merge_raises_api_version();
        test_ray_reconstruction_extensions_are_appended_all_or_nothing();
    } catch (const std::exception& error) {
        std::cerr << "shared_device_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "shared_device_tests passed\n";
    return 0;
}
