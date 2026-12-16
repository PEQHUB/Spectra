// JNI entry points for the shared VkDevice (GOAL.md, device/shared_device.h).
// Minecraft's renderpearl backend calls these in place of vkCreateInstance and
// vkCreateDevice; arguments are LWJGL struct/buffer addresses.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include <jni.h>
#include <vulkan/vulkan.h>

#include "../device/shared_device.h"
#include "../ngx/dlss_rr.h"
#include "../ngx/openrr.h"

namespace {

template <typename T>
T* address_to(jlong address) {
    return reinterpret_cast<T*>(static_cast<std::uintptr_t>(address));
}

// PG §2.3.1 (ngx/dlss_rr.h): NGX's Ray Reconstruction extensions are
// discovered before each host object is created. Discovery never fails the
// host: anything it throws leaves the request empty and the baseline merge
// stands.
std::optional<std::vector<std::string>> dlss_rr_instance_request() noexcept {
    try {
        // RADSER2_RR=openrr: OpenRR serves every GPU, and NGX stays out.
        if (renderer::ngx::openrr::forced()) {
            return std::nullopt;
        }
        return renderer::ngx::rr_instance_extensions();
    } catch (...) {
        return std::nullopt;
    }
}

// The device list is only requested when the instance took NGX's list.
std::optional<std::vector<std::string>> dlss_rr_device_request(
    VkPhysicalDevice physical_device) noexcept {
    try {
        const renderer::device::SharedDeviceRecord record = renderer::device::shared_device_record();
        if (!record.dlss_rr_instance_extensions) {
            return std::nullopt;
        }
        return renderer::ngx::rr_device_extensions(record.instance, physical_device);
    } catch (...) {
        return std::nullopt;
    }
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_createSharedInstance(
    JNIEnv*, jclass, jlong create_info, jlong allocator, jlong instance_out) {
    if (create_info == 0 || instance_out == 0) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    try {
        const std::optional<std::vector<std::string>> dlss_rr = dlss_rr_instance_request();
        return renderer::device::create_shared_instance(
            *address_to<VkInstanceCreateInfo>(create_info),
            address_to<const VkAllocationCallbacks>(allocator),
            address_to<VkInstance>(instance_out),
            dlss_rr);
    } catch (...) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_createSharedDevice(
    JNIEnv*, jclass, jlong physical_device, jlong create_info, jlong allocator, jlong device_out) {
    if (physical_device == 0 || create_info == 0 || device_out == 0) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    try {
        const auto vk_physical_device =
            reinterpret_cast<VkPhysicalDevice>(static_cast<std::uintptr_t>(physical_device));
        // A GPU NGX does not serve gets OpenRR's addition instead of NGX's
        // extensions (ngx/openrr.h).
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(vk_physical_device, &properties);
        const bool openrr = renderer::ngx::openrr::serves_vendor(properties.vendorID);
        // The device Minecraft picked (VulkanBackend.findPhysicalDevice), which on
        // a PC with more than one need not be the one the support check found:
        // one that cannot host the renderer runs the game as vanilla does. So
        // does any device on an instance made as Minecraft asked, which the
        // merged one could not be (create_shared_instance).
        std::string why;
        if (const renderer::device::SharedDeviceRecord record = renderer::device::shared_device_record();
            record.instance == VK_NULL_HANDLE) {
            why = record.error.empty() ? "shared-instance-missing" : record.error;
        }
        if (why.empty()) {
            why = renderer::device::shared_device_unsupported(vk_physical_device);
        }
#if defined(SPECTRA_PLAYER_BUILD)
        if (properties.vendorID != 0x10DE) why = "nvidia-required";
#endif
        if (why.empty() && openrr) {
            why = renderer::ngx::openrr::device_unsupported(vk_physical_device);
        }
        if (!why.empty()) {
            return renderer::device::create_declined_device(
                vk_physical_device,
                *address_to<VkDeviceCreateInfo>(create_info),
                address_to<const VkAllocationCallbacks>(allocator),
                address_to<VkDevice>(device_out),
                why);
        }
        const renderer::device::SharedDeviceAddition addition{
            &renderer::ngx::openrr::prepare_device, &renderer::ngx::openrr::finish_device};
        const std::optional<std::vector<std::string>> dlss_rr =
            openrr ? std::nullopt : dlss_rr_device_request(vk_physical_device);
        return renderer::device::create_shared_device(
            vk_physical_device,
            *address_to<VkDeviceCreateInfo>(create_info),
            address_to<const VkAllocationCallbacks>(allocator),
            address_to<VkDevice>(device_out),
            dlss_rr,
            openrr ? &addition : nullptr);
    } catch (...) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
}

// Before Minecraft starts (renderer.client.setup.Support): whether a Vulkan
// device here can host the renderer, with Ray Reconstruction from OpenRR on
// a GPU NGX does not serve, asked of a throwaway instance. Null when one can,
// or when the check itself fails, so the PC is never turned away on a doubt;
// otherwise {why, device name, PCI vendor ID in hex} for the device that came
// closest: an NVIDIA one, else a discrete one, else the first. The why is
// "vulkan-1.3" when the loader or instance is older, "no-device" with no
// device, else shared_device_unsupported's, else
// openrr::device_unsupported's. The best device that can is noted for the
// runtime files (runtime_files_jni.cpp).
extern "C" JNIEXPORT jobjectArray JNICALL
Java_renderer_client_nativebridge_RendererNative_unsupportedDevice(JNIEnv* env, jclass) {
    try {
        std::vector<std::string> answer;
        std::uint32_t loader = VK_API_VERSION_1_0;
        if (vkEnumerateInstanceVersion(&loader) != VK_SUCCESS || loader < VK_API_VERSION_1_3) {
            answer = {"vulkan-1.3", "", ""};
        } else {
            VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
            app.pApplicationName = "Spectra support check";
            app.apiVersion = VK_API_VERSION_1_3;
            VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
            info.pApplicationInfo = &app;
            VkInstance instance = VK_NULL_HANDLE;
            if (vkCreateInstance(&info, nullptr, &instance) != VK_SUCCESS) {
                answer = {"vulkan-1.3", "", ""};
            } else {
                std::uint32_t count = 0;
                vkEnumeratePhysicalDevices(instance, &count, nullptr);
                std::vector<VkPhysicalDevice> devices(count);
                vkEnumeratePhysicalDevices(instance, &count, devices.data());
                devices.resize(count);
                answer = {"no-device", "", ""};
                int closest = -1;
                int best = -1;
                std::uint32_t best_vendor = 0;
                for (VkPhysicalDevice device : devices) {
                    VkPhysicalDeviceProperties properties{};
                    vkGetPhysicalDeviceProperties(device, &properties);
                    std::string why = renderer::device::shared_device_unsupported(device);
#if defined(SPECTRA_PLAYER_BUILD)
                    if (properties.vendorID != 0x10DE) why = "nvidia-required";
#endif
                    if (why.empty() && renderer::ngx::openrr::serves_vendor(properties.vendorID)) {
                        why = renderer::ngx::openrr::device_unsupported(device);
                    }
                    const int rank = properties.vendorID == 0x10DE ? 2
                        : properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1 : 0;
                    if (why.empty()) {
                        if (rank > best) {
                            best = rank;
                            best_vendor = properties.vendorID;
                        }
                        continue;
                    }
                    if (rank > closest) {
                        closest = rank;
                        char vendor[16];
                        std::snprintf(vendor, sizeof vendor, "%x", properties.vendorID);
                        answer = {why, properties.deviceName, vendor};
                    }
                }
                if (best >= 0) {
                    answer.clear();
                    renderer::ngx::openrr::note_probed_vendor(best_vendor);
                }
                vkDestroyInstance(instance, nullptr);
            }
        }
        if (answer.empty()) {
            return nullptr;
        }
        jclass string_class = env->FindClass("java/lang/String");
        if (string_class == nullptr) {
            return nullptr;
        }
        jobjectArray array = env->NewObjectArray(static_cast<jsize>(answer.size()), string_class, nullptr);
        for (std::size_t i = 0; array != nullptr && i < answer.size(); ++i) {
            jstring item = env->NewStringUTF(answer[i].c_str());
            if (item == nullptr) {
                return nullptr;
            }
            env->SetObjectArrayElement(array, static_cast<jsize>(i), item);
            env->DeleteLocalRef(item);
        }
        return array;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_renderer_client_nativebridge_RendererNative_sharedDeviceError(JNIEnv* env, jclass) {
    try {
        const renderer::device::SharedDeviceRecord record = renderer::device::shared_device_record();
        return env->NewStringUTF(record.error.c_str());
    } catch (...) {
        return nullptr;
    }
}
