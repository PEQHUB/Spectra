#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

#include <vulkan/vulkan.h>

namespace renderer::device {

// Debug labels (VK_EXT_debug_utils) around the renderer's GPU passes, by which
// Nsight Graphics' GPU Trace and Nsight Systems name each range of a frame and
// export its counters. The loader provides the extension itself
// (shared_device.cpp, merge_shared_instance_create_info); without it every call
// here does nothing.
struct GpuLabelFunctions {
    PFN_vkCmdBeginDebugUtilsLabelEXT begin = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT end = nullptr;
};

inline GpuLabelFunctions g_gpu_labels{};

// Once, after the shared instance is created with the extension.
inline void load_gpu_labels(const VkInstance instance) {
    g_gpu_labels.begin = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
        vkGetInstanceProcAddr(instance, "vkCmdBeginDebugUtilsLabelEXT"));
    g_gpu_labels.end = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
        vkGetInstanceProcAddr(instance, "vkCmdEndDebugUtilsLabelEXT"));
    if (g_gpu_labels.begin == nullptr || g_gpu_labels.end == nullptr) {
        g_gpu_labels = {};
    }
}

// Which pass the GPU had reached when it was lost. Every label also has the
// GPU write a number into host memory (VK_AMD_buffer_marker) as its front end
// reaches the label: a top-of-pipe write. A bottom-of-pipe write would wait
// for every command before it, which on NVIDIA drains the GPU as a timestamp
// does between passes meant to overlap (+0.45 ms, 11-27). The host keeps what
// each number was. A lost device leaves that memory readable, so the last
// number written names the last pass the GPU began, or a later one up to the
// next barrier after it (renderer_runtime.cpp, report_host_device_loss).
inline constexpr std::uint32_t kGpuMarkerSlots = 512;

struct GpuMarkers {
    std::atomic<PFN_vkCmdWriteBufferMarkerAMD> write{nullptr};
    VkBuffer buffer = VK_NULL_HANDLE;
    std::atomic<const volatile std::uint32_t*> slots{nullptr};
    std::atomic<std::uint32_t> ticket{0};
    std::atomic<std::uint32_t> issued{0};
    // What marker number n was: the label's name, null for the end of one.
    std::array<std::atomic<const char*>, kGpuMarkerSlots> names{};
};

inline GpuMarkers g_gpu_markers{};

// Once, over a host-visible buffer of kGpuMarkerSlots words in system memory.
inline void start_gpu_markers(const PFN_vkCmdWriteBufferMarkerAMD write, const VkBuffer buffer, void* const mapped) {
    if (write == nullptr || buffer == VK_NULL_HANDLE || mapped == nullptr) {
        return;
    }
    std::memset(mapped, 0, kGpuMarkerSlots * sizeof(std::uint32_t));
    for (auto& slot_name : g_gpu_markers.names) {
        slot_name.store(nullptr, std::memory_order_relaxed);
    }
    g_gpu_markers.buffer = buffer;
    g_gpu_markers.ticket.store(0, std::memory_order_relaxed);
    g_gpu_markers.issued.store(0, std::memory_order_relaxed);
    g_gpu_markers.slots.store(static_cast<const volatile std::uint32_t*>(mapped), std::memory_order_release);
    g_gpu_markers.write.store(write, std::memory_order_release);
}

// Before the buffer is destroyed, with no command buffer being recorded.
inline void stop_gpu_markers() {
    g_gpu_markers.write.store(nullptr, std::memory_order_release);
    g_gpu_markers.slots.store(nullptr, std::memory_order_release);
    g_gpu_markers.buffer = VK_NULL_HANDLE;
}

inline void mark_gpu_label(const VkCommandBuffer cmd, const char* const name) {
    const PFN_vkCmdWriteBufferMarkerAMD write = g_gpu_markers.write.load(std::memory_order_acquire);
    if (write == nullptr || cmd == VK_NULL_HANDLE) {
        return;
    }
    const std::uint32_t number = g_gpu_markers.ticket.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint32_t slot = number % kGpuMarkerSlots;
    g_gpu_markers.names[slot].store(name, std::memory_order_release);
    // Publish issued after names[slot] is visible so describe_gpu_markers never
    // reads a stale label name for a newly issued marker.
    std::uint32_t observed = g_gpu_markers.issued.load(std::memory_order_relaxed);
    while (observed < number && !g_gpu_markers.issued.compare_exchange_weak(
               observed, number, std::memory_order_release, std::memory_order_relaxed)) {
    }
    write(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_gpu_markers.buffer, VkDeviceSize{slot} * sizeof(std::uint32_t),
        number);
}

// The markers about the last the GPU wrote: "number+name" where it wrote the
// number, "number-name" where it had not. A run of + then the first - is where
// its front end stopped; markers recorded for frames it never began end the
// list.
inline std::string describe_gpu_markers() {
    const volatile std::uint32_t* const slots = g_gpu_markers.slots.load(std::memory_order_acquire);
    const std::uint32_t issued = g_gpu_markers.issued.load(std::memory_order_acquire);
    if (slots == nullptr || issued == 0) {
        return "none";
    }
    std::uint32_t reached = 0;
    const std::uint32_t oldest = issued > kGpuMarkerSlots - 1 ? issued - (kGpuMarkerSlots - 1) : 1;
    for (std::uint32_t number = oldest; number <= issued; ++number) {
        if (slots[number % kGpuMarkerSlots] == number) {
            reached = number;
        }
    }
    const std::uint32_t anchor = reached != 0 ? reached : oldest;
    const std::uint32_t first = anchor > oldest + 24 ? anchor - 24 : oldest;
    const std::uint32_t last = anchor + 16 < issued ? anchor + 16 : issued;
    std::string text = "issued=" + std::to_string(issued) + " lastWritten=" + std::to_string(reached) + " markers=";
    for (std::uint32_t number = first; number <= last; ++number) {
        const char* const name = g_gpu_markers.names[number % kGpuMarkerSlots].load(std::memory_order_acquire);
        text += std::to_string(number) + (slots[number % kGpuMarkerSlots] == number ? "+" : "-")
            + (name != nullptr ? name : "end") + ' ';
    }
    return text;
}

inline void begin_gpu_label(const VkCommandBuffer cmd, const char* const name) {
    mark_gpu_label(cmd, name);
    if (g_gpu_labels.begin != nullptr && cmd != VK_NULL_HANDLE) {
        VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = name;
        g_gpu_labels.begin(cmd, &label);
    }
}

inline void end_gpu_label(const VkCommandBuffer cmd) {
    mark_gpu_label(cmd, nullptr);
    if (g_gpu_labels.end != nullptr && cmd != VK_NULL_HANDLE) {
        g_gpu_labels.end(cmd);
    }
}

// A label over the commands recorded in its scope.
class GpuLabel {
public:
    GpuLabel(const VkCommandBuffer cmd, const char* const name) : cmd_(cmd) { begin_gpu_label(cmd_, name); }
    ~GpuLabel() { end_gpu_label(cmd_); }
    GpuLabel(const GpuLabel&) = delete;
    GpuLabel& operator=(const GpuLabel&) = delete;

private:
    VkCommandBuffer cmd_;
};

// Consecutive labels: each next() closes the open one and opens its own, and
// the last closes with the scope, however it is left.
class GpuLabelSequence {
public:
    explicit GpuLabelSequence(const VkCommandBuffer cmd) : cmd_(cmd) {}
    ~GpuLabelSequence() {
        if (open_) {
            end_gpu_label(cmd_);
        }
    }
    GpuLabelSequence(const GpuLabelSequence&) = delete;
    GpuLabelSequence& operator=(const GpuLabelSequence&) = delete;
    void next(const char* const name) {
        if (open_) {
            end_gpu_label(cmd_);
        }
        begin_gpu_label(cmd_, name);
        open_ = true;
    }

private:
    VkCommandBuffer cmd_;
    bool open_ = false;
};

}  // namespace renderer::device
