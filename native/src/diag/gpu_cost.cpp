#include "diag/gpu_cost.h"

#include "diag/engine_log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace renderer::diag {
namespace {

std::string environment(const char* name) {
    char* value = nullptr;
    std::size_t length = 0;
    std::string text;
    if (_dupenv_s(&value, &length, name) == 0 && value != nullptr) {
        text = value;
    }
    std::free(value);
    return text;
}

std::string utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
    gmtime_s(&utc, &now);
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return text;
}

// The capture's course: off without RADSER2_GPU_COST_OUT; waiting for its
// start; summing frames; its copy recorded in a frame not yet submitted,
// then submitted and not yet retired; done once written, or given up.
enum class Phase { off, waiting, summing, copy_recorded, copying, done };

struct Capture {
    bool configured = false;
    Phase phase = Phase::off;
    std::filesystem::path out;
    double start_seconds = 45.0;
    std::uint32_t frames = 240;
    bool first_frame_seen = false;
    std::chrono::steady_clock::time_point first_frame{};
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t summed = 0;
    // This frame adds to the cells, or records the copy at its end.
    bool frame_sums = false;
    bool frame_copies = false;
    std::uint64_t copy_retire = 0;
    std::string began;
    std::string ended;
    device::BufferResource cells{};
    device::BufferResource staging{};
};

Capture g_capture;

void configure() {
    Capture& c = g_capture;
    if (c.configured) {
        return;
    }
    c.configured = true;
    c.out = environment("RADSER2_GPU_COST_OUT");
    if (c.out.empty()) {
        return;
    }
    const std::string start = environment("RADSER2_GPU_COST_START");
    const std::string frames = environment("RADSER2_GPU_COST_FRAMES");
    if (!start.empty()) {
        c.start_seconds = std::max(0.0, std::strtod(start.c_str(), nullptr));
    }
    if (!frames.empty()) {
        c.frames = static_cast<std::uint32_t>(std::max(1ul, std::strtoul(frames.c_str(), nullptr, 10)));
    }
    c.phase = Phase::waiting;
    engine_log_line("GPU_COST armed out=" + c.out.string() + " start=" + std::to_string(c.start_seconds)
        + "s frames=" + std::to_string(c.frames));
}

void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 source_stage, VkAccessFlags2 source_access,
    VkPipelineStageFlags2 destination_stage, VkAccessFlags2 destination_access) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = source_stage;
    barrier.srcAccessMask = source_access;
    barrier.dstStageMask = destination_stage;
    barrier.dstAccessMask = destination_access;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

void release(device::GpuRuntimeContext& runtime) {
    Capture& c = g_capture;
    if (c.cells.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, c.cells);
    }
    if (c.staging.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, c.staging);
    }
}

// The copy is done: the cells and what they hold, then the buffers freed (no
// frame since the copy's has read them).
void write(device::GpuRuntimeContext& runtime) {
    Capture& c = g_capture;
    const std::size_t bytes = static_cast<std::size_t>(c.staging.size);
    std::vector<char> cells(bytes);
    std::memcpy(cells.data(), c.staging.mapped, bytes);
    release(runtime);
    std::error_code error;
    std::filesystem::create_directories(c.out, error);
    const std::filesystem::path bin = c.out / "gpu_cost.bin";
    std::ofstream(bin, std::ios::binary).write(cells.data(), static_cast<std::streamsize>(cells.size()));
    std::string passes;
    for (std::uint32_t pass = 0; pass < kGpuCostPasses; ++pass) {
        passes += std::string(pass == 0 ? "" : ", ") + "\"" + kGpuCostPassNames[pass] + "\"";
    }
    std::ofstream(c.out / "gpu_cost.json")
        << "{\n  \"width\": " << c.width << ",\n  \"height\": " << c.height << ",\n  \"frames\": " << c.summed
        << ",\n  \"passes\": [" << passes << "],\n  \"cell\": \"float32 device clock ticks (ns) summed, float32 count\""
        << ",\n  \"began\": \"" << c.began << "\",\n  \"ended\": \"" << c.ended << "\"\n}\n";
    c.phase = Phase::done;
    engine_log_line("GPU_COST written path=" + bin.string() + " frames=" + std::to_string(c.summed)
        + " width=" + std::to_string(c.width) + " height=" + std::to_string(c.height));
}

}  // namespace

std::uint64_t gpu_cost_begin(device::GpuRuntimeContext& runtime, const VkCommandBuffer cmd, const std::uint32_t width,
    const std::uint32_t height, const std::uint64_t completed_retire) {
    configure();
    Capture& c = g_capture;
    c.frame_sums = false;
    c.frame_copies = false;
    switch (c.phase) {
    case Phase::off:
    case Phase::done:
        return 0;
    case Phase::copying:
        if (completed_retire >= c.copy_retire) {
            write(runtime);
        }
        return 0;
    case Phase::copy_recorded:
        // The frame that recorded the copy was not submitted: again.
        c.frame_copies = true;
        return 0;
    case Phase::waiting: {
        const auto now = std::chrono::steady_clock::now();
        if (!c.first_frame_seen) {
            c.first_frame_seen = true;
            c.first_frame = now;
        }
        if (std::chrono::duration<double>(now - c.first_frame).count() < c.start_seconds || width == 0 || height == 0) {
            return 0;
        }
        const VkDeviceSize bytes = VkDeviceSize{kGpuCostPasses} * width * height * 8;
        try {
            c.cells = device::create_buffer(runtime, bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            c.staging = device::create_buffer(runtime, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        } catch (const std::exception& error) {
            release(runtime);
            c.phase = Phase::done;
            engine_log_line(std::string("GPU_COST given up reason=") + error.what());
            return 0;
        }
        c.width = width;
        c.height = height;
        c.summed = 0;
        c.began = utc_now();
        vkCmdFillBuffer(cmd, c.cells.buffer, 0, VK_WHOLE_SIZE, 0);
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        c.phase = Phase::summing;
        engine_log_line("GPU_COST began width=" + std::to_string(width) + " height=" + std::to_string(height));
        break;
    }
    case Phase::summing:
        break;
    }
    if (width != c.width || height != c.height) {
        // The render's size changed under the capture: its cells no longer
        // name these pixels. Given up; freed with the renderer.
        c.phase = Phase::done;
        engine_log_line("GPU_COST given up reason=render-size-changed");
        return 0;
    }
    c.frame_sums = true;
    return device::buffer_address(runtime, c.cells);
}

void gpu_cost_end(const VkCommandBuffer cmd) {
    Capture& c = g_capture;
    if (c.frame_sums && ++c.summed >= c.frames) {
        c.frame_copies = true;
        c.ended = utc_now();
    }
    if (!c.frame_copies) {
        return;
    }
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy region{0, 0, c.cells.size};
    vkCmdCopyBuffer(cmd, c.cells.buffer, c.staging.buffer, 1, &region);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_READ_BIT);
    c.phase = Phase::copy_recorded;
}

void gpu_cost_submitted(const std::uint64_t retire) {
    Capture& c = g_capture;
    if (c.phase == Phase::copy_recorded && c.frame_copies) {
        c.copy_retire = retire;
        c.phase = Phase::copying;
    }
    c.frame_sums = false;
    c.frame_copies = false;
}

void gpu_cost_destroy(device::GpuRuntimeContext& runtime) {
    release(runtime);
    if (g_capture.phase != Phase::off) {
        g_capture.phase = Phase::done;
    }
}

void gpu_cost_abandon() {
    g_capture.cells = {};
    g_capture.staging = {};
    if (g_capture.phase != Phase::off) {
        g_capture.phase = Phase::done;
    }
}

}  // namespace renderer::diag
