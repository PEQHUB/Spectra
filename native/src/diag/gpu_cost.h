#pragma once

// Dev builds only (RADSER2_GPU_COST, native/CMakeLists.txt): what each pixel's
// work costs the GPU, pass by pass. The path tracer's passes (the build, the
// fill, SHaRC's training; shaders/rtxpt/minecraft_gpu_cost.hlsli) and the
// clouds' (their march and the pass over the view; shaders/world_rt_gpu_cost.glsl)
// read the device's clock (VK_KHR_shader_clock's device scope, ns on NVIDIA;
// one clock for every SM, as SER may end a thread on another SM than it began)
// where a pixel's work starts and ends, and add the time and a count to that
// pixel's cell. RADSER2_GPU_COST_OUT
// names the directory a capture is written to, and turns it on: once
// RADSER2_GPU_COST_START seconds (45) have passed since the first world frame,
// RADSER2_GPU_COST_FRAMES frames (240) are summed, then copied for the host and
// written as gpu_cost.bin (a float pair a cell, the ticks' sum and the count,
// pass by pass, row by row) and gpu_cost.json; tools/gpu-cost.py draws them.
// One capture a run. Every call is the render thread's.

#if !RADSER2_GPU_COST
#error "diag/gpu_cost.h is for RADSER2_GPU_COST builds only"
#endif

#include <cstdint>

#include <vulkan/vulkan.h>

#include "device/gpu_runtime.h"

namespace renderer::diag {

// The passes, in the cells' order (the shaders' MINECRAFT_GPU_COST_* and
// kGpuCost* name the same).
inline constexpr std::uint32_t kGpuCostPasses = 5;
inline constexpr const char* kGpuCostPassNames[kGpuCostPasses] = {
    "rtxpt_build", "rtxpt_fill", "sharc_training", "clouds_march", "clouds_view"};

// While the frame's command buffer is open, before its passes: the cells'
// device address for this frame's passes to add to, 0 for none.
// completed_retire: the frame retire value the GPU has passed, by which a
// capture's copy is known to be done and is written.
std::uint64_t gpu_cost_begin(device::GpuRuntimeContext& runtime, VkCommandBuffer cmd, std::uint32_t width,
    std::uint32_t height, std::uint64_t completed_retire);
// After the frame's passes, in the same command buffer: the copy for the host
// on a capture's last frame.
void gpu_cost_end(VkCommandBuffer cmd);
// The frame was submitted; it retires at `retire`.
void gpu_cost_submitted(std::uint64_t retire);
// After the device is idle; or with the device lost.
void gpu_cost_destroy(device::GpuRuntimeContext& runtime);
void gpu_cost_abandon();

}  // namespace renderer::diag
