/*
* Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
*
* NVIDIA CORPORATION and its licensors retain all intellectual property
* and proprietary rights in and to this software, related documentation
* and any modifications thereto.  Any use, reproduction, disclosure or
* distribution of this software and related documentation without an express
* license agreement from NVIDIA CORPORATION is strictly prohibited.
*
* This software contains source code provided by NVIDIA Corporation.
* Modified for RADSER2: the Minecraft bridge.
*/

#pragma once

#include "device/gpu_runtime.h"
#include "frame/water_waves.h"
#include "frame/world_rt_tlas.h"
#include "rtxpt/water_wave_field.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

namespace renderer::rtxpt {

struct WaterSurfaceInput {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    // The camera (m).
    float camera[3]{};
    // The field's waves for the frame (frame/water_waves.h) and the field
    // the frame made of them (rtxpt/water_wave_field.h), the same the shading
    // takes.
    frame::WaterWaves waves{};
    WaterWaveView field{};
    // The water map of the last frame (shaders/rtxpt/minecraft_water.hlsl):
    // its device address, 0 for none, its columns along a side and its
    // window's first column.
    std::uint64_t water_map = 0;
    std::uint32_t water_map_size = 0;
    std::int32_t water_map_window[2]{};
};

// What the bridge reads of the surface (shaders/rtxpt/minecraft_constants.h):
// the mesh's vertices this frame and where each point was the frame before,
// its quads along a side, step (m) and first vertex (in steps). Nothing
// without a mesh.
struct WaterSurfaceView {
    bool present = false;
    std::uint64_t vertices = 0;
    std::uint64_t previous = 0;
    std::uint32_t quads = 0;
    float step = 0.0f;
    std::int32_t mesh_window[2]{};
};

// The water's surface about the camera (shaders/rtxpt/minecraft_water_surface.hlsl),
// made each frame before the TLAS: a mesh of kWaterSurfaceQuads quads of
// kWaterSurfaceStep metres along a side, raised to the open, still water
// about the camera and moved with the wind's waves, its BLAS built anew each
// frame, a vertex with no water beside it NaN so that its triangles are
// inactive (tall sheets between the water and a floor under the world stopped
// the GPU); one instance in the frame's TLAS at scene::kWaterSurfaceCustomIndex.
// Rays meet it in place of the water's own top faces it covers
// (shaders/rtxpt/minecraft_water.hlsli), so the water's edge rises and falls
// against the shore as the waves do.
class WaterSurface {
public:
    WaterSurface() = default;
    WaterSurface(const WaterSurface&) = delete;
    WaterSurface& operator=(const WaterSurface&) = delete;

    // False, with why, when its pipelines or buffers cannot be made. Not per
    // frame.
    bool create(const frame::WorldRtTlasDevice& device, std::string& error);
    // After the queue is idle.
    void destroy(const frame::WorldRtTlasDevice& device);
    // A lost device's teardown: its objects are left to it, never destroyed.
    void abandon();
    bool ready() const;

    // Records the frame's surface into input.cmd, before the TLAS build,
    // after every earlier frame's rays read the last one, and adds its
    // instance and row to the frame's; nothing without the water map or
    // the field. Throws only for a lost device.
    WaterSurfaceView record(const frame::WorldRtTlasDevice& device, const WaterSurfaceInput& input,
        frame::WorldRtFrameInstances& instances);

private:
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline columns_pass_ = VK_NULL_HANDLE;
    VkPipeline vertices_ = VK_NULL_HANDLE;
    device::BufferResource mesh_{};
    device::BufferResource previous_{};
    device::BufferResource columns_{};
    device::BufferResource indices_{};
    device::BufferResource blas_storage_{};
    device::BufferResource scratch_{};
    VkAccelerationStructureKHR blas_ = VK_NULL_HANDLE;
    VkDeviceAddress blas_address_ = 0;
};

}  // namespace renderer::rtxpt
