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

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

namespace renderer::rtxpt {

// What the frame's readers take of the field (shaders/rtxpt/minecraft_water.hlsli,
// WaterWaveSlope; minecraft_water_surface.hlsl): its image, every layer and
// level, in VK_IMAGE_LAYOUT_GENERAL, and its sampler, linear and anisotropic
// over every level, repeating; this frame's first layer and the frame
// before's (this frame's on the field's first frame); the longest cascade's
// heights now and the frame before; and how far the gusts' patches have
// drifted (m, east and south, within their tile). Nothing without a field.
struct WaterWaveView {
    bool present = false;
    VkImageView image = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    std::uint32_t layer = 0;
    std::uint32_t layer_before = 0;
    std::uint64_t heights = 0;
    std::uint64_t heights_before = 0;
    float gust_shift[2]{};
};

// The water's waves remade each frame (shaders/rtxpt/minecraft_water_waves.hlsl,
// frame/water_waves.h): the cascades' spectra, their inverse FFTs, the
// texels of this frame's layers, written into the first level of the field's
// image and halved into its mip chains, and the longest cascade's heights.
// The image holds two frames' layers, which frames take in turn, so the frame
// before's are there for the reflections' motion
// (shaders/rtxpt/minecraft_denoising_guides.hlsl, WaterImageMove), as are its
// heights for the surface's.
class WaterWaveField {
public:
    WaterWaveField() = default;
    WaterWaveField(const WaterWaveField&) = delete;
    WaterWaveField& operator=(const WaterWaveField&) = delete;

    // False, with why, when its pipelines, buffers or image cannot be made;
    // its sampler takes up to anisotropy samples along a footprint (1 for
    // none). Not per frame.
    bool create(device::GpuRuntimeContext runtime, float anisotropy, std::string& error);
    // After the queue is idle.
    void destroy(device::GpuRuntimeContext runtime);
    // A lost device's teardown: its objects are left to it, never destroyed.
    void abandon();
    bool ready() const;

    // Records the frame's field into cmd after every earlier frame's rays
    // read the layers it replaces, and before this frame's read them; the
    // frame's step (s) drifts the gusts. Nothing without waves. Throws only
    // for a lost device.
    WaterWaveView record(device::GpuRuntimeContext runtime, VkCommandBuffer cmd, const frame::WaterWaves& waves,
        float step);

    // The field's image itself, for copies out of it.
    VkImage image() const { return image_.image; }

private:
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline spectrum_ = VK_NULL_HANDLE;
    VkPipeline rows_ = VK_NULL_HANDLE;
    VkPipeline columns_ = VK_NULL_HANDLE;
    VkPipeline texels_ = VK_NULL_HANDLE;
    VkPipeline mips_1_to_5_ = VK_NULL_HANDLE;
    VkPipeline mips_6_to_9_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    device::BufferResource field_{};
    device::BufferResource parameters_{};
    device::BufferResource heights_[2]{};
    device::ImageResource image_{};
    // Each set of layers' mip levels as unsigned integers, which the texels
    // and mip compute passes store into, and the descriptor set of each.
    VkImageView mip_views_[2][10]{};
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet texel_sets_[2]{};
    bool image_ready_ = false;
    // The set of layers the last frame made (0 or 1), and whether one was.
    std::uint32_t last_ = 0;
    bool made_ = false;
    double gust_shift_[2]{};
};

}  // namespace renderer::rtxpt
