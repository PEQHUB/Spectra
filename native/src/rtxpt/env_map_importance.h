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
* Modified for RADSER2: on NVRHI alone, without Donut's engine.
*/

#pragma once

#include "rtxpt/rtxpt_compute.h"

#include <nvrhi/nvrhi.h>

#include <array>
#include <cstdint>

namespace renderer::rtxpt {

// RTXPT's environment map importance sampling baker
// (Rtxpt/Lighting/Distant/EnvMapImportanceSamplingBaker.cpp): from the
// environment's cube map, the map NEE-AT's environment lights are cut from
// (LightsBaker's t_envRadianceAndImportanceMap), the cube's radiance over an
// equal-area octahedral map with its importance, the radiance's luminance
// and mean, in alpha, and that map's mip chain (Donut's MipMapGenPass). The
// importance map the shader writes beside it is the one RTXPT's MIP descent
// sampler reads; the path tracer samples the environment through NEE-AT
// alone, so it has no mips here.
class EnvMapImportance {
public:
    // The passes and maps; false when NVRHI cannot make one.
    bool create(nvrhi::IDevice& device);
    // Both maps from the cube's level 0, recorded in `commands`.
    void update(nvrhi::ICommandList& commands, nvrhi::ITexture* cube);

    nvrhi::ITexture* radiance_and_importance_map() const { return radiance_map_.Get(); }
    // Texels along each side of the map.
    static std::uint32_t resolution();

private:
    // MAX_PASSES and NUM_LODS (donut/shaders/mipmapgen_cb.h).
    static constexpr std::uint32_t kMipPasses = 4;
    static constexpr std::uint32_t kMipLevelsPerPass = 4;

    nvrhi::DeviceHandle device_;
    nvrhi::SamplerHandle point_clamp_;
    nvrhi::SamplerHandle linear_wrap_;
    nvrhi::BufferHandle constants_;
    nvrhi::TextureHandle importance_map_;
    nvrhi::TextureHandle radiance_map_;
    nvrhi::BindingLayoutHandle layout_;
    ComputePass pass_;
    nvrhi::BindingSetHandle bindings_;
    nvrhi::ITexture* bound_cube_ = nullptr;

    // The radiance map's mip chain, kMipLevelsPerPass levels a dispatch,
    // the slots past its last level bound to textures of their own.
    nvrhi::BufferHandle mip_constants_;
    nvrhi::BindingLayoutHandle mip_layout_;
    ComputePass mip_pass_;
    std::array<nvrhi::TextureHandle, kMipLevelsPerPass> mip_null_textures_;
    std::array<nvrhi::BindingSetHandle, kMipPasses> mip_bindings_;
};

}  // namespace renderer::rtxpt
