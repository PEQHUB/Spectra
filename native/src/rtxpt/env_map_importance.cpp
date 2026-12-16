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
*
* The mip chain follows Donut's MipMapGenPass (src/render/MipMapGenPass.cpp):
*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#include "rtxpt/env_map_importance.h"

#include "rtxpt_spv.hpp"

#include <donut/core/math/math.h>

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace donut::math;
#include "Lighting/Distant/EnvMapImportanceSamplingBaker.hlsl"
#include <donut/shaders/mipmapgen_cb.h>

namespace renderer::rtxpt {
namespace {

std::uint32_t mip_levels(const std::uint32_t dimensions) {
    std::uint32_t levels = 1;
    while ((dimensions >> levels) != 0u) {
        ++levels;
    }
    return levels;
}

std::uint32_t groups(const std::uint32_t texels, const std::uint32_t group_size) {
    return (texels + group_size - 1u) / group_size;
}

}  // namespace

std::uint32_t EnvMapImportance::resolution() {
    return EMISB_IMPORTANCE_MAP_DIM;
}

bool EnvMapImportance::create(nvrhi::IDevice& device) {
    device_ = &device;

    nvrhi::SamplerDesc sampler_desc;
    sampler_desc.setBorderColor(nvrhi::Color(0.f));
    sampler_desc.setAllFilters(true);
    sampler_desc.setMipFilter(true);
    sampler_desc.setAllAddressModes(nvrhi::SamplerAddressMode::Wrap);
    linear_wrap_ = device.createSampler(sampler_desc);
    sampler_desc.setAllFilters(false);
    sampler_desc.setAllAddressModes(nvrhi::SamplerAddressMode::Clamp);
    point_clamp_ = device.createSampler(sampler_desc);

    nvrhi::BufferDesc constants_desc;
    constants_desc.byteSize = sizeof(EnvMapImportanceSamplingBakerConstants);
    constants_desc.debugName = "EnvMapImportanceSamplingBakerConstants";
    constants_desc.isConstantBuffer = true;
    constants_desc.isVolatile = true;
    constants_desc.maxVersions = 16;
    constants_ = device.createBuffer(constants_desc);

    nvrhi::BindingLayoutDesc layout_desc;
    layout_desc.visibility = nvrhi::ShaderType::Compute;
    layout_desc.bindings = {
        nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
        nvrhi::BindingLayoutItem::Texture_SRV(0),
        nvrhi::BindingLayoutItem::Texture_UAV(0),
        nvrhi::BindingLayoutItem::Texture_UAV(1),
        nvrhi::BindingLayoutItem::Sampler(0),
        nvrhi::BindingLayoutItem::Sampler(1),
    };
    layout_ = device.createBindingLayout(layout_desc);
    pass_ = RTXPT_COMPUTE_PASS(device, BuildMIPDescentImportanceMapCS, {layout_});

    const std::uint32_t dimensions = resolution();
    nvrhi::TextureDesc texture_desc;
    texture_desc.width = dimensions;
    texture_desc.height = dimensions;
    texture_desc.isUAV = true;
    texture_desc.setInitialState(nvrhi::ResourceStates::UnorderedAccess);
    texture_desc.keepInitialState = true;
    texture_desc.format = nvrhi::Format::R32_FLOAT;
    texture_desc.mipLevels = 1;
    texture_desc.debugName = "EnvImportanceMap";
    importance_map_ = device.createTexture(texture_desc);
    texture_desc.format = nvrhi::Format::RGBA16_FLOAT;
    texture_desc.mipLevels = mip_levels(dimensions);
    texture_desc.debugName = "EnvRadianceMap";
    radiance_map_ = device.createTexture(texture_desc);

    nvrhi::BufferDesc mip_constants_desc;
    mip_constants_desc.byteSize = sizeof(MipmmapGenConstants);
    mip_constants_desc.debugName = "MipMapGenPass/Constants";
    mip_constants_desc.isConstantBuffer = true;
    mip_constants_desc.isVolatile = true;
    mip_constants_desc.maxVersions = 16;
    mip_constants_ = device.createBuffer(mip_constants_desc);

    nvrhi::BindingLayoutDesc mip_layout_desc;
    mip_layout_desc.visibility = nvrhi::ShaderType::Compute;
    mip_layout_desc.bindings = {
        nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
        nvrhi::BindingLayoutItem::Texture_SRV(0),
        nvrhi::BindingLayoutItem::Texture_UAV(0).setSize(kMipLevelsPerPass),
    };
    mip_layout_ = device.createBindingLayout(mip_layout_desc);
    mip_pass_ = RTXPT_COMPUTE_PASS(device, MipMapGenColor, {mip_layout_});

    nvrhi::TextureDesc null_desc;
    null_desc.width = 1;
    null_desc.height = 1;
    null_desc.format = nvrhi::Format::RGBA16_FLOAT;
    null_desc.isUAV = true;
    null_desc.setInitialState(nvrhi::ResourceStates::UnorderedAccess);
    null_desc.keepInitialState = true;
    null_desc.debugName = "MipMapGenPass/NullTexture";
    for (nvrhi::TextureHandle& texture : mip_null_textures_) {
        texture = device.createTexture(null_desc);
    }
    if (!radiance_map_ || !importance_map_ || !pass_.pipeline || !mip_pass_.pipeline) {
        return false;
    }

    // One binding set a dispatch: its first level as the source, the next
    // kMipLevelsPerPass as the outputs.
    const std::uint32_t levels = radiance_map_->getDesc().mipLevels;
    for (std::uint32_t pass = 0; pass < kMipPasses && pass * kMipLevelsPerPass < levels; ++pass) {
        nvrhi::BindingSetDesc set_desc;
        set_desc.bindings.push_back(nvrhi::BindingSetItem::ConstantBuffer(0, mip_constants_));
        set_desc.bindings.push_back(nvrhi::BindingSetItem::Texture_SRV(0, radiance_map_, nvrhi::Format::UNKNOWN,
            nvrhi::TextureSubresourceSet(pass * kMipLevelsPerPass, 1, 0, 1)));
        for (std::uint32_t level = 1; level <= kMipLevelsPerPass; ++level) {
            const std::uint32_t output = pass * kMipLevelsPerPass + level;
            set_desc.bindings.push_back(output < levels
                ? nvrhi::BindingSetItem::Texture_UAV(0, radiance_map_)
                      .setArrayElement(level - 1)
                      .setSubresources(nvrhi::TextureSubresourceSet(output, 1, 0, 1))
                : nvrhi::BindingSetItem::Texture_UAV(0, mip_null_textures_[level - 1]).setArrayElement(level - 1));
        }
        mip_bindings_[pass] = device.createBindingSet(set_desc, mip_layout_);
        if (!mip_bindings_[pass]) {
            return false;
        }
    }
    return true;
}

void EnvMapImportance::update(nvrhi::ICommandList& commands, nvrhi::ITexture* cube) {
    if (cube == nullptr || !pass_.pipeline) {
        return;
    }
    if (cube != bound_cube_ || !bindings_) {
        nvrhi::BindingSetDesc set_desc;
        set_desc.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, constants_),
            nvrhi::BindingSetItem::Texture_SRV(0, cube),
            nvrhi::BindingSetItem::Texture_UAV(0, importance_map_),
            nvrhi::BindingSetItem::Texture_UAV(1, radiance_map_),
            nvrhi::BindingSetItem::Sampler(0, point_clamp_),
            nvrhi::BindingSetItem::Sampler(1, linear_wrap_),
        };
        bindings_ = device_->createBindingSet(set_desc, layout_);
        bound_cube_ = cube;
        if (!bindings_) {
            return;
        }
    }

    // EnvMapImportanceSamplingBaker::FillBakerConsts; the MIP descent's
    // base level is left at 0, as nothing samples the importance map.
    const std::uint32_t dimensions = resolution();
    const std::uint32_t samples = EMISB_IMPORTANCE_SAMPLES_PER_PIXEL;
    const std::uint32_t samples_x = std::max(1u, static_cast<std::uint32_t>(std::sqrt(static_cast<double>(samples))));
    const std::uint32_t samples_y = samples / samples_x;
    EnvMapImportanceSamplingBakerConstants constants;
    std::memset(&constants, 0, sizeof(constants));
    constants.SourceCubeDim = cube->getDesc().width;
    constants.SourceCubeMIPCount = cube->getDesc().mipLevels;
    constants.SampleIndex = ~0u;
    constants.ImportanceMapDim = uint2(dimensions, dimensions);
    constants.ImportanceMapDimInSamples = uint2(dimensions * samples_x, dimensions * samples_y);
    constants.ImportanceMapNumSamples = uint2(samples_x, samples_y);
    constants.ImportanceMapInvSamples = 1.f / static_cast<float>(samples_x * samples_y);
    commands.writeBuffer(constants_, &constants, sizeof(constants));
    const std::uint32_t map_groups = groups(dimensions, EMISB_NUM_COMPUTE_THREADS_PER_DIM);
    dispatch(commands, pass_, {bindings_}, map_groups, map_groups);

    // MipMapGenPass::Dispatch, each dispatch covering its own source level
    // (Donut's covers level 0's extent every time).
    const std::uint32_t levels = radiance_map_->getDesc().mipLevels;
    for (std::uint32_t pass = 0; pass < kMipPasses && pass * kMipLevelsPerPass < levels; ++pass) {
        MipmmapGenConstants mip_constants{};
        mip_constants.numLODs = std::min(levels - pass * kMipLevelsPerPass - 1u, kMipLevelsPerPass);
        mip_constants.dispatch = pass;
        if (mip_constants.numLODs == 0) {
            break;
        }
        commands.writeBuffer(mip_constants_, &mip_constants, sizeof(mip_constants));
        const std::uint32_t source = std::max(1u, dimensions >> (pass * kMipLevelsPerPass));
        const std::uint32_t source_groups = groups(source, GROUP_SIZE);
        dispatch(commands, mip_pass_, {mip_bindings_[pass]}, source_groups, source_groups);
    }
}

}  // namespace renderer::rtxpt
