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

#include "rtxpt/water_wave_field.h"

#include "device/gpu_allocator.h"
#include "rtxpt_spv.hpp"

#include <donut/core/math/math.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

using namespace donut::math;
#include "minecraft_water_waves.h"

namespace renderer::rtxpt {
namespace {

static_assert(WATER_WAVE_CASCADES == frame::kWaterWaveCascades, "the shaders make the host's cascades");
static_assert(WATER_WAVE_SIZE == frame::kWaterWaveSize, "the shaders' tiles are the host's");
static_assert(WATER_WAVE_SIZE == 1u << WATER_WAVE_LOG_SIZE && WATER_WAVE_LEVELS == WATER_WAVE_LOG_SIZE + 1,
    "a tile's side is a power of two, halved to 1");
static_assert(WATER_WAVE_SIZE == 512u && WATER_WAVE_LEVELS == 10u,
    "compute mip reduction assumes 512x512 (levels 0..9)");
static_assert(WATER_WAVE_GROUP * 2 == WATER_WAVE_SIZE, "a transform's thread takes one butterfly a stage");
static_assert(sizeof(WaterWaveCascade) == 32, "the parameters' buffer strides a cascade by 32 bytes");

constexpr std::uint32_t kTexels = WATER_WAVE_SIZE * WATER_WAVE_SIZE;
// Both frames' layers.
constexpr std::uint32_t kLayers = 2 * WATER_WAVE_LAYERS;
constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
// The image's 64 bits a texel read as four 16-bit unsigned integers, the
// format the texels pass stores the halves it rounds through
// (minecraft_water_waves.hlsl, g_Texels). In the Vulkan specification, views
// of compatible formats map texels to the same memory and only read the bits
// otherwise ("Image Views"), and an integer store keeps every value the
// format holds ("Texel Output Format Conversion"), where a half float store
// would be the device's own rounding.
constexpr VkFormat kTexelFormat = VK_FORMAT_R16G16B16A16_UINT;

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult " + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

uint2 words(const VkDeviceAddress address) {
    return uint2(static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32));
}

void barrier(const VkCommandBuffer cmd, const VkPipelineStageFlags source, const VkAccessFlags source_access,
    const VkPipelineStageFlags target, const VkAccessFlags target_access) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = source_access;
    memory.dstAccessMask = target_access;
    vkCmdPipelineBarrier(cmd, source, target, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

VkPipeline make_pipeline(const VkDevice device, const VkPipelineLayout layout, const std::uint8_t* code,
    const std::size_t size, const char* entry) {
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = size;
    module_info.pCode = reinterpret_cast<const std::uint32_t*>(code);
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device, &module_info, nullptr, &module), "vkCreateShaderModule water waves");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = entry;
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult created = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    vkDestroyShaderModule(device, module, nullptr);
    check(created, entry);
    return pipeline;
}

double positive_modulo(const double value, const double period) {
    const double rest = std::fmod(value, period);
    return rest < 0.0 ? rest + period : rest;
}

}  // namespace

bool WaterWaveField::create(device::GpuRuntimeContext runtime, const float anisotropy, std::string& error) {
    destroy(runtime);
    if (runtime.device == VK_NULL_HANDLE || runtime.allocator == nullptr) {
        error = "inputs-missing";
        return false;
    }
    const char* step = "pipelines";
    try {
        // The texels and mip passes' binding: all mip levels of this frame's
        // layers (mip_views_).
        VkDescriptorSetLayoutBinding texels{};
        texels.binding = 0;
        texels.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        texels.descriptorCount = WATER_WAVE_LEVELS;
        texels.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo set_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_layout.bindingCount = 1;
        set_layout.pBindings = &texels;
        check(vkCreateDescriptorSetLayout(runtime.device, &set_layout, nullptr, &set_layout_),
            "vkCreateDescriptorSetLayout water waves");
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(WaterWavesPush);
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set_layout_;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(runtime.device, &layout_info, nullptr, &layout_), "vkCreatePipelineLayout water waves");
        spectrum_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterWavesSpectrum,
            rtxpt_shaders::MinecraftWaterWavesSpectrum_size, "WaterWavesSpectrum");
        rows_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterWavesRows,
            rtxpt_shaders::MinecraftWaterWavesRows_size, "WaterWavesRows");
        columns_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterWavesColumns,
            rtxpt_shaders::MinecraftWaterWavesColumns_size, "WaterWavesColumns");
        texels_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterWavesTexels,
            rtxpt_shaders::MinecraftWaterWavesTexels_size, "WaterWavesTexels");
        mips_1_to_5_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterWavesMips1To5,
            rtxpt_shaders::MinecraftWaterWavesMips1To5_size, "WaterWavesMips1To5");
        mips_6_to_9_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterWavesMips6To9,
            rtxpt_shaders::MinecraftWaterWavesMips6To9_size, "WaterWavesMips6To9");

        step = "sampler";
        // Linear over every level, the slopes' means and their squares
        // filtered as LEAN mapping takes them, anisotropic along the view as
        // far as the device goes (16 samples): a pixel's footprint on the
        // water is 1/c times as long along the view as across it.
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = VK_FILTER_LINEAR;
        sampler.minFilter = VK_FILTER_LINEAR;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.anisotropyEnable = anisotropy > 1.0f ? VK_TRUE : VK_FALSE;
        sampler.maxAnisotropy = anisotropy > 1.0f ? anisotropy : 1.0f;
        sampler.maxLod = VK_LOD_CLAMP_NONE;
        check(vkCreateSampler(runtime.device, &sampler, nullptr, &sampler_), "vkCreateSampler water waves");

        step = "buffers";
        constexpr VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        field_ = device::create_buffer(runtime, VkDeviceSize{WATER_WAVE_CASCADES} * kTexels * 16, storage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, device::GpuMemoryPool::general, 16);
        parameters_ = device::create_buffer(runtime, VkDeviceSize{WATER_WAVE_CASCADES} * sizeof(WaterWaveCascade),
            storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::general, 16);
        for (device::BufferResource& heights : heights_) {
            heights = device::create_buffer(runtime, VkDeviceSize{kTexels} * 4, storage,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, device::GpuMemoryPool::general, 16);
        }

        step = "image";
        // Its views' formats, and no others: a driver that knows them can
        // keep the image as fast to read as with one format, where a mutable
        // format alone may cost it its compression (VK_KHR_image_format_list,
        // core in Vulkan 1.2).
        const std::array<VkFormat, 2> formats{kFormat, kTexelFormat};
        VkImageFormatListCreateInfo format_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        format_list.viewFormatCount = static_cast<std::uint32_t>(formats.size());
        format_list.pViewFormats = formats.data();
        VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        image.pNext = &format_list;
        image.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = kFormat;
        image.extent = VkExtent3D{WATER_WAVE_SIZE, WATER_WAVE_SIZE, 1};
        image.mipLevels = WATER_WAVE_LEVELS;
        image.arrayLayers = kLayers;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        image_ = runtime.allocator->create_image(image);
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = image_.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        view.format = kFormat;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view.subresourceRange.levelCount = WATER_WAVE_LEVELS;
        view.subresourceRange.layerCount = kLayers;
        check(vkCreateImageView(runtime.device, &view, nullptr, &image_.view), "vkCreateImageView water waves");
        view.format = kTexelFormat;
        view.subresourceRange.levelCount = 1;
        view.subresourceRange.layerCount = WATER_WAVE_LAYERS;
        for (std::uint32_t set = 0; set < 2; ++set) {
            view.subresourceRange.baseArrayLayer = set * WATER_WAVE_LAYERS;
            for (std::uint32_t level = 0; level < WATER_WAVE_LEVELS; ++level) {
                view.subresourceRange.baseMipLevel = level;
                check(vkCreateImageView(runtime.device, &view, nullptr, &mip_views_[set][level]),
                    "vkCreateImageView water wave mips");
            }
        }

        step = "descriptors";
        const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u * WATER_WAVE_LEVELS};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 2;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &pool_size;
        check(vkCreateDescriptorPool(runtime.device, &pool, nullptr, &pool_), "vkCreateDescriptorPool water waves");
        const std::array<VkDescriptorSetLayout, 2> set_layouts{set_layout_, set_layout_};
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = pool_;
        allocate.descriptorSetCount = static_cast<std::uint32_t>(set_layouts.size());
        allocate.pSetLayouts = set_layouts.data();
        check(vkAllocateDescriptorSets(runtime.device, &allocate, texel_sets_), "vkAllocateDescriptorSets water waves");
        std::array<std::array<VkDescriptorImageInfo, WATER_WAVE_LEVELS>, 2> images{};
        std::array<VkWriteDescriptorSet, 2> writes{};
        for (std::uint32_t set = 0; set < 2; ++set) {
            for (std::uint32_t level = 0; level < WATER_WAVE_LEVELS; ++level) {
                images[set][level] = VkDescriptorImageInfo{VK_NULL_HANDLE, mip_views_[set][level], VK_IMAGE_LAYOUT_GENERAL};
            }
            writes[set] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[set].dstSet = texel_sets_[set];
            writes[set].descriptorCount = WATER_WAVE_LEVELS;
            writes[set].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[set].pImageInfo = images[set].data();
        }
        vkUpdateDescriptorSets(runtime.device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception& e) {
        error = std::string(step) + ": " + e.what();
        destroy(runtime);
        return false;
    }
    return true;
}

void WaterWaveField::destroy(device::GpuRuntimeContext runtime) {
    if (runtime.device != VK_NULL_HANDLE) {
        for (VkPipeline* pipeline : {&spectrum_, &rows_, &columns_, &texels_, &mips_1_to_5_, &mips_6_to_9_}) {
            if (*pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(runtime.device, *pipeline, nullptr);
            }
        }
        if (layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(runtime.device, layout_, nullptr);
        }
        // Destroying the pool frees its sets.
        if (pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(runtime.device, pool_, nullptr);
        }
        if (set_layout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(runtime.device, set_layout_, nullptr);
        }
        if (sampler_ != VK_NULL_HANDLE) {
            vkDestroySampler(runtime.device, sampler_, nullptr);
        }
        for (auto& views : mip_views_) {
            for (const VkImageView view : views) {
                if (view != VK_NULL_HANDLE) {
                    vkDestroyImageView(runtime.device, view, nullptr);
                }
            }
        }
    }
    if (image_.image != VK_NULL_HANDLE) {
        device::destroy_image(runtime, image_);
    }
    for (device::BufferResource* buffer : {&field_, &parameters_, &heights_[0], &heights_[1]}) {
        if (buffer->buffer != VK_NULL_HANDLE) {
            device::destroy_buffer(runtime, *buffer);
        }
    }
    abandon();
}

void WaterWaveField::abandon() {
    layout_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    texel_sets_[0] = texel_sets_[1] = VK_NULL_HANDLE;
    spectrum_ = rows_ = columns_ = texels_ = mips_1_to_5_ = mips_6_to_9_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    for (device::BufferResource* buffer : {&field_, &parameters_, &heights_[0], &heights_[1]}) {
        *buffer = {};
    }
    for (auto& views : mip_views_) {
        for (VkImageView& view : views) {
            view = VK_NULL_HANDLE;
        }
    }
    image_ = {};
    image_ready_ = false;
    last_ = 0;
    made_ = false;
    gust_shift_[0] = gust_shift_[1] = 0.0;
}

bool WaterWaveField::ready() const {
    return texels_ != VK_NULL_HANDLE && mips_1_to_5_ != VK_NULL_HANDLE && mips_6_to_9_ != VK_NULL_HANDLE
        && image_.view != VK_NULL_HANDLE && sampler_ != VK_NULL_HANDLE;
}

WaterWaveView WaterWaveField::record(device::GpuRuntimeContext runtime, const VkCommandBuffer cmd,
    const frame::WaterWaves& waves, const float step) {
    if (!ready() || cmd == VK_NULL_HANDLE || !(waves.gain > 0.0f)) {
        // The next field starts afresh: its frame before is not this one's.
        made_ = false;
        return {};
    }
    const std::uint32_t set = made_ ? 1u - last_ : 0u;
    const std::uint32_t before = made_ ? last_ : set;

    // The gusts drift downwind with the wind's heading at the moment, so a
    // turn of the wind never throws them.
    const double drift = frame::kWaterGustDrift * std::clamp(std::isfinite(step) ? static_cast<double>(step) : 0.0, 0.0, 0.25);
    gust_shift_[0] = positive_modulo(gust_shift_[0] + drift * std::cos(waves.heading), frame::kWaterGustTile);
    gust_shift_[1] = positive_modulo(gust_shift_[1] + drift * std::sin(waves.heading), frame::kWaterGustTile);

    // The earlier frames' rays and passes read the layers and heights this
    // frame replaces before it does.
    barrier(cmd,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
            | VK_ACCESS_TRANSFER_WRITE_BIT);
    if (!image_ready_) {
        // Before the texels pass's stores, the first level's first writes,
        // and the blits', the other levels'.
        VkImageMemoryBarrier layout{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        layout.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        layout.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        layout.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        layout.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layout.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layout.image = image_.image;
        layout.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, WATER_WAVE_LEVELS, 0, kLayers};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
            &layout);
        image_ready_ = true;
    }

    std::array<WaterWaveCascade, WATER_WAVE_CASCADES> cascades{};
    for (std::uint32_t c = 0; c < WATER_WAVE_CASCADES; ++c) {
        const frame::WaterWaveShape& shape = frame::kWaterWaveShapes[c];
        // The wind's heading in the tile's axes.
        const double heading = static_cast<double>(waves.heading) - shape.turn;
        cascades[c].shape = float4(static_cast<float>(shape.tile), static_cast<float>(shape.shortest),
            static_cast<float>(shape.longest), waves.gain);
        cascades[c].motion = float4(static_cast<float>(shape.time_scale), static_cast<float>(std::cos(heading)),
            static_cast<float>(std::sin(heading)), 0.0f);
    }
    vkCmdUpdateBuffer(cmd, parameters_.buffer, 0, sizeof(cascades), cascades.data());
    barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT);

    WaterWavesPush push{};
    const uint2 field = words(device::buffer_address(runtime, field_));
    const uint2 heights = words(device::buffer_address(runtime, heights_[set]));
    const uint2 parameters = words(device::buffer_address(runtime, parameters_));
    push.buffers = uint4(field.x, field.y, 0u, 0u);
    push.heights = uint4(heights.x, heights.y, parameters.x, parameters.y);
    push.clock = uint4(waves.whole_seconds, 0u, 0u, 0u);
    push.wind = float4(waves.wind, waves.second_fraction, static_cast<float>(frame::kWaterGustTile), 0.0f);
    const auto dispatch = [&](const VkPipeline pipeline, const std::uint32_t groups_x, const std::uint32_t groups_y,
                              const std::uint32_t layers) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groups_x, groups_y, layers);
    };
    const auto compute_barrier = [&]() {
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    };
    dispatch(spectrum_, kTexels / WATER_WAVE_GROUP, 1u, WATER_WAVE_CASCADES);
    compute_barrier();
    dispatch(rows_, WATER_WAVE_SIZE, 1u, WATER_WAVE_CASCADES);
    compute_barrier();
    dispatch(columns_, WATER_WAVE_SIZE, 1u, WATER_WAVE_CASCADES);
    compute_barrier();
    // The texels into this frame's layers' first level, then levels 1..9 in
    // two compute reductions (replacing nine serial blits).
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &texel_sets_[set], 0, nullptr);
    dispatch(texels_, kTexels / WATER_WAVE_GROUP, 1u, WATER_WAVE_LAYERS);
    compute_barrier();
    dispatch(mips_1_to_5_, WATER_WAVE_SIZE / 32u, WATER_WAVE_SIZE / 32u, WATER_WAVE_LAYERS);
    compute_barrier();
    dispatch(mips_6_to_9_, 1u, 1u, WATER_WAVE_LAYERS);
    barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_SHADER_READ_BIT);

    const std::uint32_t first = set * WATER_WAVE_LAYERS;

    WaterWaveView view;
    view.present = true;
    view.image = image_.view;
    view.sampler = sampler_;
    view.layer = first;
    view.layer_before = before * WATER_WAVE_LAYERS;
    view.heights = device::buffer_address(runtime, heights_[set]);
    view.heights_before = device::buffer_address(runtime, heights_[before]);
    view.gust_shift[0] = static_cast<float>(gust_shift_[0]);
    view.gust_shift[1] = static_cast<float>(gust_shift_[1]);
    last_ = set;
    made_ = true;
    return view;
}

}  // namespace renderer::rtxpt
