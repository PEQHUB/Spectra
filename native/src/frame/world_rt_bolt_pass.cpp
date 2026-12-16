#include "world_rt_bolt_pass.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#include "world_rt_spv.hpp"

namespace renderer::frame {
namespace {

// A slot's buffer: the pieces, then the tiles, then the indices.
constexpr VkDeviceSize kSegmentBytes = kBoltMaxDrawSegments * sizeof(WorldRtBoltDrawSegment);
constexpr VkDeviceSize kTileBytes = kBoltMaxDrawTiles * sizeof(WorldRtBoltDrawTile);
constexpr VkDeviceSize kIndexBytes = kBoltMaxDrawIndices * sizeof(std::uint32_t);

// std430 mirror of Push in shaders/world_rt_bolt.comp.
struct WorldRtBoltPush {
    VkDeviceAddress segments = 0;
    VkDeviceAddress tiles = 0;
    VkDeviceAddress indices = 0;
    float jitter[2]{};
    float depth_scale[2]{};
    float unused[2]{};
    float colour[4]{};
};
static_assert(sizeof(WorldRtBoltPush) == 64, "world_rt_bolt.comp's push constants changed");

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

}  // namespace

void create_world_rt_bolt_pass(
    device::GpuRuntimeContext& runtime, WorldRtBoltPass& pass, const std::size_t slot_count) {
    destroy_world_rt_bolt_pass(runtime, pass);
    try {
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = renderer_shaders::world_rt_bolt_comp_size;
        module.pCode = reinterpret_cast<const std::uint32_t*>(renderer_shaders::world_rt_bolt_comp);
        check(vkCreateShaderModule(runtime.device, &module, nullptr, &pass.module), "vkCreateShaderModule bolt");
        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        for (std::uint32_t binding = 0; binding < bindings.size(); ++binding) {
            bindings[binding].binding = binding;
            bindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            bindings[binding].descriptorCount = 1;
            bindings[binding].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo set_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_layout.bindingCount = static_cast<std::uint32_t>(bindings.size());
        set_layout.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(runtime.device, &set_layout, nullptr, &pass.set_layout),
            "vkCreateDescriptorSetLayout bolt");
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(WorldRtBoltPush)};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &pass.set_layout;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(runtime.device, &layout, nullptr, &pass.layout), "vkCreatePipelineLayout bolt");
        VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = pass.module;
        pipeline.stage.pName = "main";
        pipeline.layout = pass.layout;
        check(vkCreateComputePipelines(runtime.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pass.pipeline),
            "vkCreateComputePipelines bolt");
        const VkDescriptorPoolSize pool_size{
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, static_cast<std::uint32_t>(2 * slot_count)};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = static_cast<std::uint32_t>(slot_count);
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &pool_size;
        check(vkCreateDescriptorPool(runtime.device, &pool, nullptr, &pass.pool), "vkCreateDescriptorPool bolt");
        pass.slots.assign(slot_count, {});
        for (WorldRtBoltPass::Slot& slot : pass.slots) {
            VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate.descriptorPool = pass.pool;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &pass.set_layout;
            check(vkAllocateDescriptorSets(runtime.device, &allocate, &slot.set), "vkAllocateDescriptorSets bolt");
            slot.buffer = device::create_buffer(runtime, kSegmentBytes + kTileBytes + kIndexBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            slot.address = device::buffer_address(runtime, slot.buffer);
        }
    } catch (...) {
        destroy_world_rt_bolt_pass(runtime, pass);
        throw;
    }
}

void destroy_world_rt_bolt_pass(device::GpuRuntimeContext& runtime, WorldRtBoltPass& pass) {
    if (runtime.device != VK_NULL_HANDLE) {
        for (WorldRtBoltPass::Slot& slot : pass.slots) {
            device::destroy_buffer(runtime, slot.buffer);
        }
        if (pass.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(runtime.device, pass.pipeline, nullptr);
        }
        if (pass.layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(runtime.device, pass.layout, nullptr);
        }
        // Destroying the pool frees its sets.
        if (pass.pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(runtime.device, pass.pool, nullptr);
        }
        if (pass.set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(runtime.device, pass.set_layout, nullptr);
        }
        if (pass.module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(runtime.device, pass.module, nullptr);
        }
    }
    pass = {};
}

bool record_world_rt_bolt(device::GpuRuntimeContext& runtime, WorldRtBoltPass& pass, const std::uint32_t slot_index,
    const VkCommandBuffer cmd, const WorldRtBoltPassInput& input) {
    const bool shown = std::any_of(input.strikes.begin(), input.strikes.end(),
        [](const WorldRtBoltStrike& strike) { return strike.steady || strike.brightness > 0.0f; });
    if (!shown || slot_index >= pass.slots.size() || input.target == VK_NULL_HANDLE || input.depth == VK_NULL_HANDLE) {
        return false;
    }
    world_rt_bolt_draw(input.view, input.strikes, input.intensity_per_metre, pass.draw);
    pass.dropped += pass.draw.dropped;
    if (pass.draw.tiles.empty()) {
        return false;
    }
    const WorldRtBoltPass::Slot& slot = pass.slots[slot_index];
    auto* const bytes = static_cast<std::uint8_t*>(slot.buffer.mapped);
    std::memcpy(bytes, pass.draw.segments.data(), pass.draw.segments.size() * sizeof(WorldRtBoltDrawSegment));
    std::memcpy(bytes + kSegmentBytes, pass.draw.tiles.data(), pass.draw.tiles.size() * sizeof(WorldRtBoltDrawTile));
    std::memcpy(
        bytes + kSegmentBytes + kTileBytes, pass.draw.indices.data(), pass.draw.indices.size() * sizeof(std::uint32_t));

    const std::array<VkDescriptorImageInfo, 2> images{
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.target, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.depth, VK_IMAGE_LAYOUT_GENERAL}};
    std::array<VkWriteDescriptorSet, 2> writes{};
    for (std::uint32_t binding = 0; binding < writes.size(); ++binding) {
        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[binding].dstSet = slot.set;
        writes[binding].dstBinding = binding;
        writes[binding].descriptorCount = 1;
        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[binding].pImageInfo = &images[binding];
    }
    vkUpdateDescriptorSets(runtime.device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);

    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);

    WorldRtBoltPush push{};
    push.segments = slot.address;
    push.tiles = slot.address + kSegmentBytes;
    push.indices = slot.address + kSegmentBytes + kTileBytes;
    push.jitter[0] = input.jitter[0];
    push.jitter[1] = input.jitter[1];
    push.depth_scale[0] = static_cast<float>(input.depth_extent.width) / static_cast<float>(input.view.width);
    push.depth_scale[1] = static_cast<float>(input.depth_extent.height) / static_cast<float>(input.view.height);
    std::copy(std::begin(input.colour), std::end(input.colour), std::begin(push.colour));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, 1, &slot.set, 0, nullptr);
    vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, static_cast<std::uint32_t>(pass.draw.tiles.size()), 1, 1);

    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    vkCmdPipelineBarrier2(cmd, &dependency);
    return true;
}

}  // namespace renderer::frame
