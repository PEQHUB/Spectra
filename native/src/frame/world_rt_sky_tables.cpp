#include "world_rt_sky_tables.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "../sky/prague_sky_gpu.h"
#include "world_rt_spv.hpp"

namespace renderer::frame {
namespace {

constexpr std::uint32_t kGroupSize = 64;

// std430 mirror of SkyTablesPush in shaders/world_rt_sky_tables.comp.
struct SkyTablesPush {
    std::uint32_t dataset[2]{};
    std::uint32_t tables[2]{};
    std::uint32_t blocks[sky::kPragueSkyTables]{};
    // Sun breaks, zenith breaks, where a block's zenith rows start, and the
    // tables to make, one bit each.
    std::uint32_t shape[4]{};
};

static_assert(sizeof(SkyTablesPush) == 64, "sky tables push constants changed");

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

}  // namespace

void create_world_rt_sky_tables(device::GpuRuntimeContext& runtime, WorldRtSkyTablesPass& pass) {
    destroy_world_rt_sky_tables(runtime, pass);
    try {
        VkShaderModuleCreateInfo module{};
        module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        module.codeSize = renderer_shaders::world_rt_sky_tables_comp_size;
        module.pCode = reinterpret_cast<const std::uint32_t*>(renderer_shaders::world_rt_sky_tables_comp);
        check(vkCreateShaderModule(runtime.device, &module, nullptr, &pass.module),
            "vkCreateShaderModule world_rt_sky_tables");
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(SkyTablesPush);
        VkPipelineLayoutCreateInfo layout{};
        layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(runtime.device, &layout, nullptr, &pass.layout),
            "vkCreatePipelineLayout world_rt_sky_tables");
        VkComputePipelineCreateInfo pipeline{};
        pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = pass.module;
        pipeline.stage.pName = "main";
        pipeline.layout = pass.layout;
        check(vkCreateComputePipelines(runtime.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pass.pipeline),
            "vkCreateComputePipelines world_rt_sky_tables");
    } catch (...) {
        destroy_world_rt_sky_tables(runtime, pass);
        throw;
    }
}

void destroy_world_rt_sky_tables(device::GpuRuntimeContext& runtime, WorldRtSkyTablesPass& pass) {
    if (runtime.device != VK_NULL_HANDLE) {
        if (pass.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(runtime.device, pass.pipeline, nullptr);
        }
        if (pass.layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(runtime.device, pass.layout, nullptr);
        }
        if (pass.module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(runtime.device, pass.module, nullptr);
        }
    }
    pass = {};
}

void record_world_rt_sky_tables(
    WorldRtSkyTablesPass& pass,
    const VkCommandBuffer cmd,
    const WorldRtSkyGpuData& sky) {
    pass.has_pending = false;
    if (pass.pipeline == VK_NULL_HANDLE || !(sky.background[3] > 0.5f)
        || (sky.prague_tables[0] == 0 && sky.prague_tables[1] == 0)) {
        return;
    }
    SkyTablesPush push{};
    push.dataset[0] = sky.prague[0];
    push.dataset[1] = sky.prague[1];
    push.tables[0] = sky.prague_tables[0];
    push.tables[1] = sky.prague_tables[1];
    std::uint32_t tables = 0;
    for (std::uint32_t k = 0; k < 4; ++k) {
        if (sky.sun_sky.weights[k] > 0.0f) {
            push.blocks[k] = sky.sun_sky.blocks[k];
            tables |= 1u << k;
        }
        if (sky.moon_sky.weights[k] > 0.0f) {
            push.blocks[4 + k] = sky.moon_sky.blocks[k];
            tables |= 1u << (4 + k);
        }
    }
    if (tables == 0) {
        return;
    }
    push.shape[0] = sky.prague[2];
    push.shape[1] = sky.prague[3];
    push.shape[2] = sky.prague_layout[1];

    const bool same_target = pass.committed.valid_mask != 0
        && pass.committed.dataset[0] == push.dataset[0]
        && pass.committed.dataset[1] == push.dataset[1]
        && pass.committed.tables[0] == push.tables[0]
        && pass.committed.tables[1] == push.tables[1]
        && pass.committed.shape[0] == push.shape[0]
        && pass.committed.shape[1] == push.shape[1]
        && pass.committed.shape[2] == push.shape[2];
    WorldRtSkyTablesCache next{};
    if (same_target) {
        next = pass.committed;
    } else {
        next.dataset[0] = push.dataset[0];
        next.dataset[1] = push.dataset[1];
        next.tables[0] = push.tables[0];
        next.tables[1] = push.tables[1];
        next.shape[0] = push.shape[0];
        next.shape[1] = push.shape[1];
        next.shape[2] = push.shape[2];
    }
    std::uint32_t dirty = 0;
    for (std::uint32_t k = 0; k < sky::kPragueSkyTables; ++k) {
        const std::uint32_t bit = 1u << k;
        if ((tables & bit) == 0) {
            continue;
        }
        if ((next.valid_mask & bit) == 0 || next.blocks[k] != push.blocks[k]) {
            dirty |= bit;
            next.blocks[k] = push.blocks[k];
            next.valid_mask |= bit;
        }
    }
    if (dirty == 0) {
        return;
    }
    push.shape[3] = dirty;
    const std::uint64_t entries = static_cast<std::uint64_t>(push.shape[0]) * push.shape[1]
        * static_cast<std::uint64_t>(sky::kPragueChannels);

    // The earlier frames' rays have read their tables before they change.
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
    vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, static_cast<std::uint32_t>((entries + kGroupSize - 1) / kGroupSize), sky::kPragueSkyTables, 1);
    VkMemoryBarrier written{};
    written.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    written.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        0, 1, &written, 0, nullptr, 0, nullptr);
    pass.pending = next;
    pass.has_pending = true;
}

void commit_world_rt_sky_tables(WorldRtSkyTablesPass& pass) noexcept {
    if (pass.has_pending) {
        pass.committed = pass.pending;
        pass.has_pending = false;
    }
}

void abort_world_rt_sky_tables(WorldRtSkyTablesPass& pass) noexcept {
    pass.has_pending = false;
}

}  // namespace renderer::frame
