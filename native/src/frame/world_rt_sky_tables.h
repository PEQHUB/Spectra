#pragma once

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "../sky/prague_sky_gpu.h"
#include "world_rt_sky.h"

namespace renderer::frame {

// The Prague sky's tables (shaders/world_rt_sky_tables.comp): before its
// rays, each frame that shows the Prague sky makes, for the configuration
// blocks its sun's and moon's skies read, the sums those rays interpolate
// (shaders/world_rt_sky.glsl), in the buffer that came with the dataset
// (sky::PragueSkyGpu::tables): tables 0 to 3 for the sun's blocks, 4 to 7
// for the moon's. Making them costs the frame a few tens of microseconds; a
// ray then reads 4 sums per block and channel where the model's two rank-9
// functions took 36 values.
struct WorldRtSkyTablesCache {
    std::uint32_t dataset[2]{};
    std::uint32_t tables[2]{};
    std::uint32_t blocks[sky::kPragueSkyTables]{};
    std::uint32_t shape[3]{};
    std::uint32_t valid_mask = 0;
};

struct WorldRtSkyTablesPass {
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    WorldRtSkyTablesCache committed{};
    WorldRtSkyTablesCache pending{};
    bool has_pending = false;
};

// Throws where the pipeline cannot be made; not per frame.
void create_world_rt_sky_tables(device::GpuRuntimeContext& runtime, WorldRtSkyTablesPass& pass);

// After the device is idle.
void destroy_world_rt_sky_tables(device::GpuRuntimeContext& runtime, WorldRtSkyTablesPass& pass);

// Records any tables whose Prague configuration blocks changed since the last
// submitted frame, after earlier frames' rays read theirs and before this
// frame's: nothing where the sky does not evaluate the Prague model or the
// active blocks are already built in the buffer.
void record_world_rt_sky_tables(
    WorldRtSkyTablesPass& pass,
    VkCommandBuffer cmd,
    const WorldRtSkyGpuData& sky);

// Commits or discards the pending table update after the frame submits or aborts.
void commit_world_rt_sky_tables(WorldRtSkyTablesPass& pass) noexcept;
void abort_world_rt_sky_tables(WorldRtSkyTablesPass& pass) noexcept;

}  // namespace renderer::frame
