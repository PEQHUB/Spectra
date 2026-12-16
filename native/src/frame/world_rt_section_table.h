#pragma once

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "world_rt_scene_selection.h"
#include "world_rt_tlas.h"

namespace renderer::frame {

// The section table: row i holds the hit-record addresses of the TLAS
// instance whose custom index is i (shaders/world_rt_hit_data.glsl). There is
// one host-visible table per frame submit slot. A frame writes only the rows
// that changed since the slot's previous frame, after that frame retired, and
// the rows of the frame's own instances. Rows no instance uses are
// never read.
struct WorldRtSectionTable {
    renderer::device::BufferResource buffer{};
    std::uint32_t row_capacity = 0;
    // Bumped whenever the buffer is replaced; handles alone are not identity.
    std::uint64_t generation = 0;
    // The selection revision the rows hold.
    std::uint64_t revision = 0;
    // The selection's change lists, kept so a frame allocates nothing.
    std::vector<std::uint32_t> changed_rows;
    std::vector<std::uint32_t> changed_positions;
};

struct WorldRtSectionTableWrite {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    VkDeviceSize range = 0;
    std::uint64_t generation = 0;
    std::uint32_t rows_written = 0;
};

// `frame` holds the rows of the frame's own instances, at their custom
// indices.
WorldRtSectionTableWrite write_world_rt_section_table(
    renderer::device::GpuRuntimeContext& runtime,
    WorldRtSectionTable& table,
    const WorldRtSceneSelection& selection,
    const WorldRtFrameInstances& frame,
    std::uint64_t& next_generation);

void destroy_world_rt_section_table(
    renderer::device::GpuRuntimeContext& runtime,
    WorldRtSectionTable& table);

}  // namespace renderer::frame
