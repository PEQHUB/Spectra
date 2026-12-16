#pragma once

#include <array>
#include <cstdint>

#include <vulkan/vulkan.h>

namespace renderer::frame {

// The frame's TLAS builds, the slot's (world_rt_tlas.h, prepare_world_rt_tlas)
// and the particle sheets' own (world_rt_particles.h): each described on the
// host once its structure exists, for the frame's descriptors to name, and
// recorded later, together and with no barrier between them, each with its
// own storage and scratch. RTXPT's real-time frame records them beside the
// sky's map, whose rays read neither (world_rt_frame_graph.h); a frame that
// does not records them alone before any pass reads them. A frame that adds
// a build must record it before it is submitted. Header-only: the frame graph
// records them without the TLAS's own sources.
struct WorldRtTlasBuilds {
    static constexpr std::uint32_t kCapacity = 2;
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build = nullptr;
    std::array<VkAccelerationStructureGeometryKHR, kCapacity> geometries{};
    // Each names its geometry when recorded.
    std::array<VkAccelerationStructureBuildGeometryInfoKHR, kCapacity> infos{};
    std::array<VkAccelerationStructureBuildRangeInfoKHR, kCapacity> ranges{};
    std::uint32_t count = 0;
    // The frame's command buffer holds them.
    bool recorded = false;
};

// What the builds' readers wait on: the rays and the compute passes that
// meet the structures.
inline constexpr VkMemoryBarrier2 kWorldRtTlasBuilt{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};

// Adds a TLAS build over `instances` instances; ignored past capacity or
// once recorded. The slot's TLAS is the frame's first.
inline void add_world_rt_tlas_build(
    WorldRtTlasBuilds& builds,
    const PFN_vkCmdBuildAccelerationStructuresKHR cmd_build,
    const VkAccelerationStructureGeometryKHR& geometry,
    const VkAccelerationStructureBuildGeometryInfoKHR& info,
    const std::uint32_t instances) noexcept {
    if (builds.recorded || builds.count >= WorldRtTlasBuilds::kCapacity) {
        return;
    }
    builds.cmd_build = cmd_build;
    builds.geometries[builds.count] = geometry;
    builds.infos[builds.count] = info;
    builds.infos[builds.count].pGeometries = nullptr;
    builds.ranges[builds.count] = VkAccelerationStructureBuildRangeInfoKHR{instances, 0, 0, 0};
    ++builds.count;
}

// Builds added and not yet recorded.
inline bool world_rt_tlas_builds_pending(const WorldRtTlasBuilds& builds) noexcept {
    return !builds.recorded && builds.count > 0 && builds.cmd_build != nullptr;
}

// Records the pending builds, without a barrier: the caller joins
// kWorldRtTlasBuilt to the barrier that ends the work they run beside.
inline void record_world_rt_tlas_builds_beside(WorldRtTlasBuilds& builds, const VkCommandBuffer cmd) noexcept {
    if (!world_rt_tlas_builds_pending(builds) || cmd == VK_NULL_HANDLE) {
        return;
    }
    // Each in a call of its own, the call it had where it was described. The
    // instance writes are host-coherent and made visible by the submit; the
    // slot's previous trace finished before acquire returned, and the BLASes
    // the instances name were built behind barriers that hold every later
    // build.
    for (std::uint32_t index = 0; index < builds.count; ++index) {
        VkAccelerationStructureBuildGeometryInfoKHR info = builds.infos[index];
        info.pGeometries = &builds.geometries[index];
        const VkAccelerationStructureBuildRangeInfoKHR* const range = &builds.ranges[index];
        builds.cmd_build(cmd, 1, &info, &range);
    }
    builds.recorded = true;
}

// Records the pending builds alone, with kWorldRtTlasBuilt after them.
inline void record_world_rt_tlas_builds(WorldRtTlasBuilds& builds, const VkCommandBuffer cmd) noexcept {
    if (!world_rt_tlas_builds_pending(builds) || cmd == VK_NULL_HANDLE) {
        return;
    }
    record_world_rt_tlas_builds_beside(builds, cmd);
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &kWorldRtTlasBuilt;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

}  // namespace renderer::frame
