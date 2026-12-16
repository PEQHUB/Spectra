#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "../scene/section_hit_blob.h"
#include "world_rt_scene_selection.h"
#include "world_rt_tlas_builds.h"

namespace renderer::frame {

struct WorldRtTlasDevice {
    device::GpuRuntimeContext runtime{};
    VkDeviceSize scratch_alignment = 0;
    PFN_vkCreateAccelerationStructureKHR create_acceleration_structure = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroy_acceleration_structure = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR get_build_sizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_acceleration_structures = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR get_acceleration_structure_address = nullptr;
};

// The camera frame's own instances, its entities, its hands, its particles and
// the water's surface (world_rt_entities.h, world_rt_particles.h,
// rtxpt/water_surface.h), each with its hit row at its custom index, placed
// after the selection's instances. `key` names the BLAS builds they
// reference: every frame that traces them builds them anew.
struct WorldRtFrameInstances {
    static constexpr std::uint32_t kCapacity = 5;
    std::array<VkAccelerationStructureInstanceKHR, kCapacity> instances{};
    std::array<scene::GpuSectionHitEntry, kCapacity> rows{};
    std::uint32_t count = 0;
    std::uint64_t key = 0;

    void add(const VkAccelerationStructureInstanceKHR& instance, const scene::GpuSectionHitEntry& row) noexcept {
        if (count < kCapacity) {
            instances[count] = instance;
            rows[count] = row;
            ++count;
        }
    }
};

// One frame-submit slot's TLAS. Its instance buffer persists: a frame writes
// only the instances that changed since the slot's previous frame, and the GPU
// rebuilds the TLAS from that buffer in place whenever the selection or the
// frame's own instances moved on. Everything here is touched only after acquire
// proved the slot's previous frame retired, so replaced allocations are
// destroyed at once.
struct WorldRtTlas {
    device::BufferResource instances{};
    std::uint32_t instance_capacity = 0;
    // The selection revision the instance buffer holds.
    std::uint64_t instances_revision = 0;
    device::BufferResource storage{};
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    // Instances the storage and the scratch were sized for.
    std::uint32_t storage_capacity = 0;
    VkDeviceSize build_scratch_size = 0;
    device::BufferResource scratch{};
    // Unique across slots; changes whenever the storage is replaced.
    std::uint64_t allocation_generation = 0;
    // The selection revision, instance count and frame instances' builds of
    // the last build a submitted frame ran; 0 when the storage holds none.
    std::uint64_t built_revision = 0;
    std::uint32_t built_count = 0;
    std::uint64_t built_frame_key = 0;
    // The build the slot's frame prepared, which its command buffer records;
    // it counts as built only once that frame is submitted.
    std::uint64_t recorded_revision = 0;
    std::uint32_t recorded_count = 0;
    std::uint64_t recorded_frame_key = 0;
    // The instance positions the frame's own instances were last written to.
    std::uint32_t frame_position = 0;
    std::uint32_t frame_count = 0;
    // The selection's change lists, kept so a frame allocates nothing.
    std::vector<std::uint32_t> changed_rows;
    std::vector<std::uint32_t> changed_positions;
};

struct WorldRtTlasRecord {
    bool built = false;
    std::uint32_t instances_written = 0;
    VkDeviceSize storage_bytes = 0;
    VkDeviceSize build_scratch_bytes = 0;
};

// Brings the slot's TLAS up to the selection and the frame's own instances:
// the changed instances are written, and when the selection's revision, the
// count or the frame instances' builds differ from the last submitted build,
// its storage is made ready and its build added to `builds`
// (world_rt_tlas_builds.h). There must be an instance.
WorldRtTlasRecord prepare_world_rt_tlas(
    const WorldRtTlasDevice& device,
    WorldRtTlas& tlas,
    const WorldRtSceneSelection& selection,
    const WorldRtFrameInstances& frame,
    WorldRtTlasBuilds& builds,
    std::uint64_t& next_allocation_generation);

// The frame that recorded the slot's build was submitted.
void commit_world_rt_tlas(WorldRtTlas& tlas) noexcept;

// The frame that recorded the slot's build will not be submitted.
void abort_world_rt_tlas(WorldRtTlas& tlas) noexcept;

// After the device is idle.
void destroy_world_rt_tlas(const WorldRtTlasDevice& device, WorldRtTlas& tlas);

}  // namespace renderer::frame
