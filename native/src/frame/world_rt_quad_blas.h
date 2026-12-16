#pragma once

#include <array>
#include <cstdint>

#include <vulkan/vulkan.h>

#include "../scene/section_hit_blob.h"
#include "world_rt_frame_textures.h"
#include "world_rt_tlas.h"

namespace renderer::frame {

// One kind of the camera frame's quads as one BLAS (its entities, its
// particles): two triangles per quad (012, 023), float3 vertices without an
// index buffer, so the primitive index is the quad index the hit shaders
// read; then, at that quad index, its material, its corner uvs and, where the
// kind keeps them, extra records. Each frame-submit slot owns one, made once
// for the kind's quad capacity, so a frame only copies and builds the quads
// it traces.
struct WorldRtQuadBlasLayout {
    // Bytes from the geometry's start; positions are first.
    VkDeviceSize materials = 0;
    VkDeviceSize uvs = 0;
    VkDeviceSize extras = 0;
    VkDeviceSize bytes = 0;
};

struct WorldRtQuadBlas {
    std::uint32_t capacity = 0;
    WorldRtQuadBlasLayout layout{};
    device::BufferResource staging{};
    device::BufferResource geometry{};
    VkDeviceAddress geometry_address = 0;
    device::BufferResource blas_storage{};
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkDeviceAddress blas_address = 0;
    device::BufferResource scratch{};
    VkDeviceAddress scratch_address = 0;
};

// Two triangles per quad, three float3 vertices each.
inline constexpr VkDeviceSize kWorldRtQuadPositionBytes = 6u * 3u * sizeof(float);

WorldRtQuadBlasLayout world_rt_quad_blas_layout(std::uint32_t capacity, VkDeviceSize extra_bytes_per_quad);

// Makes the BLAS and its buffers for `capacity` quads. Throws as
// create_buffer does; a part made before is destroyed.
void create_world_rt_quad_blas(
    const WorldRtTlasDevice& device,
    WorldRtQuadBlas& blas,
    std::uint32_t capacity,
    VkDeviceSize extra_bytes_per_quad);

void destroy_world_rt_quad_blas(const WorldRtTlasDevice& device, WorldRtQuadBlas& blas);

// The host-visible memory the frame writes its quads into, in the layout:
// the geometry itself where it lies in video memory the host writes
// (resizable BAR), else its staging. Written only, in order: video memory
// the host writes is write-combined, slow to read back.
std::uint8_t* world_rt_quad_blas_staging(const WorldRtQuadBlas& blas);

// The frame's quad BLASes (its entities', its hands', its particles' two
// kinds), each over the first `quads` quads staged in it, built together.
// RTXPT's real-time frame records them beside the cloud map, whose rays read
// none of them (world_rt_frame_graph.h); a frame that does not records them
// alone before the TLAS builds read them. Header-only recording: the frame
// graph records them without world_rt_quad_blas.cpp.
struct WorldRtQuadBlasBuilds {
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build = nullptr;
    std::array<WorldRtQuadBlas*, 4> blases{};
    std::array<std::uint32_t, 4> quads{};
    std::uint32_t count = 0;
    bool recorded = false;
};

// What the quad BLAS builds wait on after staging copies (non-ReBAR hosts).
inline constexpr VkMemoryBarrier2 kWorldRtQuadBlasCopied{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};

// What the TLAS builds and rays wait on after the quad BLAS builds finish.
inline constexpr VkMemoryBarrier2 kWorldRtQuadBlasBuilt{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};

// Adds one to the frame's builds; ignored past capacity or empty.
void add_world_rt_quad_blas_build(WorldRtQuadBlasBuilds& builds, WorldRtQuadBlas& blas, std::uint32_t quads);

inline bool world_rt_quad_blas_builds_pending(const WorldRtQuadBlasBuilds& builds) noexcept {
    return !builds.recorded && builds.count > 0 && builds.cmd_build != nullptr;
}

inline void describe_world_rt_quad_blas(
    VkAccelerationStructureGeometryKHR& geometry,
    VkAccelerationStructureBuildGeometryInfoKHR& info,
    const VkDeviceAddress vertices,
    const std::uint32_t quads) noexcept {
    geometry = {};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    // Cutout and translucent quads need the any-hit; one geometry keeps the
    // primitive index the quad index the hit shaders read.
    geometry.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    VkAccelerationStructureGeometryTrianglesDataKHR& triangles = geometry.geometry.triangles;
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexData.deviceAddress = vertices;
    triangles.vertexStride = sizeof(float) * 3;
    triangles.maxVertex = quads * 6u - 1u;
    triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
    info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    // Built anew every frame for few quads: the build's speed over the trace's.
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geometry;
}

// Records any staging-to-geometry copies (non-ReBAR hosts), without a barrier;
// returns true when any copy was recorded so the caller can join
// kWorldRtQuadBlasCopied into the barrier before the builds.
inline bool record_world_rt_quad_blas_copies(
    const WorldRtQuadBlasBuilds& builds,
    const VkCommandBuffer cmd) noexcept {
    if (!world_rt_quad_blas_builds_pending(builds) || cmd == VK_NULL_HANDLE) {
        return false;
    }
    bool copied_any = false;
    for (std::uint32_t i = 0; i < builds.count; ++i) {
        const WorldRtQuadBlas& blas = *builds.blases[i];
        const std::uint32_t quads = builds.quads[i];
        if (blas.staging.buffer == VK_NULL_HANDLE || blas.capacity == 0) {
            continue;
        }
        copied_any = true;
        const WorldRtQuadBlasLayout& layout = blas.layout;
        const VkDeviceSize mat_bytes = (layout.uvs - layout.materials) / blas.capacity;
        const VkDeviceSize uv_bytes = (layout.extras - layout.uvs) / blas.capacity;
        const VkDeviceSize extra_bytes = (layout.bytes - layout.extras) / blas.capacity;
        VkBufferCopy copies[4] = {
            {0, 0, quads * kWorldRtQuadPositionBytes},
            {layout.materials, layout.materials, quads * mat_bytes},
            {layout.uvs, layout.uvs, quads * uv_bytes},
            {layout.extras, layout.extras, quads * extra_bytes}};
        vkCmdCopyBuffer(cmd, blas.staging.buffer, blas.geometry.buffer, extra_bytes > 0 ? 4u : 3u, copies);
    }
    return copied_any;
}

// Records the pending BLAS builds in one call, without a trailing barrier: the
// caller joins kWorldRtQuadBlasBuilt to the barrier that ends the work they
// run beside.
inline void record_world_rt_quad_blas_builds_beside(
    WorldRtQuadBlasBuilds& builds,
    const VkCommandBuffer cmd) noexcept {
    if (!world_rt_quad_blas_builds_pending(builds) || cmd == VK_NULL_HANDLE) {
        return;
    }
    constexpr std::size_t kBuilds = std::tuple_size_v<decltype(builds.blases)>;
    std::array<VkAccelerationStructureGeometryKHR, kBuilds> geometries{};
    std::array<VkAccelerationStructureBuildGeometryInfoKHR, kBuilds> infos{};
    std::array<VkAccelerationStructureBuildRangeInfoKHR, kBuilds> ranges{};
    std::array<const VkAccelerationStructureBuildRangeInfoKHR*, kBuilds> range_pointers{};
    for (std::uint32_t i = 0; i < builds.count; ++i) {
        const WorldRtQuadBlas& blas = *builds.blases[i];
        describe_world_rt_quad_blas(geometries[i], infos[i], blas.geometry_address, builds.quads[i]);
        infos[i].dstAccelerationStructure = blas.blas;
        infos[i].scratchData.deviceAddress = blas.scratch_address;
        ranges[i].primitiveCount = builds.quads[i] * 2u;
        range_pointers[i] = &ranges[i];
    }
    builds.cmd_build(cmd, builds.count, infos.data(), range_pointers.data());
    builds.recorded = true;
}

// Records the pending copies and BLAS builds alone, with their own barriers.
inline void record_world_rt_quad_blas_builds(
    WorldRtQuadBlasBuilds& builds,
    const VkCommandBuffer cmd) noexcept {
    if (!world_rt_quad_blas_builds_pending(builds) || cmd == VK_NULL_HANDLE) {
        return;
    }
    if (record_world_rt_quad_blas_copies(builds, cmd)) {
        VkDependencyInfo copied{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        copied.memoryBarrierCount = 1;
        copied.pMemoryBarriers = &kWorldRtQuadBlasCopied;
        vkCmdPipelineBarrier2(cmd, &copied);
    }
    record_world_rt_quad_blas_builds_beside(builds, cmd);
    VkDependencyInfo built{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    built.memoryBarrierCount = 1;
    built.pMemoryBarriers = &kWorldRtQuadBlasBuilt;
    vkCmdPipelineBarrier2(cmd, &built);
}

// The built BLAS as a TLAS instance translated to `origin`, traced from both
// sides, visible to the rays whose cull mask meets `mask`.
VkAccelerationStructureInstanceKHR world_rt_quad_blas_instance(
    const WorldRtQuadBlas& blas,
    const std::int32_t origin[3],
    std::uint32_t custom_index,
    std::uint8_t mask);

// Its hit row: the quads' records and the textures' pool.
scene::GpuSectionHitEntry world_rt_quad_blas_row(
    const WorldRtQuadBlas& blas,
    std::uint32_t quads,
    const WorldRtFrameTexturePool& pool);

}  // namespace renderer::frame
