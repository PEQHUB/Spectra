#include "rtxpt/relief_surface.h"

#include "device/gpu_allocator.h"
#include "rtxpt_spv.hpp"

#include <donut/core/math/math.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>

using namespace donut::math;
#include "minecraft_relief_surface.h"

namespace renderer::rtxpt {
namespace {

static_assert(sizeof(ReliefSurfacePush) <= 128, "the push constants fit every device's minimum");
static_assert(RELIEF_HALO_BLOCKS <= 0xFFFFu, "a shell's control word names its halo block in 16 bits");
static_assert(RELIEF_BOX_BYTES == sizeof(VkAabbPositionsKHR), "a box is the AABB the BLAS reads");
static_assert(static_cast<std::uint32_t>(RtxptReliefFilter::pixelated) == RELIEF_MODE_PIXELATED
        && static_cast<std::uint32_t>(RtxptReliefFilter::smooth) == RELIEF_MODE_SMOOTH
        && static_cast<std::uint32_t>(RtxptReliefFilter::columns) == RELIEF_MODE_COLUMNS
        && static_cast<std::uint32_t>(RtxptReliefFilter::automatic) == RELIEF_FILTER_AUTO,
    "the setting's filters are the shaders' modes");

constexpr std::uint32_t kGroupSize = 64;

// What a stage's passes leave in the section's readback once they have run,
// so that the host knows the frame that recorded them was submitted.
constexpr std::uint32_t kMarker = 0x52454C46u;

// Sections classified a frame, and built a frame: in play, and while the
// world loader holds its screen, where no frame is shown and the view's
// carving is made before the player goes in. Each section in the making holds
// its halo (RELIEF_HALO_BYTES, 2 MB) for two frames to classify and two to
// build.
constexpr std::uint32_t kPlayClassifies = 16;
constexpr std::uint32_t kPlayBuilds = 16;
constexpr std::uint32_t kLoadingClassifies = 64;
constexpr std::uint32_t kLoadingBuilds = 64;
// A section with more quads than this is no section the mesher makes.
constexpr std::uint32_t kMaxQuads = 1u << 18;
// Waiting sections looked at a frame for the nearest, and the nearest kept.
constexpr std::size_t kSweepPerFrame = 4096;
constexpr std::size_t kMaxCandidates = 2 * kLoadingClassifies;
// Frames before a pass that found no memory is tried again.
constexpr std::uint64_t kRetryFrames = 30;

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
constexpr VkBufferUsageFlags kGeometry = kStorage | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
// The readback, which the host reads: cached host memory, whose reads are not
// the uncached reads of the write-combined memory the allocator gives a buffer
// the host only writes.
constexpr VkMemoryPropertyFlags kHostCached =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr VkMemoryPropertyFlags kHostVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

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
    check(vkCreateShaderModule(device, &module_info, nullptr, &module), "vkCreateShaderModule relief surface");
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

device::BufferResource make_buffer(device::GpuRuntimeContext& runtime, const VkDeviceSize size,
    const VkBufferUsageFlags usage, const device::GpuMemoryPool pool = device::GpuMemoryPool::general,
    const VkDeviceSize alignment = 16) {
    return device::create_buffer(
        runtime, std::max<VkDeviceSize>(size, 16), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, pool, alignment);
}

void retire_buffer(frame::FrameRetireBatch& retired, device::BufferResource& buffer) {
    if (buffer.buffer != VK_NULL_HANDLE) {
        retired.buffers.push_back(buffer);
    }
    buffer = {};
}

void destroy_buffer_now(device::GpuRuntimeContext& runtime, device::BufferResource& buffer) {
    if (buffer.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, buffer);
    }
    buffer = {};
}

// Whether a row holds what the passes read of a section's quads.
bool usable_row(const scene::GpuSectionHitEntry& row) {
    return row.materials != 0 && row.uvs != 0 && row.texture_records != 0 && row.positions_offset != 0
        && row.quad_count > 0 && static_cast<std::uint32_t>(row.quad_count) <= kMaxQuads;
}

// The 27 sections about a section, its own among them, a bit each
// (ReliefSurfacePush.shape.w).
constexpr std::uint32_t present_bit(const int dx, const int dy, const int dz) {
    return 1u << static_cast<std::uint32_t>((dy + 1) * 9 + (dz + 1) * 3 + (dx + 1));
}

// The device addresses a section's passes read and write, 0 for those a pass
// does not touch.
struct PassAddresses {
    VkDeviceAddress control = 0;
    VkDeviceAddress halo = 0;
    VkDeviceAddress records = 0;
    VkDeviceAddress flat = 0;
};

struct PushShape {
    std::uint32_t row = 0;
    std::uint32_t flags = 0;
    std::uint32_t present = 0;
    std::uint32_t shells = 0;
};

// Where the camera is for the faces too shallow to show (FaceShows): its
// cell and half a pixel of its picture (rad, as float bits; 0 carves every
// face).
struct PushView {
    int cell[3]{};
    std::uint32_t limit_bits = 0;
};

ReliefSurfacePush make_push(const scene::GpuSectionHitEntry& row, const PassAddresses& addresses,
    const PushShape& shape, const int (&origin)[3], const float depth, const RtxptReliefFilter filter,
    const bool from_normals, const PushView& view) {
    ReliefSurfacePush push{};
    const uint2 materials = words(row.materials);
    const uint2 uvs = words(row.uvs);
    push.records = uint4(materials.x, materials.y, uvs.x, uvs.y);
    // The section's flat positions are the buffer the hit records follow.
    const uint2 records = words(row.texture_records);
    const uint2 positions = words(row.materials - row.positions_offset);
    push.store = uint4(records.x, records.y, positions.x, positions.y);
    const uint2 control = words(addresses.control);
    const uint2 halo = words(addresses.halo);
    push.control = uint4(control.x, control.y, halo.x, halo.y);
    const uint2 mesh = words(addresses.records);
    push.mesh = uint4(mesh.x, mesh.y, shape.shells, 0u);
    const uint2 flat = words(addresses.flat);
    push.flat = uint4(flat.x, flat.y, 0u, 0u);
    push.shape = uint4(static_cast<std::uint32_t>(row.quad_count), shape.row, shape.flags, shape.present);
    push.origin = int4(origin[0], origin[1], origin[2], static_cast<int>(view.limit_bits));
    std::uint32_t cell = 0;
    for (int axis = 0; axis < 3; ++axis) {
        // A section is a cell: its origin is RELIEF_VIEW_CELL times its
        // coordinate.
        const int offset = std::clamp(view.cell[axis] - origin[axis] / RELIEF_VIEW_CELL, -127, 127);
        cell |= static_cast<std::uint32_t>(offset + 128) << (8 * axis);
    }
    push.params = uint4(
        std::bit_cast<std::uint32_t>(depth), static_cast<std::uint32_t>(filter), from_normals ? 1u : 0u, cell);
    return push;
}

struct BlasInputs {
    VkDeviceAddress flat = 0;
    VkDeviceAddress boxes = 0;
    std::uint32_t quads = 0;
    // What the section's own BLAS names its triangles' opacity by.
    const scene::SectionOpacityReference* opacity = nullptr;
    bool opaque = false;
    bool translucent = false;
};

VkAccelerationStructureBuildGeometryInfoKHR bottom_level(const VkAccelerationStructureGeometryKHR& geometry) {
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geometry;
    return info;
}

// The section's triangles: its own positions, the carved faces' NaN, as the
// section's own BLAS is (scene_async/scene_residency_proxy_batch_prepare.cpp):
// opaque when no triangle is left to the any-hit shader; otherwise not, a
// translucent section's triangles reported once, and each triangle's opacity
// the section's own, its micromap with it: the triangles are the section's
// in its order, and a carved face's, inactive, was opaque.
void describe_flat(VkAccelerationStructureGeometryKHR& flat,
    VkAccelerationStructureTrianglesOpacityMicromapEXT& opacity, const BlasInputs& inputs) {
    flat = {};
    flat.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    flat.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    flat.flags = inputs.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR
        : (inputs.translucent ? VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR : 0u);
    VkAccelerationStructureGeometryTrianglesDataKHR& triangles = flat.geometry.triangles;
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexStride = 12;
    triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
    triangles.vertexData.deviceAddress = inputs.flat;
    triangles.maxVertex = inputs.quads * 6u - 1u;
    if (!inputs.opaque && inputs.opacity != nullptr && inputs.opacity->indices != 0) {
        opacity = {};
        opacity.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT;
        opacity.indexType = VK_INDEX_TYPE_UINT32;
        opacity.indexBuffer.deviceAddress = inputs.opacity->indices;
        opacity.indexStride = sizeof(std::int32_t);
        opacity.micromap = inputs.opacity->micromap;
        opacity.usageCountsCount = inputs.opacity->usage_count;
        opacity.pUsageCounts = inputs.opacity->usage_count != 0 ? inputs.opacity->usage.data() : nullptr;
        triangles.pNext = &opacity;
    }
}

// The shells' boxes, opaque: only opaque blocks are carved.
void describe_boxes(VkAccelerationStructureGeometryKHR& boxes, const BlasInputs& inputs) {
    boxes = {};
    boxes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    boxes.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    boxes.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    boxes.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    boxes.geometry.aabbs.data.deviceAddress = inputs.boxes;
    boxes.geometry.aabbs.stride = RELIEF_BOX_BYTES;
}

}  // namespace

// One frame's passes of the surface: the texture store's set and what the
// passes read are made ready by the first.
struct ReliefSurface::Recording {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    bool begun = false;

    void begin() {
        if (begun) {
            return;
        }
        begun = true;
        // What the passes read, the textures and the section's records and
        // the earlier passes' words, was written by this frame's earlier
        // commands or an earlier frame's.
        barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    }

    void dispatch(const VkPipeline pipeline, const ReliefSurfacePush& push, const std::uint64_t threads) {
        const std::uint64_t groups = (threads + kGroupSize - 1) / kGroupSize;
        if (groups == 0) {
            return;
        }
        if (pipeline != bound) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            bound = pipeline;
        }
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, static_cast<std::uint32_t>(groups), 1, 1);
    }

    void compute_barrier() const {
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    void transfer_to_compute() const {
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    // Each job's control header copied to its readback with the stage's
    // marker word, once everything before them has run, for the host.
    void mark(const std::vector<const Work*>& works, const std::uint32_t word, const VkPipelineStageFlags after,
        const VkAccessFlags after_access) const {
        if (works.empty()) {
            return;
        }
        barrier(cmd, after, after_access, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy copy{};
        copy.size = VkDeviceSize{RELIEF_CONTROL_HEADER_WORDS} * sizeof(std::uint32_t);
        for (const Work* work : works) {
            vkCmdCopyBuffer(cmd, work->control.buffer, work->readback.buffer, 1, &copy);
        }
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT);
        for (const Work* work : works) {
            vkCmdFillBuffer(cmd, work->readback.buffer, VkDeviceSize{word} * sizeof(std::uint32_t),
                sizeof(std::uint32_t), kMarker);
        }
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
    }

    // The frame's classifications, then its builds, each stage's passes over
    // all of them between one pair of barriers: a section's passes touch its
    // own buffers alone, so no section waits on another's.
    struct Classification {
        const Work* work = nullptr;
        bool immediate = false;
        ReliefSurfacePush own{};
        std::uint32_t quads = 0;
        std::array<ReliefSurfacePush, 26> sources{};
        std::array<std::uint32_t, 26> source_quads{};
        std::size_t source_count = 0;
    };
    // A build's BLAS inputs stay where its infos point until it is recorded.
    struct Build {
        const Work* work = nullptr;
        ReliefSurfacePush push{};
        std::uint32_t quads = 0;
        std::uint32_t shells = 0;
        VkAccelerationStructureGeometryKHR flat_geometry{};
        VkAccelerationStructureGeometryKHR boxes_geometry{};
        VkAccelerationStructureTrianglesOpacityMicromapEXT opacity_info{};
        std::array<VkAccelerationStructureBuildGeometryInfoKHR, 2> infos{};
        std::array<VkAccelerationStructureBuildRangeInfoKHR, 2> ranges{};
        std::uint32_t builds = 0;
    };
    std::vector<Classification> classifications;
    std::vector<std::unique_ptr<Build>> builds;
    VkPipeline bound = VK_NULL_HANDLE;
};

bool ReliefSurface::create(const frame::WorldRtTlasDevice& device, const VkDescriptorSetLayout texture_layout,
    const bool opacity_micromap, std::string& error) {
    destroy(device);
    device::GpuRuntimeContext runtime = device.runtime;
    if (runtime.device == VK_NULL_HANDLE || texture_layout == VK_NULL_HANDLE || device.create_acceleration_structure == nullptr
        || device.destroy_acceleration_structure == nullptr || device.get_build_sizes == nullptr
        || device.cmd_build_acceleration_structures == nullptr || device.get_acceleration_structure_address == nullptr
        || device.scratch_alignment == 0) {
        error = "inputs-missing";
        return false;
    }
    try {
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(ReliefSurfacePush);
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &texture_layout;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(runtime.device, &layout_info, nullptr, &layout_), "vkCreatePipelineLayout relief surface");
        populate_halo_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftReliefPopulateHalo,
            rtxpt_shaders::MinecraftReliefPopulateHalo_size, "ReliefPopulateHalo");
        classify_blocks_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftReliefClassifyBlocks,
            rtxpt_shaders::MinecraftReliefClassifyBlocks_size, "ReliefClassifyBlocks");
        emit_shells_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftReliefEmitShells,
            rtxpt_shaders::MinecraftReliefEmitShells_size, "ReliefEmitShells");
        flat_copy_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftReliefFlatCopy,
            rtxpt_shaders::MinecraftReliefFlatCopy_size, "ReliefFlatCopy");
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception& e) {
        error = std::string("pipelines: ") + e.what();
        destroy(device);
        return false;
    }
    opacity_micromap_ = opacity_micromap;
    return true;
}

void ReliefSurface::destroy_now(const frame::WorldRtTlasDevice& device, Section& section) {
    device::GpuRuntimeContext runtime = device.runtime;
    const auto destroy_carving = [&](Carving& carving) {
        for (Blas* blas : {&carving.flat, &carving.boxes}) {
            if (blas->handle != VK_NULL_HANDLE && device.destroy_acceleration_structure != nullptr
                && runtime.device != VK_NULL_HANDLE) {
                device.destroy_acceleration_structure(runtime.device, blas->handle, nullptr);
            }
            destroy_buffer_now(runtime, blas->storage);
        }
        destroy_buffer_now(runtime, carving.records);
        destroy_buffer_now(runtime, carving.positions);
        carving = {};
    };
    if (section.job != nullptr) {
        Job& job = *section.job;
        for (device::BufferResource* buffer : {&job.work.control, &job.work.readback, &job.work.halo, &job.flat_copy,
                 &job.scratch}) {
            destroy_buffer_now(runtime, *buffer);
        }
        destroy_carving(job.next);
        section.job.reset();
    }
    destroy_carving(section.live);
}

void ReliefSurface::destroy(const frame::WorldRtTlasDevice& device, frame::WorldRtSceneSelection* const selection) {
    device::GpuRuntimeContext runtime = device.runtime;
    // The overrides go first: no TLAS built from here on names a BLAS the
    // surface is about to destroy.
    for (auto& entry : sections_) {
        if (selection != nullptr && entry.second.overridden) {
            selection->clear_override(entry.first);
        }
        destroy_now(device, entry.second);
    }
    for (Work& work : spare_) {
        for (device::BufferResource* buffer : {&work.control, &work.readback, &work.halo}) {
            destroy_buffer_now(runtime, *buffer);
        }
    }
    sections_.clear();
    waiting_.clear();
    candidates_.clear();
    working_.clear();
    spare_.clear();
    sweep_cursor_ = 0;
    waiting_count_ = 0;
    revision_ = 0;
    synced_ = false;
    serial_ = 0;
    retry_after_ = 0;
    status_ = {};
    if (runtime.device != VK_NULL_HANDLE) {
        for (VkPipeline* pipeline : {&populate_halo_, &classify_blocks_, &emit_shells_, &flat_copy_}) {
            if (*pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(runtime.device, *pipeline, nullptr);
            }
            *pipeline = VK_NULL_HANDLE;
        }
        if (layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(runtime.device, layout_, nullptr);
        }
    }
    layout_ = VK_NULL_HANDLE;
}

void ReliefSurface::abandon() {
    sections_.clear();
    waiting_.clear();
    candidates_.clear();
    working_.clear();
    spare_.clear();
    sweep_cursor_ = 0;
    waiting_count_ = 0;
    synced_ = false;
    status_ = {};
    layout_ = VK_NULL_HANDLE;
    populate_halo_ = classify_blocks_ = emit_shells_ = flat_copy_ = VK_NULL_HANDLE;
}

void ReliefSurface::retire_carving(Carving& carving, frame::FrameRetireBatch& retired) {
    retire_buffer(retired, carving.records);
    retire_buffer(retired, carving.positions);
    for (Blas* blas : {&carving.flat, &carving.boxes}) {
        if (blas->handle != VK_NULL_HANDLE) {
            frame::add_frame_retire_acceleration_structure(
                retired, frame::FrameRetireAccelerationResource{blas->handle, blas->storage});
            blas->storage = {};
        } else {
            retire_buffer(retired, blas->storage);
        }
    }
    carving = {};
}

void ReliefSurface::retire_job(Section& section, frame::FrameRetireBatch& retired) {
    if (section.job == nullptr) {
        return;
    }
    Job& job = *section.job;
    for (device::BufferResource* buffer : {&job.work.control, &job.work.readback, &job.work.halo, &job.flat_copy,
             &job.scratch}) {
        retire_buffer(retired, *buffer);
    }
    retire_carving(job.next, retired);
    section.job.reset();
}

void ReliefSurface::spare_work(Section& section, frame::FrameRetireBatch& retired) {
    if (section.job == nullptr) {
        return;
    }
    // The passes that used them retired: the next section may take them.
    Job& job = *section.job;
    if (spare_.size() < spare_limit_ && job.work.control.buffer != VK_NULL_HANDLE
        && job.work.readback.buffer != VK_NULL_HANDLE && job.work.halo.buffer != VK_NULL_HANDLE) {
        spare_.push_back(job.work);
        job.work = {};
    }
    retire_job(section, retired);
}

void ReliefSurface::drop_override(
    Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired) {
    // Frames already submitted may still trace the BLAS; the TLAS of the
    // frame being recorded no longer names it.
    if (section.overridden) {
        selection.clear_override(section.custom_index);
        section.overridden = false;
        --status_.sections;
        status_.shells -= section.live.shells;
        status_.bytes -= section.live.bytes;
    }
    retire_carving(section.live, retired);
}

void ReliefSurface::release(Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired) {
    drop_override(section, selection, retired);
    retire_job(section, retired);
    status_.omitted_faces -= section.omitted;
    section.omitted = 0;
    if (section.stage == Stage::waiting) {
        --waiting_count_;
    }
    section.stage = Stage::idle;
}

void ReliefSurface::set_waiting(Section& section) {
    if (section.stage != Stage::waiting) {
        section.stage = Stage::waiting;
        ++waiting_count_;
    }
    if (!section.listed) {
        section.listed = true;
        waiting_.push_back(section.custom_index);
    }
}

void ReliefSurface::track(const frame::WorldRtSceneSelection& selection, const std::uint32_t custom_index) {
    Section section{};
    section.stage = Stage::idle;
    section.custom_index = custom_index;
    section.source_blas = selection.blas_address(custom_index);
    section.opacity = selection.blas_opacity(custom_index);
    section.flat_row = selection.row(custom_index);
    selection.section_coord(custom_index, section.coord);
    section.quad_count = section.flat_row.quad_count > 0 ? static_cast<std::uint32_t>(section.flat_row.quad_count) : 0u;
    Section& tracked = sections_.emplace(custom_index, std::move(section)).first->second;
    set_waiting(tracked);
}

void ReliefSurface::neighbors_changed(const frame::WorldRtSceneSelection& selection, const int (&coord)[3]) {
    // Each section whose halo holds the changed one's blocks: made again, or
    // once the making it is in has finished.
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                const std::uint32_t index = selection.find_section(coord[0] + dx, coord[1] + dy, coord[2] + dz);
                const auto found = index == frame::WorldRtSceneSelection::kAbsent ? sections_.end() : sections_.find(index);
                if (found == sections_.end()) {
                    continue;
                }
                Section& section = found->second;
                if (section.stage == Stage::idle) {
                    set_waiting(section);
                    ++status_.remade;
                } else if (section.stage != Stage::waiting) {
                    section.again = true;
                }
            }
        }
    }
}

void ReliefSurface::restart(
    frame::WorldRtSceneSelection& selection, Section& section, frame::FrameRetireBatch& retired) {
    // Its slot holds another BLAS: the selection has dropped its override,
    // and the carving it had, and any being made, go.
    int coord[3]{};
    section.replaced = (section.overridden || section.replaced)
        && selection.section_coord(section.custom_index, coord)
        && std::equal(std::begin(coord), std::end(coord), std::begin(section.coord));
    drop_override(section, selection, retired);
    retire_job(section, retired);
    section.source_blas = selection.blas_address(section.custom_index);
    section.opacity = selection.blas_opacity(section.custom_index);
    section.flat_row = selection.row(section.custom_index);
    selection.section_coord(section.custom_index, section.coord);
    section.quad_count = section.flat_row.quad_count > 0 ? static_cast<std::uint32_t>(section.flat_row.quad_count) : 0u;
    section.again = false;
    if (section.stage != Stage::waiting) {
        section.stage = Stage::idle;
    }
    set_waiting(section);
    // Do not make a direct edit wait a full sweep behind distant terrain.
    if (section.replaced && !section.candidate) {
        candidates_.push_back({section.custom_index});
        section.candidate = true;
    }
}

void ReliefSurface::sync(frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired) {
    if (synced_ && selection.revision() == revision_) {
        return;
    }
    std::vector<std::uint32_t> rows;
    std::vector<std::uint32_t> positions;
    const bool logged = synced_ && selection.changes_since(revision_, rows, positions);
    revision_ = selection.revision();
    // A first look, or a log that no longer reaches back: every section the
    // surface tracks and the selection holds is looked at.
    const bool initial = sections_.empty();
    if (!logged) {
        rows.clear();
        for (const auto& entry : sections_) {
            rows.push_back(entry.first);
        }
        const std::span<const std::uint32_t> selected = selection.instance_custom_indices();
        rows.insert(rows.end(), selected.begin(), selected.end());
        synced_ = true;
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    for (const std::uint32_t custom_index : rows) {
        const bool selected = selection.contains(custom_index);
        const auto found = sections_.find(custom_index);
        if (found == sections_.end()) {
            if (!selected) {
                continue;
            }
            track(selection, custom_index);
            if (!initial) {
                neighbors_changed(selection, sections_.at(custom_index).coord);
            }
            continue;
        }
        Section& section = found->second;
        const int coord[3] = {section.coord[0], section.coord[1], section.coord[2]};
        if (!selected) {
            release(section, selection, retired);
            sections_.erase(found);
            neighbors_changed(selection, coord);
            continue;
        }
        // Its own override, set or cleared, changes its row and nothing it is
        // made from; another BLAS in its slot, or an override the selection
        // dropped, makes it again.
        if (selection.blas_address(custom_index) != section.source_blas
            || (section.overridden && selection.override_blas(custom_index) != section.live.flat.address)) {
            restart(selection, section, retired);
            neighbors_changed(selection, coord);
            if (section.coord[0] != coord[0] || section.coord[1] != coord[1] || section.coord[2] != coord[2]) {
                neighbors_changed(selection, section.coord);
            }
        }
    }
}

void ReliefSurface::read_classification(Section& section, const std::uint32_t* const header) {
    section.shells = std::min<std::uint32_t>(header[RELIEF_WORD_SHELLS], RELIEF_MAX_SHELLS);
    section.corners = header[RELIEF_WORD_CORNERS];
    section.dependents = header[RELIEF_WORD_DEPENDENTS];
    status_.omitted_faces -= section.omitted;
    section.omitted = header[RELIEF_WORD_OMITTED];
    status_.omitted_faces += section.omitted;
    const std::uint32_t flags = header[RELIEF_WORD_QUAD_FLAGS];
    section.any_hit = (flags & RELIEF_QUAD_ANY_HIT) != 0u;
    section.translucent = (flags & RELIEF_QUAD_TRANSLUCENT) != 0u;
    section.heights_most = header[RELIEF_WORD_HEIGHTS_MOST];
    section.heights_least = header[RELIEF_WORD_HEIGHTS_LEAST];
}

bool ReliefSurface::finish_classification(
    Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired) {
    const auto* const header = static_cast<const std::uint32_t*>(section.job->work.readback.mapped);
    if (header == nullptr || header[RELIEF_WORD_CLASSIFIED] != kMarker) {
        // The frame that recorded it was never submitted.
        ++status_.lost;
        return false;
    }
    read_classification(section, header);
    if (section.shells == 0 && section.dependents == 0) {
        // Nothing of it to carve: rays meet its own BLAS.
        drop_override(section, selection, retired);
        spare_work(section, retired);
        section.stage = Stage::idle;
        section.replaced = false;
        return true;
    }
    section.stage = Stage::classified;
    return true;
}

bool ReliefSurface::finish_build(
    Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired) {
    Job& job = *section.job;
    const auto* const header = static_cast<const std::uint32_t*>(job.work.readback.mapped);
    if (header == nullptr || header[RELIEF_WORD_BUILT] != kMarker) {
        ++status_.lost;
        if (job.published) drop_override(section, selection, retired);
        return false;
    }
    if (job.published) {
        // The same-frame build provisioned one box per possible face. Its
        // unused boxes are inactive. Account only for the actual shells.
        read_classification(section, header);
        if (section.shells == 0 && section.dependents == 0) {
            drop_override(section, selection, retired);
        } else {
            section.live.shells = section.shells;
            status_.shells += section.live.shells;
        }
    } else if (!publish(section, selection, retired)) {
        return false;
    }
    spare_work(section, retired);
    section.stage = Stage::idle;
    section.replaced = false;
    return true;
}

bool ReliefSurface::publish(
    Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired) {
    Job& job = *section.job;
    // The section's own row, which the hit shaders read the carving by too
    // (scene/section_hit_blob.h): its shells with their boxes after them, and
    // the positions its plants were dropped to.
    scene::GpuSectionHitEntry row = section.flat_row;
    row.sprite_records = job.next.records_address;
    row.sprite_pixels = job.next.positions_address;
    row.sprite_record_count = static_cast<std::int32_t>(job.next.shells);
    row.sprite_pixel_count = 0;
    if (!selection.set_override(
            section.custom_index, section.source_blas, job.next.flat.address, job.next.boxes.address, row)) {
        return false;
    }
    // The carving rays met until now goes once the frames that may still
    // trace it have retired.
    if (section.overridden) {
        --status_.sections;
        status_.shells -= section.live.shells;
        status_.bytes -= section.live.bytes;
    }
    retire_carving(section.live, retired);
    section.live = job.next;
    job.next = {};
    section.overridden = true;
    if (job.published) section.live.shells = 0; // read back on retirement
    ++status_.sections;
    status_.shells += section.live.shells;
    status_.bytes += section.live.bytes;
    return true;
}

// The camera's cell and half pixel the faces are decided by
// (minecraft_relief_surface.hlsl, FaceShows), and the sections a change of
// them can decide otherwise, made again. The half pixel follows the picture's
// only when it falls below the one held (a narrower view shows shallower
// carving) or passes twice it, so the game's own changes of the field of view
// (a sprint, a potion) decide nothing again; the cell follows the camera once
// it is RELIEF_VIEW_CELL_MARGIN past its side. Under the world loader's
// screen the camera's field of view still settles over its first ticks: the
// half pixel follows it there within a tenth, so that play starts from the
// settled view's carving rather than make it all again.
void ReliefSurface::view_moved(const ReliefSurfaceInput& input) {
    const float exact = 0.5f * input.pixel_angle;
    float limit = std::bit_cast<float>(view_limit_bits_);
    const float held = limit / 0.70710678f;
    const bool outside = input.loading ? exact < 0.9f * held || exact > 1.1f * held : exact < limit || exact > 2.0f * limit;
    const bool limit_changed = !(exact > 0.0f) ? limit != 0.0f : (!(limit > 0.0f) || outside);
    if (limit_changed) {
        limit = exact > 0.0f ? exact * 0.70710678f : 0.0f;
    }
    int cell[3];
    bool cell_changed = false;
    for (int axis = 0; axis < 3; ++axis) {
        const double low = static_cast<double>(view_cell_[axis]) * RELIEF_VIEW_CELL - RELIEF_VIEW_CELL_MARGIN;
        const double high = static_cast<double>(view_cell_[axis] + 1) * RELIEF_VIEW_CELL + RELIEF_VIEW_CELL_MARGIN;
        const bool within = input.camera[axis] >= low && input.camera[axis] <= high;
        cell[axis] = within ? view_cell_[axis] : static_cast<int>(std::floor(input.camera[axis] / RELIEF_VIEW_CELL));
        cell_changed |= !within;
    }
    if (!limit_changed && !(cell_changed && limit > 0.0f)) {
        return;
    }
    // A face of depth d (m) shows within d / limit of the camera, by the
    // distance from the cell's centre less a slack; a section's faces lie
    // within its halo's half diagonal of its centre. A section whose faces'
    // depths, over the limit, all lie on one side of every distance its
    // blocks have from the old cell and from the new keeps what it has.
    const double reach = 0.5 * RELIEF_HALO_SIDE * 1.7320508;
    const double unit = static_cast<double>(std::bit_cast<float>(depth_bits_)) / 255.0;
    const auto from = [](const Section& section, const int (&view)[3]) {
        double squared = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            const double gap = (static_cast<double>(section.coord[axis]) - static_cast<double>(view[axis])) * RELIEF_VIEW_CELL;
            squared += gap * gap;
        }
        return std::sqrt(squared);
    };
    for (auto& entry : sections_) {
        Section& section = entry.second;
        if (section.stage == Stage::waiting) {
            continue;
        }
        bool again = limit_changed;
        if (!again && section.heights_most != 0) {
            const double before = from(section, view_cell_);
            const double after = from(section, cell);
            const double nearest = std::min(before, after) - reach;
            const double farthest = std::max(before, after) + reach;
            // FaceShows takes its slack off the distance: a depth shows to
            // its distance plus the slack.
            const double slack = (0.5 * RELIEF_VIEW_CELL + RELIEF_VIEW_CELL_MARGIN + 0.5) * 1.7320508;
            const double shallowest = static_cast<double>(256u - section.heights_least) * unit / limit + slack;
            const double deepest = static_cast<double>(section.heights_most) * unit / limit + slack;
            again = deepest >= nearest && shallowest <= farthest;
        }
        if (!again) {
            continue;
        }
        if (section.stage == Stage::idle) {
            set_waiting(section);
            ++status_.remade;
        } else {
            section.again = true;
        }
    }
    view_limit_bits_ = std::bit_cast<std::uint32_t>(limit);
    for (int axis = 0; axis < 3; ++axis) {
        view_cell_[axis] = cell[axis];
    }
}

void ReliefSurface::sweep(const ReliefSurfaceInput& input) {
    const auto distance = [&](const Section& section) {
        double squared = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            const double gap = static_cast<double>(section.coord[axis]) * 16.0 + 8.0 - input.camera[axis];
            squared += gap * gap;
        }
        return squared;
    };
    std::erase_if(candidates_, [&](Candidate& candidate) {
        const auto found = sections_.find(candidate.custom_index);
        if (found == sections_.end()) {
            return true;
        }
        if (found->second.stage != Stage::waiting) {
            found->second.candidate = false;
            return true;
        }
        candidate.distance = distance(found->second);
        return false;
    });
    // A part of the waiting list a frame: each waiting section is looked at
    // within a few frames, and the nearest are kept.
    const std::size_t count = waiting_.size();
    if (count != 0) {
        const std::size_t visited = std::min(count, kSweepPerFrame);
        for (std::size_t step = 0; step < visited; ++step) {
            const auto found = sections_.find(waiting_[(sweep_cursor_ + step) % count]);
            if (found == sections_.end() || found->second.stage != Stage::waiting || found->second.candidate) {
                continue;
            }
            found->second.candidate = true;
            candidates_.push_back(Candidate{found->first, distance(found->second)});
        }
        sweep_cursor_ += visited;
        if (sweep_cursor_ >= count) {
            // A whole round: the list lets go of the sections no longer
            // waiting.
            std::erase_if(waiting_, [&](const std::uint32_t custom_index) {
                const auto found = sections_.find(custom_index);
                if (found == sections_.end()) {
                    return true;
                }
                if (found->second.stage != Stage::waiting) {
                    found->second.listed = false;
                    return true;
                }
                return false;
            });
            sweep_cursor_ = 0;
        }
    }
    // Two section widths cover the edited section and adjacent sections
    // within normal interaction distance, even at a section corner.
    for (Candidate& candidate : candidates_) {
        candidate.immediate = !input.loading && candidate.distance <= 32.0 * 32.0
            && sections_.at(candidate.custom_index).replaced;
    }
    std::sort(candidates_.begin(), candidates_.end(), [](const Candidate& a, const Candidate& b) {
        return a.immediate != b.immediate ? a.immediate : a.distance < b.distance;
    });
    if (candidates_.size() > kMaxCandidates) {
        for (std::size_t index = kMaxCandidates; index < candidates_.size(); ++index) {
            const auto found = sections_.find(candidates_[index].custom_index);
            if (found != sections_.end()) {
                found->second.candidate = false;
            }
        }
        candidates_.resize(kMaxCandidates);
    }
}

bool ReliefSurface::take_work(const frame::WorldRtTlasDevice& device, Work& work) {
    if (!spare_.empty()) {
        work = spare_.back();
        spare_.pop_back();
    } else {
        device::GpuRuntimeContext runtime = device.runtime;
        try {
            work.control = make_buffer(runtime, VkDeviceSize{RELIEF_CONTROL_WORDS} * sizeof(std::uint32_t),
                kStorage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            const VkDeviceSize readback_bytes = VkDeviceSize{RELIEF_CONTROL_HEADER_WORDS} * sizeof(std::uint32_t);
            constexpr VkBufferUsageFlags readback_usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            try {
                work.readback = device::create_buffer(
                    runtime, readback_bytes, readback_usage, kHostCached, device::GpuMemoryPool::general, 16);
            } catch (const device::VulkanDeviceLostError&) {
                throw;
            } catch (const std::exception&) {
                // No cached host memory: the header's reads are slower, and few.
                work.readback = device::create_buffer(
                    runtime, readback_bytes, readback_usage, kHostVisible, device::GpuMemoryPool::general, 16);
            }
            if (work.readback.mapped == nullptr) {
                throw std::runtime_error("readback-not-mapped");
            }
            work.halo = make_buffer(runtime, RELIEF_HALO_BYTES, kStorage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        } catch (const device::VulkanDeviceLostError&) {
            throw;
        } catch (const std::exception&) {
            for (device::BufferResource* buffer : {&work.control, &work.readback, &work.halo}) {
                destroy_buffer_now(runtime, *buffer);
            }
            return false;
        }
    }
    // A marker another section's passes left is none of this one's.
    std::memset(work.readback.mapped, 0,
        static_cast<std::size_t>(VkDeviceSize{RELIEF_CONTROL_HEADER_WORDS} * sizeof(std::uint32_t)));
    return true;
}

bool ReliefSurface::begin_classification(const frame::WorldRtTlasDevice& device, const ReliefSurfaceInput& input,
    Recording& recording, const frame::WorldRtSceneSelection& selection, Section& section) {
    device::GpuRuntimeContext runtime = device.runtime;
    auto job = std::make_unique<Job>();
    if (!take_work(device, job->work)) {
        ++status_.omitted_memory;
        retry_after_ = serial_ + kRetryFrames;
        return false;
    }
    PassAddresses addresses{};
    addresses.control = device::buffer_address(runtime, job->work.control);
    addresses.halo = device::buffer_address(runtime, job->work.halo);

    // The sections whose blocks the halo holds: its own and those of its 26
    // neighbours whose quads the passes can read; a carved neighbour's
    // quads are those of the row it was made from.
    struct Source {
        std::uint32_t index = 0;
        const scene::GpuSectionHitEntry* row = nullptr;
    };
    std::array<Source, 26> sources{};
    std::size_t source_count = 0;
    std::uint32_t present = present_bit(0, 0, 0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                const std::uint32_t index = selection.find_section(
                    section.coord[0] + dx, section.coord[1] + dy, section.coord[2] + dz);
                if (index == frame::WorldRtSceneSelection::kAbsent || index == section.custom_index
                    || selection.blas_address(index) == 0) {
                    continue;
                }
                const auto tracked = sections_.find(index);
                const scene::GpuSectionHitEntry& row = tracked != sections_.end() && tracked->second.overridden
                    ? tracked->second.flat_row : selection.row(index);
                if (!usable_row(row)) {
                    continue;
                }
                sources[source_count++] = Source{index, &row};
                present |= present_bit(dx, dy, dz);
            }
        }
    }

    const int origin[3] = {section.coord[0] * 16, section.coord[1] * 16, section.coord[2] * 16};
    const float depth = std::bit_cast<float>(depth_bits_);
    const PushView view{{view_cell_[0], view_cell_[1], view_cell_[2]}, view_limit_bits_};
    job->view = {view.cell[0], view.cell[1], view.cell[2], view.limit_bits};
    Recording::Classification& classification = recording.classifications.emplace_back();
    classification.work = &job->work;
    classification.own = make_push(section.flat_row, addresses,
        PushShape{section.custom_index, RELIEF_FLAG_OWN, present, 0u}, origin, depth, filter_, from_normals_, view);
    classification.quads = section.quad_count;
    for (std::size_t source = 0; source < source_count; ++source) {
        const scene::GpuSectionHitEntry& row = *sources[source].row;
        classification.sources[source] =
            make_push(row, addresses, PushShape{sources[source].index, 0u, present, 0u}, origin, depth, filter_,
                from_normals_, view);
        classification.source_quads[source] = static_cast<std::uint32_t>(row.quad_count);
    }
    classification.source_count = source_count;
    job->present = present;
    section.job = std::move(job);
    section.stage = Stage::classifying;
    --waiting_count_;
    section.again = false;
    section.slot = input.slot;
    section.serial = serial_;
    working_.push_back(section.custom_index);
    return true;
}

bool ReliefSurface::begin_build(const frame::WorldRtTlasDevice& device, const ReliefSurfaceInput& input,
    Recording& recording, Section& section, const bool immediate) {
    device::GpuRuntimeContext runtime = device.runtime;
    Job& job = *section.job;
    const std::uint64_t quads = section.quad_count;
    // Classification emits at most one shell per unique face quad, and
    // never more than six per block. For replacements use that bound now;
    // the GPU marks the unused tail of the AABB array inactive.
    const std::uint32_t shells = immediate ? std::min(section.quad_count, RELIEF_MAX_SHELLS) : section.shells;
    // The positions with its plants dropped stay for the hit shaders.
    const bool dropped = immediate || section.dependents != 0;
    Carving& next = job.next;

    // Nothing has been recorded yet, so what a failure has made is the
    // surface's alone to destroy.
    const auto discard = [&] {
        for (device::BufferResource* buffer : {&job.flat_copy, &job.scratch}) {
            destroy_buffer_now(runtime, *buffer);
        }
        for (Blas* blas : {&next.flat, &next.boxes}) {
            if (blas->handle != VK_NULL_HANDLE) {
                device.destroy_acceleration_structure(runtime.device, blas->handle, nullptr);
            }
            destroy_buffer_now(runtime, blas->storage);
        }
        destroy_buffer_now(runtime, next.records);
        destroy_buffer_now(runtime, next.positions);
        next = {};
    };

    PassAddresses addresses{};
    // The triangles' BLAS, then the boxes' where there are carved faces,
    // described where the frame's one build command reads them.
    auto entry = std::make_unique<Recording::Build>();
    VkAccelerationStructureGeometryKHR& flat_geometry = entry->flat_geometry;
    VkAccelerationStructureGeometryKHR& boxes_geometry = entry->boxes_geometry;
    VkAccelerationStructureTrianglesOpacityMicromapEXT& opacity_info = entry->opacity_info;
    std::array<VkAccelerationStructureBuildGeometryInfoKHR, 2>& infos = entry->infos;
    std::array<VkAccelerationStructureBuildRangeInfoKHR, 2>& ranges = entry->ranges;
    std::uint32_t& builds = entry->builds;
    try {
        // Only a face capping an inside corner needs its two edge profiles.
        // An immediate replacement has no readback yet, so reserve all four
        // corners per face. Keep the profiles aligned for uint4 loads.
        const VkDeviceSize corners = immediate ? 4u * shells : section.corners;
        const VkDeviceSize mesh_bytes = VkDeviceSize{shells} * (RELIEF_SHELL_BYTES + RELIEF_BOX_BYTES);
        const VkDeviceSize record_bytes = ((mesh_bytes + 15u) & ~VkDeviceSize{15}) + corners * RELIEF_CORNER_BYTES;
        if (record_bytes != 0) {
            next.records = make_buffer(runtime, record_bytes, kGeometry);
        }
        device::BufferResource& flat_copy = dropped ? next.positions : job.flat_copy;
        flat_copy = make_buffer(runtime, quads * 72u, kGeometry);
        addresses.control = device::buffer_address(runtime, job.work.control);
        addresses.halo = device::buffer_address(runtime, job.work.halo);
        addresses.records = record_bytes != 0 ? device::buffer_address(runtime, next.records) : 0;
        addresses.flat = device::buffer_address(runtime, flat_copy);

        BlasInputs blas_inputs{};
        blas_inputs.flat = addresses.flat;
        blas_inputs.boxes = addresses.records + VkDeviceSize{shells} * RELIEF_SHELL_BYTES;
        blas_inputs.quads = section.quad_count;
        blas_inputs.opacity = &section.opacity;
        // Where the device has micromaps, a section without indices has
        // no triangle its own BLAS leaves to the any-hit shader.
        blas_inputs.opaque = (!immediate && !section.any_hit) || (opacity_micromap_ && section.opacity.indices == 0);
        blas_inputs.translucent = immediate || section.translucent;
        describe_flat(flat_geometry, opacity_info, blas_inputs);
        infos[builds] = bottom_level(flat_geometry);
        ranges[builds++] = {static_cast<std::uint32_t>(quads * 2u), 0, 0, 0};
        if (shells != 0) {
            describe_boxes(boxes_geometry, blas_inputs);
            infos[builds] = bottom_level(boxes_geometry);
            ranges[builds++] = {shells, 0, 0, 0};
        }
        // Each BLAS's storage, and its part of one scratch buffer. The size
        // query is given the opacity indices' real address: with a null one
        // the driver has sized a BLAS without its opacity, and the build then
        // lost the device.
        const VkDeviceSize alignment = std::max<VkDeviceSize>(device.scratch_alignment, 1);
        std::array<VkDeviceSize, 2> scratch_offsets{};
        VkDeviceSize scratch_bytes = 0;
        for (std::uint32_t build = 0; build < builds; ++build) {
            Blas& blas = build == 0 ? next.flat : next.boxes;
            VkAccelerationStructureBuildSizesInfoKHR sizes{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            device.get_build_sizes(runtime.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &infos[build],
                &ranges[build].primitiveCount, &sizes);
            if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
                throw std::runtime_error("build-sizes-empty");
            }
            scratch_offsets[build] = scratch_bytes;
            scratch_bytes += (sizes.buildScratchSize + alignment - 1u) / alignment * alignment;
            blas.storage = make_buffer(runtime, sizes.accelerationStructureSize,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                device::GpuMemoryPool::general, 256);
            VkAccelerationStructureCreateInfoKHR create_info{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            create_info.buffer = blas.storage.buffer;
            create_info.size = sizes.accelerationStructureSize;
            create_info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            check(device.create_acceleration_structure(runtime.device, &create_info, nullptr, &blas.handle),
                "vkCreateAccelerationStructureKHR relief surface");
            VkAccelerationStructureDeviceAddressInfoKHR address_info{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            address_info.accelerationStructure = blas.handle;
            blas.address = device.get_acceleration_structure_address(runtime.device, &address_info);
            infos[build].dstAccelerationStructure = blas.handle;
        }
        job.scratch = make_buffer(runtime,
            device::acceleration_structure_scratch_allocation_size(scratch_bytes, device.scratch_alignment),
            kStorage, device::GpuMemoryPool::build_scratch, 0);
        const VkDeviceAddress scratch_address = device::aligned_acceleration_structure_scratch_address(
            device::buffer_address(runtime, job.scratch), device.scratch_alignment);
        for (std::uint32_t build = 0; build < builds; ++build) {
            infos[build].scratchData.deviceAddress = scratch_address + scratch_offsets[build];
        }
        next.records_address = addresses.records;
        next.positions_address = dropped ? addresses.flat : 0;
        next.shells = shells;
        next.bytes = next.records.size + next.flat.storage.size + next.boxes.storage.size + next.positions.size;
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception&) {
        discard();
        ++status_.omitted_memory;
        retry_after_ = serial_ + kRetryFrames;
        return false;
    }

    const int origin[3] = {section.coord[0] * 16, section.coord[1] * 16, section.coord[2] * 16};
    const float depth = std::bit_cast<float>(depth_bits_);
    entry->work = &job.work;
    entry->push = make_push(section.flat_row, addresses,
        PushShape{section.custom_index, RELIEF_FLAG_OWN, job.present, shells}, origin, depth, filter_, from_normals_,
        PushView{{job.view.cell[0], job.view.cell[1], job.view.cell[2]}, job.view.limit_bits});
    entry->quads = section.quad_count;
    entry->shells = shells;
    recording.builds.push_back(std::move(entry));
    section.stage = Stage::building;
    section.slot = input.slot;
    section.serial = serial_;
    return true;
}

void ReliefSurface::record(const frame::WorldRtTlasDevice& device, Recording& recording) {
    if (recording.builds.empty() && recording.classifications.empty()) {
        return;
    }
    recording.begin();
    const VkCommandBuffer cmd = recording.cmd;
    std::vector<const Work*> works;
    if (!recording.classifications.empty()) {
        // Each halo cleared and populated from its section and neighbours,
        // then each section's blocks classified.
        works.clear();
        for (const Recording::Classification& classification : recording.classifications) {
            vkCmdFillBuffer(cmd, classification.work->control.buffer, 0, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, classification.work->halo.buffer, 0, VK_WHOLE_SIZE, 0u);
            if (!classification.immediate) works.push_back(classification.work);
        }
        recording.transfer_to_compute();
        for (const Recording::Classification& classification : recording.classifications) {
            recording.dispatch(populate_halo_, classification.own, classification.quads);
            for (std::size_t source = 0; source < classification.source_count; ++source) {
                recording.dispatch(populate_halo_, classification.sources[source], classification.source_quads[source]);
            }
        }
        recording.compute_barrier();
        for (const Recording::Classification& classification : recording.classifications) {
            recording.dispatch(classify_blocks_, classification.own, RELIEF_OWN_BLOCKS);
        }
        // Immediate builds below consume these results directly on the GPU.
        if (recording.classifications.size() > works.size()) recording.compute_barrier();
        recording.mark(works, RELIEF_WORD_CLASSIFIED, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (!recording.builds.empty()) {
        works.clear();
        // The shells and the flat copies, then every BLAS in one command.
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
        for (const std::unique_ptr<Recording::Build>& build : recording.builds) {
            if (build->shells != 0) {
                recording.dispatch(emit_shells_, build->push, build->shells);
            }
        }
        for (const std::unique_ptr<Recording::Build>& build : recording.builds) {
            recording.dispatch(flat_copy_, build->push, build->quads);
            for (std::uint32_t index = 0; index < build->builds; ++index) {
                infos.push_back(build->infos[index]);
                ranges.push_back(&build->ranges[index]);
            }
            works.push_back(build->work);
        }
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        device.cmd_build_acceleration_structures(
            cmd, static_cast<std::uint32_t>(infos.size()), infos.data(), ranges.data());
        barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT);
        recording.mark(works, RELIEF_WORD_BUILT,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_SHADER_WRITE_BIT);
    }
}

void ReliefSurface::update(const frame::WorldRtTlasDevice& device, const ReliefSurfaceInput& input,
    frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired) {
    // What the batch holds is buffers of the surface's own, not upload
    // staging buffers.
    retired.recycle_upload_buffers = false;
    ++serial_;
    if (!ready()) {
        return;
    }
    const bool finite_camera = std::isfinite(input.camera[0]) && std::isfinite(input.camera[1])
        && std::isfinite(input.camera[2]);
    const bool on = input.active && input.cmd != VK_NULL_HANDLE && input.texture_set != VK_NULL_HANDLE && finite_camera
        && std::isfinite(input.depth) && input.depth > 0.0f;
    const std::uint32_t depth_bits = std::bit_cast<std::uint32_t>(input.depth);
    if (!on || depth_bits != depth_bits_ || input.filter != filter_ || input.from_normals != from_normals_) {
        // What was made for another setting goes, and with the surface off,
        // everything.
        for (auto& entry : sections_) {
            release(entry.second, selection, retired);
        }
        sections_.clear();
        waiting_.clear();
        candidates_.clear();
        working_.clear();
        sweep_cursor_ = 0;
        waiting_count_ = 0;
        synced_ = false;
        status_.sections = 0;
        status_.shells = 0;
        status_.bytes = 0;
        status_.pending = 0;
        status_.omitted_faces = 0;
        depth_bits_ = depth_bits;
        filter_ = input.filter;
        from_normals_ = input.from_normals;
        if (!on) {
            return;
        }
    }
    sync(selection, retired);

    view_moved(input);

    // Work buffers kept for the next sections, as many as two frames'
    // classifications take; those past it go once the screen is gone.
    spare_limit_ = 2 * static_cast<std::size_t>(input.loading ? kLoadingClassifies : kPlayClassifies);
    while (spare_.size() > spare_limit_) {
        for (device::BufferResource* buffer : {&spare_.back().control, &spare_.back().readback, &spare_.back().halo}) {
            retire_buffer(retired, *buffer);
        }
        spare_.pop_back();
    }

    // The passes of the frames that retired.
    bool promoted = false;
    for (std::size_t index = 0; index < working_.size();) {
        const auto found = sections_.find(working_[index]);
        Section* const section = found == sections_.end() ? nullptr : &found->second;
        const bool working = section != nullptr && section->job != nullptr
            && (section->stage == Stage::classifying || section->stage == Stage::classified
                || section->stage == Stage::building);
        // Same-frame publication can precede queue submission. If that
        // frame was abandoned, remove the unbuilt BLAS before this TLAS
        // can name it, even if its frame slot has not come round yet.
        const bool abandoned = working && section->job->published && !input.previous_submitted
            && section->serial + 1 == serial_;
        if (abandoned) {
            ++status_.lost;
            restart(selection, *section, retired);
        }
        if (!working || abandoned) {
            working_[index] = working_.back();
            working_.pop_back();
            continue;
        }
        // Acquire proved the slot's previous frame retired, which is the
        // frame that recorded the pass if the slot has come round to it
        // again.
        const bool retired_frame = section->slot == input.slot && serial_ > section->serial;
        if (section->stage == Stage::classified || !retired_frame) {
            ++index;
            continue;
        }
        const bool finished = section->stage == Stage::classifying
            ? finish_classification(*section, selection, retired)
            : finish_build(*section, selection, retired);
        promoted = promoted || (finished && section->stage == Stage::idle && section->overridden);
        if (!finished) {
            // The work is lost, or its slot holds another BLAS: the section
            // keeps what rays meet and is made again.
            if (selection.blas_address(section->custom_index) != section->source_blas) {
                restart(selection, *section, retired);
            } else {
                retire_job(*section, retired);
                section->stage = Stage::idle;
                set_waiting(*section);
            }
        } else if (section->stage == Stage::idle && section->again) {
            // A neighbour changed while it was made.
            section->again = false;
            set_waiting(*section);
            ++status_.remade;
        }
        if (section->stage == Stage::classified) {
            ++index;
        } else {
            working_[index] = working_.back();
            working_.pop_back();
        }
    }
    if (promoted) {
        // The passes of the frames that built what rays now meet are made
        // visible to this frame's TLAS build and trace.
        barrier(input.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_READ_BIT);
    }

    Recording recording{input.cmd, input.texture_set, layout_};
    const std::uint32_t max_builds = input.loading ? kLoadingBuilds : kPlayBuilds;
    const std::uint32_t max_classifies = input.loading ? kLoadingClassifies : kPlayClassifies;
    try {
        // Direct edits spend both budgets first. Other work keeps its
        // normal classify/readback/build path and its exact allocations.
        recording.builds.reserve(max_builds);
        recording.classifications.reserve(max_classifies);
        std::uint32_t builds = 0;
        sweep(input);
        std::uint32_t classifies = 0;
        for (Candidate& candidate : candidates_) {
            if (classifies >= max_classifies || serial_ < retry_after_) {
                break;
            }
            Section& section = sections_.at(candidate.custom_index);
            if (section.stage != Stage::waiting) {
                continue;
            }
            if (!begin_classification(device, input, recording, selection, section)) {
                break;
            }
            section.candidate = false;
            ++classifies;
            if (candidate.immediate && builds < max_builds
                && begin_build(device, input, recording, section, true)) {
                recording.classifications.back().immediate = true;
                ++builds;
            }
        }
        for (const std::uint32_t custom_index : working_) {
            Section& section = sections_.at(custom_index);
            if (section.stage != Stage::classified) {
                continue;
            }
            if (builds >= max_builds || serial_ < retry_after_ || !begin_build(device, input, recording, section)) {
                break;
            }
            ++builds;
        }
        std::erase_if(candidates_, [&](const Candidate& candidate) {
            const auto found = sections_.find(candidate.custom_index);
            return found == sections_.end() || found->second.stage != Stage::waiting;
        });
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception&) {
        // Too little memory for the surface's own bookkeeping: it waits.
        ++status_.omitted_memory;
        retry_after_ = serial_ + kRetryFrames;
    }
    // What was begun is recorded; what is not reaches no marker, and the
    // section is made again (finish_classification, finish_build).
    try {
        record(device, recording);
        // The AS build-to-read barrier is already in this command buffer.
        // Keep the scratch, new positions and readback alive as usual.
        for (const auto& classification : recording.classifications) {
            if (!classification.immediate) continue;
            Section& section = sections_.at(classification.own.shape.y);
            section.job->published = true;
            if (!publish(section, selection, retired)) section.job->published = false;
        }
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception&) {
        ++status_.omitted_memory;
        retry_after_ = serial_ + kRetryFrames;
    }
    status_.pending = waiting_count_ + static_cast<std::uint32_t>(working_.size());
}

}  // namespace renderer::rtxpt
