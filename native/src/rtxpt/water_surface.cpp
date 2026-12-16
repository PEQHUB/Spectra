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

#include "rtxpt/water_surface.h"

#include "device/gpu_allocator.h"
#include "rtxpt_spv.hpp"
#include "frame/water_waves.h"
#include "scene/terrain_section_limits.h"

#include <donut/core/math/math.h>

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace donut::math;
#include "minecraft_water_surface.h"

namespace renderer::rtxpt {
namespace {

// The mesh's quads along a side and their size (m): 96 m about the camera.
// Half a metre resolves the longest cascade's waves, from 3 m long, six to a
// wave; its vertices lie on the columns' boundaries and middles.
constexpr std::uint32_t kWaterSurfaceQuads = 192;
constexpr float kWaterSurfaceStep = 0.5f;
constexpr std::uint32_t kWaterSurfaceVertices = (kWaterSurfaceQuads + 1) * (kWaterSurfaceQuads + 1);
// The map columns under the mesh whose water the vertices read, with three
// more on each side.
constexpr std::uint32_t kWaterSurfaceColumns =
    static_cast<std::uint32_t>(kWaterSurfaceQuads * kWaterSurfaceStep) + 6;
// The width (m) over which the waves fade toward a column that is not open,
// still water.
constexpr float kWaterSurfaceRamp = 1.0f;
// And the width (m) over which they fade toward the mesh's edge.
constexpr float kWaterSurfaceFade = 8.0f;
constexpr std::uint32_t kGroupSize = 64;

constexpr VkDeviceSize kMeshBytes = VkDeviceSize{kWaterSurfaceVertices} * 12;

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

void compute_barrier(const VkCommandBuffer cmd) {
    barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

VkPipeline make_pipeline(const VkDevice device, const VkPipelineLayout layout, const std::uint8_t* code,
    const std::size_t size, const char* entry) {
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = size;
    module_info.pCode = reinterpret_cast<const std::uint32_t*>(code);
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device, &module_info, nullptr, &module), "vkCreateShaderModule water surface");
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

void describe_blas(VkAccelerationStructureGeometryKHR& geometry, VkAccelerationStructureBuildGeometryInfoKHR& info,
    const VkDeviceAddress vertices, const VkDeviceAddress indices) {
    geometry = {};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    // Not opaque: the any-hit keeps a hit only over the open water it
    // stands for (shaders/rtxpt/minecraft_water.hlsli).
    geometry.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    VkAccelerationStructureGeometryTrianglesDataKHR& triangles = geometry.geometry.triangles;
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexData.deviceAddress = vertices;
    triangles.vertexStride = 12;
    triangles.maxVertex = kWaterSurfaceVertices - 1;
    triangles.indexType = VK_INDEX_TYPE_UINT32;
    triangles.indexData.deviceAddress = indices;
    info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geometry;
}

}  // namespace

bool WaterSurface::create(const frame::WorldRtTlasDevice& device, std::string& error) {
    destroy(device);
    device::GpuRuntimeContext runtime = device.runtime;
    if (runtime.device == VK_NULL_HANDLE || device.create_acceleration_structure == nullptr
        || device.get_build_sizes == nullptr || device.cmd_build_acceleration_structures == nullptr
        || device.get_acceleration_structure_address == nullptr || device.scratch_alignment == 0) {
        error = "inputs-missing";
        return false;
    }
    const char* step = "pipelines";
    try {
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(WaterSurfacePush);
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(runtime.device, &layout_info, nullptr, &layout_), "vkCreatePipelineLayout water surface");
        columns_pass_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterSurfaceColumns,
            rtxpt_shaders::MinecraftWaterSurfaceColumns_size, "WaterSurfaceColumns");
        vertices_ = make_pipeline(runtime.device, layout_, rtxpt_shaders::MinecraftWaterSurfaceVertices,
            rtxpt_shaders::MinecraftWaterSurfaceVertices_size, "WaterSurfaceVertices");

        step = "buffers";
        constexpr VkBufferUsageFlags storage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        constexpr VkBufferUsageFlags geometry =
            storage | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        mesh_ = device::create_buffer(runtime, kMeshBytes, geometry, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::general, 16);
        previous_ = device::create_buffer(runtime, kMeshBytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::general, 16);
        columns_ = device::create_buffer(runtime, VkDeviceSize{kWaterSurfaceColumns} * kWaterSurfaceColumns * 16,
            storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, device::GpuMemoryPool::general, 16);
        // Two triangles a quad, wound counter-clockwise seen from above.
        std::vector<std::uint32_t> indices;
        indices.reserve(std::size_t{kWaterSurfaceQuads} * kWaterSurfaceQuads * 6);
        constexpr std::uint32_t side = kWaterSurfaceQuads + 1;
        for (std::uint32_t row = 0; row < kWaterSurfaceQuads; ++row) {
            for (std::uint32_t column = 0; column < kWaterSurfaceQuads; ++column) {
                const std::uint32_t v00 = row * side + column;
                const std::uint32_t v10 = v00 + 1;
                const std::uint32_t v01 = v00 + side;
                const std::uint32_t v11 = v01 + 1;
                indices.insert(indices.end(), {v00, v01, v11, v00, v11, v10});
            }
        }
        indices_ = device::create_buffer(runtime, indices.size() * sizeof(std::uint32_t),
            geometry | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            device::GpuMemoryPool::general, 16);
        step = "indices";
        device::upload_device_buffer_data(runtime, indices_, indices.data(), indices.size() * sizeof(std::uint32_t));

        step = "acceleration-structure";
        VkAccelerationStructureGeometryKHR geometry_info{};
        VkAccelerationStructureBuildGeometryInfoKHR build{};
        describe_blas(geometry_info, build, device::buffer_address(runtime, mesh_),
            device::buffer_address(runtime, indices_));
        const std::uint32_t primitives = kWaterSurfaceQuads * kWaterSurfaceQuads * 2;
        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        device.get_build_sizes(runtime.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primitives, &sizes);
        if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
            throw std::runtime_error("build-sizes-empty");
        }
        blas_storage_ = device::create_buffer(runtime, sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, device::GpuMemoryPool::general, 256);
        scratch_ = device::create_buffer(runtime,
            device::acceleration_structure_scratch_allocation_size(sizes.buildScratchSize, device.scratch_alignment),
            storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, device::GpuMemoryPool::build_scratch);
        VkAccelerationStructureCreateInfoKHR create_info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        create_info.buffer = blas_storage_.buffer;
        create_info.size = sizes.accelerationStructureSize;
        create_info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(device.create_acceleration_structure(runtime.device, &create_info, nullptr, &blas_),
            "vkCreateAccelerationStructureKHR water surface");
        VkAccelerationStructureDeviceAddressInfoKHR address_info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        address_info.accelerationStructure = blas_;
        blas_address_ = device.get_acceleration_structure_address(runtime.device, &address_info);
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception& e) {
        error = std::string(step) + ": " + e.what();
        destroy(device);
        return false;
    }
    return true;
}

void WaterSurface::destroy(const frame::WorldRtTlasDevice& device) {
    device::GpuRuntimeContext runtime = device.runtime;
    if (runtime.device != VK_NULL_HANDLE) {
        for (VkPipeline* pipeline : {&columns_pass_, &vertices_}) {
            if (*pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(runtime.device, *pipeline, nullptr);
            }
            *pipeline = VK_NULL_HANDLE;
        }
        if (layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(runtime.device, layout_, nullptr);
        }
        if (blas_ != VK_NULL_HANDLE && device.destroy_acceleration_structure != nullptr) {
            device.destroy_acceleration_structure(runtime.device, blas_, nullptr);
        }
    }
    layout_ = VK_NULL_HANDLE;
    blas_ = VK_NULL_HANDLE;
    blas_address_ = 0;
    for (device::BufferResource* buffer :
        {&mesh_, &previous_, &columns_, &indices_, &blas_storage_, &scratch_}) {
        if (buffer->buffer != VK_NULL_HANDLE) {
            device::destroy_buffer(runtime, *buffer);
        }
        *buffer = {};
    }
}

void WaterSurface::abandon() {
    layout_ = VK_NULL_HANDLE;
    columns_pass_ = vertices_ = VK_NULL_HANDLE;
    blas_ = VK_NULL_HANDLE;
    blas_address_ = 0;
    for (device::BufferResource* buffer :
        {&mesh_, &previous_, &columns_, &indices_, &blas_storage_, &scratch_}) {
        *buffer = {};
    }
}

bool WaterSurface::ready() const {
    return blas_ != VK_NULL_HANDLE && vertices_ != VK_NULL_HANDLE && mesh_.buffer != VK_NULL_HANDLE;
}

WaterSurfaceView WaterSurface::record(const frame::WorldRtTlasDevice& device, const WaterSurfaceInput& input,
    frame::WorldRtFrameInstances& instances) {
    const VkCommandBuffer cmd = input.cmd;
    if (!ready() || cmd == VK_NULL_HANDLE || input.water_map == 0 || input.water_map_size == 0 || !input.field.present
        || !std::isfinite(input.camera[0]) || !std::isfinite(input.camera[2])) {
        return {};
    }
    device::GpuRuntimeContext runtime = device.runtime;

    const std::int32_t mesh_window[2] = {
        static_cast<std::int32_t>(std::floor(input.camera[0] / kWaterSurfaceStep))
            - static_cast<std::int32_t>(kWaterSurfaceQuads / 2),
        static_cast<std::int32_t>(std::floor(input.camera[2] / kWaterSurfaceStep))
            - static_cast<std::int32_t>(kWaterSurfaceQuads / 2)};

    // The earlier frames' rays and TLAS builds read the last surface before
    // this one replaces it.
    barrier(cmd,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    const VkDeviceAddress mesh = device::buffer_address(runtime, mesh_);
    const VkDeviceAddress previous = device::buffer_address(runtime, previous_);
    WaterSurfacePush push{};
    push.shape = uint4(kWaterSurfaceQuads, input.water_map_size, frame::kWaterWaveSize, kWaterSurfaceColumns);
    const uint2 now = words(mesh);
    const uint2 before = words(previous);
    push.mesh = uint4(now.x, now.y, before.x, before.y);
    const uint2 columns = words(device::buffer_address(runtime, columns_));
    const uint2 heights = words(input.field.heights);
    push.buffers = uint4(columns.x, columns.y, heights.x, heights.y);
    const uint2 map = words(input.water_map);
    const uint2 heights_before = words(input.field.heights_before);
    push.map = uint4(map.x, map.y, heights_before.x, heights_before.y);
    push.meshWindow = int4(mesh_window[0], mesh_window[1], input.water_map_window[0], input.water_map_window[1]);
    push.columnWindow = int4(static_cast<std::int32_t>(std::floor(static_cast<float>(mesh_window[0]) * kWaterSurfaceStep)) - 3,
        static_cast<std::int32_t>(std::floor(static_cast<float>(mesh_window[1]) * kWaterSurfaceStep)) - 3, 0, 0);
    // The longest cascade's tile is not turned (frame/water_waves.h): the
    // mesh's first vertex lies in it where the origin does, on by the
    // vertex's offset from the origin.
    static_assert(frame::kWaterWaveShapes[0].turn == 0.0, "the mesh's heights take the longest tile unturned");
    const double tile = frame::kWaterWaveShapes[0].tile;
    push.params = float4(kWaterSurfaceStep, kWaterSurfaceRamp, static_cast<float>(1.0 / tile), kWaterSurfaceFade);
    const auto in_tile = [&](const std::int32_t first, const float origin, const float shift) {
        const double place = static_cast<double>(first) * kWaterSurfaceStep - static_cast<double>(origin) + shift;
        const double rest = std::fmod(place, tile);
        return static_cast<float>(rest < 0.0 ? rest + tile : rest);
    };
    push.field = float4(in_tile(mesh_window[0], input.waves.origin[0], input.waves.shifts[0][0]),
        in_tile(mesh_window[1], input.waves.origin[1], input.waves.shifts[0][1]), 0.0f, 0.0f);

    const auto dispatch = [&](const VkPipeline pipeline, const std::uint32_t groups) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groups, 1, 1);
        compute_barrier(cmd);
    };
    dispatch(columns_pass_, (kWaterSurfaceColumns * kWaterSurfaceColumns + kGroupSize - 1) / kGroupSize);
    dispatch(vertices_, (kWaterSurfaceVertices + kGroupSize - 1) / kGroupSize);

    // The BLAS built anew over the frame's vertices: a vertex with no water
    // beside it is NaN and its triangles inactive, which a refit could not
    // keep.
    VkAccelerationStructureGeometryKHR geometry{};
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    describe_blas(geometry, info, mesh, device::buffer_address(runtime, indices_));
    info.dstAccelerationStructure = blas_;
    info.scratchData.deviceAddress = device::aligned_acceleration_structure_scratch_address(
        device::buffer_address(runtime, scratch_), device.scratch_alignment);
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = kWaterSurfaceQuads * kWaterSurfaceQuads * 2;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
    barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_SHADER_READ_BIT);
    device.cmd_build_acceleration_structures(cmd, 1, &info, ranges);
    barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
            | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT);

    // Its instance, at the mesh's first vertex, traced from both sides.
    VkAccelerationStructureInstanceKHR instance{};
    instance.transform.matrix[0][0] = 1.0f;
    instance.transform.matrix[1][1] = 1.0f;
    instance.transform.matrix[2][2] = 1.0f;
    instance.transform.matrix[0][3] = static_cast<float>(mesh_window[0]) * kWaterSurfaceStep;
    instance.transform.matrix[2][3] = static_cast<float>(mesh_window[1]) * kWaterSurfaceStep;
    instance.instanceCustomIndex = scene::kWaterSurfaceCustomIndex;
    instance.mask = 0x01;
    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    instance.accelerationStructureReference = blas_address_;
    scene::GpuSectionHitEntry row{};
    row.quad_count = static_cast<std::int32_t>(kWaterSurfaceQuads * kWaterSurfaceQuads);
    instances.add(instance, row);

    WaterSurfaceView view;
    view.present = true;
    view.vertices = mesh;
    view.previous = previous;
    view.quads = kWaterSurfaceQuads;
    view.step = kWaterSurfaceStep;
    view.mesh_window[0] = mesh_window[0];
    view.mesh_window[1] = mesh_window[1];
    return view;
}

}  // namespace renderer::rtxpt
