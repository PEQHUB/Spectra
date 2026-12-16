#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../scene/geometry_payload_hash.h"
#include "../scene/gpu_hit_data.h"
#include "../scene/scene.h"
#include "../scene/section_admission_status.h"
#include "../scene/section_proxy_resources.h"
#include "test_support.h"

namespace renderer::tests {

using renderer::scene::WorldRtSectionPayload;

inline int g_proxy_resource_build_calls = 0;
inline int g_proxy_resource_destroy_calls = 0;

inline renderer::scene::SectionAdmissionStatus proxy_status(
    std::string section_key,
    std::string source_hash) {
    renderer::scene::SectionAdmissionStatus status{};
    status.available = true;
    status.dimension = "hash:aabbccddeeff0011";
    status.section_key = std::move(section_key);
    status.native_hash = std::move(source_hash);
    status.triangle_count = 2;
    status.compiled_geometry_world_space = true;
    status.compiled_geometry_min_x = 16.0f;
    status.compiled_geometry_min_y = 32.0f;
    status.compiled_geometry_min_z = -48.0f;
    status.compiled_geometry_max_x = 17.0f;
    status.compiled_geometry_max_y = 33.0f;
    status.compiled_geometry_max_z = -48.0f;
    return status;
}

inline WorldRtSectionPayload proxy_geometry(
    std::string section_key,
    std::string payload_hash) {
    WorldRtSectionPayload geometry{};
    geometry.available = true;
    geometry.section_key = std::move(section_key);
    geometry.payload_hash = std::move(payload_hash);
    geometry.quad_count = 1;
    geometry.vertices = {
        16.0f, 32.0f, -48.0f,
        17.0f, 32.0f, -48.0f,
        17.0f, 33.0f, -48.0f,
        16.0f, 33.0f, -48.0f,
    };
    geometry.uvs = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    geometry.materials.resize(16, 0);
    geometry.blas_hash = renderer::scene::geometry_blas_hash(
        geometry.vertices,
        geometry.quad_count);
    return geometry;
}

inline renderer::scene::NativeSectionProxySlot proxy_slot(
    std::string section_key,
    std::string source_hash,
    std::string payload_hash) {
    WorldRtSectionPayload geometry =
        proxy_geometry(section_key, std::move(payload_hash));
    renderer::scene::NativeSectionProxySlot slot{};
    slot.active = true;
    slot.non_empty = true;
    slot.handle = 7;
    slot.generation = 11;
    slot.last_use_generation = 21;
    slot.section_x = 1;
    slot.section_y = 2;
    slot.section_z = -3;
    slot.dimension = "hash:aabbccddeeff0011";
    slot.section_key = std::move(section_key);
    slot.source_hash = std::move(source_hash);
    slot.proxy_hash = geometry.payload_hash;
    slot.blas_hash = geometry.blas_hash;
    slot.quad_count = geometry.quad_count;
    slot.bounds_valid = true;
    slot.min_x = 16.0f;
    slot.min_y = 32.0f;
    slot.min_z = -48.0f;
    slot.max_x = 17.0f;
    slot.max_y = 33.0f;
    slot.max_z = -48.0f;
    slot.vertices = geometry.vertices;
    slot.uvs = geometry.uvs;
    slot.materials = geometry.materials;
    return slot;
}

inline void mark_proxy_resources_built(renderer::scene::NativeSectionProxySlot& slot) {
    ++g_proxy_resource_build_calls;
    if (slot.blas_hash.empty()) {
        slot.blas_hash = renderer::scene::geometry_blas_hash(slot.vertices, slot.quad_count);
    }
    slot.proxy_hash = slot.proxy_hash.empty() ? slot.source_hash : slot.proxy_hash;
    const std::uintptr_t handle_base = static_cast<std::uintptr_t>(
        (slot.handle == 0 ? 1 : slot.handle) * 0x100u);
    slot.blas.built = true;
    slot.blas.generation = slot.generation == 0 ? 1 : slot.generation;
    slot.blas.handle = fake_handle<VkAccelerationStructureKHR>(handle_base + 1u);
    slot.blas.storage_buffer = fake_handle<VkBuffer>(handle_base + 2u);
    slot.blas.storage_memory = fake_handle<renderer::device::GpuAllocation>(handle_base + 3u);
    slot.blas.storage_size = 4096;
    slot.blas.address = static_cast<VkDeviceAddress>(handle_base + 4u);
    slot.blas.vertex_buffer = fake_handle<VkBuffer>(handle_base + 5u);
    slot.blas.vertex_memory = fake_handle<renderer::device::GpuAllocation>(handle_base + 6u);
    slot.blas.vertex_size = 1024;
    slot.blas.triangle_count = std::max(0, slot.quad_count) * 2;
    slot.blas.dimension = slot.dimension;
    slot.blas.section_key = slot.section_key;
    slot.blas.payload_hash = slot.blas_hash;
    renderer::scene::publish_resident_section_blas_generation(
        slot.blas,
        slot.palette_resource_generation);
    slot.hit_data.built = true;
    slot.hit_data.dimension = slot.dimension;
    slot.hit_data.section_key = slot.section_key;
    slot.hit_data.payload_hash = slot.proxy_hash;
    slot.hit_data.material_count = static_cast<int>(
        renderer::scene::gpu_materials_from_records(slot.materials, slot.quad_count).size());
    slot.hit_data.uv_count = static_cast<int>(
        renderer::scene::gpu_uvs_from_records(slot.uvs, slot.quad_count).size());
}

inline void mark_proxy_resources_destroyed(renderer::scene::NativeSectionProxySlot& slot) {
    ++g_proxy_resource_destroy_calls;
    slot.blas = {};
    slot.hit_data = {};
}

}  // namespace renderer::tests
