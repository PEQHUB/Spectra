#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../device/gpu_runtime.h"
#include "../scene/geometry_payload_hash.h"
#include "../scene/gpu_hit_data.h"
#include "../scene/section_store.h"
#include "../scene/terrain_section_limits.h"
#include "test_support.h"

namespace renderer::tests {

inline renderer::scene::WorldRtSectionPayload world_rt_proxy_geometry(
    std::string section_key,
    std::string payload_hash) {
    renderer::scene::WorldRtSectionPayload geometry{};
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

inline renderer::scene::NativeSectionProxySlot world_rt_proxy_slot(
    std::string section_key,
    std::string source_hash,
    std::string payload_hash) {
    renderer::scene::WorldRtSectionPayload geometry =
        world_rt_proxy_geometry(section_key, std::move(payload_hash));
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
    slot.hit_data.material_count = static_cast<int>(
        renderer::scene::gpu_materials_from_records(slot.materials, slot.quad_count).size());
    slot.hit_data.uv_count = static_cast<int>(
        renderer::scene::gpu_uvs_from_records(slot.uvs, slot.quad_count).size());
    return slot;
}

inline void mark_ready_for_world_frame_selection(
    renderer::scene::NativeSectionProxySlot& slot,
    std::uint64_t blas_address,
    std::uint64_t blas_generation,
    std::uint64_t hit_generation) {
    slot.blas.built = true;
    slot.blas.handle = fake_handle<VkAccelerationStructureKHR>(blas_address);
    slot.blas.address = blas_address;
    slot.blas.triangle_count = slot.quad_count * 2;
    slot.blas.generation = blas_generation;
    slot.hit_data.built = true;
    slot.hit_data.generation = hit_generation;
    slot.hit_data.material_count = static_cast<int>(
        renderer::scene::gpu_materials_from_records(slot.materials, slot.quad_count).size());
    slot.hit_data.uv_count = static_cast<int>(
        renderer::scene::gpu_uvs_from_records(slot.uvs, slot.quad_count).size());
}

}  // namespace renderer::tests
