#include "section_proxy_admission.h"

#include <stdexcept>
#include <utility>

#include "geometry_payload_hash.h"
#include "section_geometry.h"
#include "section_key.h"

namespace renderer::scene {

namespace {

struct SectionCoordinates {
    int x = 0;
    int y = 0;
    int z = 0;
};

SectionCoordinates validate_proxy_admission(
    const SectionAdmissionStatus& status,
    const WorldRtSectionPayload& payload) {
    if (!payload.available || payload.quad_count <= 0) {
        throw std::runtime_error("WORLD RT section payload is not available for native section admission");
    }
    if (payload.section_key != status.section_key) {
        throw std::runtime_error("WORLD RT section payload key does not match admitted section key");
    }
    if (payload.vertices.size()
        != static_cast<std::size_t>(payload.quad_count) * kVertexFloatsPerQuad) {
        throw std::runtime_error("WORLD RT section payload vertex count does not match admitted quad count");
    }

    SectionCoordinates coordinates{};
    if (!parse_section_key(
            status.section_key,
            coordinates.x,
            coordinates.y,
            coordinates.z)) {
        throw std::runtime_error(
            "Native section proxy key is malformed; expected x,y,z: " + status.section_key);
    }
    return coordinates;
}

}  // namespace

NativeSectionProxySlot make_native_section_proxy_slot(
    const SectionAdmissionStatus& status,
    WorldRtSectionPayload payload,
    std::uint64_t handle,
    std::uint64_t& generation,
    std::uint64_t& access_generation) {
    const SectionCoordinates coordinates = validate_proxy_admission(status, payload);
    const std::string blas_hash = payload.blas_hash.empty()
        ? geometry_blas_hash(payload.vertices, payload.quad_count)
        : payload.blas_hash;

    NativeSectionProxySlot candidate{};
    candidate.handle = handle;

    candidate.active = true;
    candidate.non_empty = status.triangle_count > 0;
    candidate.generation = ++generation;
    candidate.last_use_generation = ++access_generation;
    candidate.section_x = coordinates.x;
    candidate.section_y = coordinates.y;
    candidate.section_z = coordinates.z;
    candidate.dimension = status.dimension;
    candidate.section_key = status.section_key;
    candidate.source_hash = status.native_hash;
    candidate.proxy_hash = payload.payload_hash;
    candidate.blas_hash = blas_hash;
    candidate.quad_count = payload.quad_count;
    candidate.bounds_valid = status.compiled_geometry_world_space;
    candidate.min_x = status.compiled_geometry_min_x;
    candidate.min_y = status.compiled_geometry_min_y;
    candidate.min_z = status.compiled_geometry_min_z;
    candidate.max_x = status.compiled_geometry_max_x;
    candidate.max_y = status.compiled_geometry_max_y;
    candidate.max_z = status.compiled_geometry_max_z;
    candidate.vertices = std::move(payload.vertices);
    candidate.uvs = std::move(payload.uvs);
    candidate.materials = std::move(payload.materials);
    candidate.textures = std::move(payload.textures);
    candidate.texture_slots = std::move(payload.texture_slots);
    candidate.emitter_manifest = std::move(payload.emitter_manifest);
    return candidate;
}

}  // namespace renderer::scene
