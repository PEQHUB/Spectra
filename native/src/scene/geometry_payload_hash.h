#ifndef NATIVE_RENDERER_SCENE_GEOMETRY_PAYLOAD_HASH_H
#define NATIVE_RENDERER_SCENE_GEOMETRY_PAYLOAD_HASH_H

#include <cstdint>
#include <string>
#include <vector>

namespace renderer::scene {

// The quads' content: positions, UVs, materials (their texture slots
// included) and material ids, and the texture store the slots index, whose
// identity differs for every resource generation.
std::string geometry_hash(
    const std::vector<float>& vertices,
    const std::vector<float>& uvs,
    const std::vector<int32_t>& material_records,
    const std::vector<std::uint64_t>& material_ids,
    std::uint64_t texture_store_id,
    int quad_count);

std::string geometry_blas_hash(
    const std::vector<float>& vertices,
    int quad_count);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_GEOMETRY_PAYLOAD_HASH_H
