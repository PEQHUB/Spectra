#ifndef NATIVE_RENDERER_SCENE_SECTION_GEOMETRY_H
#define NATIVE_RENDERER_SCENE_SECTION_GEOMETRY_H

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace renderer::scene {

inline constexpr int kVertexFloatsPerQuad = 12;

struct TrianglePairQuad {
    bool valid = false;
    std::array<int, 4> indices{-1, -1, -1, -1};
    std::string_view reason;
};

TrianglePairQuad quad_from_triangle_pair(
    const std::array<int, 3>& first,
    const std::array<int, 3>& second);

TrianglePairQuad quad_from_minecraft_quad_indices(const std::array<int, 6>& indices);

int face_direction_code_from_quad_vertices(const float* vertices, std::size_t float_count);

void validate_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count);

// Section coordinates identify ownership only; resource-pack model transforms are not spatially capped.
void validate_section_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count,
    int section_x,
    int section_y,
    int section_z);

std::vector<float> triangulate_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count);

std::vector<float> triangulate_section_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count,
    int section_x,
    int section_y,
    int section_z);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_GEOMETRY_H
