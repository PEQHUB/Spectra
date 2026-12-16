#include "section_geometry.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace renderer::scene {
namespace {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

constexpr double kDegenerateNormalLengthSquared = 1.0e-16;

bool contains(const std::array<int, 3>& values, int needle) {
    return values[0] == needle || values[1] == needle || values[2] == needle;
}

bool has_duplicate_index(const std::array<int, 3>& values) {
    return values[0] == values[1] || values[0] == values[2] || values[1] == values[2];
}

int unique_index_in_first(const std::array<int, 3>& first, const std::array<int, 3>& second) {
    int unique_position = -1;
    for (int i = 0; i < 3; ++i) {
        if (!contains(second, first[static_cast<std::size_t>(i)])) {
            if (unique_position >= 0) {
                return -1;
            }
            unique_position = i;
        }
    }
    return unique_position;
}

int unique_value_in_first(const std::array<int, 3>& first, const std::array<int, 3>& second) {
    int unique_value = -1;
    for (int value : first) {
        if (!contains(second, value)) {
            if (unique_value >= 0) {
                return -1;
            }
            unique_value = value;
        }
    }
    return unique_value;
}

bool quad_indices_are_unique(const std::array<int, 4>& indices) {
    for (int i = 0; i < 4; ++i) {
        if (indices[static_cast<std::size_t>(i)] < 0) {
            return false;
        }
        for (int j = i + 1; j < 4; ++j) {
            if (indices[static_cast<std::size_t>(i)] == indices[static_cast<std::size_t>(j)]) {
                return false;
            }
        }
    }
    return true;
}

Vec3 subtract(Vec3 a, Vec3 b) {
    return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 cross(Vec3 a, Vec3 b) {
    return Vec3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x};
}

double length(Vec3 value) {
    return std::sqrt(value.x * value.x + value.y * value.y + value.z * value.z);
}

double length_squared(Vec3 value) {
    return value.x * value.x + value.y * value.y + value.z * value.z;
}

double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

int face_direction_code_from_normal(Vec3 normal) {
    const double ax = std::abs(normal.x);
    const double ay = std::abs(normal.y);
    const double az = std::abs(normal.z);
    if (ax <= 0.000001f && ay <= 0.000001f && az <= 0.000001f) {
        return 0;
    }
    if (ay >= ax && ay >= az) {
        return normal.y >= 0.0f ? 2 : 1;
    }
    if (az >= ax) {
        return normal.z >= 0.0f ? 4 : 3;
    }
    return normal.x >= 0.0f ? 6 : 5;
}

Vec3 vertex_at(const float* vertices, int corner) {
    const int base = corner * 3;
    return Vec3{vertices[base], vertices[base + 1], vertices[base + 2]};
}

std::string quad_label(int quad_index) {
    return "Geometry quad " + std::to_string(quad_index);
}

void validate_topology_size(const std::vector<float>& quad_vertices, int quad_count) {
    if (quad_count <= 0) {
        throw std::runtime_error("No geometry quads are available for BLAS build");
    }
    if (quad_count > std::numeric_limits<int>::max() / 2) {
        throw std::runtime_error("Geometry quad count exceeds the supported triangle topology range");
    }
    const std::size_t count = static_cast<std::size_t>(quad_count);
    if (count > std::numeric_limits<std::size_t>::max()
            / static_cast<std::size_t>(kVertexFloatsPerQuad)
        || quad_vertices.size() != count * static_cast<std::size_t>(kVertexFloatsPerQuad)) {
        throw std::runtime_error("Geometry vertex array length does not match quad topology");
    }
}

// std::isfinite, inline: an exponent of all ones is an infinity or NaN.
bool finite(const double value) {
    constexpr std::uint64_t kExponent = 0x7FF0000000000000ull;
    return (std::bit_cast<std::uint64_t>(value) & kExponent) != kExponent;
}

void validate_vertex_finite(Vec3 vertex, int quad_index, int corner) {
    if (!finite(vertex.x) || !finite(vertex.y) || !finite(vertex.z)) {
        throw std::runtime_error(
            quad_label(quad_index) + " vertex " + std::to_string(corner)
            + " contains a non-finite coordinate");
    }
}

void validate_quad_topology(const float* quad, int quad_index) {
    const Vec3 v0 = vertex_at(quad, 0);
    const Vec3 v1 = vertex_at(quad, 1);
    const Vec3 v2 = vertex_at(quad, 2);
    const Vec3 v3 = vertex_at(quad, 3);
    const Vec3 first_normal = cross(subtract(v1, v0), subtract(v2, v0));
    const Vec3 second_normal = cross(subtract(v2, v0), subtract(v3, v0));
    const bool first_nondegenerate =
        length_squared(first_normal) > kDegenerateNormalLengthSquared;
    const bool second_nondegenerate =
        length_squared(second_normal) > kDegenerateNormalLengthSquared;
    if (first_nondegenerate
        && second_nondegenerate
        && dot(first_normal, second_normal) <= 0.0) {
        throw std::runtime_error(
            quad_label(quad_index) + " has inconsistent winding or self-intersecting topology");
    }
}

void validate_quad_vertices_impl(
    const std::vector<float>& quad_vertices,
    int quad_count) {
    validate_topology_size(quad_vertices, quad_count);
    for (int q = 0; q < quad_count; ++q) {
        const float* quad =
            quad_vertices.data() + static_cast<std::size_t>(q) * kVertexFloatsPerQuad;
        for (int corner = 0; corner < 4; ++corner) {
            const Vec3 vertex = vertex_at(quad, corner);
            validate_vertex_finite(vertex, q, corner);
        }
        validate_quad_topology(quad, q);
    }
}

// Corners 0, 1, 2 then 0, 2, 3 of each quad.
std::vector<float> triangulate_validated_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count) {
    std::vector<float> triangle_vertices(static_cast<std::size_t>(quad_count) * 18u);
    const float* quad = quad_vertices.data();
    float* triangles = triangle_vertices.data();
    for (int q = 0; q < quad_count; ++q, quad += kVertexFloatsPerQuad, triangles += 18) {
        std::memcpy(triangles, quad, 9 * sizeof(float));
        std::memcpy(triangles + 9, quad, 3 * sizeof(float));
        std::memcpy(triangles + 12, quad + 6, 6 * sizeof(float));
    }
    return triangle_vertices;
}

}  // namespace

TrianglePairQuad quad_from_triangle_pair(
    const std::array<int, 3>& first,
    const std::array<int, 3>& second) {
    TrianglePairQuad result{};
    if (has_duplicate_index(first) || has_duplicate_index(second)) {
        result.reason = "degenerate-triangle-index";
        return result;
    }

    const int first_unique_position = unique_index_in_first(first, second);
    const int second_unique_value = unique_value_in_first(second, first);
    if (first_unique_position < 0 || second_unique_value < 0) {
        result.reason = "triangle-pair-not-a-quad";
        return result;
    }

    const int previous_shared = first[static_cast<std::size_t>((first_unique_position + 2) % 3)];
    const int first_unique_value = first[static_cast<std::size_t>(first_unique_position)];
    const int next_shared = first[static_cast<std::size_t>((first_unique_position + 1) % 3)];
    result.indices = std::array<int, 4>{
        previous_shared,
        first_unique_value,
        next_shared,
        second_unique_value};
    result.valid = quad_indices_are_unique(result.indices);
    result.reason = result.valid ? "triangle-pair-quad" : "triangle-pair-duplicate-output";
    return result;
}

TrianglePairQuad quad_from_minecraft_quad_indices(const std::array<int, 6>& indices) {
    TrianglePairQuad result{};
    if (indices[3] == indices[2] && indices[5] == indices[0]) {
        result.indices = std::array<int, 4>{indices[0], indices[1], indices[2], indices[4]};
        result.valid = quad_indices_are_unique(result.indices);
        result.reason = result.valid ? "minecraft-quad-six-index" : "minecraft-quad-duplicate-output";
        return result;
    }
    result.reason = "minecraft-quad-noncanonical-six-index";
    return result;
}

int face_direction_code_from_quad_vertices(const float* vertices, std::size_t float_count) {
    if (vertices == nullptr || float_count < kVertexFloatsPerQuad) {
        return 0;
    }
    const Vec3 v0 = vertex_at(vertices, 0);
    const Vec3 v1 = vertex_at(vertices, 1);
    const Vec3 v2 = vertex_at(vertices, 2);
    const Vec3 v3 = vertex_at(vertices, 3);
    Vec3 normal = cross(subtract(v1, v0), subtract(v2, v0));
    if (length(normal) <= 0.000001f) {
        normal = cross(subtract(v2, v0), subtract(v3, v0));
    }
    return face_direction_code_from_normal(normal);
}

void validate_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count) {
    validate_quad_vertices_impl(quad_vertices, quad_count);
}

void validate_section_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count,
    int section_x,
    int section_y,
    int section_z) {
    (void)section_x;
    (void)section_y;
    (void)section_z;
    validate_quad_vertices_impl(quad_vertices, quad_count);
}

std::vector<float> triangulate_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count) {
    validate_quad_vertices(quad_vertices, quad_count);
    return triangulate_validated_quad_vertices(quad_vertices, quad_count);
}

std::vector<float> triangulate_section_quad_vertices(
    const std::vector<float>& quad_vertices,
    int quad_count,
    int section_x,
    int section_y,
    int section_z) {
    validate_section_quad_vertices(
        quad_vertices,
        quad_count,
        section_x,
        section_y,
        section_z);
    return triangulate_validated_quad_vertices(quad_vertices, quad_count);
}

}  // namespace renderer::scene
