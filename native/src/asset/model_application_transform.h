#pragma once

#include <array>
#include <stdexcept>
#include <vector>

#include "asset/block_state_definition.h"
#include "asset/model_geometry.h"

namespace renderer::asset {

inline int model_application_quarter_turns(int degrees) {
    if (degrees % 90 != 0) {
        throw std::runtime_error("blockstate rotation must be a multiple of 90");
    }
    return ((degrees / 90) % 4 + 4) % 4;
}

inline bool model_application_is_identity(const ModelApplication& application) {
    return model_application_quarter_turns(application.x) == 0
        && model_application_quarter_turns(application.y) == 0
        && model_application_quarter_turns(application.z) == 0;
}

namespace model_application_detail {

using Vector = std::array<float, 3>;

// Quadrant.fromXYZAngles: BLOCK_ROT_X/Y/Z_90, applied X then Y then Z.
// All three are negative right-handed quarter turns in the pinned 26.2 engine.
inline Vector rotate(Vector value, int x, int y, int z) {
    for (int i = 0; i < x; ++i) value = {value[0], value[2], -value[1]};
    for (int i = 0; i < y; ++i) value = {-value[2], value[1], value[0]};
    for (int i = 0; i < z; ++i) value = {value[1], -value[0], value[2]};
    return value;
}

inline float dot(const Vector& a, const Vector& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

inline Vector normal(CubeFace face) {
    switch (face) {
        case CubeFace::Down: return {0, -1, 0};
        case CubeFace::Up: return {0, 1, 0};
        case CubeFace::North: return {0, 0, -1};
        case CubeFace::South: return {0, 0, 1};
        case CubeFace::West: return {-1, 0, 0};
        case CubeFace::East: return {1, 0, 0};
    }
    throw std::runtime_error("invalid model face");
}

inline CubeFace nearest_face(const Vector& value) {
    // Direction.values order and strict positive maximum, including ties.
    CubeFace result = CubeFace::Up;
    float maximum = 0;
    for (CubeFace face : {CubeFace::Down, CubeFace::Up, CubeFace::North,
                         CubeFace::South, CubeFace::West, CubeFace::East}) {
        const float projection = dot(value, normal(face));
        if (projection > maximum) { maximum = projection; result = face; }
    }
    return result;
}

struct FaceBasis { Vector u; Vector v; };

// BlockMath.VANILLA_UV_TRANSFORM_LOCAL_TO_GLOBAL columns, not geometry tangents.
inline FaceBasis uv_basis(CubeFace face) {
    switch (face) {
        case CubeFace::Down: return {{1,0,0}, {0,0,1}};
        case CubeFace::Up: return {{1,0,0}, {0,0,-1}};
        case CubeFace::North: return {{-1,0,0}, {0,1,0}};
        case CubeFace::South: return {{1,0,0}, {0,1,0}};
        case CubeFace::West: return {{0,0,1}, {0,1,0}};
        case CubeFace::East: return {{0,0,-1}, {0,1,0}};
    }
    throw std::runtime_error("invalid UV-lock face");
}

inline void lock_uvs(BakedQuad& quad, int x, int y, int z) {
    // FaceBakery uses the authored face, before any element/model rotation.
    const auto source = uv_basis(quad.face);
    const auto target = uv_basis(nearest_face(rotate(normal(quad.face), x, y, z)));
    const auto rotated_u = rotate(source.u, x, y, z);
    const auto rotated_v = rotate(source.v, x, y, z);
    // F = targetBasis^-1 * R * sourceBasis. Orthogonal inverse F^-1 = F^T.
    const float f00 = dot(target.u, rotated_u), f01 = dot(target.u, rotated_v);
    const float f10 = dot(target.v, rotated_u), f11 = dot(target.v, rotated_v);
    for (auto& vertex : quad.vertices) {
        const float u = vertex.uv[0] - 0.5f, v = vertex.uv[1] - 0.5f;
        vertex.uv = {f00*u + f10*v + 0.5f, f01*u + f11*v + 0.5f};
    }
}

}  // namespace model_application_detail

inline void apply_model_application_transform(
    std::vector<BakedQuad>& quads, const ModelApplication& application) {
    const int x = model_application_quarter_turns(application.x);
    const int y = model_application_quarter_turns(application.y);
    const int z = model_application_quarter_turns(application.z);
    if (x == 0 && y == 0 && z == 0) return;
    using namespace model_application_detail;
    for (auto& quad : quads) {
        if (application.uvlock) lock_uvs(quad, x, y, z);
        for (auto& vertex : quad.vertices) {
            Vector point = vertex.position;
            for (auto& component : point) component -= 8.0f;
            point = rotate(point, x, y, z);
            for (auto& component : point) component += 8.0f;
            vertex.position = point;
        }
        quad.normal = rotate(quad.normal, x, y, z);
        quad.face = nearest_face(quad.normal);
        if (quad.cullface) {
            quad.cullface = nearest_face(rotate(normal(*quad.cullface), x, y, z));
        }
    }
}

}  // namespace renderer::asset
