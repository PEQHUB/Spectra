#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "asset/model_geometry.h"

namespace renderer::mesh {

inline bool section_near_model_value(float value, float expected) {
    return std::fabs(value - expected) < 0.0001f;
}

// A cube face's plane, in model units, and the two axes across it.
struct SectionFaceAxes {
    int fixed_axis = 0;
    float fixed_value = 0.0f;
    int axis_a = 1;
    int axis_b = 2;
};

inline SectionFaceAxes section_face_axes(renderer::asset::CubeFace face) {
    using CF = renderer::asset::CubeFace;
    switch (face) {
        case CF::Down:  return {1, 0.0f, 0, 2};
        case CF::Up:    return {1, 16.0f, 0, 2};
        case CF::North: return {2, 0.0f, 0, 1};
        case CF::South: return {2, 16.0f, 0, 1};
        case CF::West:  return {0, 0.0f, 2, 1};
        case CF::East:  return {0, 16.0f, 2, 1};
    }
    return {};
}

inline bool section_full_face_quad(const renderer::asset::BakedQuad& quad) {
    const SectionFaceAxes axes = section_face_axes(quad.cullface.value_or(quad.face));

    bool has_a0 = false;
    bool has_a16 = false;
    bool has_b0 = false;
    bool has_b16 = false;
    for (const renderer::asset::BakedVertex& vertex : quad.vertices) {
        if (!section_near_model_value(vertex.position[axes.fixed_axis], axes.fixed_value)) {
            return false;
        }
        has_a0 = has_a0 || section_near_model_value(vertex.position[axes.axis_a], 0.0f);
        has_a16 = has_a16 || section_near_model_value(vertex.position[axes.axis_a], 16.0f);
        has_b0 = has_b0 || section_near_model_value(vertex.position[axes.axis_b], 0.0f);
        has_b16 = has_b16 || section_near_model_value(vertex.position[axes.axis_b], 16.0f);
    }
    return has_a0 && has_a16 && has_b0 && has_b16;
}

// The squares, 1/16 of a block a side, of each of a cell's six faces (by
// CubeFace) that a model's quads lie on: 16 rows along the face's axis_b of 16
// bits along its axis_a (section_face_axes).
struct ModelFaceCover {
    std::array<std::array<std::uint16_t, 16>, 6> faces{};
};

// A quad on its face's plane, an upright rectangle there, covers the squares
// wholly inside it. A layer lifted off the plane (lift_coplanar_quads) lies over
// what covers it already.
inline void section_add_quad_cover(const renderer::asset::BakedQuad& quad, ModelFaceCover& cover) {
    const renderer::asset::CubeFace face = quad.cullface.value_or(quad.face);
    const SectionFaceAxes axes = section_face_axes(face);
    float low_a = 16.0f;
    float high_a = 0.0f;
    float low_b = 16.0f;
    float high_b = 0.0f;
    for (const renderer::asset::BakedVertex& vertex : quad.vertices) {
        if (!section_near_model_value(vertex.position[axes.fixed_axis], axes.fixed_value)) {
            return;
        }
        low_a = std::min(low_a, vertex.position[axes.axis_a]);
        high_a = std::max(high_a, vertex.position[axes.axis_a]);
        low_b = std::min(low_b, vertex.position[axes.axis_b]);
        high_b = std::max(high_b, vertex.position[axes.axis_b]);
    }
    for (const renderer::asset::BakedVertex& vertex : quad.vertices) {
        const float a = vertex.position[axes.axis_a];
        const float b = vertex.position[axes.axis_b];
        if ((!section_near_model_value(a, low_a) && !section_near_model_value(a, high_a))
            || (!section_near_model_value(b, low_b) && !section_near_model_value(b, high_b))) {
            return;
        }
    }
    const int a0 = std::clamp(static_cast<int>(std::ceil(low_a - 0.001f)), 0, 16);
    const int a1 = std::clamp(static_cast<int>(std::floor(high_a + 0.001f)), 0, 16);
    const int b0 = std::clamp(static_cast<int>(std::ceil(low_b - 0.001f)), 0, 16);
    const int b1 = std::clamp(static_cast<int>(std::floor(high_b + 0.001f)), 0, 16);
    if (a1 <= a0) {
        return;
    }
    const std::uint16_t bits = static_cast<std::uint16_t>(((1u << a1) - 1u) & ~((1u << a0) - 1u));
    for (int b = b0; b < b1; ++b) {
        cover.faces[static_cast<std::size_t>(face)][static_cast<std::size_t>(b)] |= bits;
    }
}

// Whether a model holds a cube's six faces whole, each culled across its own
// side. What else it holds hides nothing more and changes nothing: grass_block's
// tinted layer over its sides stands clear of them (asset/model_geometry.cpp,
// lift_coplanar_quads).
inline bool section_exact_full_cube(
    const std::vector<renderer::asset::BakedQuad>& quads) {
    std::array<bool, 6> faces{};
    for (const renderer::asset::BakedQuad& quad : quads) {
        if (quad.cullface.has_value() && section_full_face_quad(quad)) {
            faces[static_cast<std::size_t>(*quad.cullface)] = true;
        }
    }
    for (bool face_present : faces) {
        if (!face_present) {
            return false;
        }
    }
    return true;
}

}  // namespace renderer::mesh
