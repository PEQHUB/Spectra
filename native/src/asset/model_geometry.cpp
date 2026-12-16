#include "model_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace renderer::asset {
namespace {

// Right-handed rotation of `v` about a single axis by `angle` (cos/sin precomputed) -
// the same convention as vanilla's Quaternionf.rotateAxis used by FaceBakery.
std::array<float, 3> rotate_about_axis(const std::array<float, 3>& v, char axis,
                                       float cos_a, float sin_a) {
    switch (axis) {
        case 'x': return {v[0], v[1] * cos_a - v[2] * sin_a, v[1] * sin_a + v[2] * cos_a};
        case 'y': return {v[0] * cos_a + v[2] * sin_a, v[1], -v[0] * sin_a + v[2] * cos_a};
        case 'z': return {v[0] * cos_a - v[1] * sin_a, v[0] * sin_a + v[1] * cos_a, v[2]};
        default:  return v;
    }
}

float single_axis_rescale_factor(float cos_a, float sin_a) {
    const float max_component = std::max(std::fabs(cos_a), std::fabs(sin_a));
    return max_component > 1e-6f ? 1.0f / max_component : 1.0f;
}

// Apply a model element's rotation to a baked quad: rotate each vertex about `origin`
// (optionally using Minecraft 26.2's matrix-derived rescale on the perpendicular axes)
// and rotate the normal.
void apply_element_rotation(BakedQuad& quad, const ElementRotation& rotation) {
    constexpr float kPi = 3.14159265358979323846f;
    const float radians = rotation.angle * kPi / 180.0f;
    const float cos_a = std::cos(radians);
    const float sin_a = std::sin(radians);
    const float rescale = rotation.rescale ? single_axis_rescale_factor(cos_a, sin_a) : 1.0f;
    for (BakedVertex& vertex : quad.vertices) {
        std::array<float, 3> delta = {
            vertex.position[0] - rotation.origin[0],
            vertex.position[1] - rotation.origin[1],
            vertex.position[2] - rotation.origin[2]};
        // Rescale the two axes perpendicular to the rotation axis. The scale is uniform in
        // that plane, so it commutes with the in-plane rotation.
        if (rotation.rescale) {
            if (rotation.axis != 'x') delta[0] *= rescale;
            if (rotation.axis != 'y') delta[1] *= rescale;
            if (rotation.axis != 'z') delta[2] *= rescale;
        }
        delta = rotate_about_axis(delta, rotation.axis, cos_a, sin_a);
        vertex.position = {
            delta[0] + rotation.origin[0],
            delta[1] + rotation.origin[1],
            delta[2] + rotation.origin[2]};
    }
    std::array<float, 3> normal = rotate_about_axis(quad.normal, rotation.axis, cos_a, sin_a);
    const float length =
        std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
    if (length > 1e-6f) {
        normal = {normal[0] / length, normal[1] / length, normal[2] / length};
    }
    quad.normal = normal;
}

#include "model_face_geometry.inl"

// Two quads in one plane would hit at random: a ray meets both at the same
// distance, and Vulkan leaves the tie to traversal order. Minecraft draws a
// later element over an earlier one in the same plane (grass_block's tinted
// side overlay over its side), so a quad that lies in the plane of an earlier
// quad it overlaps, the n-th such, stands n/2048 of a block out along its
// normal: under a connected-texture overlay's 1/1024 (section_mesher.cpp,
// ctm_overlay_quad), and under the 1/500 rays start from a surface
// (kRayOriginOffset). Model units are 1/16 of a block.
void lift_coplanar_quads(std::vector<BakedQuad>& quads) {
    constexpr float kLiftPerLayer = 16.0f / 2048.0f;
    const auto dot = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    // The quad's extent in its plane: its corners on the two axes the
    // normal's largest component leaves.
    const auto extent = [](const BakedQuad& quad, int axis) {
        float low = quad.vertices[0].position[static_cast<std::size_t>(axis)];
        float high = low;
        for (const BakedVertex& vertex : quad.vertices) {
            low = std::min(low, vertex.position[static_cast<std::size_t>(axis)]);
            high = std::max(high, vertex.position[static_cast<std::size_t>(axis)]);
        }
        return std::pair<float, float>{low, high};
    };
    std::vector<int> layers(quads.size(), 0);
    for (std::size_t later = 1; later < quads.size(); ++later) {
        const BakedQuad& quad = quads[later];
        const std::array<float, 3>& normal = quad.normal;
        int major = 0;
        for (int axis = 1; axis < 3; ++axis) {
            if (std::abs(normal[static_cast<std::size_t>(axis)]) > std::abs(normal[static_cast<std::size_t>(major)])) {
                major = axis;
            }
        }
        const int u = (major + 1) % 3;
        const int v = (major + 2) % 3;
        const float plane = dot(normal, quad.vertices[0].position);
        for (std::size_t earlier = 0; earlier < later; ++earlier) {
            const BakedQuad& other = quads[earlier];
            if (dot(normal, other.normal) < 0.9999f || std::abs(dot(normal, other.vertices[0].position) - plane) > 1.0e-3f) {
                continue;
            }
            const auto [quad_u0, quad_u1] = extent(quad, u);
            const auto [quad_v0, quad_v1] = extent(quad, v);
            const auto [other_u0, other_u1] = extent(other, u);
            const auto [other_v0, other_v1] = extent(other, v);
            if (std::min(quad_u1, other_u1) - std::max(quad_u0, other_u0) > 1.0e-3f
                && std::min(quad_v1, other_v1) - std::max(quad_v0, other_v0) > 1.0e-3f) {
                ++layers[later];
            }
        }
    }
    for (std::size_t index = 0; index < quads.size(); ++index) {
        if (layers[index] == 0) {
            continue;
        }
        const float lift = kLiftPerLayer * static_cast<float>(layers[index]);
        for (BakedVertex& vertex : quads[index].vertices) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                vertex.position[axis] += quads[index].normal[axis] * lift;
            }
        }
    }
}

// The axis a quad's plane is square to, when its normal lies along one and its
// corners on one plane across it; -1 otherwise.
int square_axis(const BakedQuad& quad) {
    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(quad.normal[static_cast<std::size_t>(axis)]) < 0.9999f) {
            continue;
        }
        const float plane = quad.vertices[0].position[static_cast<std::size_t>(axis)];
        for (const BakedVertex& vertex : quad.vertices) {
            if (std::abs(vertex.position[static_cast<std::size_t>(axis)] - plane) > 1.0e-3f) {
                return -1;
            }
        }
        return axis;
    }
    return -1;
}

}  // namespace

void bind_layers(std::vector<BakedQuad>& quads) {
    // How far over its quad a layer may lie, and how near its corners must
    // lie to the quad's across the plane (model units).
    constexpr float kReach = 1.0f;
    constexpr float kTolerance = 1.0e-3f;
    constexpr float kLift = 16.0f / 2048.0f;
    const std::size_t count = quads.size();
    if (count < 2) {
        return;
    }
    // Each quad's square axis, once. A layer and its quad share their
    // cullface, that axis and their normals' side along it (the tests
    // below), so where no two quads that may take part share all three, as
    // in most cells, none binds.
    constexpr std::size_t kInlineQuads = 32;
    std::array<int, kInlineQuads> inline_axes{};
    std::vector<int> spilled_axes;
    int* axis_of = inline_axes.data();
    if (count > kInlineQuads) {
        spilled_axes.resize(count);
        axis_of = spilled_axes.data();
    }
    std::uint64_t seen = 0;
    bool may_bind = false;
    for (std::size_t i = 0; i < count; ++i) {
        const BakedQuad& quad = quads[i];
        const int axis = square_axis(quad);
        axis_of[i] = axis;
        if (may_bind || axis < 0 || quad.element_emission > 0) {
            continue;
        }
        const float along = quad.normal[static_cast<std::size_t>(axis)];
        if (along != along) {
            // A NaN normal passes the side test below either way.
            may_bind = true;
            continue;
        }
        const std::uint32_t cull = quad.cullface.has_value() ? 1u + static_cast<std::uint32_t>(*quad.cullface) : 0u;
        const std::uint32_t key = (cull * 3u + static_cast<std::uint32_t>(axis)) * 2u + (along > 0.0f ? 1u : 0u);
        const std::uint64_t bit = std::uint64_t{1} << key;
        may_bind = (seen & bit) != 0;
        seen |= bit;
    }
    if (!may_bind) {
        return;
    }
    std::vector<int> base_of(count, -1);
    std::vector<int> layer_of(count, -1);
    std::vector<int> turn_of(count, 0);
    for (std::size_t l = 0; l < count; ++l) {
        const BakedQuad& layer = quads[l];
        const int axis = axis_of[l];
        if (layer_of[l] >= 0 || axis < 0 || layer.element_emission > 0) {
            continue;
        }
        const std::size_t a = static_cast<std::size_t>(axis);
        const std::size_t u = (a + 1) % 3;
        const std::size_t v = (a + 2) % 3;
        const float sign = layer.normal[a] > 0.0f ? 1.0f : -1.0f;
        for (std::size_t b = 0; b < count && base_of[l] < 0; ++b) {
            const BakedQuad& base = quads[b];
            if (b == l || base_of[b] >= 0 || layer_of[b] >= 0 || base.element_emission > 0
                || base.cullface != layer.cullface || axis_of[b] != axis || base.normal[a] * sign < 0.9999f) {
                continue;
            }
            // Over the quad, or in its plane and drawn after it.
            const float offset = (layer.vertices[0].position[a] - base.vertices[0].position[a]) * sign;
            if (offset < -kTolerance || offset > kReach + kTolerance || (offset <= kTolerance && b > l)) {
                continue;
            }
            // Its corners over the quad's, in the same turn.
            for (int turn = 0; turn < 4; ++turn) {
                bool over = true;
                for (std::size_t k = 0; k < 4 && over; ++k) {
                    const BakedVertex& mine = layer.vertices[(k + static_cast<std::size_t>(turn)) % 4];
                    over = std::abs(mine.position[u] - base.vertices[k].position[u]) <= kTolerance
                        && std::abs(mine.position[v] - base.vertices[k].position[v]) <= kTolerance;
                }
                if (over) {
                    base_of[l] = static_cast<int>(b);
                    layer_of[b] = static_cast<int>(l);
                    turn_of[l] = turn;
                    break;
                }
            }
        }
    }
    if (std::all_of(base_of.begin(), base_of.end(), [](const int base) { return base < 0; })) {
        return;
    }
    std::vector<BakedQuad> ordered;
    ordered.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        if (base_of[index] >= 0) {
            continue;
        }
        ordered.push_back(std::move(quads[index]));
        const int l = layer_of[index];
        if (l < 0) {
            continue;
        }
        BakedQuad layer = std::move(quads[static_cast<std::size_t>(l)]);
        const BakedQuad& base = ordered.back();
        const std::size_t turn = static_cast<std::size_t>(turn_of[static_cast<std::size_t>(l)]);
        std::array<BakedVertex, 4> vertices{};
        for (std::size_t k = 0; k < 4; ++k) {
            vertices[k].uv = layer.vertices[(k + turn) % 4].uv;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                vertices[k].position[axis] = base.vertices[k].position[axis] + base.normal[axis] * kLift;
            }
        }
        layer.vertices = vertices;
        layer.normal = base.normal;
        layer.layer = true;
        ordered.push_back(std::move(layer));
    }
    quads = std::move(ordered);
}

std::vector<BakedQuad> bake_block_model(const ResolvedBlockModel& model) {
    std::vector<BakedQuad> quads;
    for (const BlockModelElement& element : model.elements) {
        for (const auto& [face, model_face] : element.faces) {
            const FaceGeometry geometry = face_geometry(face, element.from, element.to);
            const std::array<float, 4>& uv = model_face.uv_explicit ? model_face.uv : geometry.default_uv;

            const float u1 = uv[0] / 16.0f;
            const float v1 = uv[1] / 16.0f;
            const float u2 = uv[2] / 16.0f;
            const float v2 = uv[3] / 16.0f;

            // Corner UVs aligned to the positions order ([0,0]=top-left convention).
            std::array<std::array<float, 2>, 4> corner_uv = {{{u1, v1}, {u1, v2}, {u2, v2}, {u2, v1}}};

            // Face rotation: rotate the texture in 90° steps by cycling the corner
            // assignment (set of corners is preserved; per-vertex pairing rotates).
            const int steps = (((model_face.rotation / 90) % 4) + 4) % 4;

            BakedQuad quad{};
            quad.face = face;
            quad.normal = geometry.normal;
            quad.texture = intern_texture(model_face.texture);
            quad.force_translucent = model_face.force_translucent;
            quad.tintindex = model_face.tintindex;
            quad.cullface = model_face.cullface;
            quad.element_emission = element.light_emission;
            for (int i = 0; i < 4; ++i) {
                quad.vertices[i].position = geometry.positions[i];
                quad.vertices[i].uv = corner_uv[static_cast<std::size_t>((i + steps) % 4)];
            }
            if (element.rotation.has_value()) {
                apply_element_rotation(quad, *element.rotation);
            }
            quads.push_back(std::move(quad));
        }
    }
    lift_coplanar_quads(quads);
    bind_layers(quads);
    return quads;
}

}  // namespace renderer::asset
