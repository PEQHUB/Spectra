// Portions of this file are translated from pbrt-v4, Copyright 1998-2020
// Matt Pharr, Wenzel Jakob and Greg Humphreys, under the Apache License 2.0
// (LICENSES/Apache-2.0.txt). Changes: fitted to RADSER2's emitter quads; each
// translated part names its pbrt-v4 source.
#include "emitter_manifest.h"

#include <algorithm>
#include <cmath>

#include "../material/black_body_emitters.h"
#include "gpu_hit_data.h"
#include "world_rt_material_layout.h"

namespace renderer::scene {
namespace {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vec3 vertex_at(const std::vector<float>& vertices, int quad, int corner) {
    const std::size_t base =
        static_cast<std::size_t>(quad) * kWorldRtVertexFloatsPerQuad
        + static_cast<std::size_t>(corner) * 3u;
    return Vec3{vertices[base], vertices[base + 1u], vertices[base + 2u]};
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

double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

double length(Vec3 value) {
    return std::sqrt(dot(value, value));
}

Vec3 normalize_or_up(Vec3 value) {
    const double len = length(value);
    if (len <= 0.000001) {
        return Vec3{0.0, 1.0, 0.0};
    }
    return Vec3{value.x / len, value.y / len, value.z / len};
}

double quad_area(const Vec3 (&v)[4]) {
    const double a = length(cross(subtract(v[1], v[0]), subtract(v[2], v[0]))) * 0.5;
    const double b = length(cross(subtract(v[2], v[0]), subtract(v[3], v[0]))) * 0.5;
    return a + b;
}

// The cosine of the half-angle of the cone about `axis` that holds the
// normals of the triangles (0, 1, 2) and (0, 2, 3), bounded as pbrt-v4's
// BilinearPatch::NormalBounds bounds a patch's: the least cosine between the
// axis and a face normal, clamped to [-1, 1]. A triangle without area gives
// off nothing and is left out. The axis is the normal as stored, and the
// cosine is rounded down to a float, as pbrt-v4's CompactLightBounds rounds
// the bounds it stores outward (QuantizeCos), so the stored cone holds both
// normals.
float normal_cone_cos(const Vec3 (&v)[4], const Vec3 axis) {
    const Vec3 faces[2] = {
        cross(subtract(v[1], v[0]), subtract(v[2], v[0])),
        cross(subtract(v[2], v[0]), subtract(v[3], v[0]))};
    const double axis_length = length(axis);
    double cos_theta = 1.0;
    for (const Vec3& face : faces) {
        const double face_length = length(face);
        if (face_length > 0.0 && axis_length > 0.0) {
            cos_theta = std::min(cos_theta, dot(axis, face) / (face_length * axis_length));
        }
    }
    cos_theta = std::clamp(cos_theta, -1.0, 1.0);
    const float stored = static_cast<float>(cos_theta);
    return static_cast<double>(stored) > cos_theta ? std::nextafter(stored, -1.0f) : stored;
}

// pbrt-v4 (Pharr, Jakob & Humphreys), BilinearPatch::IsRectangle, with the
// patch's p00, p10, p11 and p01 as corners 0 to 3: no two neighbouring
// corners coincide, corner 2 lies in the plane of the others, and all four
// lie equally far from their mean.
bool is_rectangle(const Vec3 (&v)[4], const Vec3 center) {
    for (int corner = 0; corner < 4; ++corner) {
        const Vec3 edge = subtract(v[(corner + 1) % 4], v[corner]);
        if (edge.x == 0.0 && edge.y == 0.0 && edge.z == 0.0) {
            return false;
        }
    }
    const Vec3 normal = cross(subtract(v[1], v[0]), subtract(v[3], v[0]));
    const Vec3 diagonal = subtract(v[2], v[0]);
    const double scale = length(normal) * length(diagonal);
    if (!(scale > 0.0) || std::abs(dot(diagonal, normal)) > 1e-5 * scale) {
        return false;
    }
    const Vec3 first = subtract(v[0], center);
    const double first_squared = dot(first, first);
    for (int corner = 1; corner < 4; ++corner) {
        const Vec3 offset = subtract(v[corner], center);
        if (std::abs(dot(offset, offset) - first_squared) > 1e-4 * first_squared) {
            return false;
        }
    }
    return true;
}

int material_emission_level(const std::int32_t* material) {
    const int flags = material[kWorldRtMaterialFlags];
    const int explicit_level =
        std::clamp<int>(material[kWorldRtMaterialLightEmission], 0, 15);
    if (explicit_level > 0) {
        return explicit_level;
    }
    return (flags & kWorldRtFlagLight) != 0 ? 15 : 0;
}

std::size_t available_material_quads(const std::vector<std::int32_t>& material_records) {
    return material_records.size() / static_cast<std::size_t>(k_gpu_hit_material_ints_per_quad);
}

std::size_t available_geometry_quads(const std::vector<float>& vertices) {
    return vertices.size() / static_cast<std::size_t>(kWorldRtVertexFloatsPerQuad);
}

void append_emitter_quad(
    SectionEmitterManifest& manifest,
    const std::vector<float>& vertices,
    const std::vector<std::int32_t>& material_records,
    int local_quad,
    int manifest_quad_index) {
    const std::int32_t* material =
        material_records.data()
        + static_cast<std::size_t>(local_quad) * k_gpu_hit_material_ints_per_quad;
    const int emission_level = material_emission_level(material);
    if (emission_level <= 0) {
        return;
    }

    SectionEmitterQuad emitter{};
    emitter.quad_index = manifest_quad_index;
    emitter.emission_level = emission_level;
    emitter.material_flags = material[kWorldRtMaterialFlags];
    emitter.sprite_index = material[kWorldRtMaterialSpriteIndex];
    if (static_cast<std::size_t>(local_quad) < available_geometry_quads(vertices)) {
        Vec3 v[4];
        Vec3 center{};
        for (int corner = 0; corner < 4; ++corner) {
            v[corner] = vertex_at(vertices, local_quad, corner);
            emitter.corners[corner][0] = static_cast<float>(v[corner].x);
            emitter.corners[corner][1] = static_cast<float>(v[corner].y);
            emitter.corners[corner][2] = static_cast<float>(v[corner].z);
            center.x += v[corner].x * 0.25;
            center.y += v[corner].y * 0.25;
            center.z += v[corner].z * 0.25;
        }
        // The cross product of a quad's diagonals is twice its vector area
        // when it is planar, and points to the side from which its corners
        // run counter-clockwise: the side Minecraft's quads face.
        const Vec3 normal =
            normalize_or_up(cross(subtract(v[2], v[0]), subtract(v[3], v[1])));
        emitter.center[0] = static_cast<float>(center.x);
        emitter.center[1] = static_cast<float>(center.y);
        emitter.center[2] = static_cast<float>(center.z);
        emitter.normal[0] = static_cast<float>(normal.x);
        emitter.normal[1] = static_cast<float>(normal.y);
        emitter.normal[2] = static_cast<float>(normal.z);
        emitter.normal_cone_cos = normal_cone_cos(
            v, Vec3{emitter.normal[0], emitter.normal[1], emitter.normal[2]});
        emitter.area = static_cast<float>(quad_area(v));
        emitter.rectangle = is_rectangle(v, center);
    }
    const std::int32_t group = material[kWorldRtMaterialEmitterGroup];
    emitter.emitter_group = group > 0 && group <= material::kEmitterGroupCount ? group : 0;
    manifest.total_area += emitter.area;
    manifest.max_emission_level = std::max(manifest.max_emission_level, emission_level);
    manifest.quads.push_back(emitter);
}

}  // namespace

SectionEmitterManifest build_section_emitter_manifest(
    const std::vector<float>& vertices,
    const std::vector<std::int32_t>& material_records,
    int quad_count) {
    SectionEmitterManifest manifest{};
    manifest.source_quad_count = std::max(0, quad_count);

    const int bounded_quad_count =
        std::min(manifest.source_quad_count, static_cast<int>(available_material_quads(material_records)));
    manifest.built = bounded_quad_count == manifest.source_quad_count;
    manifest.quads.reserve(static_cast<std::size_t>(bounded_quad_count));

    for (int q = 0; q < bounded_quad_count; ++q) {
        append_emitter_quad(manifest, vertices, material_records, q, q);
    }

    manifest.emitter_quad_count = static_cast<int>(manifest.quads.size());
    return manifest;
}

}  // namespace renderer::scene
