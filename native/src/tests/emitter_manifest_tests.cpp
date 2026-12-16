#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "../scene/emitter_manifest.h"
#include "../scene/gpu_hit_data.h"
#include "../scene/section_store.h"
#include "test_support.h"

namespace {

using renderer::tests::require;
using renderer::tests::require_equal;
using renderer::tests::require_near;

constexpr std::int32_t kWorldRtFlagLight = 32;

void append_quad_vertices(
    std::vector<float>& vertices,
    float x0,
    float y0,
    float z0,
    float x1,
    float y1,
    float z1,
    float x2,
    float y2,
    float z2,
    float x3,
    float y3,
    float z3) {
    const float values[] = {
        x0, y0, z0,
        x1, y1, z1,
        x2, y2, z2,
        x3, y3, z3};
    vertices.insert(vertices.end(), std::begin(values), std::end(values));
}

void append_material(
    std::vector<std::int32_t>& materials,
    std::int32_t flags,
    std::int32_t emission_level,
    std::int32_t sprite_index,
    std::int32_t block_light,
    std::int32_t sky_light) {
    const std::int32_t record[renderer::scene::k_gpu_hit_material_ints_per_quad] = {
        0xFF8800,
        flags,
        emission_level,
        1,
        sprite_index,
        0,
        0xFFFFFF,
        0,
        2,
        2,
        -1,
        0,
        block_light,
        sky_light,
        (sky_light << 16) | block_light,
        (sky_light << 16) | block_light};
    materials.insert(materials.end(), std::begin(record), std::end(record));
}

void test_emitter_manifest_extracts_material_emitters() {
    std::vector<float> vertices;
    append_quad_vertices(vertices, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1);
    append_quad_vertices(vertices, 2, 0, 0, 4, 0, 0, 4, 0, 2, 2, 0, 2);

    std::vector<std::int32_t> materials;
    append_material(materials, 0, 0, -1, 15, 15);
    append_material(materials, kWorldRtFlagLight, 12, 4, 0, 0);

    const renderer::scene::SectionEmitterManifest manifest =
        renderer::scene::build_section_emitter_manifest(vertices, materials, 2);

    require(manifest.built, "emitter manifest built from complete geometry/material table");
    require_equal(manifest.source_quad_count, 2, "emitter manifest source quads");
    require_equal(manifest.emitter_quad_count, 1, "emitter manifest emitter quads");
    require_equal(manifest.max_emission_level, 12, "emitter manifest max emission");
    require_near(manifest.total_area, 4.0f, "emitter manifest total area");

    const renderer::scene::SectionEmitterQuad& emitter = manifest.quads.front();
    require_equal(emitter.quad_index, 1, "emitter quad index");
    require_equal(emitter.sprite_index, 4, "emitter sprite index");
    require_equal(emitter.material_flags, kWorldRtFlagLight, "emitter material flags");
    require_near(emitter.center[0], 3.0f, "emitter center x");
    require_near(emitter.center[1], 0.0f, "emitter center y");
    require_near(emitter.center[2], 1.0f, "emitter center z");
    require(std::fabs(std::fabs(emitter.normal[1]) - 1.0f) < 0.0001f, "emitter normal is normalized");
}

void test_emitter_manifest_ignores_lightmap_without_emissive_material() {
    std::vector<float> vertices;
    append_quad_vertices(vertices, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1);

    std::vector<std::int32_t> materials;
    append_material(materials, 0, 0, -1, 15, 15);

    const renderer::scene::SectionEmitterManifest manifest =
        renderer::scene::build_section_emitter_manifest(vertices, materials, 1);

    require(manifest.built, "emitter manifest built with lightmap-only material");
    require_equal(manifest.emitter_quad_count, 0, "lightmap-only material is not an emitter");
    require_equal(manifest.max_emission_level, 0, "lightmap-only material has no emission");
    require_near(manifest.total_area, 0.0f, "lightmap-only material has no emitter area");
}

void test_emitter_manifest_builds_from_material_only_selected_table() {
    std::vector<float> vertices;
    std::vector<std::int32_t> materials;
    append_material(materials, kWorldRtFlagLight, 15, 8, 0, 0);

    const renderer::scene::SectionEmitterManifest manifest =
        renderer::scene::build_section_emitter_manifest(vertices, materials, 1);

    require(manifest.built, "emitter manifest builds from selected material table without CPU vertices");
    require_equal(manifest.emitter_quad_count, 1, "material-only emitter quad count");
    require_equal(manifest.max_emission_level, 15, "material-only max emission");
    require_near(manifest.total_area, 0.0f, "material-only emitter has no sampled area yet");
    require_equal(manifest.quads.front().sprite_index, 8, "material-only emitter keeps sprite index");
}

void test_emitter_manifest_tells_rectangles_from_other_quads() {
    std::vector<float> vertices;
    // A square; a lava side face with corner heights 0.5 and 0.75, a
    // trapezoid facing north; a lava top with four corner heights, not planar.
    append_quad_vertices(vertices, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0);
    append_quad_vertices(vertices, 0, 0, 0, 0, 0.5f, 0, 1, 0.75f, 0, 1, 0, 0);
    append_quad_vertices(vertices, 0, 0.9f, 0, 0, 0.5f, 1, 1, 0.3f, 1, 1, 0.6f, 0);

    std::vector<std::int32_t> materials;
    for (int quad = 0; quad < 3; ++quad) {
        append_material(materials, kWorldRtFlagLight, 15, -1, 0, 0);
    }

    const renderer::scene::SectionEmitterManifest manifest =
        renderer::scene::build_section_emitter_manifest(vertices, materials, 3);

    require_equal(manifest.emitter_quad_count, 3, "every lit quad is an emitter");
    require(manifest.quads[0].rectangle, "a square is a rectangle");
    require(
        manifest.quads[0].normal[1] == 1.0f && manifest.quads[0].corners[2][0] == 1.0f,
        "a square faces up and keeps its corners");
    // (0.5 + 0.75) / 2 m^2, facing -z.
    const renderer::scene::SectionEmitterQuad& side = manifest.quads[1];
    require(!side.rectangle, "a trapezoid is not a rectangle");
    require_near(side.area, 0.625f, "a trapezoid's area");
    require(side.normal[2] == -1.0f, "a trapezoid faces the side its corners wind toward");
    require(
        manifest.quads[0].normal_cone_cos == 1.0f && side.normal_cone_cos == 1.0f,
        "a planar quad's normals are its normal");
    require(!manifest.quads[2].rectangle, "a quad that is not planar is not a rectangle");
    // The top's triangles face (.2, 1, .4) and (.3, 1, .3) about its normal
    // (.5, 2, .7); the second lies farther off it, at cos
    // 2.36 / sqrt(1.18 x 4.74).
    require_near(
        manifest.quads[2].normal_cone_cos,
        0.99788807f,
        "a folded quad's normal cone holds both triangles' normals");
}

void test_emitter_manifest_marks_incomplete_inputs() {
    std::vector<float> vertices;
    append_quad_vertices(vertices, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1);

    std::vector<std::int32_t> materials;

    const renderer::scene::SectionEmitterManifest manifest =
        renderer::scene::build_section_emitter_manifest(vertices, materials, 1);

    require(!manifest.built, "emitter manifest reports incomplete input table");
    require_equal(manifest.source_quad_count, 1, "incomplete manifest records requested quads");
    require_equal(manifest.emitter_quad_count, 0, "incomplete manifest emits no quads");
}

}  // namespace

int main() {
    try {
        test_emitter_manifest_extracts_material_emitters();
        test_emitter_manifest_ignores_lightmap_without_emissive_material();
        test_emitter_manifest_builds_from_material_only_selected_table();
        test_emitter_manifest_tells_rectangles_from_other_quads();
        test_emitter_manifest_marks_incomplete_inputs();
        std::cout << "emitter_manifest_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "emitter_manifest_tests failed: " << error.what() << "\n";
        return 1;
    }
}
