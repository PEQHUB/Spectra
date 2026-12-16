#include "asset/model_geometry.h"
#include "asset/model_application_transform.h"

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <utility>

using renderer::asset::BakedQuad;
using renderer::asset::BlockModelElement;
using renderer::asset::BlockModelFace;
using renderer::asset::CubeFace;
using renderer::asset::ResolvedBlockModel;
using renderer::asset::bake_block_model;

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

#include "asset_geometry_reference_tests.inl"
#include "model_application_reference_tests.inl"

}  // namespace

int main(int argc,char** argv) {
    // argv[1] the face UV oracle, argv[2] the model-application oracle, both
    // from the pinned Minecraft (mod/src/test/java/renderer/host).
    if (argc != 3) return 2;
    test_engine_face_uv_reference(argv[1]);
    test_engine_model_application_reference(argv[2]);
    {
        ResolvedBlockModel model;
        BlockModelElement element;
        auto face = texface("minecraft:block/glass");
        face.force_translucent = true;
        element.faces.emplace(CubeFace::South, face);
        model.elements.push_back(element);
        const auto baked = bake_block_model(model);
        check(baked.size() == 1 && baked[0].force_translucent,
            "baking preserves structured material translucency");
    }
    // --- full unit cube: every face's geometry + outward winding + full default UV ---
    ResolvedBlockModel cube;
    {
        BlockModelElement e;
        e.from = {0, 0, 0};
        e.to = {16, 16, 16};
        for (CubeFace f : {CubeFace::Down, CubeFace::Up, CubeFace::North, CubeFace::South,
                           CubeFace::West, CubeFace::East}) {
            e.faces.emplace(f, texface("minecraft:block/stone"));
        }
        cube.elements.push_back(e);
    }
    const auto cube_quads = bake_block_model(cube);
    check(cube_quads.size() == 6, "cube: one quad per face");
    const auto cube_by_face = by_face(cube_quads);

    struct Expect {
        CubeFace face;
        V3 normal;
        int fixed_axis;   // 0=x,1=y,2=z
        float fixed_value;
    };
    const Expect expects[6] = {
        {CubeFace::Down, {0, -1, 0}, 1, 0},
        {CubeFace::Up, {0, 1, 0}, 1, 16},
        {CubeFace::North, {0, 0, -1}, 2, 0},
        {CubeFace::South, {0, 0, 1}, 2, 16},
        {CubeFace::West, {-1, 0, 0}, 0, 0},
        {CubeFace::East, {1, 0, 0}, 0, 16},
    };

    const std::set<std::pair<int, int>> full_uv = {{0, 0}, {0, 1000}, {1000, 0}, {1000, 1000}};

    for (const Expect& ex : expects) {
        const auto it = cube_by_face.find(ex.face);
        if (it == cube_by_face.end()) {
            check(false, "cube: face present");
            continue;
        }
        const BakedQuad& q = it->second;

        // stored outward normal correct
        check(approx3({q.normal[0], q.normal[1], q.normal[2]}, ex.normal.x, ex.normal.y, ex.normal.z),
              "cube: stored normal is outward");

        // winding produces that same outward normal (this is the real correctness check)
        const V3 geo = normalize(cross(sub(vertex(q, 1), vertex(q, 0)), sub(vertex(q, 2), vertex(q, 0))));
        check(approx3(geo, ex.normal.x, ex.normal.y, ex.normal.z), "cube: winding normal == outward");

        // all four vertices lie on the face plane, and span the unit-cube face
        std::set<std::pair<int, int>> spanned;
        bool plane_ok = true;
        for (int i = 0; i < 4; ++i) {
            const V3 p = vertex(q, i);
            const float axis = (ex.fixed_axis == 0 ? p.x : ex.fixed_axis == 1 ? p.y : p.z);
            if (!approx(axis, ex.fixed_value)) plane_ok = false;
            int a = 0, b = 0;
            if (ex.fixed_axis == 0) { a = (int)std::lround(p.y); b = (int)std::lround(p.z); }
            else if (ex.fixed_axis == 1) { a = (int)std::lround(p.x); b = (int)std::lround(p.z); }
            else { a = (int)std::lround(p.x); b = (int)std::lround(p.y); }
            spanned.insert({a, b});
        }
        check(plane_ok, "cube: 4 vertices on the face plane");
        check((spanned == std::set<std::pair<int, int>>{{0, 0}, {0, 16}, {16, 0}, {16, 16}}),
              "cube: 4 vertices are the face corners");

        check(uv_corner_set(q) == full_uv, "cube: default UV covers full [0..1] rect");
        check(renderer::asset::texture_id(q.texture) == "minecraft:block/stone" && q.tintindex == -1, "cube: texture + untinted");
    }

    // --- partial element: a bottom slab's north face has a HALF-height default UV ---
    ResolvedBlockModel slab;
    {
        BlockModelElement e;
        e.from = {0, 0, 0};
        e.to = {16, 8, 16};
        e.faces.emplace(CubeFace::North, texface("minecraft:block/stone"));
        e.faces.emplace(CubeFace::Up, texface("minecraft:block/stone"));
        slab.elements.push_back(e);
    }
    const auto slab_by_face = by_face(bake_block_model(slab));
    {
        const BakedQuad& north = slab_by_face.at(CubeFace::North);
        // Pinned engine north UV selects the bottom half: [0,8,16,16].
        const std::set<std::pair<int, int>> half = {{0, 500}, {0, 1000}, {1000, 500}, {1000, 1000}};
        check(uv_corner_set(north) == half, "slab north: default UV is half-height");
        // up face is still full 16x16 (top of a slab is a full texture)
        check(uv_corner_set(slab_by_face.at(CubeFace::Up)) == full_uv, "slab up: default UV full");
    }

    // --- cutout-style flat geometry: panes/overlays are valid zero-thickness quads ---
    // TODO(native asset parity): real Minecraft short_grass/vine/redstone fixtures should
    // be loaded from selected resource-pack model JSON once pack model discovery is wired
    // into this layer. This synthetic fixture captures the current baked-quad behavior.
    {
        ResolvedBlockModel pane;
        BlockModelElement e;
        e.from = {0, 0, 16};
        e.to = {16, 16, 16};
        e.faces.emplace(CubeFace::North, texface("minecraft:block/vine"));
        e.faces.emplace(CubeFace::South, texface("minecraft:block/vine"));
        pane.elements.push_back(e);

        const auto pane_by_face = by_face(bake_block_model(pane));
        check(pane_by_face.size() == 2, "pane: two coincident one-sided faces bake");
        check(approx3({pane_by_face.at(CubeFace::North).normal[0],
                       pane_by_face.at(CubeFace::North).normal[1],
                       pane_by_face.at(CubeFace::North).normal[2]},
                      0.0f, 0.0f, -1.0f),
              "pane: north normal stays outward");
        check(approx3({pane_by_face.at(CubeFace::South).normal[0],
                       pane_by_face.at(CubeFace::South).normal[1],
                       pane_by_face.at(CubeFace::South).normal[2]},
                      0.0f, 0.0f, 1.0f),
              "pane: south normal stays outward");
        for (const auto& [face, quad] : pane_by_face) {
            (void)face;
            for (int i = 0; i < 4; ++i) {
                check(approx(vertex(quad, i).z, 16.0f), "pane: every vertex lies on z=16");
            }
            check(uv_corner_set(quad) == full_uv, "pane: flat wall card keeps full UV");
        }
    }

    {
        ResolvedBlockModel overlay;
        BlockModelElement e;
        e.from = {0, 16, 0};
        e.to = {16, 16, 16};
        e.faces.emplace(CubeFace::Up, texface("minecraft:block/redstone_dust_line0"));
        overlay.elements.push_back(e);

        const auto quads = bake_block_model(overlay);
        check(quads.size() == 1, "overlay: one redstone-like top card bakes");
        const BakedQuad& up = quads[0];
        check(up.face == CubeFace::Up, "overlay: face identity is up");
        for (int i = 0; i < 4; ++i) {
            check(approx(vertex(up, i).y, 16.0f), "overlay: every vertex lies on y=16");
        }
        check(uv_corner_set(up) == full_uv, "overlay: top card keeps full UV");
    }

    // --- explicit UV + face rotation are honored ---
    ResolvedBlockModel rotated;
    {
        BlockModelElement e;
        e.from = {0, 0, 0};
        e.to = {16, 16, 16};
        BlockModelFace up = texface("minecraft:block/stone");
        up.uv = {0, 0, 8, 16};
        up.uv_explicit = true;
        up.rotation = 90;
        e.faces.emplace(CubeFace::Up, up);
        rotated.elements.push_back(e);
    }
    {
        const auto rotated_quads = bake_block_model(rotated);
        const BakedQuad& up = rotated_quads[0];
        const std::set<std::pair<int, int>> rect = {{0, 0}, {0, 1000}, {500, 0}, {500, 1000}};
        check(uv_corner_set(up) == rect, "rotated: explicit UV rect [0,0,8,16] honored");

        // rotation must actually permute the per-vertex pairing vs the unrotated case
        ResolvedBlockModel unrot = rotated;
        unrot.elements[0].faces.at(CubeFace::Up).rotation = 0;
        const auto unrotated_quads = bake_block_model(unrot);
        const BakedQuad& up0 = unrotated_quads[0];
        bool differs = false;
        for (int i = 0; i < 4; ++i) {
            if (!approx(up.vertices[i].uv[0], up0.vertices[i].uv[0]) ||
                !approx(up.vertices[i].uv[1], up0.vertices[i].uv[1])) {
                differs = true;
            }
        }
        check(differs, "rotated: rotation=90 changes per-vertex UV assignment");
    }

    {
        // GEO-1: a west face (normal -X) rotated +45 deg about Y becomes a diagonal normal,
        // matching vanilla's right-handed element rotation. Locks the rotation handedness.
        ResolvedBlockModel model;
        BlockModelElement el;
        el.from = {0.0f, 0.0f, 0.0f};
        el.to = {16.0f, 16.0f, 16.0f};
        el.faces.emplace(CubeFace::West, texface("minecraft:block/stone"));
        renderer::asset::ElementRotation rot;
        rot.origin = {8.0f, 8.0f, 8.0f};
        rot.axis = 'y';
        rot.angle = 45.0f;
        rot.rescale = false;
        el.rotation = rot;
        model.elements.push_back(el);
        const auto quads = bake_block_model(model);
        check(quads.size() == 1, "element rotation: one west face baked");
        const float s = 0.70710678f;
        check(approx(quads[0].normal[0], -s), "element rotation: west normal x = -1/sqrt2");
        check(approx(quads[0].normal[1], 0.0f), "element rotation: west normal y unchanged");
        check(approx(quads[0].normal[2], s), "element rotation: west normal z = +1/sqrt2");
    }

    {
        // GEO-1 rescale: a 45 deg rotation with rescale=true stretches the perpendicular
        // axes by the matrix-envelope factor (~1.414) so the rotated plane spans the block
        // (the block/cross behavior). The rescaled west corner overshoots to z~24; rotation
        // alone reaches ~19.
        ResolvedBlockModel model;
        BlockModelElement el;
        el.from = {0.0f, 0.0f, 0.0f};
        el.to = {16.0f, 16.0f, 16.0f};
        el.faces.emplace(CubeFace::West, texface("minecraft:block/stone"));
        renderer::asset::ElementRotation rot;
        rot.origin = {8.0f, 8.0f, 8.0f};
        rot.axis = 'y';
        rot.angle = 45.0f;
        rot.rescale = true;
        el.rotation = rot;
        model.elements.push_back(el);
        const auto quads = bake_block_model(model);
        float max_z = -1.0e9f;
        for (int i = 0; i < 4; ++i) {
            if (quads[0].vertices[i].position[2] > max_z) {
                max_z = quads[0].vertices[i].position[2];
            }
        }
        check(max_z > 23.0f, "element rotation rescale: perpendicular axes stretched ~1.414x");

        ResolvedBlockModel norescale = model;
        norescale.elements[0].rotation->rescale = false;
        const auto plain = bake_block_model(norescale);
        float plain_max_z = -1.0e9f;
        for (int i = 0; i < 4; ++i) {
            if (plain[0].vertices[i].position[2] > plain_max_z) {
                plain_max_z = plain[0].vertices[i].position[2];
            }
        }
        check(plain_max_z < 20.0f && max_z > plain_max_z + 3.0f,
              "element rotation rescale: rescale extends further than rotation alone");
    }

    {
        // Minecraft 26.2 computes arbitrary-angle rescale from the rotation matrix
        // envelope: factor = 1 / max(abs(component)). At 60 deg that is 1/sin(60), not
        // 1/cos(60). The old formula over-expanded this card to z~30.
        ResolvedBlockModel model;
        BlockModelElement el;
        el.from = {0.0f, 0.0f, 0.0f};
        el.to = {16.0f, 16.0f, 16.0f};
        el.faces.emplace(CubeFace::West, texface("minecraft:block/stone"));
        renderer::asset::ElementRotation rot;
        rot.origin = {8.0f, 8.0f, 8.0f};
        rot.axis = 'y';
        rot.angle = 60.0f;
        rot.rescale = true;
        el.rotation = rot;
        model.elements.push_back(el);
        const auto quads = bake_block_model(model);
        float max_z = -1.0e9f;
        for (int i = 0; i < 4; ++i) {
            if (quads[0].vertices[i].position[2] > max_z) {
                max_z = quads[0].vertices[i].position[2];
            }
        }
        check(max_z > 20.0f && max_z < 22.0f,
              "element rotation rescale: arbitrary angle uses matrix envelope, not 1/cos");
    }

    if (g_failures == 0) {
        std::printf("native_asset_model_geometry_tests: all passed\n");
        return 0;
    }
    std::printf("native_asset_model_geometry_tests: %d failure(s)\n", g_failures);
    return 1;
}
