#include <array>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../asset/model_geometry.h"
#include "../scene/section_geometry.h"

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_runtime_error_contains(
    const std::function<void()>& operation,
    const std::string& expected,
    const char* message) {
    try {
        operation();
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(expected) != std::string::npos) {
            return;
        }
        throw std::runtime_error(
            std::string(message) + ": unexpected blocker: " + error.what());
    }
    throw std::runtime_error(std::string(message) + ": no blocker was raised");
}

std::vector<float> unit_quad() {
    return {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
}

void test_valid_quad_triangulates_with_canonical_topology() {
    const std::vector<float> triangles =
        renderer::scene::triangulate_quad_vertices(unit_quad(), 1);
    require(triangles.size() == 18u, "valid quad triangle float count");
    require(triangles[0] == 0.0f && triangles[3] == 1.0f && triangles[6] == 1.0f,
            "valid quad first triangle topology");
    require(triangles[9] == 0.0f && triangles[12] == 1.0f && triangles[15] == 0.0f,
            "valid quad second triangle topology");
}

void test_invalid_quad_counts_fail_closed() {
    require_runtime_error_contains(
        [] { renderer::scene::validate_quad_vertices({}, 0); },
        "No geometry quads",
        "zero quad count");
    require_runtime_error_contains(
        [] { renderer::scene::validate_quad_vertices(unit_quad(), 2); },
        "does not match quad topology",
        "short vertex topology");
    require_runtime_error_contains(
        [] {
            renderer::scene::validate_quad_vertices(
                {},
                std::numeric_limits<int>::max());
        },
        "exceeds the supported triangle topology range",
        "out-of-range quad topology");
}

void test_non_finite_coordinates_fail_closed() {
    std::vector<float> vertices = unit_quad();
    vertices[4] = std::numeric_limits<float>::quiet_NaN();
    require_runtime_error_contains(
        [&] { renderer::scene::validate_quad_vertices(vertices, 1); },
        "vertex 1 contains a non-finite coordinate",
        "nan coordinate");

    vertices = unit_quad();
    vertices[8] = std::numeric_limits<float>::infinity();
    require_runtime_error_contains(
        [&] { renderer::scene::validate_quad_vertices(vertices, 1); },
        "vertex 2 contains a non-finite coordinate",
        "infinite coordinate");
}

void test_degenerate_triangles_remain_publishable_when_authored_content_collapses() {
    std::vector<float> first_degenerate = {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        2.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
    const std::vector<float> first_triangles =
        renderer::scene::triangulate_quad_vertices(first_degenerate, 1);
    require(first_triangles.size() == 18u, "first degenerate triangle remains publishable");

    std::vector<float> second_degenerate = {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
        2.0f, 2.0f, 0.0f,
    };
    const std::vector<float> second_triangles =
        renderer::scene::triangulate_quad_vertices(second_degenerate, 1);
    require(second_triangles.size() == 18u, "second degenerate triangle remains publishable");
}

void test_vanilla_mangrove_propagule_declared_degenerate_face_remains_publishable() {
    // Minecraft 26.2 assets/minecraft/models/block/mangrove_propagule_hanging_0.json,
    // first element. Its zero Y extent is intentional even though all six faces are declared.
    renderer::asset::BlockModelElement element{};
    element.from = {7.0f, 13.61104f, 10.07193f};
    element.to = {9.0f, 13.61104f, 12.07193f};
    renderer::asset::ElementRotation rotation{};
    rotation.angle = 22.5f;
    rotation.axis = 'x';
    rotation.origin = {8.0f, 16.0f, 8.0f};
    element.rotation = rotation;
    for (renderer::asset::CubeFace face : {
             renderer::asset::CubeFace::Down,
             renderer::asset::CubeFace::Up,
             renderer::asset::CubeFace::North,
             renderer::asset::CubeFace::South,
             renderer::asset::CubeFace::West,
             renderer::asset::CubeFace::East}) {
        renderer::asset::BlockModelFace model_face{};
        model_face.texture = "minecraft:block/mangrove_propagule_hanging";
        element.faces.emplace(face, std::move(model_face));
    }
    renderer::asset::ResolvedBlockModel model{};
    model.elements.push_back(std::move(element));

    const std::vector<renderer::asset::BakedQuad> baked =
        renderer::asset::bake_block_model(model);
    require(baked.size() == 6u, "mangrove propagule keeps every declared face");

    const renderer::asset::BakedQuad* collapsed_north = nullptr;
    for (const renderer::asset::BakedQuad& quad : baked) {
        if (quad.face == renderer::asset::CubeFace::North) {
            collapsed_north = &quad;
            break;
        }
    }
    require(collapsed_north != nullptr, "mangrove propagule north face is baked");

    std::vector<float> world_vertices;
    world_vertices.reserve(renderer::scene::kVertexFloatsPerQuad);
    for (const renderer::asset::BakedVertex& vertex : collapsed_north->vertices) {
        world_vertices.push_back(16.0f + vertex.position[0] / 16.0f);
        world_vertices.push_back(32.0f + vertex.position[1] / 16.0f);
        world_vertices.push_back(-48.0f + vertex.position[2] / 16.0f);
    }
    require(
        world_vertices[0] == world_vertices[3]
            && world_vertices[1] == world_vertices[4]
            && world_vertices[2] == world_vertices[5],
        "mangrove propagule declared north face collapses under the baker");

    const std::vector<float> triangles =
        renderer::scene::triangulate_section_quad_vertices(
            world_vertices,
            1,
            1,
            2,
            -3);
    require(triangles.size() == 18u, "mangrove propagule collapsed face reaches BLAS topology");
}

void test_self_intersecting_winding_fails_closed() {
    const std::vector<float> bow_tie = {
        0.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
    };
    require_runtime_error_contains(
        [&] { renderer::scene::validate_quad_vertices(bow_tie, 1); },
        "inconsistent winding or self-intersecting topology",
        "bow-tie topology");
}

void test_large_finite_transformed_geometry_is_not_capped_by_section_identity() {
    const std::vector<float> transformed_quad = {
        1000000.0f, -500000.0f, 750000.0f,
        1000032.0f, -499984.0f, 750000.0f,
        1000016.0f, -499952.0f, 750000.0f,
        999984.0f, -499968.0f, 750000.0f,
    };
    const std::vector<float> triangles =
        renderer::scene::triangulate_section_quad_vertices(
            transformed_quad,
            1,
            1,
            2,
            -3);
    require(triangles.size() == 18u, "large finite transformed section geometry survives");
}

void test_index_topology_helpers_remain_fail_closed() {
    const renderer::scene::TrianglePairQuad paired =
        renderer::scene::quad_from_triangle_pair({0, 1, 2}, {2, 3, 0});
    require(paired.valid, "valid triangle pair topology");

    const renderer::scene::TrianglePairQuad duplicate =
        renderer::scene::quad_from_triangle_pair({0, 0, 2}, {2, 3, 0});
    require(!duplicate.valid && duplicate.reason == "degenerate-triangle-index",
            "duplicate triangle index blocker");

    const renderer::scene::TrianglePairQuad noncanonical =
        renderer::scene::quad_from_minecraft_quad_indices({0, 1, 2, 0, 3, 2});
    require(!noncanonical.valid && noncanonical.reason == "minecraft-quad-noncanonical-six-index",
            "noncanonical minecraft topology blocker");
}

}  // namespace

int main() {
    try {
        test_valid_quad_triangulates_with_canonical_topology();
        test_invalid_quad_counts_fail_closed();
        test_non_finite_coordinates_fail_closed();
        test_degenerate_triangles_remain_publishable_when_authored_content_collapses();
        test_vanilla_mangrove_propagule_declared_degenerate_face_remains_publishable();
        test_self_intersecting_winding_fails_closed();
        test_large_finite_transformed_geometry_is_not_capped_by_section_identity();
        test_index_topology_helpers_remain_fail_closed();
    } catch (const std::exception& error) {
        std::cerr << "section_geometry_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "section_geometry_tests passed\n";
    return 0;
}
