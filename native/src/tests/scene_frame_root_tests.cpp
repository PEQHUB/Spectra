#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "../scene/scene_frame_root.h"

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::shared_ptr<const renderer::scene::CommittedSceneGeneration> static_scene(
    std::uint64_t world_generation,
    std::uint64_t scene_generation,
    std::uint64_t resource_generation = 7) {
    auto scene = std::make_shared<renderer::scene::CommittedSceneGeneration>();
    scene->world_generation = world_generation;
    scene->resource_generation = resource_generation;
    scene->scene_generation = scene_generation;
    scene->access_generation = 9;
    return scene;
}

void test_build_binds_static_generations() {
    const renderer::scene::SceneFrameRootBuildResult built =
        renderer::scene::build_scene_frame_root({static_scene(3, 21), 9, 7});

    require(built.ready(), "compatible scene frame root must build");
    require(built.root->generations.world_generation == 3, "root world generation");
    require(built.root->generations.dimension_id_hash == 9, "root dimension generation");
    require(built.root->generations.resource_generation == 7, "root resource generation");
    require(built.root->generations.static_scene_generation == 21, "root static generation");
}

void test_build_rejects_static_resource_generation_mismatch() {
    const auto built = renderer::scene::build_scene_frame_root({static_scene(3, 21, 6), 9, 7});
    require(!built.ready(), "old-resource static content must block root publication");
    require(
        built.blocker == "scene-frame-root-static-resource-generation-mismatch",
        "static resource mismatch blocker");
}

}  // namespace

int main() {
    try {
        test_build_binds_static_generations();
        test_build_rejects_static_resource_generation_mismatch();
    } catch (const std::exception& error) {
        std::cerr << "scene_frame_root_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "scene_frame_root_tests passed\n";
    return 0;
}
