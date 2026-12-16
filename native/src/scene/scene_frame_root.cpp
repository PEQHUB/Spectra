#include "scene_frame_root.h"

#include <utility>

namespace renderer::scene {
namespace {

SceneFrameRootBuildResult blocked(std::string blocker) {
    SceneFrameRootBuildResult result{};
    result.blocker = std::move(blocker);
    return result;
}

}  // namespace

SceneFrameRootBuildResult build_scene_frame_root(
    SceneFrameRootBuildInput input) {
    if (input.static_scene == nullptr) {
        return blocked("scene-frame-root-static-scene-missing");
    }
    if (input.static_scene->world_generation == 0) {
        return blocked("scene-frame-root-world-generation-missing");
    }
    if (input.dimension_id_hash == 0) {
        return blocked("scene-frame-root-dimension-missing");
    }
    if (input.resource_generation == 0) {
        return blocked("scene-frame-root-resource-generation-missing");
    }

    if (input.static_scene->resource_generation != input.resource_generation
        || !input.static_scene->resource_generation_consistent) {
        return blocked("scene-frame-root-static-resource-generation-mismatch");
    }

    auto root = std::make_shared<SceneFrameRoot>();
    root->generations.world_generation = input.static_scene->world_generation;
    root->generations.dimension_id_hash = input.dimension_id_hash;
    root->generations.resource_generation = input.resource_generation;
    root->generations.static_scene_generation = input.static_scene->scene_generation;
    root->static_scene = std::move(input.static_scene);

    SceneFrameRootBuildResult result{};
    result.root = std::move(root);
    return result;
}

}  // namespace renderer::scene
