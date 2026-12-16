#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "committed_scene_generation.h"
#include "frame/world_rt_descriptor_root_snapshot.h"

namespace renderer::scene {

struct SceneFrameGenerationVector {
    std::uint64_t world_generation = 0;
    std::uint64_t dimension_id_hash = 0;
    std::uint64_t resource_generation = 0;
    std::uint64_t static_scene_generation = 0;
};

// The frame root is a small compatibility envelope around immutable child
// roots. Asset/material/light/UI/output roots will join this envelope only when
// each domain has an immutable owner; mutable pointers are intentionally banned.
struct SceneFrameRoot {
    SceneFrameGenerationVector generations{};
    std::shared_ptr<const CommittedSceneGeneration> static_scene;
};

struct SceneFrameRootBuildResult {
    std::shared_ptr<const SceneFrameRoot> root;
    std::string blocker;

    bool ready() const noexcept { return root != nullptr && blocker.empty(); }
};

struct SceneFrameRootBuildInput {
    std::shared_ptr<const CommittedSceneGeneration> static_scene;
    std::uint64_t dimension_id_hash = 0;
    std::uint64_t resource_generation = 0;
};

SceneFrameRootBuildResult build_scene_frame_root(
    SceneFrameRootBuildInput input);

// The descriptor root of one recorded frame: the root's generations, the
// submit slot's section table, and the lighting and TLAS bindings the frame
// records. The caller checks valid() before binding it.
renderer::frame::WorldRtDescriptorRootSnapshot build_scene_frame_descriptor_root(
    const SceneFrameRoot& root,
    VkBuffer section_table,
    VkDeviceSize section_table_range,
    std::uint64_t section_table_generation,
    std::shared_ptr<const renderer::frame::WorldRtLightingGpuBindingSnapshot> lighting,
    std::shared_ptr<const renderer::frame::WorldRtTlasGpuBindingSnapshot> tlas);

}  // namespace renderer::scene
