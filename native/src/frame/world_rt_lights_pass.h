#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "../scene/light_tree.h"
#include "world_rt_scene_selection.h"

namespace renderer::frame {

// The thread that builds the light tree's top (world_rt_lights_pass.cpp).
class WorldRtLightTreeBuilder;

// One frame submit slot's light tree top (shaders/world_rt_emitters.glsl,
// binding 10): a count, then a tree over the selected sections that hold
// lights, built from the bounds of each one's own tree
// (scene::SectionHitBlobLayout::light_root), each leaf a section's custom
// index, below which the path tracer descends into that section's tree.
// Host-written (video memory where the host can write it) and rewritten
// only after the slot's previous frame retired, so the frame's submit makes
// it visible.
struct WorldRtLightSlot {
    device::BufferResource tree{};
    std::uint32_t node_capacity = 0;
    std::uint32_t node_count = 0;
    // Bumped whenever the buffer the path tracer binds is created; handles
    // alone are not identity.
    std::uint64_t generation = 0;
    // The selection's emitter revision the tree was built for.
    bool built = false;
    std::uint64_t emitter_revision = 0;
};

// The top is built on its own thread (scene::build_light_tree_top, a few
// milliseconds over thousands of sections, and rebuilt nearly every frame
// while sections stream): the frame hands it the selection's light roots
// when they change and takes the newest tree it finished, so a rebuild never
// holds a frame up. A tree a frame or two old draws every light it reaches
// as it draws them now, its probabilities its own; a section that came since
// joins when the next tree lands, and one that went leaves its row empty
// (no emitters), which draws nothing.
struct WorldRtLightsPass {
    std::vector<WorldRtLightSlot> slots;
    std::uint64_t next_generation = 0;
    std::shared_ptr<WorldRtLightTreeBuilder> builder;
    // The emitter revision last handed to the builder, and the newest tree it
    // finished with the revision it was built for.
    bool requested = false;
    std::uint64_t requested_revision = 0;
    bool finished = false;
    std::uint64_t finished_revision = 0;
    std::vector<scene::GpuLightTreeNode> finished_nodes;
    // Frames that drew from an older tree than the selection's: the new one
    // was still being built, or could not be built or its buffer grown.
    std::uint64_t stale_frames = 0;
};

void create_world_rt_lights_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtLightsPass& pass,
    std::size_t slot_count);

// After the device is idle.
void destroy_world_rt_lights_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtLightsPass& pass);

// Hands the builder the selection's light roots where they changed, and
// writes the newest tree it finished into the idle submit slot, unless the
// slot already holds it; returns the slot. Where that tree is older than the
// selection's, or cannot be written, the slot keeps the tree it has and
// stale_frames counts the frame; only a lost device throws.
const WorldRtLightSlot& update_world_rt_lights(
    device::GpuRuntimeContext& runtime,
    WorldRtLightsPass& pass,
    std::uint32_t slot_index,
    const WorldRtSceneSelection& selection);

}  // namespace renderer::frame
