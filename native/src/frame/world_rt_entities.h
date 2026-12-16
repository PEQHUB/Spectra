#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <vulkan/vulkan.h>

#include "../diag/status_json.h"
#include "world_rt_frame_constants.h"
#include "world_rt_tlas.h"

namespace renderer::asset {
class ResourcePackStack;
}

namespace renderer::frame {

// The camera frame's entities (R2_PKT_ENTITY_FRAME): the quads Minecraft
// posed for them, traced as one more TLAS instance at
// scene::kEntityFrameCustomIndex. Each frame-submit slot rebuilds its own
// BLAS from its frame's packet (world_rt_quad_blas.h); a frame without a
// packet stamped with its camera traces none and never reuses an earlier
// frame's quads. Their textures are the registry's of world_rt_frame_textures.h;
// a quad is traced once its texture is on the GPU. Buffers are made once,
// for the caps in r2_packet.h, when the submit ring is configured, so frames
// allocate nothing, and no allocation failure reaches the frame: entities
// are omitted and counted instead.

// An entity quad's record beside its material (the row's emitters_offset,
// shaders/world_rt_integrator.glsl, entityMotion): its motion as a function
// of where on the quad a ray hits it, the previous frame less now (blocks),
// axis k being dot(motion_k.xyz, hit - corner.xyz) + motion_k.w. A model
// part moves rigidly, so its motion is affine in position, and corners 0-2
// of the packet's quad fix it across the whole quad.
struct WorldRtEntityQuadGpuData {
    // xyz: corner 0 in world space.
    float corner[4]{};
    float motion_x[4]{};
    float motion_y[4]{};
    float motion_z[4]{};
};
static_assert(sizeof(WorldRtEntityQuadGpuData) == 64, "entity quad record layout changed");

struct WorldRtEntityFrame {
    // The quads this frame traces (their textures are on the GPU by then);
    // 0 for none.
    std::uint32_t quad_count = 0;
    std::uint32_t entity_count = 0;
    // World-space bounds of those quads.
    WorldRtFrameBounds bounds{};
    // The camera's first-person hands in the packet
    // (R2_ENTITY_RECORD_VIEW_MODEL), the main hand's first: where each one's
    // light stands, and the glowing block it holds.
    std::array<WorldRtHandInput, 2> hands{};
    // The packet's water masks (R2EntityWaterMask): a boat keeps the water's
    // surface out of its hull, whether or not its quads are traced.
    WorldRtWaterMasks water_masks{};
};

// The render thread, which calls beginFrame, without the renderer's lock.
// Checks the packet's first `used_bytes` bytes, registers its textures and
// keeps it for the next frame. Returns R2_REJECT_NONE, or the reason it was
// refused: then nothing of it was registered or kept.
std::int32_t submit_world_rt_entity_frame(
    const void* packet,
    std::size_t used_bytes,
    std::uint64_t world_generation,
    std::uint64_t resource_generation) noexcept;

// beginFrame, when the resource generation switches: the packs textures
// decode from. Another generation forgets every texture.
void set_world_rt_entity_resources(
    std::shared_ptr<const asset::ResourcePackStack> stack,
    std::uint64_t resource_generation) noexcept;

// After the frame submit ring was created: one entity slot per submit slot.
void configure_world_rt_entity_slots(const WorldRtTlasDevice& device, std::size_t slot_count);

// beginFrame, before acquire: takes the newest packet and plans the frame's
// quads and texture uploads. Touches no GPU state.
const WorldRtEntityFrame& prepare_world_rt_entities(
    std::uint64_t camera_frame_id,
    std::uint64_t world_generation,
    std::uint64_t resource_generation) noexcept;

// The hands of the frame prepare_world_rt_entities last planned.
std::array<WorldRtHandInput, 2> world_rt_entity_hands() noexcept;

// The water masks of the frame prepare_world_rt_entities last planned.
const WorldRtWaterMasks& world_rt_entity_water_masks() noexcept;

struct WorldRtQuadBlasBuilds;

// After acquire proved `slot` idle: records the planned uploads into `cmd`,
// stages the quads, adds the slot's BLAS build to `builds`, which the caller
// records (record_world_rt_quad_blas_builds) before the TLAS, and adds the
// instance and its row to `frame` when the frame traces entities. Throws only
// device::VulkanDeviceLostError.
void record_world_rt_entities(
    std::uint32_t slot,
    VkCommandBuffer cmd,
    WorldRtFrameInstances& frame,
    WorldRtQuadBlasBuilds& builds);

// The frame recorded for `slot` was submitted: its uploads count.
void commit_world_rt_entities(std::uint32_t slot) noexcept;

// The frame recorded for `slot` will not be submitted: its uploads decode
// again.
void abort_world_rt_entities(std::uint32_t slot) noexcept;

// After the device is idle: every GPU resource. The decoder stops; textures
// already registered decode again once slots are configured.
void destroy_world_rt_entities(const WorldRtTlasDevice& device);

diag::EntityCounters world_rt_entity_counters() noexcept;

}  // namespace renderer::frame
