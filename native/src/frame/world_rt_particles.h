#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <r2/r2_packet.h>
#include <vulkan/vulkan.h>

#include "../diag/status_json.h"
#include "world_rt_frame_constants.h"
#include "world_rt_tlas.h"

namespace renderer::asset {
class ResourcePackStack;
}

namespace renderer::frame {

// The camera frame's particles (R2_PKT_PARTICLE_FRAME, GOAL.md G6): the
// quads Minecraft's extraction made for them, traced as two TLAS instances.
// Solid fragments (block and item debris, cutout smoke, splashes) are
// cutouts every ray sees, at scene::kParticleFrameCustomIndex. Translucent
// and glowing sheets (campfire smoke, flame, embers, portal, end rod) are at
// scene::kParticleSheetCustomIndex, with instance mask kWorldRtSheetMask,
// which the camera's rays leave out: the trace (or RTXPT's sheets pass, over
// a TLAS of their own) draws them into Ray Reconstruction's transparency
// layer instead, lit without noise by the particle light pass, and the other
// rays see them in reflections and shadows. Each frame-submit slot builds both BLASes from its frame's packet;
// a frame without a packet stamped with its camera traces no particles.
// Textures are their own registry's (world_rt_frame_textures.h), with LabPBR
// specular maps, whose emission marks which texels of a glowing particle
// glow. Buffers are made once, for the caps below, so frames allocate
// nothing, and particles past them are omitted and counted.

// The instance masks: the scene's every instance but the sheets and the
// camera's hands, the sheets alone, and the camera's first-person hands
// (world_rt_entities.h), which only the camera's own rays meet.
inline constexpr std::uint8_t kWorldRtSceneMask = 0x01;
inline constexpr std::uint8_t kWorldRtSheetMask = 0x02;
inline constexpr std::uint8_t kWorldRtViewModelMask = 0x04;

// Each kind's quads one frame traces at most.
inline constexpr std::uint32_t kWorldRtParticleKindCapacity = R2_PARTICLE_FRAME_MAX_QUADS / 2;

// A particle quad's record beside its material (the row's emitters_offset,
// shaders/world_rt_particles.glsl): where it is, how it moved, the light
// levels vanilla draws it with, and the light the particle light pass found
// at it.
struct WorldRtParticleQuadGpuData {
    // xyz: the quad's centre in world space; w: vanilla's sky light, 0-15.
    float centre_sky[4]{};
    // xyz: its centre in the previous frame less now (blocks); w: vanilla's
    // block light, 0-15.
    float motion_block[4]{};
    // rgb: the light it scatters per unit albedo (cd/m^2), written on the
    // GPU for sheets; 0 here.
    float light[4]{};
};
static_assert(sizeof(WorldRtParticleQuadGpuData) == 48, "particle quad record layout changed");

struct WorldRtParticleFrame {
    // The quads this frame traces, solid and in sheets; 0 for none.
    std::uint32_t quad_count = 0;
    std::uint32_t sheet_count = 0;
    std::uint32_t particle_count = 0;
    // World-space bounds of those quads.
    WorldRtFrameBounds bounds{};
};

// The render thread, which calls beginFrame, without the renderer's lock.
// Checks the packet's first `used_bytes` bytes, registers its textures and
// keeps it for the next frame. Returns R2_REJECT_NONE, or the reason it was
// refused: then nothing of it was registered or kept.
std::int32_t submit_world_rt_particle_frame(
    const void* packet,
    std::size_t used_bytes,
    std::uint64_t world_generation,
    std::uint64_t resource_generation) noexcept;

// beginFrame, when the resource generation switches.
void set_world_rt_particle_resources(
    std::shared_ptr<const asset::ResourcePackStack> stack,
    std::uint64_t resource_generation) noexcept;

// After the frame submit ring was created: one particle slot per submit slot.
void configure_world_rt_particle_slots(const WorldRtTlasDevice& device, std::size_t slot_count);

// beginFrame, before acquire: takes the newest packet and plans the frame's
// quads and texture uploads. Touches no GPU state.
const WorldRtParticleFrame& prepare_world_rt_particles(
    std::uint64_t camera_frame_id,
    std::uint64_t world_generation,
    std::uint64_t resource_generation) noexcept;

struct WorldRtQuadBlasBuilds;

// After acquire proved `slot` idle: records the planned uploads into `cmd`,
// stages the quads, adds the slot's BLAS builds to `builds`, which the caller
// records (record_world_rt_quad_blas_builds) before the TLAS, and adds their
// instances and rows to `frame`. Throws only device::VulkanDeviceLostError.
void record_world_rt_particles(
    std::uint32_t slot,
    VkCommandBuffer cmd,
    WorldRtFrameInstances& frame,
    WorldRtQuadBlasBuilds& builds);

// The sheets the frame recorded for `slot` traces: the particle light pass's
// threads (0 for none).
std::uint32_t world_rt_particle_sheets(std::uint32_t slot) noexcept;

// RTXPT's real time, after the slot's BLAS builds were recorded: the sheets
// as a TLAS of their own, one instance, which the sheets pass's camera rays
// meet (shaders/rtxpt/minecraft_particle_sheets.hlsl) at the cost of a box
// where they pass them all; its instance written and its build added to
// `builds`, which the frame records with the slot's TLAS before the ray
// tracing and compute shaders read it (world_rt_tlas_builds.h).
// VK_NULL_HANDLE for a frame without sheets. Throws only
// device::VulkanDeviceLostError.
VkAccelerationStructureKHR prepare_world_rt_particle_sheets_tlas(
    const WorldRtTlasDevice& device,
    std::uint32_t slot,
    WorldRtTlasBuilds& builds);

void commit_world_rt_particles(std::uint32_t slot) noexcept;
void abort_world_rt_particles(std::uint32_t slot) noexcept;

// After the device is idle: every GPU resource.
void destroy_world_rt_particles(const WorldRtTlasDevice& device);

diag::ParticleCounters world_rt_particle_counters() noexcept;

}  // namespace renderer::frame
