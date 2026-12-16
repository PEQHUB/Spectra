#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"

namespace renderer::frame {

// A compute pass over storage images, with a descriptor set per frame
// submit slot, each written only after the slot's previous frame retired.
struct WorldRtImagePass {
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
};

// The burst's bias against the converged reference, in scene luminance, over
// blocks of 16x16 render pixels in the top 80% of the frame that are not
// black (coverage: the share of the blocks that count): energy, the blocks'
// total relative difference, and energy_reference_error, the part of it the
// reference's own noise may still make, from its two halves; and
// mean_abs_relative, the mean of each block's absolute relative difference,
// both noises included. reference_noise is the mean (and p95) of each
// block's relative standard error estimated from the two independent halves.
// blocks is 0, and the measures unset, when the readback lacked a half, the
// burst or any finite block.
struct WorldRtReferenceStatistics {
    std::uint32_t blocks = 0;
    double coverage = 0.0;
    double energy = 0.0;
    double energy_reference_error = 0.0;
    double mean_abs_relative = 0.0;
    double reference_noise = 0.0;
    double reference_noise_p95 = 0.0;
    std::uint32_t reference_frames = 0;
    std::uint32_t burst_frames = 0;
};

// What the submitted frames left in the reference's images, and the readback
// they recorded. A frame's recording changes `pending`, which its submit
// commits (commit_world_rt_reference) and the next frame's begin discards if
// it was never submitted.
struct WorldRtReferenceState {
    // The images the submitted frames made GENERAL and wrote, by their
    // generation (0: none): the mean's set and the burst.
    std::uint64_t mean_ready = 0;
    std::uint64_t burst_ready = 0;
    // Whether the reference and the burst were running: a frame that starts
    // one starts its mean afresh.
    bool reference_running = false;
    bool burst_running = false;
    // The frames in the mean, the jitter cycle its halves take turns by, and
    // the camera (origin, then forward) they were traced from; the frames in
    // the burst.
    std::uint32_t frames = 0;
    std::uint32_t cycle = 1;
    float camera[6]{};
    std::uint32_t burst_frames = 0;
    // The statistics request the readback serves (0: none), the retire value
    // of the frame that copies it and what the images held then.
    std::uint64_t readback_request = 0;
    std::uint64_t readback_retire_value = 0;
    std::uint32_t readback_frames = 0;
    std::uint32_t readback_cycle = 1;
    std::uint32_t readback_burst_frames = 0;
    std::uint32_t readback_width = 0;
    std::uint32_t readback_height = 0;
    std::uint32_t readback_burst_width = 0;
    std::uint32_t readback_burst_height = 0;
};

// The converged reference the bench measures bias against (GOAL.md G4 exit).
// While it runs, each frame's trace, made without Ray Reconstruction, the
// radiance cache or reuse, joins a running mean at the render extent, which
// the frame shows instead, and by turns of a whole jitter cycle one of two
// independent means of its luminance (shaders/world_rt_reference.comp).
// While the bench's burst runs, the luminance of what each frame shows joins
// a mean at the shown extent (shaders/world_rt_burst.comp). On request one
// frame copies the halves and the burst to the host, from which the
// statistics follow.
struct WorldRtReference {
    WorldRtImagePass reference_pass{};
    WorldRtImagePass burst_pass{};
    // RGBA32F at the render extent.
    device::ImageResource mean{};
    // R32F at the render extent: the means of the two halves' luminance.
    std::array<device::ImageResource, 2> halves{};
    // R32F at the shown extent.
    device::ImageResource burst{};
    // Counted up each time the mean's set or the burst is made: handles of
    // destroyed images may come back.
    std::uint64_t mean_generation = 0;
    std::uint64_t burst_generation = 0;
    // The halves, then the burst, copied to the host.
    device::BufferResource readback{};
    WorldRtReferenceState committed{};
    WorldRtReferenceState pending{};
    // Frames that could not make an image or the readback's buffer: they
    // showed the trace, or kept the burst or the request for a later frame.
    std::uint64_t allocation_failures = 0;
    // Images replaced while frames in flight may read them; the caller
    // retires them after the last submitted frame.
    std::vector<device::ImageResource> retired;
};

// Throws where a pass cannot be made; not per frame.
void create_world_rt_reference(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    std::size_t slot_count);

// After the device is idle.
void destroy_world_rt_reference(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass);

// Before a frame records any of the below: what the submitted frames left.
void begin_world_rt_reference_frame(WorldRtReference& pass) noexcept;

// Once the frame that recorded them is submitted.
void commit_world_rt_reference(WorldRtReference& pass) noexcept;

// Whether the frame accumulates the reference: where it was not running, its
// mean starts afresh.
void run_world_rt_reference(WorldRtReference& pass, bool running) noexcept;

// Adds the frame's radiance (RGBA32F, GENERAL, written by the ray tracing
// stage) to the mean and to the half whose turn it is, in turns of `cycle`
// frames, the jitter's phases (1 without jitter); they start afresh when the
// extent, the camera or the cycle changed. Returns the mean, in GENERAL and
// written by the compute stage, or null where its images could not be made
// (counted in allocation_failures). Only a lost device throws.
const device::ImageResource* record_world_rt_reference(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    std::uint32_t slot_index,
    VkCommandBuffer cmd,
    const device::ImageResource& radiance,
    const float camera_origin[3],
    const float camera_forward[3],
    std::uint32_t cycle);

// Whether the frame accumulates the burst: where it was not running, its
// mean starts afresh.
void run_world_rt_burst(WorldRtReference& pass, bool running) noexcept;

// Adds the luminance of what the frame shows (RGBA32F, GENERAL, written by
// the compute or the ray tracing stage) to the burst's mean, which starts
// afresh when the extent changed: with `overlay`, Ray Reconstruction's
// transparency layer (RGBA32F, GENERAL, at the shown extent, written by the
// ray tracing stage) laid over it, as the present pass lays it. False where
// its image could not be made (counted). Only a lost device throws.
bool record_world_rt_burst(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    std::uint32_t slot_index,
    VkCommandBuffer cmd,
    const device::ImageResource& shown,
    const device::ImageResource& transparency,
    bool overlay);

enum class WorldRtReferenceReadback : std::uint8_t {
    recorded,
    // The last readback's copy has not completed: its buffer stays as it is.
    busy,
    // No mean to copy yet, or no buffer for it (counted).
    unavailable,
};

// Copies the halves and the burst's mean to the host, for the statistics
// request `request`, to hold them once the frame with the given retire value
// retired. Only a lost device throws.
WorldRtReferenceReadback record_world_rt_reference_readback(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    VkCommandBuffer cmd,
    std::uint64_t request,
    std::uint64_t retire_value,
    std::uint64_t completed_retire_value);

// The statistics for `request` once a submitted frame copied them and frames
// up to its retire value completed; nullopt until then.
std::optional<WorldRtReferenceStatistics> world_rt_reference_statistics(
    const WorldRtReference& pass,
    std::uint64_t request,
    std::uint64_t completed_retire_value);

}  // namespace renderer::frame
