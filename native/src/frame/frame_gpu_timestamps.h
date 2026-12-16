#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::frame {

// GPU time of one submitted WORLD frame: the whole command buffer, the TLAS's
// stamps (0 when the TLAS was reused; else near 0, as they hold only its
// description on the host: its builds run within the clouds, beside the
// sky's map, or in reference mode before the trace; world_rt_tlas_builds.h),
// the trace and Ray Reconstruction (0 when it did not run). The trace's own
// passes, in the order they run (world_rt_frame_graph.cpp): the clouds'
// volumes, the fog's shadows, the radiance cache's update and resolve, and
// the particle sheets' light, each 0 when it did not run; then the camera's
// paths, and the overlay pass after them, with RTXPT's next sky cube beside
// its launch in real time.
struct FrameGpuPassMicros {
    std::uint64_t whole = 0;
    std::uint64_t tlas = 0;
    std::uint64_t trace = 0;
    std::uint64_t reconstruction = 0;
    std::uint64_t clouds = 0;
    std::uint64_t air = 0;
    std::uint64_t cache = 0;
    std::uint64_t particles = 0;
    std::uint64_t overlay = 0;
    // Within the clouds: the sky's constants and the cloud map, then the
    // shadow volume's and the far map's passes; the sky's map, with the
    // frame's TLAS builds beside it, is the rest.
    std::uint64_t cloud_map = 0;
    std::uint64_t cloud_shadow = 0;
    // The rest of the frame, between its stamps: the entities' and
    // particles' uploads and BLAS builds before the TLAS's stamps; after them
    // and before the trace, the exposure meter's clear, the sky's tables and,
    // in reference mode, the TLAS builds; after Ray Reconstruction, the
    // present pass and the exposure meter.
    std::uint64_t entities = 0;
    std::uint64_t before_trace = 0;
    std::uint64_t output = 0;
    // Within the trace: the camera's reflections, after the paths, and the
    // overlay's barrier before its launch (part of overlay).
    std::uint64_t reflection = 0;
    std::uint64_t overlay_clouds = 0;
    // The forward drop dispatch inside rtxpt_guides, excluding material and atmospheric work.
    std::uint64_t rain_project = 0;
    // Within RTXPT's paths: its build, SHaRC's training with the camera's
    // clouds by twos beside it and the resolve, its fill, and the hit
    // distances' filter and the guides, with the next frame's sky cube
    // beside them where no overlay is recorded. The clouds over the view,
    // with the sky cube beside their launch, are the overlay.
    std::uint64_t rtxpt_build = 0;
    std::uint64_t rtxpt_cache = 0;
    std::uint64_t rtxpt_fill = 0;
    std::uint64_t rtxpt_guides = 0;
    // Within the entities' span: the entities' and particles' texture
    // uploads, their quads' copies and BLAS builds together, and RTXPT's
    // water surface.
    std::uint64_t quad_uploads = 0;
    std::uint64_t quad_builds = 0;
    std::uint64_t water_surface = 0;
    // Within RTXPT's build: the water map's passes, and the light the water
    // scatters toward the camera under it.
    std::uint64_t water_map = 0;
    std::uint64_t water_light = 0;
    // Within the output: the exposure meter and its resolve, the glare's
    // pyramid, bright adaptation, night detail, the veil, and the present
    // with what follows it.
    std::uint64_t output_meter = 0;
    std::uint64_t output_glare = 0;
    std::uint64_t output_bright = 0;
    std::uint64_t output_detail = 0;
    std::uint64_t output_veil = 0;
    std::uint64_t output_present = 0;
    // Composite-only samples have whole == UINT64_MAX; frame samples have
    // composite == UINT64_MAX. Their queues and completion timelines differ.
    std::uint64_t composite = UINT64_MAX;
    // Where the frame (or the composite) began and ended on the GPU's own
    // clock, in nanoseconds, for the bench's GPU timeline.
    std::uint64_t begin_ns = 0;
    std::uint64_t end_ns = 0;
    // The world frame's serial (RendererNative.frameSerial), 0 for composites.
    std::uint64_t serial = 0;
};

enum class FrameGpuTimestamp : std::uint32_t {
    WholeBegin = 0,
    WholeEnd = 1,
    TlasBegin = 2,
    TlasEnd = 3,
    TraceBegin = 4,
    TraceEnd = 5,
    ReconstructionBegin = 6,
    ReconstructionEnd = 7,
    // Within the trace, after each of its passes.
    CloudsEnd = 8,
    AirEnd = 9,
    CacheEnd = 10,
    ParticlesEnd = 11,
    PathsEnd = 12,
    // Within the clouds' passes: after the cloud map, after the shadow passes.
    CloudMapEnd = 13,
    CloudShadowEnd = 14,
    // After the camera's paths, before their reflection pass (CAMERA_REFLECTION),
    // which PathsEnd closes.
    ReflectionBegin = 15,
    // Before the overlay's launch, after its barrier: since its clouds march
    // within that launch (10-28), or by twos beside SHaRC's training
    // (RtxptCacheEnd), this span holds no work of its own. TraceEnd closes
    // the launch and, in real time, RTXPT's next sky cube beside it.
    OverlayCloudsEnd = 16,
    // Within RTXPT's real-time passes (rtxpt/rtxpt_frame.cpp), after its
    // build, after SHaRC's training with the camera's clouds' march beside
    // it and the resolve, and after its fill; PathsEnd closes the specular
    // hit distances' filter and the guides.
    // Where RTXPT does not trace, they follow the trace.
    RtxptBuildEnd = 17,
    RtxptCacheEnd = 18,
    RtxptFillEnd = 19,
    // Before the TLAS: before the entities' and particles' texture uploads,
    // after them, and after their BLAS builds; TlasBegin closes the water
    // surface.
    QuadUploadsBegin = 20,
    QuadUploadsEnd = 21,
    QuadBlasesBuilt = 22,
    // Within the output (world_rt_present_pass.cpp), each written once
    // whichever passes run: after the meter's resolve, the glare's pyramid,
    // bright adaptation, night detail and the veil.
    OutputMeterEnd = 23,
    OutputGlareEnd = 24,
    OutputBrightEnd = 25,
    OutputDetailEnd = 26,
    OutputVeilEnd = 27,
    // Within RTXPT's build span: before and after the map of the water about
    // the camera (rtxpt/rtxpt_frame.cpp, record_water_map), its survey and
    // wind each frame and its pyramid and fetch every 8th; where RTXPT does
    // not trace, together after the trace.
    WaterMapBegin = 28,
    WaterMapEnd = 29,
    // After the light the water scatters toward the camera under it, at
    // Ultra water while the camera is in water, its passes from WaterMapEnd;
    // else at once after it.
    WaterLightEnd = 30,
    RainBegin = 31,
    RainEnd = 32,
};

constexpr std::uint32_t k_frame_gpu_timestamps_per_slot = 33;
constexpr std::size_t k_frame_gpu_pass_capacity = 4096;
constexpr std::uint32_t k_composite_gpu_timestamp_slots = 8;

struct FrameGpuTimestampSlot {
    bool recorded = false;
    bool tlas_built = false;
    bool submitted = false;
    std::uint64_t retire_value = 0;
    std::uint64_t serial = 0;
};

// One timestamp range per frame submit slot. A slot's results are read without
// waiting, either when the slot is recorded again (its fence is idle) or when
// its frame-retire value has passed.
struct FrameGpuTimestamps {
    VkQueryPool pool = VK_NULL_HANDLE;
    std::vector<FrameGpuTimestampSlot> slots;
    std::array<FrameGpuTimestampSlot, k_composite_gpu_timestamp_slots> composite_slots{};
    double period_ns = 0.0;
    std::uint64_t valid_mask = 0;
    std::array<FrameGpuPassMicros, k_frame_gpu_pass_capacity> completed{};
    std::size_t completed_count = 0;
    std::size_t completed_next = 0;
};

void create_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkDevice device,
    std::size_t slot_count,
    float period_ns,
    std::uint32_t valid_bits) noexcept;
void destroy_frame_gpu_timestamps(FrameGpuTimestamps& timestamps, VkDevice device) noexcept;

std::uint32_t frame_gpu_timestamp_query(std::uint32_t slot, FrameGpuTimestamp which) noexcept;

// Called with the slot's command buffer open and its fence idle.
void begin_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkDevice device,
    VkCommandBuffer cmd,
    std::uint32_t slot,
    std::uint64_t serial) noexcept;
void write_frame_gpu_timestamp(
    const FrameGpuTimestamps& timestamps,
    VkCommandBuffer cmd,
    std::uint32_t slot,
    FrameGpuTimestamp which) noexcept;
void end_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkCommandBuffer cmd,
    std::uint32_t slot,
    bool tlas_built) noexcept;
void note_frame_gpu_timestamps_submitted(
    FrameGpuTimestamps& timestamps,
    std::uint32_t slot,
    std::uint64_t retire_value) noexcept;
void collect_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkDevice device,
    std::uint64_t completed_retire_value,
    std::uint64_t completed_composite_value) noexcept;

// Uses a free pair in the same query pool. Never waits or resets an in-flight
// pair; repeated composites of the same ring image still get distinct samples.
std::uint32_t begin_composite_gpu_timestamps(
    FrameGpuTimestamps& timestamps, VkDevice device, VkCommandBuffer cmd,
    std::uint64_t completed_value, std::uint64_t signal_value) noexcept;
void end_composite_gpu_timestamps(
    const FrameGpuTimestamps& timestamps, VkCommandBuffer cmd, std::uint32_t query) noexcept;

}  // namespace renderer::frame
