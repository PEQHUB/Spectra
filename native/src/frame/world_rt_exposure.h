// The auto exposure follows the design and the defaults of Caustica's
// (ComfyFluffy; its 1:5 adaptation law and exposure bounds by PEQHUB), checked
// against the sources cited below. No Caustica code is copied: this file and
// the shaders it drives are written for RADSER2, which meters absolute
// luminance without pre-exposure and measures the frame time between
// submitted frames.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"

namespace renderer::frame {

// Each frame the meter (shaders/world_rt_exposure_meter.comp) counts the
// unexposed luminance of every second ring pixel each way, weighted towards
// the centre, into surface, environment and emissive bins; the resolve
// (shaders/world_rt_exposure_resolve.comp) caps the environment and the
// emitters, takes the mean log2 luminance between two percentiles, and moves
// the exposure towards the adaptation law's target; the present pass
// (shaders/world_rt_present.comp) multiplies by it. PsychoVisual's eye adapts
// to its own field, which the meter bins apart from the camera's policy.
// The meter's stride, unless the ring is so large that the histogram could
// overflow (world_rt_exposure_stride).
inline constexpr std::uint32_t kWorldRtExposureStride = 2;
// A stalled frame advances the adaptation by at most this.
inline constexpr float kWorldRtExposureMaxFrameSeconds = 0.25f;

// log2(100 / 12.5): EV100 = log2(L S / K) with L in cd/m^2, ISO S = 100 and
// the reflected-light meter constant K = 12.5 (ISO 2720:1974).
inline constexpr float kWorldRtExposureEv100Offset = 3.0f;

enum class WorldRtExposureMode : std::uint32_t {
    // Metered, by the law, within the range, plus the compensation.
    automatic = 0,
    // The camera's EV100, applied at once; the meter still measures.
    manual = 1,
};

// The exposure's settings, Spectra's Camera & Exposure, which the settings
// packet sets (contracts/include/r2/r2_settings.h; domains in
// seam/renderer_settings.cpp). The defaults are the design's.
//
// A camera EV100 E exposes by key 2^(3 - E): a scene whose metered EV100 is
// E renders its average luminance at the key, and the automatic exposure of
// a scene metered at E, with no law, is that same camera's.
struct WorldRtExposureSettings {
    WorldRtExposureMode mode = WorldRtExposureMode::automatic;
    // EV added to the automatic exposure after its range, so that it holds
    // at the range's ends too. Manual mode ignores it.
    float compensation_ev = 0.0f;
    // The sunny 16 rule's EV100: f/16 at 1/100 s and ISO 100,
    // log2(16^2 x 100) = 14.64.
    float manual_ev100 = 14.64f;
    // Reinhard et al. 2002, "Photographic Tone Reproduction for Digital
    // Images": the mid grey a scene's log average maps to.
    float key = 0.18f;
    // The time constants of the exposure rising, as the eye adapts to the
    // dark, and falling (s).
    float darken_seconds = 2.0f;
    float brighten_seconds = 0.4f;
    // The window of cumulative metered weight the mean is taken over.
    float low_percentile = 0.50f;
    float high_percentile = 0.95f;
    // The meter's centre weighting: a Gaussian of sigma, in coordinates
    // that run from -1 to 1 across each axis of the image, over a floor.
    float centre_sigma = 0.35f;
    float centre_floor = 0.15f;
    // The most of the metered weight the environment and the emitters make
    // up where surfaces are seen.
    float environment_cap = 0.25f;
    float emissive_cap = 0.10f;
    // The 1:5 adaptation law, clamp(slope (EV100 - reference), floor, 0) EV
    // of compensation: a scene darker than the reference renders darker by a
    // fifth of its distance from it. A slope of 0 turns it off.
    float law_slope = 0.2f;
    float law_reference_ev100 = 17.45f;
    float law_floor_ev = -5.0f;
    // The automatic exposure range in camera EV100. ISO 2720 with K=12.5
    // gives EV100 = log2(8 L); the representative moonless-night value L=2^-17
    // cd/m^2 is EV -14. The five-stop adaptation law then uses effective
    // EV -9, which a -10 lower bound would never hold back. The lower bound
    // is 10, the owner's choice in game: night and caves stay darker.
    float min_ev100 = 10.0f;
    float max_ev100 = 31.09947f;
};

// The camera EV100 at which the automatic exposure shows a luminance of level-15
// light (scene::emitter_luminance(15)) at 1, by its key and law: solving
// key 2^(3 - E) 2^(slope (E - reference)) = 1 / L for E. The law's floor does not
// reach so bright a camera.
float world_rt_level_15_white_ev100(const WorldRtExposureSettings& settings) noexcept;

// shaders/world_rt_exposure.glsl.
inline constexpr std::uint32_t kWorldRtExposureBinsPerPopulation = 288;
inline constexpr std::uint32_t kWorldRtExposureHistogramBins = 3 * kWorldRtExposureBinsPerPopulation;
// The histogram buffer's words: the bins, then the samples' eye-field weights
// and those times their light's scotopic ratio, then the eye's field's high
// and low bins (world_rt_exposure.glsl).
inline constexpr std::uint32_t kWorldRtExposureHistogramWords =
    kWorldRtExposureHistogramBins + 2 + 2 * kWorldRtExposureBinsPerPopulation;
// After them, 16-byte aligned, each meter workgroup's sums over its lit
// surfaces (world_rt_exposure.glsl, ExposureAdoptedWhite), for at most this
// many workgroups: more than the most samples allow.
inline constexpr std::uint32_t kWorldRtExposureAdoptedOffset = (kWorldRtExposureHistogramWords * 4 + 15) / 16 * 16;
inline constexpr std::uint32_t kWorldRtExposureMaxMeterGroups = 131072;

// std430 mirror of ExposureState in shaders/world_rt_exposure.glsl.
struct WorldRtExposureState {
    float centre_radiance[4]{};
    float exposure = 0.0f;
    std::uint32_t initialized = 0;
    float ev100 = 0.0f;
    float log2_target = 0.0f;
    float log2_applied = 0.0f;
    float clip_low_fraction = 0.0f;
    float clip_high_fraction = 0.0f;
    std::uint32_t reset_sequence = 0;
    float environment_scale = 0.0f;
    float environment_fraction = 0.0f;
    float emissive_scale = 0.0f;
    float emissive_fraction = 0.0f;
    float compensation = 0.0f;
    float metered_weight = 0.0f;
    // PsychoVisual's eye (shaders/world_rt_eye.glsl), 1 when the last resolve
    // ran it.
    std::uint32_t eye_active = 0;
    float eye_log2_neural = 0.0f;
    float eye_pigment = 0.0f;
    float eye_pupil_mm = 0.0f;
    float eye_trolands = 0.0f;
    float eye_after_effect = 0.0f;
    // The scene light's scotopic over photopic ratio, the rods' bleached
    // fraction, their fast and slow memories (log10 scotopic td) and loss
    // (log10), and the deficit the display shows (log10).
    float eye_scotopic_ratio = 0.0f;
    float eye_rod_opsin = 0.0f;
    float eye_rod_fast = 0.0f;
    float eye_rod_slow = 0.0f;
    float eye_rod_loss = 0.0f;
    float eye_deficit = 0.0f;
    // The eye reset sequence its state belongs to, and the slow adaptation
    // stage's light (log2 cd/m^2).
    std::uint32_t eye_reset_sequence = 0;
    float eye_log2_slow = 0.0f;
    // Colour adaptation: the matrix on linear BT.709 (rows), the two filters'
    // log gains, and the adopted white's xy, luminance and confidence.
    float eye_white[3][4]{};
    float eye_chromatic_fast[4]{};
    float eye_chromatic_slow[4]{};
    float eye_adopted_white[4]{};
    // The eye's field: its trimmed mean luminance (log2 cd/m^2) and weight (in
    // samples); then the camera window's mean light (log2 cd/m^2), which the
    // eye meters the night by, and how far into the night the eye's law is
    // (0 to 1).
    float eye_field[4]{};
};

static_assert(sizeof(WorldRtExposureState) == 240 && offsetof(WorldRtExposureState, eye_deficit) == 116
        && offsetof(WorldRtExposureState, eye_white) == 128 && offsetof(WorldRtExposureState, eye_adopted_white) == 208
        && offsetof(WorldRtExposureState, eye_field) == 224
        && offsetof(WorldRtExposureState, exposure) == 16
        && offsetof(WorldRtExposureState, reset_sequence) == 44
        && offsetof(WorldRtExposureState, metered_weight) == 68
        && offsetof(WorldRtExposureState, eye_after_effect) == 92,
    "exposure state changed");

// One frame submit slot's histogram, and the host copy of the state its last
// frame left, read when the slot is next recorded after that frame retired.
struct WorldRtExposureSlot {
    device::BufferResource histogram{};
    VkDeviceAddress histogram_address = 0;
    device::BufferResource readback{};
    std::chrono::steady_clock::time_point recorded_at{};
    bool clears_state = false;
    bool recorded = false;
    bool submitted = false;
};

struct WorldRtExposure {
    std::vector<WorldRtExposureSlot> slots;
    // The controller's state, which persists across frames on the device.
    device::BufferResource state{};
    VkDeviceAddress state_address = 0;
    // A submitted frame cleared the state; until then every frame clears it.
    bool state_cleared = false;
    // The history epoch the adaptation belongs to (a world transition or a
    // jump of the day time, renderer_runtime.cpp); another advances the reset
    // sequence, and the next frame the device runs snaps to its target.
    std::uint64_t history_epoch = 0;
    std::uint32_t reset_sequence = 0;
    // The eye's own epoch (renderer_runtime.cpp: a new world or a jump of the
    // day time, not a portal), whose change advances the eye reset sequence:
    // PsychoVisual's eye adapts through portals (audit E §5).
    std::uint64_t eye_epoch = 0;
    std::uint32_t eye_reset_sequence = 0;
    bool frame_submitted = false;
    std::chrono::steady_clock::time_point submitted_frame_recorded_at{};
    WorldRtExposureState latest{};
    bool has_latest = false;
    std::chrono::steady_clock::time_point logged_at{};
};

// What the meter and the resolve of one frame need.
struct WorldRtExposureFrame {
    VkDeviceAddress histogram = 0;
    VkDeviceAddress adopted = 0;
    VkDeviceAddress state = 0;
    float frame_seconds = 0.0f;
    std::uint32_t reset_sequence = 0;
    std::uint32_t eye_reset_sequence = 0;
};

void create_world_rt_exposure(
    device::GpuRuntimeContext& runtime,
    WorldRtExposure& exposure,
    std::size_t slot_count);

// After the device is idle. The next exposure starts afresh.
void destroy_world_rt_exposure(
    device::GpuRuntimeContext& runtime,
    WorldRtExposure& exposure);

// The meter's stride for a ring of `target` pixels: kWorldRtExposureStride,
// or more where that many samples could overflow a histogram bin.
std::uint32_t world_rt_exposure_stride(VkExtent2D target) noexcept;

// For the idle submit slot: takes the state the slot's last submitted frame
// copied back and logs it once a second, records the clear of the slot's
// histogram (and of the state, until a frame that clears it is submitted)
// into `cmd`, and returns the frame's exposure inputs; for a slot it does not
// have, nothing, which the present pass refuses.
WorldRtExposureFrame begin_world_rt_exposure(
    WorldRtExposure& exposure,
    std::uint32_t slot_index,
    VkCommandBuffer cmd,
    std::chrono::steady_clock::time_point now,
    std::uint64_t history_epoch,
    std::uint64_t eye_epoch);

// After the present pass: records the state's copy to the slot's readback.
void end_world_rt_exposure(
    WorldRtExposure& exposure,
    std::uint32_t slot_index,
    VkCommandBuffer cmd);

// The frame recorded into the slot was queued. A frame that is not leaves the
// device state as it was, and the next one measures its time from the last
// submitted frame.
void note_world_rt_exposure_submitted(
    WorldRtExposure& exposure,
    std::uint32_t slot_index) noexcept;

}  // namespace renderer::frame
