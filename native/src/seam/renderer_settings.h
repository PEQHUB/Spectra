#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "../frame/world_rt_frame_constants.h"
#include "../frame/world_rt_frame_resources.h"
#include "../frame/world_rt_present_pass.h"
#include "../frame/world_rt_sky.h"
#include "../material/black_body_emitters.h"
#include "../rtxpt/rtxpt_settings.h"

namespace renderer::seam {

enum class WhiteBalanceMode : std::uint32_t {
    none = 0,
    // The scene white is a black body's at `kelvin`.
    planckian = 1,
    // The scene white is the CIE daylight's at `kelvin`, 4000-25000 K.
    daylight = 2,
};

// The white the present adapts to D65 (CAT16): the black body's or the
// daylight's at `kelvin`, moved by `duv` along the Planckian locus's normal
// (a tint; the white's Duv only for a black body). Daylight at 6504 K is D65
// within 1e-4 in xy, so it balances nothing. Daylight, the owner's choice in
// game.
struct WhiteBalanceSettings {
    WhiteBalanceMode mode = WhiteBalanceMode::daylight;
    double kelvin = 6504.0;
    double duv = 0.0;
};

constexpr std::array<double, material::kEmitterGroupCount> each_emitter_group(const double value) {
    std::array<double, material::kEmitterGroupCount> values{};
    values.fill(value);
    return values;
}

// The black-body emitters (material/black_body_emitters.h): whether the
// groups glow as black bodies or every emitter keeps its texture's colour,
// and per group its temperature (by default the measured one), its colour
// purity towards a wavelength, and its brightness. Temperature and purity
// set the colour alone, at the emitters' own luminance; the brightness
// scales the light they give off.
struct EmitterSettings {
    bool black_body = true;
    std::array<double, material::kEmitterGroupCount> kelvin = material::emitter_group_kelvins();
    std::array<double, material::kEmitterGroupCount> purity_nm =
        each_emitter_group(material::kDefaultPurityNanometres);
    std::array<double, material::kEmitterGroupCount> purity_percent{};
    std::array<double, material::kEmitterGroupCount> brightness_ev{};
    // Every emitting block's, groups or not.
    double all_brightness_ev = 0.0;

    bool operator==(const EmitterSettings&) const = default;
};

// The groups' colours for the shaders: each black body's at unit luminance,
// with its brightness.
frame::WorldRtEmitterGroupsGpuData emitter_group_colours(const EmitterSettings& settings);

// How RTXPT draws the world (Spectra's Trace mode).
enum class PathTracer : std::uint32_t {
    // RTXPT's real-time passes, for Ray Reconstruction (rtxpt/rtxpt_frame.h).
    rtxpt = 1,
    // RTXPT's reference mode: the mean of its samples while the view holds.
    rtxpt_reference = 2,
};

// Every value the settings packet sets (contracts/include/r2/r2_settings.h).
struct RendererSettings {
    // RTXPT's real time, the renderer's core since 10-25 (GOAL.md).
    PathTracer path_tracer = PathTracer::rtxpt;
    frame::WorldRtExposureSettings exposure{};
    WhiteBalanceSettings white_balance{};
    // From white_balance, when its parameters change.
    frame::WorldRtWhiteBalance white_balance_matrix{};
    frame::WorldRtSkySettings sky{};
    frame::WorldRtCameraLightSettings camera_lights{};
    frame::WorldRtVisualSettings visuals{};
    EmitterSettings emitters{};
    rtxpt::RtxptSettings rtxpt{};
    // From emitters, when their parameters change.
    frame::WorldRtEmitterGroupsGpuData emitter_group_colours = seam::emitter_group_colours(EmitterSettings{});
    frame::WorldRtEyeSettings eye{};
    // Ray Reconstruction's model (R2_SETTING_RR_MODEL): 0 NVIDIA's default,
    // 1 preset D, 2 preset E, 3 preset F.
    std::uint32_t rr_model = 3;
    // Ray Reconstruction's jitter positions (R2_SETTING_RR_JITTER_POSITIONS),
    // as a multiple of NVIDIA's minimum: 1, 4 or 16
    // (frame/world_rt_frame_constants.h, world_rt_jitter_phases).
    std::uint32_t rr_jitter_multiple = 1;
};

// Applies the settings packet of `size` bytes at `bytes` to `settings` whole,
// or leaves `settings` as it was and returns why not. Allocates and throws
// nothing.
const char* apply_renderer_settings_packet(
    const std::uint8_t* bytes,
    std::size_t size,
    RendererSettings& settings) noexcept;

// What an applied packet changes against those before it, as "id=value" pairs
// for the log, to read the passes' timings against the menu. Empty for the
// first packet, which holds every setting's start. Java sends one packet at a
// time.
std::string changed_renderer_settings(const std::uint8_t* bytes, std::size_t size);

}  // namespace renderer::seam
