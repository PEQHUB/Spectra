#pragma once

#include <cstdint>

namespace renderer::rtxpt {

// The share of pixels RTXPT's real-time fill traces each frame, RTXPT's
// RealtimeSubSamplingMode (SampleUI.h), its traced pixels weighed by the
// inverse.
enum class RtxptFillRate : std::uint32_t {
    every_pixel = 0,
    three_quarters = 1,
    half = 2,
    quarter = 3,
};

// The water (Spectra's "Water quality"): High, the flat faces with the
// waves' normals and the light under water bent through its surface; Ultra,
// and the sun's caustics, and its shafts about a camera in water.
enum class RtxptWaterQuality : std::uint32_t {
    high = 1,
    ultra = 2,
};

// The relief of blocks' textures (Spectra's "Displacement"): none; pack height
// maps only; High (pack heights plus heights integrated from normal slopes,
// per-texel stepped POM with NEE self-shadowing); and Ultra (High, with the
// full blocks near the camera carved into true geometry, rtxpt/relief_surface.h,
// and light bouncing between a groove's walls where the march stays).
enum class RtxptRelief : std::uint32_t {
    off = 0,
    pack_heights = 1,
    from_normals = 2,
    ultra = 3,
};

// How the relief reads a pack's heights (Spectra's "Displacement filtering",
// R2_SETTING_RELIEF_FILTER), as shader packs offer it (RELIEF_MODE_*,
// shaders/rtxpt/minecraft_relief_surface.h): each texel a column lit by the
// pack's normals; the heights blended between the texels' centres; each
// texel a column whose sides are lit as walls; or by the texels across a
// block's face, per pixel below 128 and smooth from it.
enum class RtxptReliefFilter : std::uint32_t {
    pixelated = 0,
    smooth = 1,
    columns = 2,
    automatic = 3,
};

// The finest detail Ultra's carving shows where the camera sees it (Spectra's
// "Displacement detail", R2_SETTING_RELIEF_DETAIL): a texel to the pixel, or
// a texel to half a pixel, what the pixel's samples resolve without aliasing.
enum class RtxptReliefDetail : std::uint32_t {
    low = 0,
    high = 1,
};

// RTXPT's path tracer in real time as Spectra's RTXPT page sets it
// (contracts/include/r2/r2_settings.h, R2_SETTING_RTXPT_*), in the terms of
// RTXPT's sample: SampleUIData (SampleUI.h) and SharcSettings
// (Sharc/SharcIntegration.h). By default the Balanced preset the sample
// starts in (SampleUI.cpp, s_performancePresets) without its firefly filter,
// which biases the picture (GOAL.md, departures from RTXPT), and SHaRC as
// its integration sets it, with 8 diffuse bounces and every pixel traced.
// Reference mode traces its own (rtxpt_frame.cpp).
struct RtxptSettings {
    std::uint32_t bounces = 14;
    std::uint32_t diffuse_bounces = 8;
    RtxptFillRate fill_rate = RtxptFillRate::every_pixel;
    RtxptWaterQuality water_quality = RtxptWaterQuality::high;
    // How tall the Ultra water's waves stand against Spectra's default of
    // them (1): the surface about the camera they move (rtxpt/water_surface.h);
    // 0 leaves it as the mesher's flat faces.
    float water_wave_height = 1.0f;
    // The relief a pack's height maps give its blocks (Spectra's
    // "Displacement", R2_SETTING_RELIEF), the depth in metres the heights'
    // whole range 0..255 stands for (R2_SETTING_RELIEF_DEPTH_CM), and the
    // world-space distance (m) where it finishes fading (R2_SETTING_RELIEF_DISTANCE_M).
    RtxptRelief relief = RtxptRelief::from_normals;
    float relief_depth = 0.25f;
    float relief_distance = 48.0f;
    RtxptReliefFilter relief_filter = RtxptReliefFilter::automatic;
    RtxptReliefDetail relief_detail = RtxptReliefDetail::high;
    // Ultra carves the heights a pack's normal maps imply where it ships none
    // too (R2_SETTING_RELIEF_FROM_NORMALS), as High displaces by them, or the
    // pack's own heights alone.
    bool relief_from_normals = false;
    bool relief_sharp_corners = true;
    // EnableLDSamplerForBSDF: the BSDF's samples before a path's first
    // diffuse bounce come from RTXPT's low-discrepancy sequence.
    bool low_discrepancy = true;
    // RealtimeFireflyFilterThreshold, 0 for none: a path's contribution is
    // held under this many times the mid grey's luminance times 1000 /
    // sqrt(0.18) (Sample::FireflyFilterThreshold).
    float firefly_threshold = 0.0f;
    // DLSS Programming Guide section 3.5. Keep the manual correction when Auto is on.
    bool auto_texture_bias = true;
    float texture_epsilon = 0.0f;
    // AllowPrimarySurfaceReplacement and DenoisingLayersMaxVertexDepth.
    bool primary_surface_replacement = true;
    std::uint32_t layer_depth = 9;
    // NEE-AT's GlobalTemporalFeedbackWeight (BakeSettings): how much the
    // lights' global sampling follows what the last frames' paths found
    // (lights_baker.h, LightsBakeSettings::global_feedback_weight).
    float neeat_feedback_weight = 0.75f;
    // SHaRC: on or off; AccumulationFrameNum, StaleFrameFrameNum,
    // SceneScale, MinRoughnessOverride, TerminateThreshold and the
    // training's BounceCount and DiffuseBounceCount.
    bool sharc = true;
    std::uint32_t sharc_accumulation_frames = 10;
    std::uint32_t sharc_stale_frames = 64;
    float sharc_scene_scale = 35.0f;
    float sharc_roughness_min = 0.4f;
    float sharc_terminate_threshold = 3.5f;
    std::uint32_t sharc_bounces = 8;
    std::uint32_t sharc_diffuse_bounces = 4;

    bool operator==(const RtxptSettings&) const = default;
};

}  // namespace renderer::rtxpt
