#include "renderer_settings.h"

#include <cmath>
#include <limits>
#include <optional>
#include <unordered_map>

#include "../material/black_body_emitters.h"
#include "../material/cie_colour.h"
#include "packet_bytes.h"
#include "r2/r2_settings.h"

namespace renderer::seam {
namespace {

enum class SettingResult { set, unknown_id, outside_domain };

// Each setting's domain: where its quantity means something and the frame's
// arithmetic stays finite (an exposure of 2^-37 to 2^13 at the extremes).
SettingResult set_setting(RendererSettings& settings, const std::uint32_t id, const double value) {
    frame::WorldRtExposureSettings& exposure = settings.exposure;
    const auto put = [value](float& field, const double low, const double high) {
        if (!(value >= low && value <= high)) {
            return SettingResult::outside_domain;
        }
        field = static_cast<float>(value);
        return SettingResult::set;
    };
    const auto put_double = [value](double& field, const double low, const double high) {
        if (!(value >= low && value <= high)) {
            return SettingResult::outside_domain;
        }
        field = value;
        return SettingResult::set;
    };
    switch (id) {
    case R2_SETTING_EXPOSURE_MODE:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        exposure.mode = value == 1.0
            ? frame::WorldRtExposureMode::manual
            : frame::WorldRtExposureMode::automatic;
        return SettingResult::set;
    case R2_SETTING_EXPOSURE_COMPENSATION_EV:
        return put(exposure.compensation_ev, -10.0, 10.0);
    case R2_SETTING_EXPOSURE_MANUAL_EV100:
        return put(exposure.manual_ev100, -10.0, 30.0);
    case R2_SETTING_EXPOSURE_KEY:
        return put(exposure.key, 0.01, 1.0);
    case R2_SETTING_EXPOSURE_DARKEN_SECONDS:
        return put(exposure.darken_seconds, 0.0, 600.0);
    case R2_SETTING_EXPOSURE_BRIGHTEN_SECONDS:
        return put(exposure.brighten_seconds, 0.0, 600.0);
    case R2_SETTING_EXPOSURE_LAW_SLOPE:
        return put(exposure.law_slope, 0.0, 1.0);
    case R2_SETTING_EXPOSURE_LAW_REFERENCE_EV100:
        return put(exposure.law_reference_ev100, -10.0, 30.0);
    case R2_SETTING_EXPOSURE_LAW_FLOOR_EV:
        return put(exposure.law_floor_ev, -20.0, 0.0);
    case R2_SETTING_EXPOSURE_MIN_EV100:
        return put(exposure.min_ev100, -10.0, 40.0);
    case R2_SETTING_WHITE_BALANCE_MODE:
        if (value != 0.0 && value != 1.0 && value != 2.0) {
            return SettingResult::outside_domain;
        }
        settings.white_balance.mode = static_cast<WhiteBalanceMode>(static_cast<std::uint32_t>(value));
        return SettingResult::set;
    case R2_SETTING_WHITE_BALANCE_KELVIN:
        return put_double(settings.white_balance.kelvin, 1000.0, 40000.0);
    case R2_SETTING_WHITE_BALANCE_DUV:
        return put_double(settings.white_balance.duv, -0.05, 0.05);
    case R2_SETTING_SKY_VISIBILITY_KM:
        // The Prague model's range (pragueskymodel README.md, -vis).
        return put_double(settings.sky.visibility_km, 20.0, 131.8);
    case R2_SETTING_SKY_LATITUDE_DEGREES:
        return put_double(settings.sky.celestial.latitude, -90.0, 90.0);
    case R2_SETTING_SKY_DATE_MODE:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.sky.celestial.fixed_date = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_SKY_DAY_OF_YEAR:
        return put_double(settings.sky.celestial.day_of_year, 1.0, 366.0);
    case R2_SETTING_MOON_DIAMETER_DEGREES:
        return put_double(settings.sky.moon_diameter_degrees, 0.25, 20.0);
    case R2_SETTING_MOON_BRIGHTNESS_EV:
        return put_double(settings.sky.moon_brightness_ev, -4.0, 8.0);
    case R2_SETTING_MOONLIGHT_EV:
        return put_double(settings.sky.moonlight_ev, -4.0, 14.0);
    case R2_SETTING_MOON_EARTHSHINE:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.sky.earthshine = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_MOON_PATH:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.sky.celestial.real_moon_path = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_SUN_DIAMETER_DEGREES:
        return put_double(settings.sky.sun_diameter_degrees, 0.25, 20.0);
    case R2_SETTING_EMITTER_COLOUR_MODE:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.emitters.black_body = value == 0.0;
        return SettingResult::set;
    case R2_SETTING_EMITTER_FLAME_KELVIN:
    case R2_SETTING_EMITTER_EMBERS_KELVIN:
    case R2_SETTING_EMITTER_SMELTING_HEARTH_KELVIN:
    case R2_SETTING_EMITTER_MOLTEN_BASALT_KELVIN:
    case R2_SETTING_EMITTER_LAVA_CRACKS_KELVIN:
        // From about where a body's glow turns visible, the Draper point
        // (798 K), to the white balance's hottest white.
        return put_double(
            settings.emitters.kelvin[id - R2_SETTING_EMITTER_FLAME_KELVIN], 798.0, 40000.0);
    case R2_SETTING_EMITTER_BRIGHTNESS_EV:
        return put_double(settings.emitters.all_brightness_ev, -10.0, 10.0);
    case R2_SETTING_HELD_TORCHES:
    case R2_SETTING_FLASHLIGHT:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        (id == R2_SETTING_HELD_TORCHES
            ? settings.camera_lights.held_torches : settings.camera_lights.flashlight) = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_HELD_TORCH_LUMENS:
        return put(settings.camera_lights.torch_lumens, 1.0, 100000.0);
    case R2_SETTING_FLASHLIGHT_LUMENS:
        return put(settings.camera_lights.flashlight_lumens, 1.0, std::numeric_limits<float>::max());
    case R2_SETTING_FLASHLIGHT_FULL_ANGLE:
        return put(settings.camera_lights.flashlight_full_angle_degrees, 0.1, 170.0);
    case R2_SETTING_FLASHLIGHT_MOUNT:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.camera_lights.flashlight_hat = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_PSYCHOVISUAL_BRIGHTNESS_SLOPE:
        return put(settings.eye.brightness_slope, 0.0, 1.0);
    case R2_SETTING_PSYCHOVISUAL_REFERENCE_WHITE:
        return put(settings.eye.reference_white, 1.0, 100000.0);
    case R2_SETTING_PSYCHOVISUAL_FLOOR_EV:
        return put(settings.eye.floor_ev, -20.0, 0.0);
    case R2_SETTING_PSYCHOVISUAL_NEURAL_SECONDS:
        return put(settings.eye.neural_seconds, 0.0, 60.0);
    case R2_SETTING_PSYCHOVISUAL_AFTER_EFFECT:
        return put(settings.eye.after_effect, 0.0, 4.0);
    case R2_SETTING_PSYCHOVISUAL_PIGMENT_SECONDS:
        return put(settings.eye.pigment_seconds, 1.0, 3600.0);
    case R2_SETTING_PSYCHOVISUAL_AGE:
        // Watson & Yellott 2012's formula holds for ages 20 to 83.
        return put(settings.eye.age, 20.0, 83.0);
    case R2_SETTING_PSYCHOVISUAL_GLARE:
    case R2_SETTING_PSYCHOVISUAL_NIGHT_VISION:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        (id == R2_SETTING_PSYCHOVISUAL_GLARE ? settings.eye.glare : settings.eye.night_vision) = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_PSYCHOVISUAL_GLARE_STRENGTH:
        return put(settings.eye.glare_strength, 0.0, 10.0);
    case R2_SETTING_PSYCHOVISUAL_EYE_COLOUR: {
        // The CIE glare function's pigmentation p (CIE 135/1999; research/05 §4).
        constexpr float kPigmentation[] = {0.0f, 0.5f, 1.0f, 1.21f};
        if (value != 0.0 && value != 1.0 && value != 2.0 && value != 3.0) {
            return SettingResult::outside_domain;
        }
        settings.eye.pigmentation = kPigmentation[static_cast<int>(value)];
        return SettingResult::set;
    }
    case R2_SETTING_PSYCHOVISUAL_COLOUR_LOSS:
        return put(settings.eye.colour_loss, 0.0, 4.0);
    case R2_SETTING_PSYCHOVISUAL_ROD_TINT:
        return put(settings.eye.rod_tint, 0.0, 4.0);
    case R2_SETTING_PSYCHOVISUAL_COLOUR_FLOOR:
        return put(settings.eye.colour_floor, 1.0e-4, 10.0);
    case R2_SETTING_PSYCHOVISUAL_LOCAL_DEGREES:
        return put(settings.eye.local_degrees, 0.01, 10.0);
    case R2_SETTING_PSYCHOVISUAL_GLARE_CORE:
        return put(settings.eye.glare_core, 1.0, 100000.0);
    case R2_SETTING_PSYCHOVISUAL_ROD_SCALE:
        return put(settings.eye.rod_scale, 0.0, 2.0);
    case R2_SETTING_PSYCHOVISUAL_DARK_SLOPE:
        return put(settings.eye.dark_slope, 0.0, 1.0);
    case R2_SETTING_PSYCHOVISUAL_SLOW_ADAPTATION:
        return put(settings.eye.slow_weight, 0.0, 0.5);
    case R2_SETTING_PSYCHOVISUAL_REALISM:
        return put(settings.eye.realism, 0.0, 1.0);
    case R2_SETTING_PSYCHOVISUAL_BRIGHT_ADAPTATION:
        return put(settings.eye.bright_adaptation, 0.0, 1.0);
    case R2_SETTING_PSYCHOVISUAL_COLOUR_ADAPTATION:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.eye.colour_adaptation = value != 0.0;
        return SettingResult::set;
    case R2_SETTING_PSYCHOVISUAL_FIELD_WEIGHTING:
        if (value != 0.0 && value != 1.0 && value != 2.0) {
            return SettingResult::outside_domain;
        }
        settings.eye.field_weighting = static_cast<std::uint32_t>(value);
        return SettingResult::set;
    case R2_SETTING_PSYCHOVISUAL_VIEWER_WHITE:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.eye.viewer_white = value != 0.0;
        return SettingResult::set;
    case R2_SETTING_PSYCHOVISUAL_NIGHT_DETAIL:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.eye.night_detail = value != 0.0;
        return SettingResult::set;
    case R2_SETTING_PSYCHOVISUAL_SCREEN_DEGREES:
        return put(settings.eye.screen_degrees, 5.0, 150.0);
    case R2_SETTING_PSYCHOVISUAL_SCREEN_BLACK:
        return put(settings.eye.screen_black, 0.0, 10.0);
    case R2_SETTING_PSYCHOVISUAL_SCREEN_LUX:
        return put(settings.eye.screen_lux, 0.0, 10000.0);
    case R2_SETTING_PSYCHOVISUAL_SCREEN_REFLECTANCE:
        return put(settings.eye.screen_reflectance, 0.0, 0.25);
    case R2_SETTING_PSYCHOVISUAL_SCREEN_WHITE:
        return put(settings.eye.screen_white, 50.0, 1000.0);
    case R2_SETTING_CLOUD_QUALITY:
        if (value != 0.0 && value != 1.0) return SettingResult::outside_domain;
        settings.visuals.cloud_quality = static_cast<std::int32_t>(value);
        return SettingResult::set;
    case R2_SETTING_RR_MODEL:
        if (!(value >= 0.0 && value <= 3.0) || std::floor(value) != value) return SettingResult::outside_domain;
        settings.rr_model = static_cast<std::uint32_t>(value);
        return SettingResult::set;
    case R2_SETTING_RR_JITTER_POSITIONS:
        if (value != 1.0 && value != 4.0 && value != 16.0) return SettingResult::outside_domain;
        settings.rr_jitter_multiple = static_cast<std::uint32_t>(value);
        return SettingResult::set;
    case R2_SETTING_SKY_CLOUD_STEPS:
        if (!(value >= 8.0 && value <= 128.0) || std::floor(value) != value) return SettingResult::outside_domain;
        settings.visuals.cloud_steps = static_cast<std::int32_t>(value);
        return SettingResult::set;
    case R2_SETTING_SKY_CLOUD_COVER:
        return put(settings.visuals.cloud_cover, -1.0, 1.0);
    case R2_SETTING_CLOUD_HEIGHT_METRES:
        return put(settings.visuals.cloud_height_metres, -1500.0, 3000.0);
    case R2_SETTING_CLOUD_THICKNESS:
        return put(settings.visuals.cloud_thickness, 0.4, 2.5);
    case R2_SETTING_CLOUD_SIZE:
        return put(settings.visuals.cloud_size, 0.5, 2.0);
    case R2_SETTING_CLOUD_PUFFINESS:
        return put(settings.visuals.cloud_puffiness, 0.25, 1.8);
    case R2_SETTING_CLOUD_WISPS:
        return put(settings.visuals.cloud_wisps, 0.0, 2.0);
    case R2_SETTING_CLOUD_DENSITY:
        return put(settings.visuals.cloud_density, 0.25, 2.5);
    case R2_SETTING_CLOUD_WIND:
        return put(settings.visuals.cloud_wind, 0.0, 5.0);
    case R2_SETTING_CLOUD_EVOLUTION:
        return put(settings.visuals.cloud_evolution, 0.0, 4.0);
    case R2_SETTING_CIRRUS_COVER:
        return put(settings.visuals.cirrus_cover, -1.0, 1.0);
    case R2_SETTING_CIRRUS_HEIGHT_METRES:
        return put(settings.visuals.cirrus_height_metres, -4000.0, 4000.0);
    case R2_SETTING_CLOUD_SHEET_COVER:
        return put(settings.visuals.cloud_sheet_cover, -1.0, 1.0);
    case R2_SETTING_CLOUD_SHEET_STYLE:
        if (!(value >= 0.0 && value <= 3.0) || std::floor(value) != value) return SettingResult::outside_domain;
        settings.visuals.cloud_sheet_style = static_cast<std::int32_t>(value);
        return SettingResult::set;
    case R2_SETTING_CIRRUS_STYLE:
        if (!(value >= 0.0 && value <= 4.0) || std::floor(value) != value) return SettingResult::outside_domain;
        settings.visuals.cirrus_style = static_cast<std::int32_t>(value);
        return SettingResult::set;
    case R2_SETTING_CLOUD_ANVIL:
        if (!(value >= 0.0 && value <= 2.0) || std::floor(value) != value) return SettingResult::outside_domain;
        settings.visuals.cloud_anvil = static_cast<std::int32_t>(value);
        return SettingResult::set;
    case R2_SETTING_SKY_CLEAR_WEATHER:
        if (!(value >= 0.0 && value <= 9.0) || std::floor(value) != value) return SettingResult::outside_domain;
        settings.visuals.clear_weather = static_cast<std::int32_t>(value);
        return SettingResult::set;
    case R2_SETTING_WATER_WAVE_HEIGHT_PERCENT:
        if (!(value >= 0.0 && value <= 1000.0)) return SettingResult::outside_domain;
        settings.rtxpt.water_wave_height = static_cast<float>(value / 100.0);
        return SettingResult::set;
    // RTXPT's, in the ranges its sample's interface keeps them to
    // (AdvancedSampleUI.cpp, Sharc/SharcIntegration.cpp): bounces to
    // MAX_BOUNCE_COUNT (PathTracer/Config.h), the layers' depth from 2 to
    // cDenoisingLayerMaxVertexIndex (DenoisingLayers.hlsli).
    case R2_SETTING_RTXPT_BOUNCES:
    case R2_SETTING_RTXPT_DIFFUSE_BOUNCES:
    case R2_SETTING_RTXPT_FILL_RATE:
    case R2_SETTING_WATER_QUALITY:
    case R2_SETTING_RTXPT_LAYER_DEPTH:
    case R2_SETTING_RTXPT_SHARC_ACCUMULATION_FRAMES:
    case R2_SETTING_RTXPT_SHARC_STALE_FRAMES:
    case R2_SETTING_RTXPT_SHARC_BOUNCES:
    case R2_SETTING_RTXPT_SHARC_DIFFUSE_BOUNCES: {
        rtxpt::RtxptSettings& rtxpt = settings.rtxpt;
        const double lowest = id == R2_SETTING_RTXPT_BOUNCES || id == R2_SETTING_RTXPT_SHARC_BOUNCES
                || id == R2_SETTING_RTXPT_SHARC_ACCUMULATION_FRAMES
            ? 1.0
            : id == R2_SETTING_RTXPT_LAYER_DEPTH ? 2.0
            : id == R2_SETTING_RTXPT_SHARC_STALE_FRAMES ? 8.0 : 0.0;
        const double highest = id == R2_SETTING_RTXPT_FILL_RATE ? 3.0
            : id == R2_SETTING_WATER_QUALITY ? 2.0
            : id == R2_SETTING_RTXPT_LAYER_DEPTH ? 15.0
            : id == R2_SETTING_RTXPT_SHARC_ACCUMULATION_FRAMES ? 60.0
            : id == R2_SETTING_RTXPT_SHARC_STALE_FRAMES ? 128.0 : 96.0;
        if (!(value >= lowest && value <= highest) || std::floor(value) != value) {
            return SettingResult::outside_domain;
        }
        const auto count = static_cast<std::uint32_t>(value);
        switch (id) {
        case R2_SETTING_RTXPT_BOUNCES: rtxpt.bounces = count; break;
        case R2_SETTING_RTXPT_DIFFUSE_BOUNCES: rtxpt.diffuse_bounces = count; break;
        case R2_SETTING_RTXPT_FILL_RATE: rtxpt.fill_rate = static_cast<rtxpt::RtxptFillRate>(count); break;
        case R2_SETTING_WATER_QUALITY: rtxpt.water_quality = static_cast<rtxpt::RtxptWaterQuality>(count); break;
        case R2_SETTING_RTXPT_LAYER_DEPTH: rtxpt.layer_depth = count; break;
        case R2_SETTING_RTXPT_SHARC_ACCUMULATION_FRAMES: rtxpt.sharc_accumulation_frames = count; break;
        case R2_SETTING_RTXPT_SHARC_STALE_FRAMES: rtxpt.sharc_stale_frames = count; break;
        case R2_SETTING_RTXPT_SHARC_BOUNCES: rtxpt.sharc_bounces = count; break;
        default: rtxpt.sharc_diffuse_bounces = count; break;
        }
        return SettingResult::set;
    }
    case R2_SETTING_RTXPT_LOW_DISCREPANCY:
    case R2_SETTING_RTXPT_PRIMARY_SURFACE_REPLACEMENT:
    case R2_SETTING_RTXPT_SHARC:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        (id == R2_SETTING_RTXPT_LOW_DISCREPANCY ? settings.rtxpt.low_discrepancy
            : id == R2_SETTING_RTXPT_PRIMARY_SURFACE_REPLACEMENT ? settings.rtxpt.primary_surface_replacement
            : settings.rtxpt.sharc) = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_RTXPT_FIREFLY_THRESHOLD:
        if (value != 0.0 && !(value >= 0.00001 && value <= 1000.0)) {
            return SettingResult::outside_domain;
        }
        settings.rtxpt.firefly_threshold = static_cast<float>(value);
        return SettingResult::set;
    case R2_SETTING_RTXPT_AUTO_TEXTURE_BIAS:
        if (value != 0.0 && value != 1.0) return SettingResult::outside_domain;
        settings.rtxpt.auto_texture_bias = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_RTXPT_TEXTURE_EPSILON:
        return put(settings.rtxpt.texture_epsilon, -3.0, 5.0);
    case R2_SETTING_RTXPT_SHARC_SCENE_SCALE:
        return put(settings.rtxpt.sharc_scene_scale, 1.0, 100.0);
    case R2_SETTING_RTXPT_SHARC_ROUGHNESS_MIN:
        return put(settings.rtxpt.sharc_roughness_min, 0.0, 1.0);
    case R2_SETTING_RTXPT_SHARC_TERMINATE_THRESHOLD:
        return put(settings.rtxpt.sharc_terminate_threshold, 0.01, 10.0);
    case R2_SETTING_RTXPT_NEEAT_FEEDBACK:
        return put(settings.rtxpt.neeat_feedback_weight, 0.0, 0.95);
    case R2_SETTING_RELIEF:
        if (!(value >= 0.0 && value <= 3.0) || std::floor(value) != value) {
            return SettingResult::outside_domain;
        }
        settings.rtxpt.relief = static_cast<rtxpt::RtxptRelief>(static_cast<std::uint32_t>(value));
        return SettingResult::set;
    case R2_SETTING_RELIEF_DEPTH_CM:
        if (!(value >= 2.0 && value <= 100.0)) {
            return SettingResult::outside_domain;
        }
        settings.rtxpt.relief_depth = static_cast<float>(value / 100.0);
        return SettingResult::set;
    case R2_SETTING_RELIEF_DISTANCE_M:
        if (!(value >= 16.0 && value <= 256.0)) {
            return SettingResult::outside_domain;
        }
        settings.rtxpt.relief_distance = static_cast<float>(value);
        return SettingResult::set;
    case R2_SETTING_RELIEF_FILTER:
        if (!(value >= 0.0 && value <= 3.0) || std::floor(value) != value) {
            return SettingResult::outside_domain;
        }
        settings.rtxpt.relief_filter = static_cast<rtxpt::RtxptReliefFilter>(static_cast<std::uint32_t>(value));
        return SettingResult::set;
    case R2_SETTING_RELIEF_DETAIL:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.rtxpt.relief_detail = static_cast<rtxpt::RtxptReliefDetail>(static_cast<std::uint32_t>(value));
        return SettingResult::set;
    case R2_SETTING_RELIEF_SHARP_CORNERS:
        if (value != 0.0 && value != 1.0) return SettingResult::outside_domain;
        settings.rtxpt.relief_sharp_corners = value == 1.0;
        return SettingResult::set;
    case R2_SETTING_RELIEF_FROM_NORMALS:
        if (value != 0.0 && value != 1.0) {
            return SettingResult::outside_domain;
        }
        settings.rtxpt.relief_from_normals = value != 0.0;
        return SettingResult::set;
    case R2_SETTING_PATH_TRACER:
        if (value != 1.0 && value != 2.0) {
            return SettingResult::outside_domain;
        }
        settings.path_tracer = static_cast<PathTracer>(static_cast<std::uint32_t>(value));
        return SettingResult::set;
    default:
        return SettingResult::unknown_id;
    }
}

// The white balance's matrix (cie_colour.h), or why there is none.
const char* derive_white_balance(const WhiteBalanceSettings& settings, frame::WorldRtWhiteBalance& matrix) {
    matrix = frame::WorldRtWhiteBalance{};
    if (settings.mode == WhiteBalanceMode::none) {
        return nullptr;
    }
    const std::array<double, 2> white = material::offset_by_duv(
        settings.mode == WhiteBalanceMode::daylight
            ? material::daylight_xy(settings.kelvin)
            : material::planckian_xy(settings.kelvin),
        settings.kelvin,
        settings.duv);
    // A low temperature moved far towards green, 2000 K at Duv +0.05, leaves
    // the colours: its z is negative.
    const std::optional<std::array<std::array<double, 3>, 3>> rows = material::cat16_rec709_to_d65(white);
    if (!rows) {
        return "settings-white-balance-white-not-a-colour";
    }
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            const double element = (*rows)[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
            if (!std::isfinite(element)) {
                return "settings-white-balance-not-finite";
            }
            matrix.rows[row][column] = static_cast<float>(element);
        }
    }
    return nullptr;
}

}  // namespace

static_assert(
    material::kEmitterGroupCount < static_cast<std::int32_t>(frame::kWorldRtEmitterGroupSlots),
    "every emitter group needs a slot after slot 0");

frame::WorldRtEmitterGroupsGpuData emitter_group_colours(const EmitterSettings& settings) {
    frame::WorldRtEmitterGroupsGpuData groups{};
    groups.colours[0][3] = static_cast<float>(std::exp2(settings.all_brightness_ev));
    for (std::int32_t group = 1; group <= material::kEmitterGroupCount; ++group) {
        const auto at = static_cast<std::size_t>(group - 1);
        const std::array<double, 3> rgb = material::black_body_rec709(
            settings.kelvin[at], settings.purity_nm[at], settings.purity_percent[at] / 100.0);
        float* const colour = groups.colours[group];
        for (std::size_t channel = 0; channel < 3; ++channel) {
            colour[channel] = static_cast<float>(rgb[channel]);
        }
        // The brightness, negative while the group keeps its texture's colour.
        const auto brightness = static_cast<float>(std::exp2(settings.brightness_ev[at]));
        colour[3] = settings.black_body ? brightness : -brightness;
    }
    return groups;
}

const char* apply_renderer_settings_packet(
    const std::uint8_t* bytes,
    const std::size_t size,
    RendererSettings& settings) noexcept {
    if (bytes == nullptr || size < sizeof(R2SettingsHeader)) {
        return "settings-packet-short";
    }
    const auto header = packet_copy_from<R2SettingsHeader>(bytes);
    if (header.version != R2_SETTINGS_VERSION) {
        return "settings-version";
    }
    const std::size_t entry_bytes = size - sizeof(R2SettingsHeader);
    if (entry_bytes % sizeof(R2SettingEntry) != 0
        || entry_bytes / sizeof(R2SettingEntry) != header.count) {
        return "settings-packet-length";
    }
    RendererSettings next = settings;
    for (std::size_t index = 0; index < header.count; ++index) {
        const auto entry = packet_copy_from<R2SettingEntry>(
            bytes + sizeof(R2SettingsHeader) + index * sizeof(R2SettingEntry));
        if (entry._pad != 0) {
            return "settings-entry-padding";
        }
        if (!std::isfinite(entry.value)) {
            return "settings-value-not-finite";
        }
        switch (set_setting(next, entry.id, entry.value)) {
        case SettingResult::set:
            break;
        case SettingResult::unknown_id:
            return "settings-unknown-id";
        case SettingResult::outside_domain:
            return "settings-value-outside-domain";
        }
    }
    // The settings that hold together: a range.
    if (!(next.exposure.min_ev100 < next.exposure.max_ev100)) {
        return "settings-exposure-range-empty";
    }
    // CIE 15:2004 defines the daylight locus from 4000 K to 25000 K.
    if (next.white_balance.mode == WhiteBalanceMode::daylight
        && !(next.white_balance.kelvin >= 4000.0 && next.white_balance.kelvin <= 25000.0)) {
        return "settings-white-balance-daylight-outside-4000-25000-kelvin";
    }
    if (next.white_balance.mode != settings.white_balance.mode
        || next.white_balance.kelvin != settings.white_balance.kelvin
        || next.white_balance.duv != settings.white_balance.duv) {
        if (const char* refused = derive_white_balance(next.white_balance, next.white_balance_matrix)) {
            return refused;
        }
    }
    if (next.emitters != settings.emitters) {
        next.emitter_group_colours = emitter_group_colours(next.emitters);
    }
    for (const auto& colour : next.emitter_group_colours.colours) {
        if (!(std::isfinite(colour[0]) && std::isfinite(colour[1]) && std::isfinite(colour[2]))) {
            return "settings-emitter-colour-not-finite";
        }
    }
    settings = next;
    return nullptr;
}

std::string changed_renderer_settings(const std::uint8_t* bytes, const std::size_t size) {
    static std::unordered_map<std::uint32_t, double> sent;
    const bool first = sent.empty();
    std::string changed;
    const std::size_t count = (size - sizeof(R2SettingsHeader)) / sizeof(R2SettingEntry);
    for (std::size_t index = 0; index < count; ++index) {
        const auto entry = packet_copy_from<R2SettingEntry>(
            bytes + sizeof(R2SettingsHeader) + index * sizeof(R2SettingEntry));
        const auto [slot, added] = sent.try_emplace(entry.id, entry.value);
        if (first || (!added && slot->second == entry.value)) {
            continue;
        }
        slot->second = entry.value;
        changed += (changed.empty() ? "" : " ") + std::to_string(entry.id) + "=" + std::to_string(entry.value);
    }
    return changed;
}

}  // namespace renderer::seam
