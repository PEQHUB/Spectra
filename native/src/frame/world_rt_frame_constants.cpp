#include "world_rt_frame_constants.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <r2/r2_packet.h>

#include "world_rt_clouds.h"

namespace renderer::frame {
namespace {

float halton(std::uint32_t index, std::uint32_t base) {
    float result = 0.0f;
    float fraction = 1.0f / static_cast<float>(base);
    std::uint32_t value = index;
    while (value > 0) {
        result += static_cast<float>(value % base) * fraction;
        value /= base;
        fraction /= static_cast<float>(base);
    }
    return result;
}

// The flashlight's beam angle as shown: it turns to the setting's at a
// steady 90 degrees a second, as a zoom head turned by hand runs, and
// stops there; a wheel notch's 8 degrees take 0.09 s and quick notches run
// on as one turn. The setting's at once when the flashlight turns on. A
// frame without a measured step counts 1/60 s.
float turned_flashlight_angle(
    WorldRtTemporalFrameState& temporal,
    const WorldRtCameraLightSettings& lights,
    const double delta_seconds) {
    const float target = lights.flashlight_full_angle_degrees;
    if (!lights.flashlight || !temporal.flashlight_angle_valid || !std::isfinite(temporal.flashlight_angle_degrees)) {
        temporal.flashlight_angle_degrees = target;
        temporal.flashlight_angle_valid = lights.flashlight;
        return target;
    }
    constexpr double kDegreesPerSecond = 90.0;
    const double step =
        std::isfinite(delta_seconds) && delta_seconds > 0.0 ? std::min(delta_seconds, 1.0) : 1.0 / 60.0;
    const double reach = kDegreesPerSecond * step;
    const double gap = static_cast<double>(target) - temporal.flashlight_angle_degrees;
    temporal.flashlight_angle_degrees = std::abs(gap) <= reach
        ? target
        : static_cast<float>(temporal.flashlight_angle_degrees + std::copysign(reach, gap));
    return temporal.flashlight_angle_degrees;
}

}  // namespace

WorldRtTemporalHistoryKey make_world_rt_temporal_history_key(
    const std::uint64_t history_epoch,
    const std::uint64_t scene_generation,
    const std::uint32_t width,
    const std::uint32_t height) {
    WorldRtTemporalHistoryKey key{};
    key.valid = width > 0 && height > 0;
    key.history_epoch = history_epoch;
    key.scene_generation = scene_generation;
    key.width = width;
    key.height = height;
    return key;
}

bool world_rt_temporal_history_key_valid(const WorldRtTemporalHistoryKey& key) {
    return key.valid
        && key.width > 0
        && key.height > 0;
}

bool world_rt_temporal_history_key_matches(
    const WorldRtTemporalHistoryKey& current,
    const WorldRtTemporalHistoryKey& expected) {
    return world_rt_temporal_history_key_valid(current)
        && world_rt_temporal_history_key_valid(expected)
        && current.history_epoch == expected.history_epoch
        && current.scene_generation == expected.scene_generation
        && current.width == expected.width
        && current.height == expected.height;
}

float world_rt_texture_lod_bias(const std::uint32_t render_width, const std::uint32_t output_width,
    const bool automatic, const float epsilon) noexcept {
    if (render_width == 0 || output_width == 0) return 0.0f;
    // NVIDIA DLSS Programming Guide section 3.5, in mip levels. Use actual dimensions
    // even for DLAA and nonstandard ratios. Epsilon is an artistic adjustment.
    const float base = static_cast<float>(std::log2(static_cast<double>(render_width) / output_width) - 1.0);
    return automatic ? base : base + epsilon;
}

std::uint32_t world_rt_jitter_phases(
    const std::uint32_t render_width,
    const std::uint32_t render_height,
    const std::uint32_t output_width,
    const std::uint32_t output_height,
    const std::uint32_t multiple) {
    const double render_area = static_cast<double>(render_width) * render_height;
    const double output_area = static_cast<double>(output_width) * output_height;
    const double scaled = render_area > 0.0 ? std::ceil(8.0 * multiple * output_area / render_area) : 0.0;
    return static_cast<std::uint32_t>(std::clamp(scaled, 32.0, 4096.0));
}

void update_world_rt_temporal_frame_state(
    WorldRtTemporalFrameState& state,
    std::uint64_t frame_index,
    std::uint32_t render_width,
    std::uint32_t render_height,
    std::uint32_t jitter_phases) {
    // PG §3.7.3: Halton(2,3) from index 1, less 0.5, in [-0.5, 0.5) render
    // pixels; the pixel centre without phases.
    const std::uint32_t sequence = jitter_phases > 0
        ? static_cast<std::uint32_t>(frame_index % jitter_phases) + 1
        : 0;
    const float next_jitter_pixels_x = sequence > 0 ? halton(sequence, 2) - 0.5f : 0.0f;
    const float next_jitter_pixels_y = sequence > 0 ? halton(sequence, 3) - 0.5f : 0.0f;
    const bool had_history = state.history_valid;
    state.jitter_history_available = had_history && frame_index > 0;
    state.jitter_sequence_index = sequence > 0 ? sequence - 1 : 0;
    state.previous_jitter_pixels_x = state.current_jitter_pixels_x;
    state.previous_jitter_pixels_y = state.current_jitter_pixels_y;
    state.previous_jitter_ndc_x = state.current_jitter_ndc_x;
    state.previous_jitter_ndc_y = state.current_jitter_ndc_y;
    state.current_jitter_pixels_x = next_jitter_pixels_x;
    state.current_jitter_pixels_y = next_jitter_pixels_y;
    state.current_jitter_ndc_x =
        render_width > 0 ? (2.0f * next_jitter_pixels_x / static_cast<float>(render_width)) : 0.0f;
    state.current_jitter_ndc_y =
        render_height > 0 ? (2.0f * next_jitter_pixels_y / static_cast<float>(render_height)) : 0.0f;
    state.history_valid = true;
}

void reset_world_rt_temporal_frame_state(WorldRtTemporalFrameState& state) {
    state.history_valid = false;
    state.history_key = {};
    state.jitter_history_available = false;
    state.jitter_sequence_index = 0;
    state.current_jitter_pixels_x = 0.0f;
    state.current_jitter_pixels_y = 0.0f;
    state.previous_jitter_pixels_x = 0.0f;
    state.previous_jitter_pixels_y = 0.0f;
    state.current_jitter_ndc_x = 0.0f;
    state.current_jitter_ndc_y = 0.0f;
    state.previous_jitter_ndc_x = 0.0f;
    state.previous_jitter_ndc_y = 0.0f;
}

void apply_world_rt_temporal_frame_state(
    WorldRtFrameConstantsInput& input,
    const WorldRtTemporalFrameState& state) {
    input.current_jitter_pixels_x = state.current_jitter_pixels_x;
    input.current_jitter_pixels_y = state.current_jitter_pixels_y;
    input.current_jitter_ndc_x = state.current_jitter_ndc_x;
    input.current_jitter_ndc_y = state.current_jitter_ndc_y;
    input.previous_jitter_pixels_x = state.previous_jitter_pixels_x;
    input.previous_jitter_pixels_y = state.previous_jitter_pixels_y;
    input.previous_jitter_ndc_x = state.previous_jitter_ndc_x;
    input.previous_jitter_ndc_y = state.previous_jitter_ndc_y;
}

WorldRtCameraConfig build_world_rt_current_camera_config(
    const WorldRtCurrentCameraInput& input) {
    WorldRtCameraConfig camera{};
    camera.mode =
        input.render_frame_camera_available && input.camera_source == "render-frame-minecraft"
        ? "render-frame-minecraft"
        : "blocked";
    camera.position[0] = input.position[0];
    camera.position[1] = input.position[1];
    camera.position[2] = input.position[2];
    camera.axes = input.axes;
    camera.fov_degrees = input.fov_degrees;
    camera.aspect_ratio = input.aspect_ratio;
    return camera;
}

renderer::scene::CameraBasisInput world_rt_camera_basis_input(
    const WorldRtCameraConfig& camera) {
    renderer::scene::CameraBasisInput input{};
    input.position[0] = camera.position[0];
    input.position[1] = camera.position[1];
    input.position[2] = camera.position[2];
    input.axes = camera.axes;
    input.fov_degrees = camera.fov_degrees;
    input.aspect_ratio = camera.aspect_ratio;
    return input;
}

void fill_world_rt_camera_basis(
    const WorldRtCameraConfig& camera,
    float origin[4],
    float right_out[4],
    float up_out[4],
    float forward_out[4]) {
    renderer::scene::fill_camera_basis(
        world_rt_camera_basis_input(camera),
        origin,
        right_out,
        up_out,
        forward_out);
}

WorldRtPushConstants build_world_rt_push_constants(
    const WorldRtFrameBounds& bounds,
    const WorldRtCameraConfig& camera,
    int32_t width,
    int32_t height,
    bool camera_is_render_frame,
    const std::uint32_t texture_ticks) {
    (void)camera_is_render_frame;
    WorldRtPushConstants push{};
    push.min_bounds[0] = bounds.min_x;
    push.min_bounds[1] = bounds.min_y;
    push.min_bounds[2] = bounds.min_z;
    push.max_bounds[0] = bounds.max_x;
    push.max_bounds[1] = bounds.max_y;
    push.max_bounds[2] = bounds.max_z;
    fill_world_rt_camera_basis(
        camera,
        push.camera_origin,
        push.camera_right,
        push.camera_up,
        push.camera_forward);
    push.info[0] = width;
    push.info[1] = height;
    // Whether fog covers the sky, which the prepared constants set with their
    // fog (build_world_rt_prepared_frame_constants).
    push.info[2] = 0;
    // The texture ticks' bits; the shaders read them unsigned.
    push.info[3] = static_cast<int32_t>(texture_ticks);
    return push;
}

WorldRtCameraHistoryGpuData build_world_rt_camera_history(
    const WorldRtCameraHistoryInput& input) {
    WorldRtCameraHistoryGpuData history{};
    std::memcpy(history.current_origin, input.current_push.camera_origin, sizeof(history.current_origin));
    std::memcpy(history.current_right, input.current_push.camera_right, sizeof(history.current_right));
    std::memcpy(history.current_up, input.current_push.camera_up, sizeof(history.current_up));
    std::memcpy(history.current_forward, input.current_push.camera_forward, sizeof(history.current_forward));
    fill_world_rt_camera_basis(
        input.previous_camera,
        history.previous_origin,
        history.previous_right,
        history.previous_up,
        history.previous_forward);
    history.current_jitter[0] = input.current_jitter_pixels_x;
    history.current_jitter[1] = input.current_jitter_pixels_y;
    history.current_jitter[2] = input.current_jitter_ndc_x;
    history.current_jitter[3] = input.current_jitter_ndc_y;
    history.previous_jitter[0] = input.previous_jitter_pixels_x;
    history.previous_jitter[1] = input.previous_jitter_pixels_y;
    history.previous_jitter[2] = input.previous_jitter_ndc_x;
    history.previous_jitter[3] = input.previous_jitter_ndc_y;
    history.present_timing[0] = static_cast<float>(input.present_delta_seconds);
    history.present_timing[1] = static_cast<float>(input.frame_index);
    history.present_timing[2] = input.current_camera_is_render_frame ? 1.0f : 0.0f;
    history.present_timing[3] = input.present_timing_available ? 1.0f : 0.0f;
    history.flags[0] = input.motion_history_available ? 1 : 0;
    history.flags[1] = std::max(0, input.material_image_count);
    history.flags[2] = std::max(0, input.albedo_image_count);
    history.flags[3] = std::isfinite(input.texture_lod_bias)
        ? static_cast<int32_t>(std::lround(std::clamp(input.texture_lod_bias, -8.0f, 8.0f) * 16.0f))
        : 0;
    history.scene_limits[0] = std::max(0, input.scene_quad_count);
    history.scene_limits[1] = std::max(0, input.instance_base_count);
    return history;
}

WorldRtPreparedFrameConstants build_world_rt_prepared_frame_constants(
    const WorldRtFrameConstantsInput& input) {
    WorldRtPreparedFrameConstants prepared{};
    prepared.camera = input.current_camera;
    prepared.camera_is_render_frame = prepared.camera.mode == "render-frame-minecraft";
    prepared.push = build_world_rt_push_constants(
        input.bounds,
        prepared.camera,
        input.width,
        input.height,
        prepared.camera_is_render_frame,
        input.texture_ticks);
    prepared.motion_history_available =
        prepared.camera_is_render_frame && input.motion_history_available;

    WorldRtCameraHistoryInput history_input{};
    history_input.current_push = prepared.push;
    history_input.previous_camera = prepared.motion_history_available
        ? input.previous_camera
        : prepared.camera;
    history_input.current_jitter_pixels_x = input.current_jitter_pixels_x;
    history_input.current_jitter_pixels_y = input.current_jitter_pixels_y;
    history_input.current_jitter_ndc_x = input.current_jitter_ndc_x;
    history_input.current_jitter_ndc_y = input.current_jitter_ndc_y;
    history_input.previous_jitter_pixels_x = input.previous_jitter_pixels_x;
    history_input.previous_jitter_pixels_y = input.previous_jitter_pixels_y;
    history_input.previous_jitter_ndc_x = input.previous_jitter_ndc_x;
    history_input.previous_jitter_ndc_y = input.previous_jitter_ndc_y;
    history_input.present_delta_seconds = input.present_delta_seconds;
    history_input.frame_index = input.frame_index;
    history_input.material_image_count = input.material_image_count;
    history_input.albedo_image_count = input.albedo_image_count;
    history_input.scene_quad_count = input.scene_quad_count;
    history_input.instance_base_count = input.instance_base_count;
    history_input.current_camera_is_render_frame = prepared.camera_is_render_frame;
    history_input.present_timing_available = input.present_timing_available;
    history_input.motion_history_available = prepared.motion_history_available;
    prepared.texture_lod_bias = input.texture_lod_bias;
    history_input.texture_lod_bias = prepared.texture_lod_bias;
    prepared.camera_history = build_world_rt_camera_history(history_input);
    prepared.camera_history.emitter_groups = input.emitter_groups;
    // PBRT 4e, section 12.2: Phi = 4 pi I for an isotropic point source.
    // RGB is linear Rec.709 with Y in cd; a shader divides by distance^2.
    // https://pbr-book.org/4ed/Light_Sources/Point_Lights
    constexpr double pi = 3.14159265358979323846;
    // The light each hand holds, where it holds it: torch_lumens at a torch's
    // level 14, as the square of the level otherwise, in its block's
    // black-body colour or white for a block that keeps its texture's.
    for (int hand = 0; hand < 2; ++hand) {
        const WorldRtHandInput& held = input.hands[hand];
        const int level = input.camera_lights.held_torches && held.present ? std::clamp(held.level, 0, 15) : 0;
        if (level == 0) {
            continue;
        }
        const double ratio = level / 14.0;
        const double intensity = input.camera_lights.torch_lumens * ratio * ratio / (4.0 * pi);
        const bool coloured = held.group > 0 && held.group < static_cast<std::int32_t>(kWorldRtEmitterGroupSlots);
        prepared.hand_light_in_water[hand] = held.light_in_water;
        for (int channel = 0; channel < 3; ++channel) {
            const double colour = coloured ? input.emitter_groups.colours[held.group][channel] : 1.0;
            prepared.hand_light_intensity[hand][channel] = static_cast<float>(intensity * colour);
            prepared.hand_light_position[hand][channel] = held.position[channel];
            prepared.camera_history.held_torch_intensity[channel] += prepared.hand_light_intensity[hand][channel];
        }
    }
    if (input.camera_lights.flashlight) {
        const double outer = std::cos(input.camera_lights.flashlight_full_angle_degrees * pi / 360.0);
        const double inner = std::cos(input.camera_lights.flashlight_full_angle_degrees * 0.8 * pi / 360.0);
        // smoothstep in cosine space averages 1/2 over the soft edge, so
        // its solid-angle integral is 2 pi (1 - (inner + outer) / 2).
        // Only the GPU float representation bounds the brightness. Keep an
        // extreme user value finite even when a narrow cone concentrates it.
        const float intensity = static_cast<float>(std::min(
            input.camera_lights.flashlight_lumens / (2.0 * pi * (1.0 - (inner + outer) * 0.5)),
            static_cast<double>(std::numeric_limits<float>::max())));
        // The beam leaves its mount beside the camera, which keeps its place
        // on the screen as the view's field of view changes (Minecraft
        // narrows it by 1/7 in water and widens it in flight or a sprint): its
        // right and up offsets scale with tan(fov / 2) against a 70-degree
        // view's, so the beam comes into the picture where it does at 70
        // degrees; it points along the view. Or a miner's lamp at the top of
        // the head, 16 cm above and 6 cm in front of the eyes, tilted down to
        // meet the view at a block's reach, 4.5 m: parallel to the view it lit
        // the spot a lamp's height above the crosshair (owner, 11-06: "the
        // miner hat angle also looks off"). Both stay inside the player's own
        // box, out of every block; a beam from the hand, 0.7 m before the
        // eyes, met blocks and flickered as the hand moved (owner, 11-06:
        // "Last one just worked. Keep it simple"). A lamp this near the eyes
        // casts its shadows almost straight behind what it lights, where the
        // eyes see little of them; the mount's, 0.3 m aside, show more. The
        // beam starts in the water where the camera does.
        constexpr double kHatUp = 0.16;
        constexpr double kHatForward = 0.06;
        constexpr double kHatAim = 4.5;
        const double hat_length = std::hypot(kHatAim - kHatForward, kHatUp);
        const double fov = std::clamp(static_cast<double>(prepared.camera.fov_degrees), 1.0, 170.0);
        const double mount = std::tan(fov * pi / 360.0) / std::tan(70.0 * pi / 360.0);
        prepared.flashlight_in_water = input.minecraft.fog_type == R2_MC_FOG_WATER;
        for (int channel = 0; channel < 3; ++channel) {
            prepared.camera_history.flashlight_intensity[channel] = intensity;
            prepared.camera_history.flashlight_direction[channel] = input.camera_lights.flashlight_hat
                ? static_cast<float>(((kHatAim - kHatForward) * prepared.push.camera_forward[channel]
                    - kHatUp * prepared.push.camera_up[channel]) / hat_length)
                : prepared.push.camera_forward[channel];
            prepared.camera_history.flashlight_position[channel] = input.camera_lights.flashlight_hat
                ? static_cast<float>(prepared.push.camera_origin[channel] + kHatUp * prepared.push.camera_up[channel]
                    + kHatForward * prepared.push.camera_forward[channel])
                : static_cast<float>(prepared.push.camera_origin[channel]
                    + mount * input.camera_lights.flashlight_offset[0] * prepared.push.camera_right[channel]
                    + mount * input.camera_lights.flashlight_offset[1] * prepared.push.camera_up[channel]
                    + input.camera_lights.flashlight_offset[2] * prepared.push.camera_forward[channel]);
        }
        prepared.camera_history.flashlight_intensity[3] = static_cast<float>(outer);
        prepared.camera_history.flashlight_direction[3] = static_cast<float>(inner);
    }
    // The camera's rays start in water while Minecraft says the camera is
    // in it (FogType.WATER: the camera's own fluid test), the water whose
    // colour Minecraft blends at the camera.
    prepared.camera_in_ice = input.minecraft.camera_in_ice && input.minecraft.fog_type != R2_MC_FOG_WATER;
    prepared.camera_history.visuals = input.visuals;
    prepared.camera_history.visuals.info[0] = input.minecraft.fog_type == R2_MC_FOG_WATER ? 1 : 0;
    prepared.camera_history.visuals.quality[0] = std::clamp(input.visual_settings.cloud_steps, 8, 128);
    prepared.camera_history.visuals.quality[1] = std::clamp(input.visual_settings.water_surfaces, 1, 16);
    prepared.camera_history.visuals.quality[2] = std::clamp(input.visual_settings.particle_layers, 1, 8);
    // The overlay's clouds (shaders/world_rt.rgen): 0 every pixel; 1 a
    // quarter, without a history to lay them into; 2 with one.
    prepared.camera_history.visuals.quality[3] = std::clamp(input.visual_settings.cloud_quality, 0, 2);
    if (input.minecraft.camera_water_colour_available) {
        const uint32_t colour = input.minecraft.camera_water_colour;
        prepared.camera_history.visuals.camera_water_colour[0] = static_cast<float>((colour >> 16) & 0xFFu) / 255.0f;
        prepared.camera_history.visuals.camera_water_colour[1] = static_cast<float>((colour >> 8) & 0xFFu) / 255.0f;
        prepared.camera_history.visuals.camera_water_colour[2] = static_cast<float>(colour & 0xFFu) / 255.0f;
    }
    // The clouds the game's weather makes over the overworld (GOAL.md G6),
    // where vanilla would draw its own: not with Clouds Off, nor where the
    // cloud colour has no alpha.
    WorldRtCloudInput clouds{};
    clouds.overworld = input.minecraft.facts_available && input.minecraft.skybox == R2_MC_SKYBOX_OVERWORLD
        && (input.minecraft.sky_flags & R2_MC_SKY_CLOUDS) != 0;
    clouds.weather = input.cloud_weather;
    clouds.camera_x = prepared.push.camera_origin[0];
    clouds.camera_y = prepared.push.camera_origin[1];
    clouds.camera_z = prepared.push.camera_origin[2];
    clouds.visibility_km = input.sky_settings.visibility_km;
    clouds.air[0] = input.cloud_weather.air[0];
    clouds.air[1] = input.cloud_weather.air[1];
    clouds.frame_index = input.frame_index;
    WorldRtSkyInput sky = world_rt_sky_input(input.minecraft);
    if (sky.overworld) {
        std::copy(std::begin(input.lightning_sky), std::end(input.lightning_sky), std::begin(sky.flash));
        if (clouds.overworld && input.cloud_weather.storm_deck > 0.0f) {
            const float camera_alt = prepared.push.camera_origin[1] - 63.0f;
            const float deck_base = input.cloud_weather.sheets[2].base;
            const float t = std::clamp((camera_alt - (deck_base - 150.0f)) / 300.0f, 0.0f, 1.0f);
            const float below_deck = 1.0f - t * t * (3.0f - 2.0f * t);
            sky.storm_deck = below_deck * std::clamp(input.cloud_weather.storm_deck, 0.0f, 1.0f);
            sky.storm_thunder = below_deck * std::clamp(input.cloud_weather.storm_thunder, 0.0f, 1.0f);
        }
    }
    prepared.camera_history.sky = build_world_rt_sky(
        sky,
        input.sky_settings,
        input.sky_model,
        prepared.sky_omissions);
    bool by_sun = true;
    clouds.body_lights = world_rt_cloud_body(prepared.camera_history.sky, clouds.body, by_sun);
    prepared.camera_history.visuals.clouds = build_world_rt_clouds(clouds);
    world_rt_ambient_light(input.minecraft, prepared.ambient_light);
    prepared.fog = world_rt_trace_fog(input.minecraft);
    // Fog over the sky hides the camera's clouds: the clouds' march takes
    // none there (shaders/world_rt_cloud_march.comp), as RTXPT's guides
    // take the same fog's (rtxpt/rtxpt_frame.cpp, fogSky).
    prepared.push.info[2] = prepared.fog.sky ? 1 : 0;
    return prepared;
}

WorldRtFrameConstantsFrameResult prepare_world_rt_frame_constants_frame(
    const WorldRtFrameConstantsFrameInput& input) {
    if (input.temporal == nullptr) {
        throw std::invalid_argument("WORLD frame constants frame missing temporal state");
    }

    bool had_temporal_history = input.temporal->history_valid;
    if (world_rt_temporal_history_key_valid(input.history_key)
        && !world_rt_temporal_history_key_matches(
            input.temporal->history_key,
            input.history_key)) {
        reset_world_rt_temporal_frame_state(*input.temporal);
        had_temporal_history = false;
    }

    update_world_rt_temporal_frame_state(
        *input.temporal,
        input.frame_index,
        input.width,
        input.height,
        input.jitter_phases);

    WorldRtFrameConstantsInput constants{};
    constants.bounds = input.bounds;
    constants.current_camera = build_world_rt_current_camera_config(input.current_camera);
    constants.previous_camera = input.previous_camera;
    constants.minecraft = input.minecraft;
    constants.sky_model = input.sky_model;
    constants.sky_settings = input.sky_settings;
    constants.emitter_groups = input.emitter_groups;
    constants.camera_lights = input.camera_lights;
    constants.hands = input.hands;
    constants.camera_lights.flashlight_full_angle_degrees =
        turned_flashlight_angle(*input.temporal, input.camera_lights, input.present_delta_seconds);
    constants.visual_settings = input.visual_settings;
    constants.cloud_weather = input.cloud_weather;
    constants.visuals = input.visuals;
    std::copy(std::begin(input.lightning_sky), std::end(input.lightning_sky), std::begin(constants.lightning_sky));
    constants.width = static_cast<std::int32_t>(input.width);
    constants.height = static_cast<std::int32_t>(input.height);
    apply_world_rt_temporal_frame_state(constants, *input.temporal);
    constants.present_delta_seconds = input.present_delta_seconds;
    constants.frame_index = input.frame_index;
    constants.material_image_count = input.material_image_count;
    constants.albedo_image_count = input.albedo_image_count;
    constants.texture_ticks = input.texture_ticks;
    constants.scene_quad_count = input.scene_quad_count;
    constants.instance_base_count = input.instance_base_count;
    constants.present_timing_available = input.present_timing_available;
    constants.texture_lod_bias = input.texture_lod_bias;
    constants.motion_history_available =
        had_temporal_history
        && input.previous_camera_available
        && input.previous_camera_frame_id != input.current_camera_frame_id;

    if (world_rt_temporal_history_key_valid(input.history_key)) {
        input.temporal->history_key = input.history_key;
    }

    WorldRtFrameConstantsFrameResult result{};
    result.prepared = build_world_rt_prepared_frame_constants(constants);
    return result;
}

WorldRtPreparedFrameConstantsFrame prepare_world_rt_frame_constants_pre_acquire(
    const WorldRtFrameConstantsFrameInput& input,
    const std::uint64_t selection_revision,
    int quad_count,
    const WorldRtTemporalHistoryKey& history_key,
    int instance_base_count) {
    if (input.temporal == nullptr) {
        throw std::invalid_argument("WORLD frame constants pre-acquire missing temporal state");
    }
    WorldRtPreparedFrameConstantsFrame prepared{};
    if (selection_revision == 0 || quad_count < 0 || input.width == 0 || input.height == 0) {
        return prepared;
    }

    prepared.temporal_after = *input.temporal;
    if (world_rt_temporal_history_key_valid(history_key)
        && !world_rt_temporal_history_key_matches(
            prepared.temporal_after.history_key,
            history_key)) {
        reset_world_rt_temporal_frame_state(prepared.temporal_after);
    }
    WorldRtFrameConstantsFrameInput pre_acquire_input = input;
    pre_acquire_input.temporal = &prepared.temporal_after;
    pre_acquire_input.history_key = history_key;
    pre_acquire_input.scene_quad_count = quad_count;
    pre_acquire_input.instance_base_count = instance_base_count;
    prepared.frame = prepare_world_rt_frame_constants_frame(pre_acquire_input);
    prepared.selection_revision = selection_revision;
    prepared.quad_count = quad_count;
    prepared.instance_base_count = instance_base_count;
    prepared.width = input.width;
    prepared.height = input.height;
    prepared.material_image_count = input.material_image_count;
    prepared.albedo_image_count = input.albedo_image_count;
    prepared.texture_ticks = input.texture_ticks;
    prepared.history_key = history_key;
    prepared.ready = true;
    return prepared;
}

bool world_rt_prepared_frame_constants_match(
    const WorldRtPreparedFrameConstantsFrame& prepared,
    const std::uint64_t selection_revision,
    int quad_count,
    std::uint32_t width,
    std::uint32_t height,
    const WorldRtTemporalHistoryKey& history_key,
    const std::uint32_t texture_ticks,
    std::int32_t material_image_count,
    std::int32_t albedo_image_count,
    std::int32_t instance_base_count) {
    const bool shape_matches = prepared.ready
        && selection_revision != 0
        && prepared.selection_revision == selection_revision
        && prepared.quad_count == quad_count
        && prepared.width == width
        && prepared.height == height
        && prepared.material_image_count == material_image_count
        && prepared.albedo_image_count == albedo_image_count
        && prepared.texture_ticks == texture_ticks
        && prepared.instance_base_count == instance_base_count;
    return shape_matches
        && (!world_rt_temporal_history_key_valid(history_key)
            || world_rt_temporal_history_key_matches(prepared.history_key, history_key));
}

}  // namespace renderer::frame
