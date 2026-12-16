#pragma once

#include "../scene/camera_basis.h"
#include "world_rt_sky.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace renderer::frame {

struct WorldRtFrameBounds {
    float min_x = 0.0f;
    float min_y = 0.0f;
    float min_z = 0.0f;
    float max_x = 1.0f;
    float max_y = 1.0f;
    float max_z = 1.0f;
};

struct WorldRtCameraConfig {
    std::string mode = "blocked";
    float position[3]{};
    renderer::scene::CameraAxes axes{};
    float fov_degrees = 70.0f;
    float aspect_ratio = 16.0f / 9.0f;
};

struct WorldRtPushConstants {
    float min_bounds[4]{};
    float max_bounds[4]{};
    float camera_origin[4]{};
    float camera_right[4]{};
    float camera_up[4]{};
    float camera_forward[4]{};
    int32_t info[4]{};
};

// The black-body emitter groups (material/black_body_emitters.h) for the
// shaders: per group, rgb its colour in linear Rec.709 at unit luminance and
// w its brightness (the factor on its light), negated while the group keeps
// its texture's colour. Slot 0 (no group) holds in w the brightness of every
// emitting block; it and the spare slots are otherwise 0.
constexpr std::size_t kWorldRtEmitterGroupSlots = 8;

struct WorldRtEmitterGroupsGpuData {
    float colours[kWorldRtEmitterGroupSlots][4]{};
};

// G6's media for the path tracer (shaders/world_rt_visuals_data.glsl): the
// water's optical classes, selected by its biome colour
// (material/water_optics.h), and the medium the camera is in.
constexpr std::size_t kWorldRtWaterClassSlots = 12;

struct WorldRtWaterClassGpuData {
    // rgb: the biome water colour that selects the class, sRGB-encoded.
    float anchor[4]{};
    // rgb: absorption (1/m); w: the scattering phase function's asymmetry.
    float absorption[4]{};
    // rgb: scattering (1/m).
    float scattering[4]{};
};

// The frame's clouds (frame/world_rt_clouds.h, shaders/world_rt_clouds.glsl).
struct WorldRtCloudGpuData {
    // xy: the drift with the wind (m), wrapped, which the cirrus follows; z:
    // its evolution (turns of the noise's third axis); w: the cirrus veil's
    // coverage.
    float wind[4]{};
    // x: extinction at full density (1/m); yzw: the droplets' phase, g_HG,
    // g_D and alpha.
    float optics[4]{};
    // x: Draine's weight in the phase; y: the air's attenuation of the view
    // (1/m); z: the cirrus's altitude (m); w: 1 where there are clouds.
    float optics2[4]{};
    // x, z: the shadow volume's corner (world xz); y: its extent (m); w: the
    // part of the sky's map this frame remakes when it remakes parts
    // (world_rt_clouds.h, kWorldRtCloudShadowParts), modulo the parts.
    float shadow[4]{};
    // x, z: the far shadow map's corner (world xz); y: its extent (m); w:
    // the part of it and of the shadow volume this frame remakes when it
    // remakes a part (world_rt_clouds.h, kWorldRtCloudShadowParts).
    float far_shadow[4]{};
    // x, z: the ground's shadow map's corner (world xz); y: its extent (m).
    float ground_shadow[4]{};
    // xy: how far the air has carried the clouds (m, east and south), from
    // which the air's coordinates count (air = world xz - xy); z, w: the
    // lowest base and highest top any cloud has (m above sea level).
    float air[4]{};
    // xy: the cloud map's corner in the air (m); z: its extent (m); w: the
    // clouds' clock (s), which their lives and billows follow.
    float map[4]{};
    // Yesterday's regime's cumulus and today's: their base (m above sea
    // level), how deep they grow (m), their cover (0-1) and their convective
    // anvil/tower strength (0-1).
    float cumulus[2][4]{};
    // The sheets (WorldRtCloudSheet): base, thickness (m), cover, cells (m).
    float sheets[3][4]{};
    // Spectra's shaping of the cumulus: x their size across, y how far their
    // bubbles press out and in, z how far they fray into wisps, each times
    // the weather's; w the share of the sky's light that reaches under the
    // rain's deck.
    float form[4]{1.0f, 1.0f, 1.0f, 1.0f};
    // Where in the noise yesterday's field lies (x) and today's (y), each
    // day's own, so that a day's clouds keep their place as it becomes
    // yesterday; zw how far the towers lean downwind per metre of height
    // (east, south).
    float days[4]{};
    // High-altitude ice-cloud mix: x cirrus (fibratus/uncinus), y cirrostratus
    // (milky veil + 22 deg halo), z cirrocumulus (mackerel ripples), w lower-
    // cloud cover (0-1) that bounces sunlight upward onto mid/high undersides.
    float high[4]{1.0f, 0.0f, 0.0f, 0.0f};
    // Sheet morphology: xy style for sheets[0..1] (0 altocumulus undulatus,
    // 0.5 altostratus frosted veil, 1 stratocumulus rolling deck); z storm/
    // cumulonimbus intensity on sheets[2] (0 nimbostratus, 1 full thunderhead
    // anvil); w spatial weather-front variation strength (0-1).
    float sheet_style[4]{};
    // Upper-troposphere jet stream frame: xy unit (cos, sin) heading of the
    // high clouds and gravity waves; zw wrapped jet-aligned drift (u, v) in m.
    float jet[4]{1.0f, 0.0f, 0.0f, 0.0f};
};

// The frame's weather (frame/world_rt_weather.h, shaders/world_rt_weather.glsl).
// The wind's carry of what falls wraps at a whole number of the shaders'
// 0.55 m cells.
inline constexpr double kWorldRtFallWrap = 1024.0 * 0.55;
struct WorldRtWeatherGpuData {
    // x: rain falling where the precipitation map rains, y: snow where it
    // snows (mm/h of water); z: how wet the rain has left surfaces (0-1); w:
    // the weather's clock (s).
    float precipitation[4]{};
    // x: the rain's extinction of the view, y: the snow's, z: the rain's
    // still in the air, which follows the clouds' deck by the drops' fall
    // and makes the rainbow (1/m).
    float extinction[4]{};
    // xyz: wind at 10 m (m/s). w: southward rain drift per metre fallen.
    float wind[4]{};
    // xy: storm drift (east and south in m), zw: falling snow drift (m).
    float fall[4]{};
    // x: the precipitation map's width in block columns
    // (kWorldRtPrecipitationMapSize); y: bit 0 where rain may fall within
    // the drops' reach of the camera, bit 1 snow; z: 1 when the map holds
    // the camera's dimension; w: the bolts striking.
    std::int32_t map[4]{};
    // xy: the map's device address, low and high 32 bits, which the frame's
    // record fills in; zw 0.
    std::uint32_t map_address[4]{};
    // xyz: where the brightest bolt lights the scene from; w: its flash (0-1).
    float lightning[4]{};
    // rgb: a bolt's luminous intensity at full flash (cd), with bolts.
    float lightning_intensity[4]{};
    // x: the camera's shutter (s); y: how far rain and snow are drawn drop
    // by drop (m). z: seconds since submission. w: eastward rain drift per metre fallen.
    float detail[4]{};
    // The air: x the haze's extinction at sea level (1/m); y the fog's at
    // its base, z that base (world y) and w its scale height (m).
    float air[4]{};
    // The sky's mean radiance under the clouds, as weights: x of the clear
    // zenith's radiance, y of the body's illuminance (sr^-1); z: how much of
    // the sun's and sky's light reaches the air around the camera (0-1),
    // which Minecraft's sky light at its block says.
    float dome[4]{};
    // Wind displacement since the last submitted frame (m): xy cloud air, zw surface.
    float displacement[4]{};
    // The chunks the precipitation map holds: the lowest chunk x and z
    // (xy) and the highest (zw), within 63 of the camera's; nothing is
    // known outside them.
    std::int32_t map_bounds[4]{};
    // x: the world y rain and snow fall from, the base of the rain's deck;
    // y: the world y over a biome that lets none land at which its rain has
    // evaporated. w: distance snow has fallen (m, wrapped).
    float layer[4]{};
};

struct WorldRtVisualsGpuData {
    // x: 1 while the camera is in water (Minecraft's FogType.WATER); y: the
    // water classes held; z: 1 when the trace draws the particle sheets into
    // Ray Reconstruction's transparency layer, 0 over its own radiance.
    std::int32_t info[4]{};
    // rgb: the biome water colour around the camera, sRGB-encoded; it picks
    // the water a camera ray starts in.
    float camera_water_colour[4]{};
    WorldRtWaterClassGpuData water_classes[kWorldRtWaterClassSlots]{};
    WorldRtCloudGpuData clouds{};
    WorldRtWeatherGpuData weather{};
    // x: the steps a camera ray marches the clouds in; y: the glass and
    // water surfaces a path crosses; z: the see-through particles a pixel
    // shows.
    std::int32_t quality[4]{48, 8, 8, 0};
};

// A stratiform sheet (shaders/world_rt_clouds.glsl): its base and
// thickness (m above sea level), its cover (0-1), and its cells' size (m).
struct WorldRtCloudSheet {
    float base = 0.0f;
    float thickness = 0.0f;
    float coverage = 0.0f;
    float cell = 0.0f;
    // 0 altocumulus undulatus, 0.5 altostratus, 1 stratocumulus; on sheets[2]
    // thunder / cumulonimbus intensity (0-1).
    float style = 0.0f;
};

// A day's cumulus (frame/world_rt_clouds.h): their base at the condensation
// level (m above sea level), how deep they grow (m), the cover they make (0-1)
// and convective anvil/tower strength (0-1).
struct WorldRtCumulus {
    float base = 1200.0f;
    float depth = 1200.0f;
    float coverage = 0.0f;
    float anvil = 0.0f;
};

// The clouds the weather makes (frame/world_rt_weather.h): yesterday's
// regime's cumulus and today's, each at its own base, the second taking
// over in the morning; yesterday's, today's and the rain's sheets; the
// high-altitude ice clouds above; the droplets' extinction; and how far and
// which way the wind carries them.
struct WorldRtCloudWeather {
    WorldRtCumulus cumulus[2]{};
    WorldRtCloudSheet sheets[3]{};
    float cirrus = 0.1f;
    float cirrus_altitude = 9000.0f;
    // High-cloud genus mix: cirrus fibratus/uncinus, cirrostratus, cirrocumulus.
    float high[3]{0.75f, 0.25f, 0.0f};
    // Spatial front/band variation strength across the sky dome (0-1).
    float front_strength = 0.35f;
    // 1/m at full density.
    float extinction = 0.1f;
    // The air's travel (m, east and south), wrapped, and unwrapped, and the
    // wind's heading at the clouds (radians from east toward south).
    double drift[2]{};
    double air[2]{};
    float heading = -0.32f;
    // The clouds' clock (s), which their forming and billows follow, run at
    // Spectra's evolution; where yesterday's and today's fields lie in the
    // noise; and Spectra's size, puffiness and wisps.
    double clock = 0.0;
    float days[2]{};
    float size = 1.0f;
    float puffiness = 1.0f;
    float wisps = 1.0f;
    // The share of the sky's light that reaches under the rain's deck: 1
    // without one.
    float under_deck = 1.0f;
    // Active storm-deck coverage (0-1) and thunderstorm intensity (0-1) for
    // horizon sky/fog continuity below the storm cloud base.
    float storm_deck = 0.0f;
    float storm_thunder = 0.0f;
};

// G6's Spectra settings (contracts/include/r2/r2_settings.h, 200-240):
// quality tiers and latitude over the physical defaults.
struct WorldRtVisualSettings {
    // The see-through particles one pixel shows, nearest first (at most 8).
    std::int32_t particle_layers = 8;
    // The glass and water surfaces a path crosses.
    std::int32_t water_surfaces = 8;
    // The steps a camera ray marches the clouds in.
    std::int32_t cloud_steps = 96;
    // 0 the clouds in view marched at every render pixel; 1 a quarter of
    // them each frame, accumulated (R2_SETTING_CLOUD_QUALITY); a frame's
    // copy holds 2 where the clouds' view keeps the last frame's at its
    // render size (frame/world_rt_clouds.h).
    std::int32_t cloud_quality = 1;
    // Added to the cloud cover the weather gives.
    float cloud_cover = 0.0f;
    // The clouds over each day's weather, whatever its preset: added to
    // their base (m); times their depth, size across, bubbles' reach,
    // wisps' reach, density, wind and evolution; and the cirrus veil's
    // cover added and altitude added (m).
    float cloud_height_metres = 0.0f;
    float cloud_thickness = 1.0f;
    float cloud_size = 1.0f;
    float cloud_puffiness = 1.0f;
    float cloud_wisps = 1.0f;
    float cloud_density = 1.0f;
    float cloud_wind = 0.12f;
    float cloud_evolution = 0.1f;
    float cirrus_cover = 0.0f;
    float cirrus_height_metres = 0.0f;
    // Independent mid-level sheet cover bias (-1 to 1) and per-tier style
    // overrides (0 = follow sky type).
    float cloud_sheet_cover = 0.0f;
    std::int32_t cloud_sheet_style = 0;
    std::int32_t cirrus_style = 0;
    std::int32_t cloud_anvil = 0;
    // How far rain and snow are drawn drop by drop (m).
    float precipitation_detail_metres = 28.0f;
    // How long a soaked surface takes to dry (s): four of the game's hours
    // on its 72x clock.
    float drying_seconds = 200.0f;
    // A lightning channel's light (J/m).
    float lightning_joules_per_metre = 150.0f;
    // How far one sees in morning fog at its thickest (m).
    float fog_visibility_metres = 250.0f;
    // The camera's shutter (s).
    float shutter_seconds = 1.0f / 30.0f;
    // 0: clear days follow one another; 1-9 hold one regime (cloudless,
    // fair-weather cumulus, cirrus, altocumulus, overcast stratocumulus,
    // morning fog, altostratus, thunderheads, layered sky).
    std::int32_t clear_weather = 3;
};

struct WorldRtCameraLightSettings {
    bool held_torches = true;
    // Stock template_torch.json + torch.png under our level-14 emission law:
    // Phi = pi * sum(face area [m^2] * mean luminance [cd/m^2]) = 7969.21 lm.
    // https://pbr-book.org/4ed/Light_Sources/Area_Lights
    // Rounded power reference for an isotropic camera light, not a measured
    // physical torch or a substitute for the item's real emissive material.
    // A glowing block in a hand gives this at a torch's level 14, and as the
    // square of its level otherwise, as a block's luminance goes.
    float torch_lumens = 8000.0f;
    bool flashlight = false;
    float flashlight_lumens = 1000.0f;
    float flashlight_full_angle_degrees = 40.0f;
    float flashlight_offset[3]{0.25f, -0.15f, 0.0f};
    // The beam leaves a miner's lamp just above the eyes, not the main hand.
    bool flashlight_hat = false;
};

struct WorldRtCameraHistoryGpuData {
    float current_origin[4]{};
    float current_right[4]{};
    float current_up[4]{};
    float current_forward[4]{};
    float previous_origin[4]{};
    float previous_right[4]{};
    float previous_up[4]{};
    float previous_forward[4]{};
    float current_jitter[4]{};
    float previous_jitter[4]{};
    float present_timing[4]{};
    // Motion history available, material images, albedo images, and the
    // textures' level of detail bias in sixteenths of a level
    // (shaders/world_rt.rchit).
    int32_t flags[4]{};
    // Appended scene-table limits make stale TLAS custom indices fail closed
    // before shader storage-buffer reads.
    int32_t scene_limits[4]{};
    WorldRtEmitterGroupsGpuData emitter_groups{};
    WorldRtSkyGpuData sky{};
    // RGB luminous intensity (cd), camera-attached; flashlight direction's
    // w is the inner cone cosine, flashlight intensity's w the outer one.
    float held_torch_intensity[4]{};
    float flashlight_intensity[4]{};
    float flashlight_direction[4]{};
    float flashlight_position[4]{};
    // Once the GLSL trace's radiance cache's: zero, which the shaders read
    // as no cache.
    float radiance_cache_grid[4]{};
    // Dev builds only (RADSER2_GPU_COST, diag/gpu_cost.h): the cells a
    // pixel's work adds its cycles to (shaders/world_rt_gpu_cost.glsl): their
    // device address in [0] and [1], the render's width and height in [2]'s
    // low and high halves; zero otherwise.
    std::uint32_t gpu_cost[4]{};
    // The radiance cache's too: zero.
    std::uint32_t radiance_cache_tuning[4]{};
    // What the paths leave the passes after them
    // (shaders/world_rt_path_records.glsl): the records' device address, 0
    // for none, and the frame's stamp in [3]. The runtime writes it into the
    // slot's mapped history before the frame's trace.
    std::uint32_t path_records[4]{};
    WorldRtVisualsGpuData visuals{};
};

static_assert(
    sizeof(WorldRtCameraHistoryGpuData)
        == (21 + kWorldRtEmitterGroupSlots) * 16 + sizeof(WorldRtSkyGpuData) + sizeof(WorldRtVisualsGpuData),
    "camera history GPU layout changed (shaders/world_rt_camera_history.glsl)");
static_assert(
    sizeof(WorldRtVisualsGpuData) == 32 + kWorldRtWaterClassSlots * 48 + 288 + 224 + 16,
    "visuals GPU layout changed (shaders/world_rt_visuals_data.glsl)");

struct WorldRtMinecraftFrameFactsInput {
    bool facts_available = false;
    bool sky_render_state_available = false;
    // The overworld clock's time (ticks) and the frame's partial tick.
    bool day_time_available = false;
    std::uint64_t day_time = 0;
    // The game's own clock (ticks), which drifts the clouds.
    std::uint64_t game_time = 0;
    float partial_tick = 0.0f;
    float rain_level = 0.0f;
    float thunder_level = 0.0f;
    float dimension_ambient_light = 0.0f;
    float ambient_light[3]{};
    std::uint32_t player_visual_effects = 0;
    float sky_star_angle = 0.0f;
    float sky_star_brightness = 0.0f;
    float sky_end_flash_intensity = 0.0f;
    float sky_end_flash_x_angle = 0.0f;
    float sky_end_flash_y_angle = 0.0f;
    float fog_color[4]{0.0f, 0.0f, 0.0f, 1.0f};
    float fog_environmental_start = 0.0f;
    float fog_environmental_end = 0.0f;
    float fog_render_distance_start = 0.0f;
    float fog_render_distance_end = 0.0f;
    float fog_sky_end = 0.0f;
    float fog_cloud_end = 0.0f;
    uint32_t sky_color = 0;
    uint32_t sunrise_and_sunset_color = 0;
    uint32_t skybox = 0;
    uint32_t fog_type = 0;
    uint32_t moon_phase = 0;
    uint32_t sky_flags = 0;
    // The water colour at the camera (0xRRGGBB), when Minecraft gave it.
    bool camera_in_ice = false;
    bool camera_water_colour_available = false;
    uint32_t camera_water_colour = 0;
};

struct WorldRtCameraHistoryInput {
    WorldRtPushConstants current_push{};
    WorldRtCameraConfig previous_camera{};
    float current_jitter_pixels_x = 0.0f;
    float current_jitter_pixels_y = 0.0f;
    float current_jitter_ndc_x = 0.0f;
    float current_jitter_ndc_y = 0.0f;
    float previous_jitter_pixels_x = 0.0f;
    float previous_jitter_pixels_y = 0.0f;
    float previous_jitter_ndc_x = 0.0f;
    float previous_jitter_ndc_y = 0.0f;
    double present_delta_seconds = 0.0;
    uint64_t frame_index = 0;
    int32_t material_image_count = 0;
    int32_t albedo_image_count = 0;
    int32_t scene_quad_count = 0;
    int32_t instance_base_count = 0;
    bool current_camera_is_render_frame = false;
    bool present_timing_available = false;
    bool motion_history_available = false;
    float texture_lod_bias = 0.0f;
};

struct WorldRtCurrentCameraInput {
    bool render_frame_camera_available = false;
    std::string_view camera_source;
    float position[3]{};
    renderer::scene::CameraAxes axes{};
    float fov_degrees = 70.0f;
    float aspect_ratio = 16.0f / 9.0f;
};

struct WorldRtTemporalHistoryKey {
    bool valid = false;
    std::uint64_t history_epoch = 0;
    std::uint64_t scene_generation = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

// The boxes of the frame's water masks (frame/world_rt_entities.h,
// R2EntityWaterMask) in world space, inside which no water's surface shows
// (shaders/rtxpt/path_tracer_bridge_minecraft.hlsli, MinecraftWaterMasked):
// each box's corner and its edges, each over its squared length, so that a
// point's place along an edge is dot(point - corner, that) in [0, 1]; and
// the bounds about every box.
inline constexpr std::size_t kWorldRtWaterMaskCapacity = 32;

struct WorldRtWaterMask {
    float corner[3]{};
    float edges[3][3]{};
};

struct WorldRtWaterMasks {
    std::uint32_t count = 0;
    std::array<WorldRtWaterMask, kWorldRtWaterMaskCapacity> boxes{};
    WorldRtFrameBounds bounds{};
};

// One of the camera's first-person hands the frame traces
// (frame/world_rt_entities.h, R2_ENTITY_RECORD_VIEW_MODEL): whether it is
// there, where its light stands (world, blocks), and the light level and
// black-body group of the glowing block it holds, 0 for none.
struct WorldRtHandInput {
    bool present = false;
    float position[3]{};
    std::int32_t level = 0;
    std::int32_t group = 0;
    // Its light stands under a water surface.
    bool light_in_water = false;
};

struct WorldRtFrameConstantsInput {
    WorldRtFrameBounds bounds{};
    WorldRtCameraConfig current_camera{};
    WorldRtCameraConfig previous_camera{};
    WorldRtMinecraftFrameFactsInput minecraft{};
    WorldRtSkyModel sky_model{};
    WorldRtSkySettings sky_settings{};
    WorldRtEmitterGroupsGpuData emitter_groups{};
    WorldRtCameraLightSettings camera_lights{};
    // The main hand's, then the off hand's.
    std::array<WorldRtHandInput, 2> hands{};
    WorldRtVisualSettings visual_settings{};
    WorldRtCloudWeather cloud_weather{};
    // The water classes; the camera's medium follows the frame's facts.
    WorldRtVisualsGpuData visuals{};
    // The strikes' light the air scatters over the sky (cd/m^2,
    // WorldRtLightningFrame::sky).
    float lightning_sky[3]{};
    int32_t width = 0;
    int32_t height = 0;
    float current_jitter_pixels_x = 0.0f;
    float current_jitter_pixels_y = 0.0f;
    float current_jitter_ndc_x = 0.0f;
    float current_jitter_ndc_y = 0.0f;
    float previous_jitter_pixels_x = 0.0f;
    float previous_jitter_pixels_y = 0.0f;
    float previous_jitter_ndc_x = 0.0f;
    float previous_jitter_ndc_y = 0.0f;
    double present_delta_seconds = 0.0;
    uint64_t frame_index = 0;
    int32_t material_image_count = 0;
    int32_t albedo_image_count = 0;
    // The steps Minecraft's animated block textures have taken
    // (R2MinecraftFrameFacts.textureTicks), which the hit shaders read in
    // the push constants' info.w; 0 without the fact.
    std::uint32_t texture_ticks = 0;
    int32_t scene_quad_count = 0;
    int32_t instance_base_count = 0;
    bool present_timing_available = false;
    bool motion_history_available = false;
    float texture_lod_bias = 0.0f;
};

struct WorldRtPreparedFrameConstants {
    WorldRtCameraConfig camera{};
    WorldRtPushConstants push{};
    WorldRtCameraHistoryGpuData camera_history{};
    // Full precision for the path tracer, before packing the history flags.
    float texture_lod_bias = 0.0f;
    // The light each hand holds (cd, rgb), the main hand's first, 0 for none,
    // and where it stands (world, blocks), which RTXPT's paths take
    // (rtxpt/rtxpt_frame.h); the GLSL trace takes their sum at the camera
    // (camera_history.held_torch_intensity).
    float hand_light_intensity[2][3]{};
    float hand_light_position[2][3]{};
    // Which of the camera's lights stand under a water surface: each hand's,
    // and the flashlight's beam where it starts.
    bool hand_light_in_water[2]{};
    bool camera_in_ice = false;
    bool flashlight_in_water = false;
    // What every surface shows of the lightmap's floor per unit albedo (cd/m^2,
    // world_rt_ambient_light).
    float ambient_light[3]{};
    WorldRtTraceFog fog{};
    WorldRtSkyOmissions sky_omissions{};
    bool camera_is_render_frame = false;
    bool motion_history_available = false;
};

struct WorldRtTemporalFrameState {
    bool history_valid = false;
    WorldRtTemporalHistoryKey history_key{};
    bool jitter_history_available = false;
    std::uint32_t jitter_sequence_index = 0;
    float current_jitter_pixels_x = 0.0f;
    float current_jitter_pixels_y = 0.0f;
    float previous_jitter_pixels_x = 0.0f;
    float previous_jitter_pixels_y = 0.0f;
    float current_jitter_ndc_x = 0.0f;
    float current_jitter_ndc_y = 0.0f;
    float previous_jitter_ndc_x = 0.0f;
    float previous_jitter_ndc_y = 0.0f;
    // The flashlight's beam angle as shown (degrees), turning to the setting's;
    // none while the flashlight is off.
    float flashlight_angle_degrees = 0.0f;
    bool flashlight_angle_valid = false;
};

struct WorldRtFrameConstantsFrameInput {
    WorldRtTemporalFrameState* temporal = nullptr;
    WorldRtFrameBounds bounds{};
    WorldRtCurrentCameraInput current_camera{};
    WorldRtCameraConfig previous_camera{};
    WorldRtMinecraftFrameFactsInput minecraft{};
    WorldRtSkyModel sky_model{};
    WorldRtSkySettings sky_settings{};
    WorldRtEmitterGroupsGpuData emitter_groups{};
    WorldRtCameraLightSettings camera_lights{};
    std::array<WorldRtHandInput, 2> hands{};
    WorldRtVisualSettings visual_settings{};
    WorldRtCloudWeather cloud_weather{};
    WorldRtVisualsGpuData visuals{};
    float lightning_sky[3]{};
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    double present_delta_seconds = 0.0;
    std::uint64_t frame_index = 0;
    std::uint64_t current_camera_frame_id = 0;
    std::uint64_t previous_camera_frame_id = 0;
    std::int32_t material_image_count = 0;
    std::int32_t albedo_image_count = 0;
    std::uint32_t texture_ticks = 0;
    std::int32_t scene_quad_count = 0;
    std::int32_t instance_base_count = 0;
    WorldRtTemporalHistoryKey history_key{};
    bool previous_camera_available = false;
    bool present_timing_available = false;
    // The jitter's phase count, world_rt_jitter_phases while Ray
    // Reconstruction runs on the frame; 0 samples pixel centres.
    std::uint32_t jitter_phases = 0;
    // The textures' level of detail bias (levels), negative for finer:
    // world_rt_texture_lod_bias while Ray Reconstruction runs on the frame.
    float texture_lod_bias = 0.0f;
};

struct WorldRtFrameConstantsFrameResult {
    WorldRtPreparedFrameConstants prepared{};
};

struct WorldRtPreparedFrameConstantsFrame {
    WorldRtFrameConstantsFrameResult frame{};
    WorldRtTemporalFrameState temporal_after{};
    std::uint64_t selection_revision = 0;
    int quad_count = 0;
    int instance_base_count = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::int32_t material_image_count = 0;
    std::int32_t albedo_image_count = 0;
    std::uint32_t texture_ticks = 0;
    WorldRtTemporalHistoryKey history_key{};
    bool camera_history_uploaded = false;
    bool ready = false;
};

WorldRtTemporalHistoryKey make_world_rt_temporal_history_key(
    std::uint64_t history_epoch,
    std::uint64_t scene_generation,
    std::uint32_t width,
    std::uint32_t height);

bool world_rt_temporal_history_key_valid(
    const WorldRtTemporalHistoryKey& key);

bool world_rt_temporal_history_key_matches(
    const WorldRtTemporalHistoryKey& current,
    const WorldRtTemporalHistoryKey& expected);

// DLSS Programming Guide section 3.5. The native ray cone has zero bias.
// Pass zero for output_width when Ray Reconstruction is off.
float world_rt_texture_lod_bias(std::uint32_t render_width, std::uint32_t output_width,
    bool automatic, float epsilon) noexcept;

// PG §3.7.1.1, RR §3.6: the Halton(2,3) phases for render extent R and
// output extent O, 8 times (O/R)^2 by area, the Programming Guide's
// minimum, times `multiple` (RR §3.6: "There is no reason to limit the
// number of samples"), at least 32 and at most 4096.
std::uint32_t world_rt_jitter_phases(
    std::uint32_t render_width,
    std::uint32_t render_height,
    std::uint32_t output_width,
    std::uint32_t output_height,
    std::uint32_t multiple);

void update_world_rt_temporal_frame_state(
    WorldRtTemporalFrameState& state,
    std::uint64_t frame_index,
    std::uint32_t render_width,
    std::uint32_t render_height,
    std::uint32_t jitter_phases);

void reset_world_rt_temporal_frame_state(WorldRtTemporalFrameState& state);

void apply_world_rt_temporal_frame_state(
    WorldRtFrameConstantsInput& input,
    const WorldRtTemporalFrameState& state);

WorldRtCameraConfig build_world_rt_current_camera_config(
    const WorldRtCurrentCameraInput& input);

renderer::scene::CameraBasisInput world_rt_camera_basis_input(
    const WorldRtCameraConfig& camera);

void fill_world_rt_camera_basis(
    const WorldRtCameraConfig& camera,
    float origin[4],
    float right_out[4],
    float up_out[4],
    float forward_out[4]);

WorldRtPushConstants build_world_rt_push_constants(
    const WorldRtFrameBounds& bounds,
    const WorldRtCameraConfig& camera,
    int32_t width,
    int32_t height,
    bool camera_is_render_frame,
    std::uint32_t texture_ticks);

WorldRtCameraHistoryGpuData build_world_rt_camera_history(
    const WorldRtCameraHistoryInput& input);

WorldRtPreparedFrameConstants build_world_rt_prepared_frame_constants(
    const WorldRtFrameConstantsInput& input);

WorldRtFrameConstantsFrameResult prepare_world_rt_frame_constants_frame(
    const WorldRtFrameConstantsFrameInput& input);

WorldRtPreparedFrameConstantsFrame prepare_world_rt_frame_constants_pre_acquire(
    const WorldRtFrameConstantsFrameInput& input,
    std::uint64_t selection_revision,
    int quad_count,
    const WorldRtTemporalHistoryKey& history_key = {},
    int instance_base_count = 0);

bool world_rt_prepared_frame_constants_match(
    const WorldRtPreparedFrameConstantsFrame& prepared,
    std::uint64_t selection_revision,
    int quad_count,
    std::uint32_t width,
    std::uint32_t height,
    const WorldRtTemporalHistoryKey& history_key = {},
    std::uint32_t texture_ticks = 0,
    std::int32_t material_image_count = 0,
    std::int32_t albedo_image_count = 0,
    std::int32_t instance_base_count = 0);

}  // namespace renderer::frame
