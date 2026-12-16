#include "world_rt_minecraft_frame_facts.h"

#include <r2/r2_packet.h>

namespace renderer::frame {

WorldRtMinecraftFrameFactsInput build_world_rt_minecraft_frame_facts_input(
    const R2MinecraftFrameFacts* facts) {
    WorldRtMinecraftFrameFactsInput input{};
    if (facts == nullptr) {
        return input;
    }
    input.facts_available = true;
    input.sky_render_state_available =
        (facts->providedFactsMask & R2_MC_FRAME_FACT_SKY_RENDER_STATE) != 0
        && (facts->skyFlags & R2_MC_SKY_HAS_RENDER_STATE) != 0;
    input.day_time_available = (facts->providedFactsMask & R2_MC_FRAME_FACT_DAY_TIME) != 0;
    input.day_time = facts->dayTime;
    input.game_time = facts->gameTime;
    input.partial_tick = facts->partialTick;
    input.rain_level = facts->rainLevel;
    input.thunder_level = facts->thunderLevel;
    input.dimension_ambient_light = facts->dimensionAmbientLight;
    input.player_visual_effects = facts->playerVisualEffectsMask;
    if ((facts->providedFactsMask & R2_MC_FRAME_FACT_AMBIENT_LIGHT) != 0) {
        input.ambient_light[0] = facts->ambientLight[0];
        input.ambient_light[1] = facts->ambientLight[1];
        input.ambient_light[2] = facts->ambientLight[2];
    }
    input.sky_star_angle = facts->skyStarAngle;
    input.sky_star_brightness = facts->skyStarBrightness;
    input.sky_end_flash_intensity = facts->skyEndFlashIntensity;
    input.sky_end_flash_x_angle = facts->skyEndFlashXAngle;
    input.sky_end_flash_y_angle = facts->skyEndFlashYAngle;
    input.fog_color[0] = facts->fogColor[0];
    input.fog_color[1] = facts->fogColor[1];
    input.fog_color[2] = facts->fogColor[2];
    input.fog_color[3] = facts->fogColor[3];
    input.fog_environmental_start = facts->fogEnvironmentalStart;
    input.fog_environmental_end = facts->fogEnvironmentalEnd;
    input.fog_render_distance_start = facts->fogRenderDistanceStart;
    input.fog_render_distance_end = facts->fogRenderDistanceEnd;
    input.fog_sky_end = facts->fogSkyEnd;
    input.fog_cloud_end = facts->fogCloudEnd;
    input.sky_color = facts->skyColor;
    input.sunrise_and_sunset_color = facts->sunriseAndSunsetColor;
    input.skybox = facts->skybox;
    input.fog_type = facts->fogType;
    input.camera_in_ice = (facts->flags & R2_MC_FRAME_CAMERA_IN_ICE) != 0;
    input.moon_phase = facts->moonPhase;
    input.sky_flags = facts->skyFlags;
    input.camera_water_colour_available =
        (facts->providedFactsMask & R2_MC_FRAME_FACT_CAMERA_WATER_COLOR) != 0;
    input.camera_water_colour = facts->cameraWaterColor;
    return input;
}

}  // namespace renderer::frame
