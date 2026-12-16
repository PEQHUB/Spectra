#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "../diag/status_json.h"
#include "world_rt_frame_constants.h"
#include "world_rt_lightning.h"

namespace renderer::frame {

// The weather around the camera (GOAL.md G6), as the game decides it: where
// rain and snow fall and how far down, the camera's biome's climate
// (R2_PKT_WEATHER_FRAME), and the lightning bolts striking now
// (world_rt_lightning.h). Surfaces wet with the rain and dry on Minecraft's
// clock.
//
// Where rain and snow fall is the precipitation map (world_rt_precipitation.h).
//
// Under the game's weather lies a visual one, which never contradicts it:
// the biome's climate sets the dew point and so the clouds' base; clear days
// follow one another through six regimes the climate makes more or less
// likely, one of them a morning's valley fog; the air hazes with the sky's
// visibility; the wind has a logarithmic profile, veers with height and
// gusts.
struct WorldRtWeatherFrame {
    // The frame has its camera's weather packet: the bolts.
    bool packet = false;
    std::uint32_t bolts = 0;
};

// The render thread, without the renderer's lock: checks the packet and
// keeps it for the next frame. Returns R2_REJECT_NONE or why it was refused.
std::int32_t submit_world_rt_weather_frame(
    const void* packet,
    std::size_t used_bytes,
    std::uint64_t world_generation) noexcept;

// After the frame submit ring was created: the precipitation map's slots.
void configure_world_rt_weather_slots(device::GpuRuntimeContext runtime, std::size_t slot_count);

struct WorldRtWeatherInput {
    std::uint64_t camera_frame_id = 0;
    std::uint64_t world_generation = 0;
    // The camera's dimension (FNV-1a 64 of its id, as the terrain's); 0
    // unknown; and where it stands (world x and z).
    std::uint64_t dimension_id_hash = 0;
    double camera_x = 0.0;
    double camera_y = 0.0;
    double camera_z = 0.0;
    // Minecraft's rain and thunder levels; and those the wind over the
    // water follows, which RTXPT, whose clouds stay the clear day's, keeps
    // apart from them (vanilla draws its rain over the trace).
    float rain_level = 0.0f;
    float thunder_level = 0.0f;
    float surface_rain_level = 0.0f;
    float surface_thunder_level = 0.0f;
    // The overworld's time of day, counting days (ticks), which the clear
    // days follow.
    double day_ticks = 0.0;
    // Since the last frame (s).
    double delta_seconds = 0.0;
    // The sky's visibility (km), which the haze follows.
    double visibility_km = 59.4;
    // Minecraft's sky light level at the camera's block (0-15), which the
    // air's haze and fog follow; -1 unknown.
    int camera_sky_light = -1;
};

// beginFrame, before acquire: takes the newest packet stamped with this
// camera and world, and steps the weather by the frame's time.
const WorldRtWeatherFrame& prepare_world_rt_weather(
    const WorldRtWeatherInput& input,
    const WorldRtVisualSettings& settings) noexcept;

// The cloud layer the frame's weather makes.
WorldRtCloudWeather world_rt_cloud_weather() noexcept;

// The frame's mean wind at 10 m over the water (m/s), raised by the
// storm; its heading now (radians from east toward south), which wanders
// about the day's; the day's, which the long waves keep; and the weather's
// clock (s), which the waves follow.
struct WorldRtSurfaceWind {
    float speed = 0.0f;
    float heading = 0.0f;
    float swell_heading = 0.0f;
    double seconds = 0.0;
    // How hard Minecraft's rain falls on the water (its rain level, 0-1),
    // which rings the water with drops.
    float rain = 0.0f;
};
WorldRtSurfaceWind world_rt_surface_wind() noexcept;

// The frame's weather for the shaders, but the map's address, which
// record_world_rt_weather gives.
WorldRtWeatherGpuData world_rt_weather_gpu_data() noexcept;

// The frame's strikes (world_rt_lightning.h), none without its weather
// packet, and a first flash's light: the intensity of each metre of the main
// channel (cd) and its colour at unit luminance. And the light the air
// scatters from the flashes now over the whole sky (cd/m^2).
struct WorldRtLightningFrame {
    std::span<const WorldRtBoltStrike> strikes;
    float intensity_per_metre = 0.0f;
    float colour[3]{1.0f, 1.0f, 1.0f};
    float sky[3]{};
};
WorldRtLightningFrame world_rt_lightning_frame() noexcept;

// After acquire proved `slot` idle, before the frame's trace in `cmd`:
// records the copies of the map's changed tiles and returns its address, 0
// when it holds no column of the camera's dimension.
VkDeviceAddress record_world_rt_weather(std::uint32_t slot, VkCommandBuffer cmd) noexcept;

// Once the slot's frame is submitted: its copies count. A slot recorded
// again without this copies its last frame's tiles again.
void commit_world_rt_weather(std::uint32_t slot) noexcept;

// After the device is idle.
void destroy_world_rt_weather(device::GpuRuntimeContext runtime);

diag::WeatherCounters world_rt_weather_counters() noexcept;

}  // namespace renderer::frame
