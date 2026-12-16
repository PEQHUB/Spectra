#pragma once

#include <array>
#include <cstdint>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "world_rt_frame_constants.h"

namespace renderer::frame {

// The sky's clouds (GOAL.md G6, shaders/world_rt_clouds.glsl): their density
// noise, a tileable Perlin-Worley volume made once on the GPU by world_rt.rgen's
// CLOUD_NOISE variant, and the optical depth from each point of a volume around
// the camera toward the sun or moon, made each frame before the trace by its
// CLOUD_SHADOW variant; both stay in GENERAL and are read through trilinear
// samplers. Made with the frame objects; not per frame.
inline constexpr std::uint32_t kWorldRtCloudNoiseSize = 128;
// Tileable mipped 2D noise for high ice clouds (cirrus/cirrostratus/
// cirrocumulus) and mid-level gravity-wave rolls, generated once alongside
// cloudNoise.
inline constexpr std::uint32_t kWorldRtCloudHighNoiseSize = 1024;
inline constexpr std::uint32_t kWorldRtCloudHighNoiseMips = 11;
inline constexpr std::uint32_t kWorldRtCloudShadowSize = 128;
inline constexpr std::uint32_t kWorldRtCloudShadowSlices = 32;
// The shadow volume's reach across, centred on the camera (m).
inline constexpr float kWorldRtCloudShadowExtent = 12800.0f;
// Past it, the far shadow map (CLOUD_SHADOW): from each point of the layer's
// base the optical depth through the whole layer toward the sun or moon, 512 m
// a texel over 131 km about the camera, so that light past the clouds is one
// lookup anywhere.
inline constexpr std::uint32_t kWorldRtCloudFarShadowSize = 256;
inline constexpr float kWorldRtCloudFarShadowExtent = 131072.0f;
// The ground's shadow map, in the far map's image to its right, from its
// top (CLOUD_SHADOW launched one texel high over both): as the far map, from
// each point of the layer's base the optical depth through the whole layer
// toward the sun or moon, but 16 m a texel over 2 km about where the
// camera's own ray toward the body crosses the base, from where the shadows
// on the ground within the render distance are cast (32 chunks, 512 m, and
// the ground's rise and fall, 50 m, cast 570 m further by a sun 5 degrees
// up). With the body low that place lies kilometres off, past the volume,
// and the far map's 512 m texels gave the shadows a cloud smaller than a
// texel casts, which grew, shrank and hopped from texel to texel as the
// cloud drifted past them. Its 16 thousand marches add a quarter of the far
// map's 65 thousand.
inline constexpr std::uint32_t kWorldRtCloudGroundShadowSize = 128;
inline constexpr float kWorldRtCloudGroundShadowExtent = 2048.0f;
static_assert(kWorldRtCloudGroundShadowSize <= kWorldRtCloudFarShadowSize, "the ground's map shares the far map's rows");
// The cloud map (shaders/world_rt.rgen, CLOUD_SHADOW launched one texel
// deep): where the air about the camera holds cumulus, made each frame, 256 m
// a texel over 262 km, for yesterday's and today's: the level of the field
// they stand in and how steeply it climbs. The field's finest swells are
// 5 km across. Its half, 131 km, is how far the clouds reach along a ray
// (world_rt_clouds.glsl, cloudReach): past it a base at 1.35 km lies under
// the horizon (sqrt(2 R h)), so that the layer runs on to the horizon. At
// 60 km its 1.5 km base had stood 1.2 degrees up, a hard edge over a band
// of clear sky.
inline constexpr std::uint32_t kWorldRtCloudMapSize = 1024;
inline constexpr float kWorldRtCloudMapExtent = 262144.0f;
// The sky's map from the camera (shaders/world_rt.rgen, CLOUD_ENV),
// equirectangular, 0.7 degrees a texel, made each frame after the shadow,
// with the heights its clouds hide the sky at, by which a ray from elsewhere
// finds them in it.
inline constexpr std::uint32_t kWorldRtCloudEnvironmentWidth = 512;
inline constexpr std::uint32_t kWorldRtCloudEnvironmentHeight = 256;
// The lanes that march a texel together: kCloudLanes in
// shaders/world_rt_clouds.glsl, whose launch is that many to a texel, one
// dimension long.
inline constexpr std::uint32_t kWorldRtCloudEnvironmentLanes = 4;
// The clouds' view at High cloud quality (shaders/world_rt.rgen, OVERLAY):
// as large as the largest render, 3840 x 2160 (Ray Reconstruction's DLAA at
// 4K), the frame's samples by twos, one of each 2 x 2 block's pixels in turn;
// and the two states the samples are laid into, a frame reading the last
// one's as its history while it writes the other. Larger renders march every
// pixel.
inline constexpr std::uint32_t kWorldRtCloudViewWidth = 3840;
inline constexpr std::uint32_t kWorldRtCloudViewHeight = 2160;
// How far below its height the rain's deck's base may hang (m): kDeckDrop in
// shaders/world_rt_clouds.glsl.
inline constexpr float kWorldRtCloudDeckDrop = 60.0f;
// Every period the shaders tile at divides this (2.4 km, 24 km, 320 m, and
// at the cirrus's 1.5x drift its 9 km by 2.5 km tiles, the 24 of them its
// lattice's offsets repeat over, and its 60 km by 30 km patches), so the
// drift wraps without a seam and stays exact in float.
inline constexpr double kWorldRtCloudDriftWrap = 360000.0;

struct WorldRtClouds {
    device::ImageResource noise{};
    device::ImageResource high_noise{};
    VkImageView high_noise_base_view = VK_NULL_HANDLE;
    device::ImageResource shadow{};
    device::ImageResource far_shadow{};
    device::ImageResource environment{};
    device::ImageResource environment_height{};
    device::ImageResource map{};
    // The view (kWorldRtCloudViewWidth): RGBA16F the clouds' light and what
    // they let through; RG16F where along each ray they begin and how far
    // the ray reached (its first hit, at most 65504 m).
    device::ImageResource view_samples{};
    device::ImageResource view_sample_depths{};
    // The view's two states, of which view_latest names the one the last
    // submitted frame wrote: the next frame reads it as its history and
    // writes the other, so that nothing is copied.
    std::array<device::ImageResource, 2> view_states{};
    std::array<device::ImageResource, 2> view_state_depths{};
    std::uint32_t view_latest = 0;
    // The render size whose clouds the history holds, 0 x 0 for none: a
    // frame at High cloud quality, recorded and then submitted, leaves it.
    std::uint32_t view_width = 0;
    std::uint32_t view_height = 0;
    std::uint32_t view_recorded_width = 0;
    std::uint32_t view_recorded_height = 0;
    // The view's images were laid out by a submitted frame; until then a
    // frame discards what they held.
    bool view_laid_out = false;
    VkSampler repeat_sampler = VK_NULL_HANDLE;
    VkSampler clamp_sampler = VK_NULL_HANDLE;
    // Wraps around the sky's map, clamps at its poles.
    VkSampler environment_sampler = VK_NULL_HANDLE;
    // Repeating trilinear sampler over high_noise's full mip chain.
    VkSampler high_noise_sampler = VK_NULL_HANDLE;
    // Bumped whenever the images are made again: the descriptors follow it.
    std::uint64_t generation = 0;
    // The noise counts as made once a frame that made it was submitted;
    // until then every frame makes it.
    bool noise_made = false;
    bool noise_recorded = false;
    // What the last submitted frame made the shadow volume and the far map
    // with (plan_world_rt_cloud_shadow): the clouds' data, the body's
    // direction, the history epoch and the lightning's flash; shadow_made
    // false until a frame made them, and after one without clouds. The
    // recorded frame's, until it is submitted.
    WorldRtCloudGpuData shadow_data{};
    float shadow_body[3]{};
    std::uint64_t shadow_epoch = 0;
    float shadow_flash = 0.0f;
    bool shadow_made = false;
    WorldRtCloudGpuData shadow_recorded_data{};
    float shadow_recorded_body[3]{};
    std::uint64_t shadow_recorded_epoch = 0;
    float shadow_recorded_flash = 0.0f;
    bool shadow_recorded = false;
};

// The cloud map, the shadow volume, the far map and the sky's map are made
// again a quarter a frame (shaders/world_rt.rgen, CLOUD_SHADOW and
// CLOUD_ENV): the map's rows, the volume's rows z, the far map's rows and the
// sky's map's columns whose index is the frame's part (frame_index modulo
// this; the clouds' data, shadow w and far_shadow w) modulo the parts, while
// the clouds only drift and evolve with their clock; each texel then lags
// its clouds by at most three frames, some 0.3 m at the wind's pace against
// texels of 256 m, 100 m and 512 m, and the sun 0.013 degrees. The ground's
// map is made whole each frame.
inline constexpr std::uint32_t kWorldRtCloudShadowParts = 4;

// How the frame makes the cloud map, the shadow volume, the far map and the
// sky's map: whole (1), by halves (2, the sky's map alone) or a part
// (kWorldRtCloudShadowParts).
struct WorldRtCloudShadowParts {
    std::uint32_t map = 1;
    std::uint32_t volume = 1;
    std::uint32_t far = 1;
    std::uint32_t environment = 1;
    bool steady = true;
    bool cumulus = false;
    bool reset_view = false;
};

// The parts for a frame whose clouds' data is `data` (with_clouds: it has
// clouds) and whose body the clouds cast toward is `body`
// (world_rt_cloud_body), in history epoch `epoch` (a world change, a jump of
// the camera or of the day time), with lightning flashing `flash` (a bolt's
// light in the deck or over the sky, 0 without); `history`: the camera has a
// frame before and the noise is made, from where the sky's map's other parts
// look out. While lightning flashes and on the frame it ends, the sky's map,
// which holds its light, is made whole.
// The clouds hold steady while a submitted frame made them in the same
// epoch, the body turned by at most 0.1 degree, the clock and the wind ran on
// without a jump, and every other of their parameters moved by at most a
// part in a thousand. Steady, the map, the volume and the far map are made by
// parts where they hold their place, and the sky's map, with history, by
// parts; else whole, and the sky's map by halves with history. Records the
// frame's for commit_world_rt_clouds.
WorldRtCloudShadowParts plan_world_rt_cloud_shadow(WorldRtClouds& clouds, bool with_clouds,
    const WorldRtCloudGpuData& data, const float (&body)[3], std::uint64_t epoch, float flash, bool history) noexcept;

// Throws as image creation does.
void create_world_rt_clouds(device::GpuRuntimeContext& runtime, WorldRtClouds& clouds, std::uint64_t& next_generation);

// After the device is idle.
void destroy_world_rt_clouds(device::GpuRuntimeContext& runtime, WorldRtClouds& clouds);

// The frame recorded with the clouds was submitted, or will not be.
void commit_world_rt_clouds(WorldRtClouds& clouds) noexcept;
void abort_world_rt_clouds(WorldRtClouds& clouds) noexcept;

struct WorldRtCloudInput {
    // The overworld has clouds; the Nether and the End none.
    bool overworld = false;
    // The layer the weather makes, and the clouds' clock it runs.
    WorldRtCloudWeather weather{};
    double camera_x = 0.0;
    double camera_y = 0.0;
    double camera_z = 0.0;
    // The body that lights the clouds (world_rt_cloud_body), if one does:
    // the ground's shadow map lies toward it.
    bool body_lights = false;
    float body[3]{0.0f, 1.0f, 0.0f};
    // The Prague sky's visibility (km), which hazes distant clouds.
    double visibility_km = 59.4;
    // How far the air has carried the clouds (m), unwrapped.
    double air[2]{};
    // The frame's index, which names the part of the cloud map, the shadow
    // volume, the far map and the sky's map it remakes
    // (kWorldRtCloudShadowParts).
    std::uint64_t frame_index = 0;
};

// The frame's cloud parameters (shaders/world_rt_clouds.glsl): the layer the
// weather makes, its drift and evolution, the droplets' optics, and where the
// shadow volume lies.
WorldRtCloudGpuData build_world_rt_clouds(const WorldRtCloudInput& input) noexcept;

}  // namespace renderer::frame
