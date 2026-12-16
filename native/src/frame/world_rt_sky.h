#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "../sky/celestial.h"
#include "../sky/prague_sky.h"

namespace renderer::frame {

// The renderer settings' sky (contracts/include/r2/r2_settings.h).
struct WorldRtSkySettings {
    // The visibility (meteorological range, km) of the Prague sky and
    // transmittance, 20 to 131.8 km, the model's range (pragueskymodel
    // README.md, -vis); by default its reference renderer's, 59.4 km, a
    // dataset node.
    double visibility_km = 59.4;
    // Where the overworld lies and which day its sky shows.
    sky::CelestialSettings celestial{};
    // The sun and the moon as drawn (Spectra's Sun and moon): their apparent
    // diameters (degrees), EV added to the moon's disc and to its light on
    // the world, and earthshine on its dark side. The moon's EVs are the
    // owner's choice in game.
    double moon_diameter_degrees = 4.0;
    double moon_brightness_ev = -2.8;
    double moonlight_ev = 2.8;
    bool earthshine = true;
    double sun_diameter_degrees = 0.533;
    // Whether Minecraft's rain and thunder dim this sky as they dim vanilla's
    // (world_rt_rain_sky): set per frame while RTXPT draws, whose weather is
    // vanilla's. Spectra's own tracer closes its clouds instead.
    bool vanilla_weather = false;
};

// What Minecraft's rain and thunder leave of the sky (0 to 1 each). Its sky
// blends to grey (net.minecraft.world.attribute.WeatherAttributes, 26.4-snapshot-7:
// SKY_COLOR by BlendToGray(0.6, 0.75) over rain less thunder, then by
// BlendToGray(0.24, 0.94) over thunder; ColorModifier.BLEND_TO_GRAY_RGB lerps a
// colour toward its grey times the brightness), as colour c' = colour c + grey
// Y(c), Y the luminance: dimensionless factors on a radiance. The discs fade
// with 1 - rain (SkyRenderer's rainBrightness) and the stars by STAR_BRIGHTNESS
// set to 0 over the same two steps.
struct WorldRtRainSky {
    float colour = 1.0f;
    float grey = 0.0f;
    float bodies = 1.0f;
    float stars = 1.0f;
};
WorldRtRainSky world_rt_rain_sky(float rain_level, float thunder_level);

// What Minecraft says about the frame's sky.
struct WorldRtSkyInput {
    // Minecraft's overworld sky: a sun, a moon and an atmosphere.
    bool overworld = false;
    // The overworld clock's time (ticks, with the frame's partial tick),
    // which places the sun and the moon (sky/celestial.h).
    bool day_time_available = false;
    double day_time = 0.0;
    // 0 full moon, 4 new moon.
    std::uint32_t moon_phase = 0;
    // Outside the overworld: the colour Minecraft draws the sky in (sRGB), if
    // it gave one, and whether that is the End's, whose texture the packs give
    // (sky/end_sky.h).
    bool has_dimension_sky = false;
    bool end = false;
    float dimension_sky[3]{};
    // Minecraft's rain and thunder levels, 0 to 1.
    float rain_level = 0.0f;
    float thunder_level = 0.0f;
    // Active volumetric storm deck cover and thunder intensity as seen below
    // the deck (0 above the deck or on clear days), used to align background
    // sky radiance, WorldEdgeFog and reflections with the brooding cloud base.
    float storm_deck = 0.0f;
    float storm_thunder = 0.0f;
    // The light the air scatters from the strikes flashing now, which the
    // whole overworld sky shows (cd/m^2, world_rt_weather.h).
    float flash[3]{};
};

// One body's Prague sky (shaders/world_rt_sky.glsl): the dataset
// configurations its elevation and the visibility fall between, or, in
// twilight past the dataset, its lowest elevation's (world_rt_sky.cpp).
struct WorldRtSkyBodyGpuData {
    // Offsets (floats) of their coefficient blocks in the dataset buffer.
    std::uint32_t blocks[4]{};
    // Their weights times the body's light relative to the sun's, and its
    // twilight's dimming; all 0 while the body lights no sky.
    float weights[4]{};
    // xyz: the reference's shadow direction; w: 1 while the body is below the
    // horizon, when the zenith functions measure their angle from it.
    float shadow[4]{};
    // xyz: the direction the angle to the body is measured from: its disc
    // where it appears, or the body lifted to the dataset's lowest elevation;
    // w unused.
    float direction[4]{};
};

// The atmosphere's transmittance from the observer to space
// (shaders/world_rt_sky.glsl), which the sun's and the moon's light meets:
// the dataset's transmittance configurations the visibility and the
// observer's altitude fall between.
struct WorldRtSkyTransmittanceGpuData {
    // x: the distance nodes; yzw unused.
    std::uint32_t nodes[4]{};
    // Offsets (floats) of the configurations' blocks of sums in the dataset
    // buffer (sky::PragueSky::transmittance_block); the second and the
    // fourth are the upper observer altitude node's.
    std::uint32_t blocks[4]{};
    // Their weights.
    float weights[4]{};
};

// The frame's sun, moon and sky for the shaders, the tail of the camera
// history (shaders/world_rt_camera_history.glsl). Light is photometric in
// linear Rec.709: the BT.709 luminance of an rgb illuminance is in lux and
// that of an rgb radiance in cd/m^2.
struct WorldRtSkyGpuData {
    // xyz: unit direction to the sun where it appears, lifted by refraction
    // (+x east, +y up, +z south); w: 1 - the cosine of its angular radius.
    float sun_direction[4]{};
    // x: the body's light above the atmosphere as a multiple of the sun's
    // (channel_sun), 1 for the sun, times what Minecraft's rain leaves of
    // it; 0 while all of its disc is below the horizon or no dataset gives
    // the transmittance. The shaders bring it to the ground through the
    // transmittance along each ray. y: the share of the disc the sun lights,
    // 1 for the sun, from the geometric directions; the shaders spread the
    // light over that part. zw unused.
    float sun_illuminance[4]{};
    float moon_direction[4]{};
    // As sun_illuminance, for the moon.
    float moon_illuminance[4]{};
    // xyz: the direction the sun lights the moon's disc from: the geometric
    // direction to the sun, turned with the moon as refraction lifts it, so
    // the sunlit part keeps its geometric place on the disc; w unused.
    float moon_sunward[4]{};
    // rgb: the sky's luminance besides the light it scatters: the natural
    // night sky in the overworld, the whole sky elsewhere; w: 1 when the
    // shaders evaluate the Prague sky.
    float background[4]{};
    // The Prague dataset (sky/prague_sky.h): xy its buffer's device address;
    // z, w its sun and zenith breaks.
    std::uint32_t prague[4]{};
    // x: its emphasis breaks; y, z: where a block's zenith and emphasis rows
    // start; w unused.
    std::uint32_t prague_layout[4]{};
    // x: the reference's altitude correction of the view direction; yzw:
    // WorldRtRainSky's colour, grey and stars.
    float prague_view[4]{};
    // The frame's tables of the sky's sums (frame/world_rt_sky_tables.h): xy
    // their buffer's device address; z where the frame's sky constants start
    // in it, in floats (shaders/world_rt_sky.glsl), 0 for none; w unused.
    std::uint32_t prague_tables[4]{};
    WorldRtSkyBodyGpuData sun_sky{};
    WorldRtSkyBodyGpuData moon_sky{};
    WorldRtSkyTransmittanceGpuData transmittance{};
    // Per dataset channel (360-760 nm by 40 nm): the linear Rec.709 radiance
    // (cd/m^2) of 1 W m^-2 sr^-1 nm^-1 across the channel; w unused.
    float channel_rec709[sky::kPragueChannels][4]{};
    // Per dataset channel: the linear Rec.709 illuminance (lux) of the sun's
    // light in the channel above the atmosphere, on a plane facing it; w
    // unused.
    float channel_sun[sky::kPragueChannels][4]{};
    // The bright stars' table (sky/bright_stars.h): xy the device address of
    // its words, zw of its vectors; all 0 without it, or without the sun's
    // place to set the stars' by.
    std::uint32_t stars[4]{};
    // The turn from the world's directions into the stars' equatorial frame
    // at the frame's sidereal time, as rows: the frame's axes; w unused.
    float star_frame[3][4]{};
    // How the eye sees the stars against their own sky (WorldRtStarSight):
    // its key over the applied exposure (cd/m^2; 0 for the stars' light as
    // it is), the night/day law's slope, the log2 of its reference luminance
    // and its floor (EV).
    float star_sight[4]{};
    // The sun's disc as drawn: x 1 - cos of its drawn angular radius (0
    // while none of it is above the horizon); yzw unused.
    float sun_disc[4]{};
    // The moon's disc as drawn: x as the sun's; y its light over the light
    // it casts (moon_illuminance x), one over Spectra's Moonlight; z its dark
    // side's earthshine, a multiple of the sun's light (0 off); w one over
    // the mean of its lit part's Lommel-Seeliger shading.
    float moon_disc[4]{};
    // rgb: the moon's colour over the sun's, unit luminance; w Spectra's Moon
    // brightness, on the disc as seen.
    float moon_tint[4]{};
    // xyz: the moon's north, the ecliptic's pole; w the albedo map's mean
    // over the near side.
    float moon_north[4]{};
    // The moon's albedo map (sky/moon_albedo.h): xy its device address, z
    // its width, w its height; all 0 without it.
    std::uint32_t moon_map[4]{};
    // rgb: the radiance a bolt's flash adds to the whole sky (cd/m^2), after
    // the rain's grey, as vanilla's flash layer comes after its weather's;
    // 0 without a flash. w unused.
    float flash[4]{};
    // The End's sky (sky/end_sky.h): xy its cells' device address, z the
    // cells along a side; all 0 outside the End or without the texture, when
    // the End shows its flat mean (background).
    std::uint32_t end_sky[4]{};
};

static_assert(
    sizeof(WorldRtSkyGpuData) == (10 + 2 * 4 + 3 + 2 * sky::kPragueChannels + 12) * 16,
    "sky GPU layout changed (shaders/world_rt_sky_data.glsl)");

// How the eye sees the stars against their own sky (shaders/world_rt_sky.glsl,
// starRadiance): with PsychoVisual's eye on, the key over the exposure the
// frames last applied (cd/m^2) and its night/day law: its slope, the log2 of
// the luminance whose scene it leaves as it is (cd/m^2) and its floor (EV).
// A key_over_exposure of 0 shows the stars' light as it is.
struct WorldRtStarSight {
    float key_over_exposure = 0.0f;
    float law_slope = 0.0f;
    float law_reference_log2 = 0.0f;
    float law_floor_ev = 0.0f;
};

// The Prague dataset in GPU memory (sky/prague_sky_gpu.h): its device address
// and layout; neither without a dataset.
struct WorldRtSkyModel {
    std::uint64_t address = 0;
    // The buffer of the frame's tables (sky::PragueSkyGpu::tables), and
    // where the frame's sky constants start in it, in floats.
    std::uint64_t tables_address = 0;
    std::uint32_t constants_offset = 0;
    const sky::PragueSky* layout = nullptr;
    // The bright stars' table's words and vectors (sky::PragueSkyGpu::stars),
    // 0 without it, and how the eye sees them.
    std::uint64_t stars_address = 0;
    std::uint64_t star_vectors_address = 0;
    WorldRtStarSight star_sight{};
    // The End's sky of the active packs (sky/end_sky.h), 0 without it.
    std::uint64_t end_sky_address = 0;
    // The moon's albedo map (sky::PragueSkyGpu::moon_map_address), 0 without
    // it.
    std::uint64_t moon_map_address = 0;
};

// What a frame's sky leaves out, for the runtime's counters.
struct WorldRtSkyOmissions {
    // The overworld's sky without the Prague model: no dataset in GPU memory.
    bool dataset = false;
    // The overworld without its sun and moon: Minecraft gave no day time to
    // place them by.
    bool day_time = false;
};

// The frame facts Minecraft gives (frame/world_rt_frame_constants.h).
struct WorldRtMinecraftFrameFactsInput;

WorldRtSkyInput world_rt_sky_input(const WorldRtMinecraftFrameFactsInput& facts);

// What the frame's lightmap floor makes of a white surface (cd/m^2). Minecraft
// multiplies a texel's sRGB value by the floor, so the linear texel by the floor's
// decoded value, and shows level-15 light at the lightmap's top.
void world_rt_ambient_light(const WorldRtMinecraftFrameFactsInput& facts, float out[3]);

// The fog Minecraft shows as the trace draws it, in its radiance before Ray Reconstruction
// (shaders/rtxpt/minecraft_denoising_guides.hlsl): at the edge of the chunks in view what is
// there fades into the sky behind it; another dimension's air, and what the camera is in but
// water, whose medium is traced, and what blindness and darkness close in, into their colour.
struct WorldRtTraceFog {
    float colour[4]{};     // cd/m^2, and how far it covers; 0 for no such fog
    float distances[4]{};  // its start and end, and the chunks' edge's (blocks)
    bool sky = false;      // it covers the sky too
    // Where vanilla's sky disc is all fog (FogData.skyEnd, blocks), which the
    // camera's rays to the sky fade into by the disc's distance; 0 for none.
    float sky_end = 0.0f;
};

WorldRtTraceFog world_rt_trace_fog(const WorldRtMinecraftFrameFactsInput& facts);

WorldRtSkyGpuData build_world_rt_sky(
    const WorldRtSkyInput& input,
    const WorldRtSkySettings& settings,
    const WorldRtSkyModel& model,
    WorldRtSkyOmissions& omissions);

// The body the clouds are lit by and cast their shadows toward
// (shaders/world_rt_clouds.glsl, cloudBodyLight): the sun or the moon,
// whichever brings the more light (world_rt_sky.glsl, celestialPickWeight),
// as `direction`, `sun` whether it is the sun; false, with straight up,
// while neither lights them.
inline bool world_rt_cloud_body(const WorldRtSkyGpuData& sky, float (&direction)[3], bool& sun) noexcept {
    const auto weight = [](const float (&body)[4], const float (&illuminance)[4]) {
        const float sin_radius = std::sqrt(std::max(body[3] * (2.0f - body[3]), 0.0f));
        return illuminance[0] > 0.0f && body[1] > -sin_radius ? illuminance[0] : 0.0f;
    };
    const float by_sun = weight(sky.sun_direction, sky.sun_illuminance);
    const float by_moon = weight(sky.moon_direction, sky.moon_illuminance);
    sun = by_sun >= by_moon;
    const float (&body)[4] = sun ? sky.sun_direction : sky.moon_direction;
    if (!(std::max(by_sun, by_moon) > 0.0f) || body[1] <= 0.0f) {
        direction[0] = 0.0f;
        direction[1] = 1.0f;
        direction[2] = 0.0f;
        return false;
    }
    direction[0] = body[0];
    direction[1] = body[1];
    direction[2] = body[2];
    return true;
}

// Krisciunas and Schaefer's illuminance of the moon above the atmosphere at a
// lunar phase angle (degrees, 0 at full moon, with the opposition effect),
// in lux.
double world_rt_moon_illuminance(double phase_angle_degrees);

// The sun's light above the atmosphere over the Prague channels (360-760 nm),
// CIE 1931 XYZ (Y in lux).
std::array<double, 3> world_rt_sun_xyz_above_atmosphere();

}  // namespace renderer::frame
