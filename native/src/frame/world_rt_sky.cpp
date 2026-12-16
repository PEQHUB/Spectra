#include "world_rt_sky.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

#include <r2/r2_packet.h>

#include "../material/cie_colour.h"
#include "../scene/section_hit_blob.h"
#include "../sky/bright_stars.h"
#include "../sky/celestial.h"
#include "../sky/end_sky.h"
#include "../sky/moon_albedo.h"
#include "../sky/solar_spectrum.h"
#include "world_rt_frame_constants.h"

namespace renderer::frame {
namespace {

using material::cie_1931_xyz;
using material::linear_from_srgb;
using material::rec709_from_xyz;

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadiansPerDegree = kPi / 180.0;

// NASA Moon Fact Sheet: the moon's mean radius and the semimajor axis of its
// orbit (km).
constexpr double kMoonRadius = 1737.4;
constexpr double kMoonDistance = 384400.0;
// One foot-candle is one lumen per square foot of 0.3048 m (lx).
constexpr double kLuxPerFootCandle = 1.0 / (0.3048 * 0.3048);

// Falchi et al. 2016, "The new world atlas of artificial night sky
// brightness", Science Advances 2(6): e1600377: the natural night sky's
// zenith luminance (cd/m^2).
constexpr double kNaturalNightSkyLuminance = 174.0e-6;

// The SI Brochure (BIPM, 9th edition 2019), section 2.2: K_cd, the luminous
// efficacy of monochromatic radiation of frequency 540 THz, is 683 lm/W; with
// the CIE photometric observer it turns radiance into luminance.
constexpr double kLuminousEfficacy = 683.0;  // lm/W

// The mean of end_sky.png under the 40/255 Minecraft tints it, sRGB-encoded: the sky
// the trace's rays meet, whose texture it does not draw.
constexpr float kEndSkyColour[3] = {0.07225f, 0.05537f, 0.09714f};

using ChannelColours = std::array<std::array<double, 3>, sky::kPragueChannels>;

// Each Prague channel's linear Rec.709 radiance for a spectral radiance of
// 1 W m^-2 sr^-1 nm^-1 across it: K_cd times the CIE 1931 observer summed
// over the channel nanometre by nanometre (W m^-2 sr^-1 nm^-1 x nm x lm/W =
// cd/m^2).
const ChannelColours& prague_channel_rec709() {
    static const ChannelColours weights = [] {
        ChannelColours result{};
        for (int channel = 0; channel < sky::kPragueChannels; ++channel) {
            const double start = sky::kPragueChannelStart
                + static_cast<double>(sky::kPragueFirstChannel + channel) * sky::kPragueChannelWidth;
            std::array<double, 3> xyz{};
            for (int step = 0; step < static_cast<int>(sky::kPragueChannelWidth); ++step) {
                const std::array<double, 3> observer = cie_1931_xyz(start + static_cast<double>(step) + 0.5);
                for (std::size_t component = 0; component < 3; ++component) {
                    xyz[component] += kLuminousEfficacy * observer[component];
                }
            }
            result[static_cast<std::size_t>(channel)] = rec709_from_xyz(xyz[0], xyz[1], xyz[2]);
        }
        return result;
    }();
    return weights;
}

struct SunAboveAtmosphere {
    // Per Prague channel, linear Rec.709 (lux).
    ChannelColours channels{};
    // Over all of them, CIE 1931 XYZ (Y in lux).
    std::array<double, 3> xyz{};
};

// The sun's light above the atmosphere: K_cd times Gueymard's spectral
// irradiance (sky/solar_spectrum.h) times the CIE 1931 observer, integrated
// over each Prague channel by the trapezoid rule on the spectrum's own
// wavelengths, whose rows the channels' edges are (W m^-2 nm^-1 x nm x lm/W =
// lx).
const SunAboveAtmosphere& sun_above_atmosphere() {
    static const SunAboveAtmosphere sun = [] {
        SunAboveAtmosphere result{};
        ChannelColours xyz{};
        const std::span<const sky::SolarSpectralIrradiance> spectrum = sky::extraterrestrial_solar_spectrum();
        for (std::size_t i = 1; i < spectrum.size(); ++i) {
            const sky::SolarSpectralIrradiance& low = spectrum[i - 1];
            const sky::SolarSpectralIrradiance& high = spectrum[i];
            const double channel =
                std::floor((low.nanometres - sky::kPragueChannelStart) / sky::kPragueChannelWidth)
                - static_cast<double>(sky::kPragueFirstChannel);
            if (channel < 0.0 || channel >= static_cast<double>(sky::kPragueChannels)) {
                continue;
            }
            const std::array<double, 3> low_observer = cie_1931_xyz(low.nanometres);
            const std::array<double, 3> high_observer = cie_1931_xyz(high.nanometres);
            const double width = high.nanometres - low.nanometres;
            std::array<double, 3>& sum = xyz[static_cast<std::size_t>(channel)];
            for (std::size_t component = 0; component < 3; ++component) {
                sum[component] += kLuminousEfficacy * 0.5 * width
                    * (low.irradiance * low_observer[component] + high.irradiance * high_observer[component]);
            }
        }
        for (std::size_t channel = 0; channel < xyz.size(); ++channel) {
            result.channels[channel] = rec709_from_xyz(xyz[channel][0], xyz[channel][1], xyz[channel][2]);
            for (std::size_t component = 0; component < 3; ++component) {
                result.xyz[component] += xyz[channel][component];
            }
        }
        return result;
    }();
    return sun;
}

// The mean, over the part of the moon's disc its phase lights, of the
// Lommel-Seeliger shading 2 mu0 / (mu0 + mu) (mu0 and mu the cosines of the
// sun's and the observer's angles from the surface's normal), which is 1
// all over the full moon: the lunar regolith's law, under which the full
// moon shows as a flat disc and a crescent fades toward its terminator
// (Hapke 1963, "A theoretical photometric function for the lunar
// surface", JGR 68(15)). A grid of 64 x 64 over the disc, the observer on
// +z and the sun at the phase angle i toward +x.
double lommel_seeliger_lit_mean(const double cos_phase) {
    const double sin_phase = std::sqrt(std::max(1.0 - cos_phase * cos_phase, 0.0));
    double sum = 0.0;
    int lit = 0;
    constexpr int kSteps = 64;
    for (int row = 0; row < kSteps; ++row) {
        for (int column = 0; column < kSteps; ++column) {
            const double x = (static_cast<double>(column) + 0.5) / kSteps * 2.0 - 1.0;
            const double y = (static_cast<double>(row) + 0.5) / kSteps * 2.0 - 1.0;
            const double across = x * x + y * y;
            if (across >= 1.0) {
                continue;
            }
            const double mu = std::sqrt(1.0 - across);
            const double mu0 = x * sin_phase + mu * cos_phase;
            if (mu0 > 0.0) {
                sum += 2.0 * mu0 / (mu0 + mu);
                ++lit;
            }
        }
    }
    return lit > 0 ? sum / lit : 1.0;
}

// A black body's linear Rec.709 colour at unit luminance.
std::array<double, 3> black_body_unit_rec709(const double kelvin) {
    const std::array<double, 3> xyz = material::planckian_xyz(kelvin);
    return rec709_from_xyz(xyz[0] / xyz[1], 1.0, xyz[2] / xyz[1]);
}

// One body's direction, and the light its disc sends while any of it is
// above the horizon: light, a multiple of the sun's above the atmosphere.
void fill_body(
    const std::array<double, 3>& to_body,
    const double angular_radius,
    const double light,
    float direction[4],
    float illuminance[4]) {
    direction[0] = static_cast<float>(to_body[0]);
    direction[1] = static_cast<float>(to_body[1]);
    direction[2] = static_cast<float>(to_body[2]);
    // 1 - cos r, without the cancellation.
    const double half_radius_sine = std::sin(angular_radius * 0.5);
    direction[3] = static_cast<float>(2.0 * half_radius_sine * half_radius_sine);
    const double elevation = std::asin(std::clamp(to_body[1], -1.0, 1.0)) / kRadiansPerDegree;
    if (elevation > -angular_radius / kRadiansPerDegree && light > 0.0) {
        illuminance[0] = static_cast<float>(light);
    }
    // Clouds at 1-12 km still catch direct sunlight over the curved horizon
    // through civil twilight (down to ~-6.5 degrees); keep that weight in [2]
    // while leaving [0] zero below the ground's horizon.
    if (elevation > -7.0 && light > 0.0) {
        illuminance[2] = static_cast<float>(light);
    }
}

// v turned by the rotation that takes the unit vector from to the unit
// vector to about their common perpendicular: Rodrigues' formula with
// a = from x to, |a| = sin t, R v = v cos t + a x v + a (a . v) / (1 + cos t).
std::array<double, 3> turned(
    const std::array<double, 3>& from,
    const std::array<double, 3>& to,
    const std::array<double, 3>& v) {
    const std::array<double, 3> a{
        from[1] * to[2] - from[2] * to[1],
        from[2] * to[0] - from[0] * to[2],
        from[0] * to[1] - from[1] * to[0]};
    const double c = from[0] * to[0] + from[1] * to[1] + from[2] * to[2];
    const double along = (a[0] * v[0] + a[1] * v[1] + a[2] * v[2]) / (1.0 + c);
    return {
        v[0] * c + (a[1] * v[2] - a[2] * v[1]) + a[0] * along,
        v[1] * c + (a[2] * v[0] - a[0] * v[2]) + a[1] * along,
        v[2] * c + (a[0] * v[1] - a[1] * v[0]) + a[2] * along};
}

// The clear sky's horizontal illuminance through twilight (AMS Glossary of
// Meteorology, "civil twilight", "nautical twilight" and "astronomical
// twilight"): about 585-410 lx as the sun sets, its centre 50' down (Meeus
// 1998, ch. 15); 3.5-2 lx with it 6 degrees down; 0.008 lx at 12; 6e-4 lx at
// 18, the scattered sunlight alone. Here each range's geometric mean, as
// log10 lux linear in the sun's elevation (degrees) between them, and on past
// the last at its fall, 0.19 decades a degree.
double twilight_log10_lux(const double elevation) {
    static const std::array<std::array<double, 2>, 4> points{{
        {-50.0 / 60.0, std::log10(std::sqrt(585.0 * 410.0))},
        {-6.0, std::log10(std::sqrt(3.5 * 2.0))},
        {-12.0, std::log10(0.008)},
        {-18.0, std::log10(6.0e-4)}}};
    std::size_t at = 0;
    while (at + 2 < points.size() && elevation < points[at + 1][0]) {
        ++at;
    }
    const double t = (elevation - points[at][0]) / (points[at + 1][0] - points[at][0]);
    return points[at][1] + (points[at + 1][1] - points[at][1]) * t;
}

// One body's Prague sky: the configurations of its elevation at the
// visibility (km), weighted by the body's light relative to the sun's, and
// the direction gamma is measured from, where the disc appears. Below the
// dataset's lowest elevation (-4.2 degrees) the model has no sky: there the
// body's sky is the lowest elevation's, the body lifted to it at its azimuth,
// dimmed as the clear twilight's illuminance falls from that elevation to the
// body's, until that light is under a hundredth of the natural night sky's
// own (the sun some 29 degrees down). The model knows no refraction, so its
// elevation and shadow direction are geometric.
void fill_body_sky(
    const std::array<double, 3>& to_body,
    const double relative_light,
    const double visibility,
    const sky::PragueSky& layout,
    WorldRtSkyBodyGpuData& body) {
    if (!(to_body[0] * to_body[0] + to_body[1] * to_body[1] + to_body[2] * to_body[2] > 0.5)
        || !(relative_light > 0.0)) {
        return;
    }
    // computeParameters: the elevation is 90 degrees less the sun's zenith
    // angle.
    const double elevation = 90.0 - std::acos(std::clamp(to_body[1], -1.0, 1.0)) / kRadiansPerDegree;
    const double lowest = layout.elevations.front();
    std::array<double, 3> modelled = to_body;
    double light = relative_light;
    if (elevation < lowest) {
        const double horizontal = std::hypot(to_body[0], to_body[2]);
        const double ground = std::log10(relative_light) + twilight_log10_lux(elevation);
        if (!(horizontal > 0.0) || ground < std::log10(0.01 * kPi * kNaturalNightSkyLuminance)) {
            return;
        }
        light *= std::pow(10.0, twilight_log10_lux(elevation) - twilight_log10_lux(lowest));
        const double lifted = lowest * kRadiansPerDegree;
        modelled = {
            std::cos(lifted) * to_body[0] / horizontal,
            std::sin(lifted),
            std::cos(lifted) * to_body[2] / horizontal};
    }
    const sky::PragueConfigurations configurations =
        sky::prague_configurations(layout, std::max(elevation, lowest), visibility);
    for (std::size_t k = 0; k < configurations.blocks.size(); ++k) {
        body.blocks[k] = configurations.blocks[k];
        body.weights[k] = static_cast<float>(configurations.weights[k] * light);
    }
    const std::array<double, 3> seen = sky::apparent_direction(modelled);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        body.direction[axis] = static_cast<float>(seen[axis]);
    }
    if (modelled[1] < 0.0) {
        const std::array<double, 3> shadow = sky::prague_shadow_direction(modelled);
        body.shadow[0] = static_cast<float>(shadow[0]);
        body.shadow[1] = static_cast<float>(shadow[1]);
        body.shadow[2] = static_cast<float>(shadow[2]);
        body.shadow[3] = 1.0f;
    }
}

}  // namespace

double world_rt_moon_illuminance(const double phase_angle_degrees) {
    // Krisciunas and Schaefer 1991, "A model of the brightness of moonlight",
    // PASP 103: 1033-1039, eq. 20: I* = 10^(-0.4 (3.84 + 0.026 |a| +
    // 4e-9 a^4)) foot-candles at the moon's mean distance, a in degrees.
    const double a = std::abs(phase_angle_degrees);
    const double magnitude = 3.84 + 0.026 * a + 4.0e-9 * a * a * a * a;
    // The opposition effect: within 7 degrees of full moon the moon is
    // brighter than that, by a factor between 1.00 and 1.35 (p. 1036), about
    // 1.35 when it is exactly full (p. 1035). The paper gives no law between
    // the two, and Minecraft's phases lie 45 degrees apart, so only its full
    // moon takes the factor.
    const double opposition = a == 0.0 ? 1.35 : 1.0;
    return std::pow(10.0, -0.4 * magnitude) * kLuxPerFootCandle * opposition;
}

std::array<double, 3> world_rt_sun_xyz_above_atmosphere() {
    return sun_above_atmosphere().xyz;
}

// The sky Minecraft shows: the overworld's sun, moon and air, or the colour
// it draws another dimension's sky in.
WorldRtSkyInput world_rt_sky_input(const WorldRtMinecraftFrameFactsInput& facts) {
    WorldRtSkyInput sky{};
    if (!facts.facts_available || !facts.sky_render_state_available) {
        return sky;
    }
    if (facts.skybox == R2_MC_SKYBOX_OVERWORLD) {
        sky.overworld = true;
        sky.rain_level = std::isfinite(facts.rain_level) ? std::clamp(facts.rain_level, 0.0f, 1.0f) : 0.0f;
        sky.thunder_level = std::isfinite(facts.thunder_level) ? std::clamp(facts.thunder_level, 0.0f, 1.0f) : 0.0f;
        sky.day_time_available = facts.day_time_available;
        sky.day_time = static_cast<double>(facts.day_time)
            + (std::isfinite(facts.partial_tick) ? std::clamp(static_cast<double>(facts.partial_tick), 0.0, 1.0) : 0.0);
        sky.moon_phase = facts.moon_phase;
        return sky;
    }
    if (facts.skybox == R2_MC_SKYBOX_END) {
        sky.has_dimension_sky = true;
        sky.end = true;
        sky.dimension_sky[0] = kEndSkyColour[0];
        sky.dimension_sky[1] = kEndSkyColour[1];
        sky.dimension_sky[2] = kEndSkyColour[2];
        return sky;
    }
    // A dimension without a sky shows Minecraft's fog colour.
    if (facts.fog_type != R2_MC_FOG_UNKNOWN) {
        sky.has_dimension_sky = true;
        sky.dimension_sky[0] = facts.fog_color[0];
        sky.dimension_sky[1] = facts.fog_color[1];
        sky.dimension_sky[2] = facts.fog_color[2];
    }
    return sky;
}

void world_rt_ambient_light(const WorldRtMinecraftFrameFactsInput& facts, float out[3]) {
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const float encoded = facts.ambient_light[channel];
        out[channel] = scene::emitter_luminance(15) * static_cast<float>(
            linear_from_srgb(std::isfinite(encoded) ? std::clamp(static_cast<double>(encoded), 0.0, 1.0) : 0.0));
    }
}

WorldRtTraceFog world_rt_trace_fog(const WorldRtMinecraftFrameFactsInput& facts) {
    WorldRtTraceFog fog{};
    const bool closing_in =
        (facts.player_visual_effects & (R2_MC_PLAYER_VISUAL_BLINDNESS | R2_MC_PLAYER_VISUAL_DARKNESS)) != 0;
    // Under water the trace's own water is the fog, unless Blindness or
    // Darkness close in: vanilla's environments take them before water's
    // (FogRenderer.FOG_ENVIRONMENTS), so the captured fog is theirs.
    if (!facts.facts_available || facts.fog_type == R2_MC_FOG_UNKNOWN
        || (facts.fog_type == R2_MC_FOG_WATER && !closing_in)) {
        return fog;
    }
    fog.distances[2] = facts.fog_render_distance_start;
    fog.distances[3] = facts.fog_render_distance_end;
    const bool inside = facts.fog_type != R2_MC_FOG_ATMOSPHERIC;
    // Night vision lights vanilla's fog (FogRenderer.computeFogColor: the
    // colour over its largest channel, which the captured colour already
    // is), and its sky disc fades into that fog by distance: the horizon
    // glows where the trace's own night sky stays dark. Its fog then stands
    // in for the trace's air on the camera's rays (the guides' pass), so
    // the light on the world is the trace's own.
    const bool night_vision = (facts.player_visual_effects & R2_MC_PLAYER_VISUAL_NIGHT_VISION) != 0
        && !inside && facts.skybox == R2_MC_SKYBOX_OVERWORLD;
    if (closing_in || inside || facts.skybox != R2_MC_SKYBOX_OVERWORLD || night_vision) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const float encoded = facts.fog_color[channel];
            fog.colour[channel] = scene::emitter_luminance(15) * static_cast<float>(
                linear_from_srgb(std::isfinite(encoded) ? std::clamp(static_cast<double>(encoded), 0.0, 1.0) : 0.0));
        }
        fog.colour[3] = std::isfinite(facts.fog_color[3]) ? std::clamp(facts.fog_color[3], 0.0f, 1.0f) : 0.0f;
        fog.distances[0] = facts.fog_environmental_start;
        fog.distances[1] = facts.fog_environmental_end;
        fog.sky = closing_in || inside || facts.skybox == R2_MC_SKYBOX_NONE;
        if (night_vision && !fog.sky && std::isfinite(facts.fog_sky_end) && facts.fog_sky_end > 0.0f) {
            fog.sky_end = facts.fog_sky_end;
        }
    }
    return fog;
}

WorldRtRainSky world_rt_rain_sky(const float rain_level, const float thunder_level) {
    constexpr float kRainFactor = 0.75f;
    constexpr float kRainBrightness = 0.6f;
    constexpr float kThunderFactor = 0.94f;
    constexpr float kThunderBrightness = 0.24f;
    // WeatherAttributes.addLayer: rain's layer over rain less thunder.
    const float rain = std::max(rain_level - thunder_level, 0.0f);
    const float a = kRainFactor * rain;
    const float b = kThunderFactor * thunder_level;
    // After rain c1 = (1 - a) c + a B Y(c), whose luminance is (1 - a + a B) Y(c);
    // after thunder c2 = (1 - b) c1 + b T Y(c1).
    WorldRtRainSky result{};
    result.colour = (1.0f - a) * (1.0f - b);
    result.grey = (1.0f - b) * a * kRainBrightness + b * kThunderBrightness * (1.0f - a + a * kRainBrightness);
    result.bodies = 1.0f - rain_level;
    result.stars = (1.0f - rain) * (1.0f - thunder_level);
    return result;
}

WorldRtSkyGpuData build_world_rt_sky(
    const WorldRtSkyInput& input,
    const WorldRtSkySettings& settings,
    const WorldRtSkyModel& model,
    WorldRtSkyOmissions& omissions) {
    omissions = {};
    WorldRtSkyGpuData sky{};
    if (!input.overworld) {
        // Minecraft's colour, where its display shows level-15 light white, as the
        // floor of its lightmap is (world_rt_ambient_light).
        if (input.has_dimension_sky) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const float encoded = input.dimension_sky[channel];
                sky.background[channel] = static_cast<float>(
                    scene::emitter_luminance(15)
                    * linear_from_srgb(std::isfinite(encoded) ? std::clamp(static_cast<double>(encoded), 0.0, 1.0) : 0.0));
            }
        }
        // The End's own texture where the packs give it; its flat mean stays
        // the background without it.
        if (input.end && model.end_sky_address != 0) {
            sky.end_sky[0] = static_cast<std::uint32_t>(model.end_sky_address);
            sky.end_sky[1] = static_cast<std::uint32_t>(model.end_sky_address >> 32);
            sky.end_sky[2] = sky::kEndSkyCells;
        }
        return sky;
    }

    // The light the air scatters from the sun and the moon and the light it
    // lets through both come from the Prague dataset; without it the
    // overworld keeps only the natural night sky.
    const bool dataset = model.layout != nullptr && model.address != 0 && model.tables_address != 0
        && !model.layout->elevations.empty();
    const SunAboveAtmosphere& sun = sun_above_atmosphere();
    // The moon reflects the sun's light, its spectrum taken as the sun's;
    // Minecraft's eight phases are 45 degrees of phase angle apart. At new
    // moon, phase angle 180 degrees, none of the disc the earth sees is lit.
    const std::uint32_t phase = input.moon_phase % 8u;
    const double phase_angle = 45.0 * static_cast<double>(std::min(phase, 8u - phase));
    const double moon_light = phase == 4u ? 0.0 : world_rt_moon_illuminance(phase_angle) / sun.xyz[1];
    // The light the moon casts on the world, with Spectra's Moonlight.
    const double moonlight = std::exp2(std::clamp(settings.moonlight_ev, -4.0, 14.0));
    const double world_moon_light = moon_light * moonlight;
    WorldRtRainSky rain = settings.vanilla_weather
        ? world_rt_rain_sky(input.rain_level, input.thunder_level)
        : WorldRtRainSky{};
    if (!settings.vanilla_weather && input.storm_deck > 0.0f) {
        // Below a volumetric rain or thunderstorm deck, dim and cool-desaturate
        // the Prague sky radiance so distant chunk border fog (WorldEdgeFog),
        // horizon cloud haze and water reflections match the brooding storm
        // cloud underside seamlessly, while keeping direct sun_illuminance
        // untouched so cloud tops and Bohren transmission stay physical.
        const float storm = std::clamp(input.storm_deck / 0.95f, 0.0f, 1.0f);
        const float thunder = std::clamp(input.storm_thunder, 0.0f, 1.0f);
        const float target_colour = 0.022f + (0.015f - 0.022f) * thunder;
        const float target_grey = 0.068f + (0.052f - 0.068f) * thunder;
        rain.colour = 1.0f + (target_colour - 1.0f) * storm;
        rain.grey = target_grey * storm;
        rain.stars = 1.0f - storm;
    }
    std::copy(std::begin(input.flash), std::end(input.flash), std::begin(sky.flash));
    // The discs, and the light the shaders bring down along them, stand where
    // the bodies appear, lifted by refraction.
    sky::CelestialDirections bodies{};
    if (input.day_time_available) {
        bodies = sky::celestial_directions(input.day_time, input.moon_phase, settings.celestial);
        const std::array<double, 3> sun_seen = sky::apparent_direction(bodies.sun);
        const std::array<double, 3> moon_seen = sky::apparent_direction(bodies.moon);
        fill_body(
            sun_seen,
            std::asin(sky::kSunRadius / sky::kAstronomicalUnit),
            dataset ? static_cast<double>(rain.bodies) : 0.0,
            sky.sun_direction,
            sky.sun_illuminance);
        fill_body(
            moon_seen,
            std::asin(kMoonRadius / kMoonDistance),
            dataset ? world_moon_light * rain.bodies : 0.0,
            sky.moon_direction,
            sky.moon_illuminance);
        // The share of the moon's disc its phase lights (Meeus 1998, eq.
        // 48.1): k = (1 + cos i) / 2, the phase angle i being 180 degrees
        // less the moon's elongation from the sun that lights it as its phase
        // is (sky::CelestialDirections::moon_lit_by), which stands far beyond
        // it. The phase and the terminator come from the geometric
        // directions: refraction moves where the disc is drawn, not how the
        // sun lights the moon, so the shaders' terminator takes that sun
        // turned with the disc from the moon's geometric direction to its
        // apparent one.
        const std::array<double, 3>& lit_by = bodies.moon_lit_by;
        sky.sun_illuminance[1] = 1.0f;
        sky.moon_illuminance[1] = static_cast<float>(0.5
            * (1.0 - (lit_by[0] * bodies.moon[0] + lit_by[1] * bodies.moon[1] + lit_by[2] * bodies.moon[2])));
        const std::array<double, 3> sunward = turned(bodies.moon, moon_seen, lit_by);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            sky.moon_sunward[axis] = static_cast<float>(sunward[axis]);
        }
        // The discs as drawn (Spectra's Sun and moon): their size, while any
        // of it stands above the horizon; their surfaces keep the real
        // bodies' brightness, and their light on the world stays the real
        // bodies' (sun_direction and moon_direction w).
        const auto drawn = [](const std::array<double, 3>& seen, const double diameter_degrees) {
            const double radius = 0.5 * std::clamp(diameter_degrees, 0.25, 20.0) * kRadiansPerDegree;
            const double elevation = std::asin(std::clamp(seen[1], -1.0, 1.0));
            if (!(elevation > -radius)) {
                return 0.0f;
            }
            const double half = std::sin(0.5 * radius);
            return static_cast<float>(2.0 * half * half);
        };
        sky.sun_disc[0] = dataset ? drawn(sun_seen, settings.sun_diameter_degrees) : 0.0f;
        sky.moon_disc[0] = dataset ? drawn(moon_seen, settings.moon_diameter_degrees) : 0.0f;
        // The disc's light over the light it casts: the real moon's,
        // without Spectra's Moonlight.
        sky.moon_disc[1] = static_cast<float>(1.0 / moonlight);
        // The phase angle i, between the sun that lights the moon and the
        // earth as the moon sees them: cos i = -(lit_by . moon).
        const double cos_phase = -(lit_by[0] * bodies.moon[0] + lit_by[1] * bodies.moon[1] + lit_by[2] * bodies.moon[2]);
        sky.moon_disc[3] = static_cast<float>(1.0 / lommel_seeliger_lit_mean(cos_phase));
        // Earthshine: the earth, of albedo 0.30 (Goode et al. 2001, "Earthshine
        // observations of the Earth's reflectance", GRL 28(9)), lights the
        // moon with (R / d)^2 0.30 of the sun's light when it is full, the
        // share (1 - cos i) / 2 of it lit as the moon sees it; the moon's
        // dark side reflects that as its lit side reflects the sun's. Over
        // the full moon's surface brightness, the disc's radiance per unit
        // of the sun's light: (E_full / (pi sin^2 r)) times that share.
        constexpr double kEarthRadius = 6371.0;
        const double moon_radius = std::asin(kMoonRadius / kMoonDistance);
        const double full_moon_radiance = world_rt_moon_illuminance(0.0) / sun.xyz[1]
            / (kPi * std::sin(moon_radius) * std::sin(moon_radius));
        sky.moon_disc[2] = settings.earthshine && dataset
            ? static_cast<float>(full_moon_radiance * 0.30 * (kEarthRadius / kMoonDistance) * (kEarthRadius / kMoonDistance)
                * 0.5 * (1.0 - cos_phase))
            : 0.0f;
        // The moon's colour: B-V 0.92 (Allen's Astrophysical Quantities, 4th
        // edition, 2000, section 12.11) against the sun's 0.65, each as the
        // black body of its B-V (Ballesteros 2012), at unit luminance.
        const std::array<double, 3> moon_colour = black_body_unit_rec709(sky::black_body_kelvin(0.92));
        const std::array<double, 3> sun_colour = black_body_unit_rec709(sky::black_body_kelvin(0.65));
        for (std::size_t channel = 0; channel < 3; ++channel) {
            sky.moon_tint[channel] = static_cast<float>(moon_colour[channel] / sun_colour[channel]);
        }
        // Spectra's Moon brightness, on the disc as seen.
        sky.moon_tint[3] = static_cast<float>(std::exp2(std::clamp(settings.moon_brightness_ev, -4.0, 8.0)));
        // The moon's north, for its face: the ecliptic's pole, 23.4393
        // degrees (the mean obliquity at J2000, IAU 2006) from the celestial
        // pole toward right ascension 18 h; its axis stands 1.5 degrees from
        // it (Cassini's laws).
        constexpr double kObliquity = 23.4393 * kRadiansPerDegree;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            sky.moon_north[axis] = static_cast<float>(
                -std::sin(kObliquity) * bodies.equatorial[1][axis] + std::cos(kObliquity) * bodies.equatorial[2][axis]);
        }
        sky.moon_north[3] = static_cast<float>(sky::kMoonAlbedoNearSideMean);
        if (model.moon_map_address != 0) {
            sky.moon_map[0] = static_cast<std::uint32_t>(model.moon_map_address);
            sky.moon_map[1] = static_cast<std::uint32_t>(model.moon_map_address >> 32);
            sky.moon_map[2] = sky::kMoonAlbedoWidth;
            sky.moon_map[3] = sky::kMoonAlbedoHeight;
        }
    } else {
        omissions.day_time = true;
    }
    // The natural night sky stays when the dataset is missing: it is the
    // sky's own glow (airglow, zodiacal light and faint starlight), taken
    // whole from Falchi et al. 2016, not light the air scatters from the sun
    // or the moon, and the dataset gives no part of it. What the dataset
    // gives, the sun's and the moon's light scattered and let through by the
    // air, is what is left out and counted.
    for (std::size_t channel = 0; channel < 3; ++channel) {
        sky.background[channel] = static_cast<float>(kNaturalNightSkyLuminance);
    }
    if (!dataset) {
        omissions.dataset = true;
        return sky;
    }

    const sky::PragueSky& layout = *model.layout;
    sky.background[3] = 1.0f;
    sky.prague[0] = static_cast<std::uint32_t>(model.address);
    sky.prague[1] = static_cast<std::uint32_t>(model.address >> 32);
    sky.prague[2] = layout.sun_breaks;
    sky.prague[3] = layout.zenith_breaks;
    sky.prague_layout[0] = layout.emphasis_breaks;
    sky.prague_layout[1] = layout.block_zenith_offset;
    sky.prague_layout[2] = layout.block_emphasis_offset;
    sky.prague_view[0] = static_cast<float>(sky::prague_view_correction());
    sky.prague_view[1] = rain.colour;
    sky.prague_view[2] = rain.grey;
    sky.prague_view[3] = rain.stars;
    sky.prague_tables[0] = static_cast<std::uint32_t>(model.tables_address);
    sky.prague_tables[1] = static_cast<std::uint32_t>(model.tables_address >> 32);
    sky.prague_tables[2] = model.constants_offset;
    sky.transmittance.nodes[0] = layout.transmittance_distances;
    const sky::PragueConfigurations transmittance =
        sky::prague_transmittance_configurations(layout, settings.visibility_km);
    for (std::size_t k = 0; k < transmittance.blocks.size(); ++k) {
        sky.transmittance.blocks[k] = transmittance.blocks[k];
        sky.transmittance.weights[k] = static_cast<float>(transmittance.weights[k]);
    }
    const ChannelColours& channels = prague_channel_rec709();
    for (std::size_t channel = 0; channel < channels.size(); ++channel) {
        for (std::size_t component = 0; component < 3; ++component) {
            sky.channel_rec709[channel][component] = static_cast<float>(channels[channel][component]);
            sky.channel_sun[channel][component] = static_cast<float>(sun.channels[channel][component]);
        }
    }
    // The moon's sky is the sun's at the moon's place scaled by its light.
    fill_body_sky(bodies.sun, 1.0, settings.visibility_km, layout, sky.sun_sky);
    fill_body_sky(bodies.moon, world_moon_light, settings.visibility_km, layout, sky.moon_sky);
    // The stars turn with the sidereal time, which the sun's place sets.
    if (input.day_time_available && model.stars_address != 0 && model.star_vectors_address != 0) {
        sky.stars[0] = static_cast<std::uint32_t>(model.stars_address);
        sky.stars[1] = static_cast<std::uint32_t>(model.stars_address >> 32);
        sky.stars[2] = static_cast<std::uint32_t>(model.star_vectors_address);
        sky.stars[3] = static_cast<std::uint32_t>(model.star_vectors_address >> 32);
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                sky.star_frame[row][axis] = static_cast<float>(bodies.equatorial[row][axis]);
            }
        }
        sky.star_sight[0] = model.star_sight.key_over_exposure;
        sky.star_sight[1] = model.star_sight.law_slope;
        sky.star_sight[2] = model.star_sight.law_reference_log2;
        sky.star_sight[3] = model.star_sight.law_floor_ev;
    }
    return sky;
}

}  // namespace renderer::frame
