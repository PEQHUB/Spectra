#include "world_rt_weather.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include <r2/r2_packet.h>

#include "../device/gpu_allocator.h"
#include "../seam/packet_bytes.h"
#include "../seam/packet_validation.h"
#include "world_rt_clouds.h"
#include "world_rt_precipitation.h"

namespace renderer::frame {
namespace {

constexpr std::size_t kPacketBytes = sizeof(R2PacketHeader) + sizeof(R2WeatherFrame);

// Rain wets an exposed surface through in two to three minutes, sooner the
// harder it falls; it dries in the settings' time.
constexpr double kWetSeconds = 120.0;

// The settings' light of a first flash per metre of channel (150 J, GOAL.md
// G6: Guo and Krider 1982 measured some 10^5 J for a whole channel) at an
// assumed luminous efficacy of 100 lm/W, given off over a tenth of a second,
// as intensity per metre spread over 4 pi (cd/m per J/m).
constexpr float kBoltCandelaPerMetrePerJoule = 100.0f / (0.1f * 4.0f * 3.14159265f);
// The length vanilla's bolt spans (m), whose whole intensity the clouds'
// flash takes (shaders/world_rt_clouds.glsl, kCloudBoltChannel).
constexpr float kBoltDrawnLength = 128.0f;
// The flash's colour: vanilla's (0.45, 0.45, 0.5), at unit luminance.
constexpr float kBoltColour[3] = {0.45f / 0.4536f, 0.45f / 0.4536f, 0.5f / 0.4536f};

// The sky's climate, one for the whole world: a temperate plain's
// (Minecraft's temperature 0.8 and downfall 0.4), its air at 16 C and 51%
// humidity, which puts the clouds' base 1.27 km up. Taken from the biome
// under the camera, a step off a beach into a cold sea sank the whole sky
// 280 m within a minute, into a forest 770 m, and the noise it sank through
// carved every cloud anew: clouds popped into and out of being (owner,
// 11-30).
constexpr double kSkyCelsius = 16.25;
constexpr double kSkyHumidity = 0.51;

// The lifting condensation level, where rising air turns to cloud (m above
// the ground): 125 m for each degree the air is warmer than its dew point
// (Lawrence 2005, "The relationship between relative humidity and the
// dewpoint temperature in moist air", BAMS 86(2)), the dew point by Magnus'
// formula with Alduchov and Eskridge's constants (1996).
double condensation_level(const double celsius, const double humidity) {
    const double gamma = std::log(std::clamp(humidity, 0.05, 1.0)) + 17.625 * celsius / (243.04 + celsius);
    const double dew_point = 243.04 * gamma / (17.625 - gamma);
    return 125.0 * std::max(celsius - dew_point, 0.0);
}

// Clouds keep above the highest ground (257 m above sea level), its trees
// and what is built on it.
constexpr double kLowestBase = 450.0;

// A clear day's weather: independent low-tier cumulus, mid/low layered sheet
// (altocumulus / altostratus / stratocumulus) and high-tier ice clouds
// (cirrus / cirrostratus / cirrocumulus), plus wind, radiation fog and
// synoptic weather-front modulation.
struct Regime {
    double cumulus_cover;
    double cumulus_depth;
    double cumulus_anvil;
    double sheet_cover;
    double sheet_base;
    double sheet_thickness;
    double sheet_cell;
    double sheet_style;  // 0 altocumulus, 0.5 altostratus, 1 stratocumulus
    double cirrus;
    double high[3];      // cirrus filaments, cirrostratus veil, cirrocumulus ripples
    double front_strength;
    double wind;
    double fog;
};

// 1: Cloudless; 2: Fair-weather cumulus; 3: Cirrus (uncinus/fibratus + subtle
// cirrostratus 22-deg halo + scattered cirrocumulus over small flat-bottomed
// cumulus humilis); 4: Altocumulus undulatus rows; 5: Overcast stratocumulus
// deck with bright breaks; 6: Morning valley radiation fog; 7: Altostratus
// pre-frontal veil; 8: Thunderheads (towering cumulonimbus with sheared
// tropopause anvils); 9: Layered 3-tier synoptic sky.
constexpr std::array<Regime, 9> kRegimes{{
    {0.00, 800.0,  0.00, 0.00, 0.0,    0.0,   0.0,    0.00, 0.00, {0.75, 0.25, 0.00}, 0.25, 3.0, 0.0},
    {0.42, 1300.0, 0.00, 0.00, 0.0,    0.0,   0.0,    0.00, 0.18, {0.85, 0.15, 0.00}, 0.35, 4.5, 0.0},
    {0.08, 650.0,  0.00, 0.00, 0.0,    0.0,   0.0,    0.00, 0.72, {0.88, 0.16, 0.18}, 0.30, 5.5, 0.0},
    {0.06, 750.0,  0.00, 0.56, 3900.0, 340.0, 550.0,  0.00, 0.26, {0.75, 0.18, 0.24}, 0.45, 5.0, 0.0},
    {0.00, 700.0,  0.00, 0.82, 1050.0, 780.0, 1100.0, 1.00, 0.15, {0.20, 0.80, 0.00}, 0.40, 6.0, 0.0},
    {0.28, 850.0,  0.00, 0.00, 0.0,    0.0,   0.0,    0.00, 0.14, {0.80, 0.20, 0.00}, 0.25, 1.5, 1.0},
    {0.08, 650.0,  0.00, 0.82, 3900.0, 760.0, 600.0,  0.50, 0.52, {0.35, 0.80, 0.00}, 0.55, 5.5, 0.0},
    {0.22, 4600.0, 0.92, 0.00, 0.0,    0.0,   0.0,    0.00, 0.44, {0.84, 0.22, 0.00}, 0.52, 6.2, 0.0},
    {0.26, 1250.0, 0.00, 0.48, 4100.0, 320.0, 560.0,  0.00, 0.66, {0.82, 0.20, 0.30}, 0.50, 5.2, 0.0},
}};

// Radiation fog forms in the small hours of a calm, humid night, is
// thickest about dawn and burns off by mid-morning: from midnight (18000
// ticks into the game's day) to 4 a.m., held till 7, gone by 10. At its
// thickest it hides what lies Spectra's visibility off (250 m) at its base,
// sea level, and thins over 30 m of height, so it lies in the valleys.
double morning_fog(const double time_of_day) {
    const auto rise = [](const double x) { return x * x * (3.0 - 2.0 * x); };
    if (time_of_day >= 18000.0) {
        return rise(std::clamp((time_of_day - 18000.0) / 4000.0, 0.0, 1.0));
    }
    return 1.0 - rise(std::clamp((time_of_day - 1000.0) / 3000.0, 0.0, 1.0));
}
constexpr double kFogBase = 63.0;
constexpr double kFogHeight = 30.0;

// The roughness of open grassland (m), which sets the wind's profile near
// the ground. The clouds stand in the mixed layer the day's convection
// stirs, whose wind is nearly the same through its depth, about 1.25 times
// the wind at 10 m (Stull 1988, "An Introduction to Boundary Layer
// Meteorology", 11.1), veered 25 degrees clockwise by the ground's friction
// (the Ekman spiral).
constexpr double kRoughness = 0.03;
constexpr double kCloudWindRatio = 1.25;
constexpr double kCloudVeer = 0.44;
// How fast the clouds' clock runs against ours at Spectra's evolution of 1.
// It drives all their change of shape: the billows' rise, the field their
// clusters gather in, the sheets' cloudlets and the cirrus. At 8, chosen to
// keep pace with Minecraft's sun, clouds popped into and out of being at the
// default evolution of 0.1 (owner, 11-30: at least ten times slower).
constexpr double kCloudTimeScale = 0.8;

std::uint64_t mix64(std::uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// The sky a day's regime makes: independent low-tier cumulus, mid/low layered
// sheet, high-tier ice clouds, and the wind's heading (radians from east
// toward south).
struct Sky {
    double cumulus_base = 1200.0;
    double cumulus_top = 2400.0;
    double cumulus_cover = 0.42;
    double cumulus_anvil = 0.0;
    double sheet_base = 3800.0;
    double sheet_thickness = 0.0;
    double sheet_cover = 0.0;
    double sheet_cell = 400.0;
    double sheet_style = 0.0;
    double cirrus = 0.08;
    double high[3]{0.75, 0.25, 0.0};
    double front_strength = 0.35;
    double wind = 4.5;
    double heading_x = 0.95;
    double heading_z = -0.31;
    double fog = 0.0;
};

// Day `day`'s sky: its regime drawn from odds the climate shifts, dry air
// clearer and humid air cloudier, or the one Spectra holds; and its wind,
// toward the east-northeast give or take 45 degrees.
Sky day_sky(const std::int64_t day, const int fixed) {
    const std::uint64_t bits = mix64(static_cast<std::uint64_t>(day));
    const double draw = static_cast<double>(bits >> 11) * 0x1.0p-53;
    const double turn = static_cast<double>(bits & 0x3FFu) / 1024.0;
    std::size_t regime = 0;
    if (fixed >= 1 && fixed <= static_cast<int>(kRegimes.size())) {
        regime = static_cast<std::size_t>(fixed - 1);
    } else {
        const std::array<double, kRegimes.size()> odds{
            std::max(0.45 - 0.45 * kSkyHumidity, 0.08), // Cloudless (less frequent so daily skies stay varied)
            0.70 + 0.85 * kSkyHumidity,                 // Fair-weather cumulus
            0.55,                                       // Cirrus
            0.48,                                       // Altocumulus
            0.20 + 0.50 * kSkyHumidity,                 // Stratocumulus
            std::max(kSkyHumidity - 0.45, 0.0) * 1.8,   // Morning fog
            0.30 + 0.28 * kSkyHumidity,                 // Altostratus
            0.24 + 0.34 * kSkyHumidity,                 // Thunderheads (cumulonimbus)
            0.52                                        // Layered sky
        };
        double total = 0.0;
        for (const double odd : odds) {
            total += odd;
        }
        double left = draw * total;
        for (regime = 0; regime + 1 < odds.size() && left >= odds[regime]; ++regime) {
            left -= odds[regime];
        }
    }
    const Regime& chosen = kRegimes[regime];
    const double lcl = std::max(condensation_level(kSkyCelsius, kSkyHumidity), kLowestBase);
    Sky sky;
    sky.cumulus_base = lcl;
    sky.cumulus_top = lcl + chosen.cumulus_depth;
    sky.cumulus_cover = chosen.cumulus_cover;
    sky.cumulus_anvil = chosen.cumulus_anvil;
    sky.sheet_base = chosen.sheet_base > 0.0 ? std::max(chosen.sheet_base, kLowestBase) : lcl;
    sky.sheet_thickness = chosen.sheet_thickness;
    sky.sheet_cover = chosen.sheet_cover;
    sky.sheet_cell = chosen.sheet_cell;
    sky.sheet_style = chosen.sheet_style;
    sky.cirrus = chosen.cirrus;
    for (int i = 0; i < 3; ++i) {
        sky.high[i] = chosen.high[i];
    }
    sky.front_strength = chosen.front_strength;
    sky.wind = chosen.wind;
    sky.fog = chosen.fog;
    const double heading = -0.32 + (turn - 0.5) * 1.57;
    sky.heading_x = std::cos(heading);
    sky.heading_z = std::sin(heading);
    return sky;
}

Sky mix_sky(const Sky& a, const Sky& b, const double t) {
    const auto mix = [t](const double x, const double y) { return x + (y - x) * t; };
    Sky sky;
    sky.cumulus_base = mix(a.cumulus_base, b.cumulus_base);
    sky.cumulus_top = mix(a.cumulus_top, b.cumulus_top);
    sky.cumulus_cover = mix(a.cumulus_cover, b.cumulus_cover);
    sky.cumulus_anvil = mix(a.cumulus_anvil, b.cumulus_anvil);
    sky.sheet_base = mix(a.sheet_base, b.sheet_base);
    sky.sheet_thickness = mix(a.sheet_thickness, b.sheet_thickness);
    sky.sheet_cover = mix(a.sheet_cover, b.sheet_cover);
    sky.sheet_cell = mix(a.sheet_cell, b.sheet_cell);
    sky.sheet_style = mix(a.sheet_style, b.sheet_style);
    sky.cirrus = mix(a.cirrus, b.cirrus);
    for (int i = 0; i < 3; ++i) {
        sky.high[i] = mix(a.high[i], b.high[i]);
    }
    sky.front_strength = mix(a.front_strength, b.front_strength);
    sky.wind = mix(a.wind, b.wind);
    sky.heading_x = mix(a.heading_x, b.heading_x);
    sky.heading_z = mix(a.heading_z, b.heading_z);
    sky.fog = mix(a.fog, b.fog);
    return sky;
}

// The gusts at 10 m: the wind's fluctuation along itself, from the Kaimal
// spectrum S(f) = 4 sigma^2 (L / U) / (1 + 6 f L / U)^(5/3), L = 56.7 m at
// 10 m (IEC 61400-1 ed. 3, annex B), sigma = 2.5 u*, u* = 0.4 U / ln(10 /
// z0): a cosine of each octave band's power from 7.5 minutes to 3.5 s, at a
// fixed phase. The bands repeat within the clock's hour.
double gust(const double mean, const double seconds) {
    if (!(mean > 0.0)) {
        return 0.0;
    }
    constexpr double kLength = 56.7;
    const double sigma = mean / std::log(10.0 / kRoughness);
    double sum = 0.0;
    for (int band = 0; band < 8; ++band) {
        const double frequency = 8.0 * std::exp2(band) / 3600.0;
        const double spectrum = 4.0 * sigma * sigma * (kLength / mean)
            / std::pow(1.0 + 6.0 * frequency * kLength / mean, 5.0 / 3.0);
        const double amplitude = std::sqrt(2.0 * spectrum * frequency * 0.6931);
        const double phase = 6.2832 * std::fmod(0.618034 * (band + 1), 1.0);
        sum += amplitude * std::cos(6.2832 * frequency * seconds + phase);
    }
    return sum;
}

struct State {
    alignas(16) std::uint8_t packets[2][kPacketBytes]{};
    bool filled[2]{};
    int back = 0;
    bool back_ready = false;
    std::atomic<std::uint64_t> packets_accepted{0};
    std::atomic<std::uint64_t> packets_rejected{0};
    WorldRtWeatherFrame frame{};
    WorldRtWeatherGpuData gpu{};
    const R2WeatherFrame* weather = nullptr;
    double wetness = 0.0;
    double clock = 0.0;
    diag::WeatherCounters counters{};
    // The sky the day makes, followed as it changes.
    std::uint64_t world_generation = 0;
    bool sky_known = false;
    int last_clear_weather = -1;
    int last_sheet_style = -1;
    int last_cirrus_style = -1;
    int last_cloud_anvil = -1;
    Sky sky{};
    // The wind at 10 m over the water (m/s), the day's raised by the storm
    // vanilla's levels give, followed as the sky's is; and the rain on it.
    double surface_wind = 4.5;
    double surface_rain = 0.0;
    double drift[2]{};
    // The air's travel unwrapped, which the clouds' field counts from, and
    // the rain's deck as it closes and opens.
    double air[2]{};
    // The clouds' clock (s): from the day's time when the world starts, then
    // run at Spectra's evolution, so that changing it moves the clouds on
    // rather than jumping them.
    double cloud_clock = 0.0;
    bool cloud_clock_known = false;
    double rain_deck = 0.0;
    double storm = 0.0;
    // Integrate through skipped frames. Only a submitted frame advances the motion origin.
    double cloud_delta[2]{};
    double wind_delta[2]{};
    double elapsed = 0.0;
    // The rain in the air under the deck (0-1 of a full shower's): its drops
    // fall from the deck's base, so it follows the deck by their fall.
    double rain_air = 0.0;
    // How far snow has drifted and fallen (m).
    double snow_fall[2]{};
    double snow_drop = 0.0;
    WorldRtCloudWeather clouds{};
    // How much of the sun's and sky's light reaches the air around the
    // camera (0-1), following Minecraft's sky light there.
    double air_open = 1.0;
    // The strikes, kept from frame to frame, and the frame's.
    WorldRtLightning lightning;
    std::span<const WorldRtBoltStrike> strikes;
    float bolt_intensity_per_metre = 0.0f;
    float bolt_sky = 0.0f;
};

State& state() {
    static State instance;
    return instance;
}

std::int32_t admit(State& s, const void* const packet, const std::size_t used_bytes,
        const std::uint64_t world_generation) noexcept {
    if (packet == nullptr || used_bytes < sizeof(R2PacketHeader)) {
        return R2_REJECT_BAD_PACKET_SIZE;
    }
    if (used_bytes > kPacketBytes) {
        return R2_REJECT_PACKET_TOO_LARGE;
    }
    const seam::PacketValidationResult validation =
        seam::validate_packet(packet, used_bytes, world_generation, 0);
    if (!validation.ok) {
        return validation.reason;
    }
    if (validation.packet_type != R2_PKT_WEATHER_FRAME) {
        return R2_REJECT_SCHEMA_MISMATCH;
    }
    std::memcpy(s.packets[s.back], packet, used_bytes);
    s.filled[s.back] = true;
    s.back_ready = true;
    return R2_REJECT_NONE;
}


}  // namespace


std::int32_t submit_world_rt_weather_frame(
    const void* const packet,
    const std::size_t used_bytes,
    const std::uint64_t world_generation) noexcept {
    State& s = state();
    const std::int32_t reason = admit(s, packet, used_bytes, world_generation);
    (reason == R2_REJECT_NONE ? s.packets_accepted : s.packets_rejected).fetch_add(1, std::memory_order_relaxed);
    return reason;
}

void configure_world_rt_weather_slots(device::GpuRuntimeContext runtime, const std::size_t slot_count) {
    configure_world_rt_precipitation(runtime, slot_count);
}

const WorldRtWeatherFrame& prepare_world_rt_weather(
    const WorldRtWeatherInput& input,
    const WorldRtVisualSettings& settings) noexcept {
    State& s = state();
    const std::uint64_t camera_frame_id = input.camera_frame_id;
    const std::uint64_t world_generation = input.world_generation;
    const float rain_level = input.rain_level;
    const float thunder_level = input.thunder_level;
    const double delta_seconds = input.delta_seconds;
    if (s.back_ready) {
        s.back ^= 1;
        s.back_ready = false;
    }
    const int front = s.back ^ 1;
    s.frame = {};
    s.weather = nullptr;
    const float rain = std::isfinite(rain_level) ? std::clamp(rain_level, 0.0f, 1.0f) : 0.0f;
    const float thunder = std::isfinite(thunder_level) ? std::clamp(thunder_level, 0.0f, 1.0f) : 0.0f;
    if (s.filled[front]) {
        const R2PacketHeader header = seam::packet_copy_from<R2PacketHeader>(s.packets[front]);
        if (header.frameId == camera_frame_id && header.worldGeneration == world_generation) {
            s.weather = reinterpret_cast<const R2WeatherFrame*>(s.packets[front] + header.headerBytes);
            s.frame.packet = true;
            s.frame.bolts = std::min(s.weather->boltCount, R2_WEATHER_MAX_BOLTS);
        }
    }
    // A shower of 5 mm/h, a thunderstorm's 30 (the game has one rain), each
    // column falling as its biome says (the map): rain, or above the height
    // its air freezes at, snow; nothing in a biome without either, as in
    // the Nether.
    const double rate = static_cast<double>(rain) * (5.0 + 25.0 * thunder);
    const double rain_rate = rate;
    const double snow_rate = rate;
    s.counters.frames_without_packet += s.weather == nullptr && rain > 0.0f ? 1u : 0u;
    s.counters.bolts = s.frame.bolts;
    const double dt = std::isfinite(delta_seconds) ? std::clamp(delta_seconds, 0.0, 0.25) : 0.0;
    // A new world starts dry, from its own sky.
    const bool new_world = s.world_generation != world_generation;
    if (new_world) {
        s.world_generation = world_generation;
        s.wetness = 0.0;
        s.cloud_delta[0] = s.cloud_delta[1] = 0.0;
        s.wind_delta[0] = s.wind_delta[1] = 0.0;
        s.elapsed = 0.0;
        s.rain_deck = rain;
        s.storm = thunder;
        s.sky_known = false;
        s.last_clear_weather = -1;
        s.last_sheet_style = -1;
        s.last_cirrus_style = -1;
        s.last_cloud_anvil = -1;
        s.air_open = 1.0;
        s.cloud_clock_known = false;
        s.lightning.reset();
    }
    s.wetness = rain_rate > 0.0
        ? std::min(1.0, s.wetness + dt / kWetSeconds * rain_rate / (rain_rate + 2.0))
        : std::max(0.0, s.wetness - dt / std::clamp(static_cast<double>(settings.drying_seconds), 10.0, 3600.0));
    s.clock = std::fmod(s.clock + dt, 3600.0);

    WorldRtWeatherGpuData& gpu = s.gpu;
    gpu = {};
    gpu.precipitation[0] = static_cast<float>(rain_rate);
    gpu.precipitation[1] = static_cast<float>(snow_rate);
    gpu.precipitation[2] = static_cast<float>(s.wetness);
    gpu.precipitation[3] = static_cast<float>(s.clock);
    s.elapsed += dt;
    gpu.detail[2] = static_cast<float>(s.elapsed);
    gpu.detail[0] = std::clamp(settings.shutter_seconds, 1.0f / 8000.0f, 1.0f);
    gpu.detail[1] = std::clamp(settings.precipitation_detail_metres, 8.0f, 64.0f);
    // The rain's extinction from the Marshall-Palmer drop sizes, N0 8000
    // m^-3 mm^-1 and Lambda 4.1 R^-0.21 mm^-1 (Marshall and Palmer 1948),
    // twice the drops' cross sections: pi N0 / Lambda^3 = 3.65e-4 R^0.63 /m,
    // a 3.9 km visibility at 5 mm/h. Snow hides more for its water.
    gpu.extinction[0] = rain_rate > 0.0 ? static_cast<float>(3.65e-4 * std::pow(rain_rate, 0.63)) : 0.0f;
    gpu.extinction[1] = snow_rate > 0.0 ? static_cast<float>(1.5e-3 * std::pow(snow_rate, 0.6)) : 0.0f;

    // The clear day's sky: each day's regime takes over from the last in
    // the three hours after midnight, so sleeping wakes to a new one. A sky
    // Spectra holds is one sky day after day, as day 0's: drawn anew at each
    // midnight, every cloud of it faded out and others grew in.
    const bool held = settings.clear_weather >= 1 && settings.clear_weather <= static_cast<int>(kRegimes.size());
    const double ticks = std::isfinite(input.day_ticks) ? std::max(input.day_ticks, 0.0) + 6000.0 : 6000.0;
    const auto day = held ? std::int64_t{0} : static_cast<std::int64_t>(std::floor(ticks / 24000.0));
    const double into = ticks - static_cast<double>(day) * 24000.0;
    const double dawn = std::clamp(into / 3000.0, 0.0, 1.0);
    const double turned = dawn * dawn * (3.0 - 2.0 * dawn);
    const Sky yesterday = day_sky(day - 1, settings.clear_weather);
    const Sky today = day_sky(day, settings.clear_weather);
    Sky sky = mix_sky(yesterday, today, turned);
    const double calm = sky.wind;
    // Precipitation follows the game. The optical thickness and the convective
    // height have independent response times in seconds. A smoothstep
    // transition keeps the sky continuous even when the game reverses a shower.
    const auto follow_front = [dt](double& level, double target, double seconds) {
        level += (target - level) * -std::expm1(-dt / seconds);
        if (std::abs(target - level) < 0.001) level = target;
    };
    follow_front(s.rain_deck, rain, rain > s.rain_deck ? 18.0 : 14.0);
    follow_front(s.storm, thunder, 16.0);
    const double deck = s.rain_deck * s.rain_deck * (3.0 - 2.0 * s.rain_deck);
    const double storm = s.storm * s.storm * (3.0 - 2.0 * s.storm);
    // Rain closes it into a nimbostratus deck where humid air condenses, at
    // 600 m at the least; thunder towers it into cumulonimbus up to the
    // inversion above the rain layer.
    const double rain_base = std::max(condensation_level(kSkyCelsius, 0.92), 600.0);
    const double tropopause = std::clamp(5600.0 + 40.0 * kSkyCelsius, 5400.0, 6800.0);
    sky.cirrus = sky.cirrus * (1.0 - deck) + 0.35 * storm;
    sky.high[0] += (0.45 - sky.high[0]) * deck;
    sky.high[1] += (0.65 - sky.high[1]) * deck;
    sky.high[2] *= 1.0 - deck;
    sky.fog *= 1.0 - deck;
    sky.wind += (7.0 - sky.wind) * rain + 5.0 * thunder;
    // The sky follows over twenty seconds during natural weather/day changes,
    // but snaps immediately whenever the player changes a cloud preset or
    // tier style in Spectra so every UI control responds on the next frame.
    const bool was_known = s.sky_known;
    const bool preset_changed = !was_known
        || settings.clear_weather != s.last_clear_weather
        || settings.cloud_sheet_style != s.last_sheet_style
        || settings.cirrus_style != s.last_cirrus_style
        || settings.cloud_anvil != s.last_cloud_anvil;
    s.last_clear_weather = settings.clear_weather;
    s.last_sheet_style = settings.cloud_sheet_style;
    s.last_cirrus_style = settings.cirrus_style;
    s.last_cloud_anvil = settings.cloud_anvil;
    const double follow = preset_changed ? 1.0 : 1.0 - std::exp(-dt / 20.0);
    s.sky = mix_sky(s.sky, sky, follow);
    const double surface_rain =
        std::isfinite(input.surface_rain_level) ? std::clamp(static_cast<double>(input.surface_rain_level), 0.0, 1.0) : 0.0;
    const double surface_thunder = std::isfinite(input.surface_thunder_level)
        ? std::clamp(static_cast<double>(input.surface_thunder_level), 0.0, 1.0)
        : 0.0;
    const double over_water = calm + (7.0 - calm) * surface_rain + 5.0 * surface_thunder;
    s.surface_rain = surface_rain;
    s.surface_wind = was_known ? s.surface_wind + (over_water - s.surface_wind) * (1.0 - std::exp(-dt / 20.0)) : over_water;
    s.sky_known = true;
    // The wind at 10 m, with its gusts, and at the clouds; the air there
    // carries the clouds.
    const double heading_length = std::max(std::hypot(s.sky.heading_x, s.sky.heading_z), 1.0e-6);
    const double east = s.sky.heading_x / heading_length;
    const double south = s.sky.heading_z / heading_length;
    const double surface = std::max(s.sky.wind + gust(s.sky.wind, s.clock), 0.0);
    gpu.wind[0] = static_cast<float>(surface * east);
    gpu.wind[1] = 0.0f;
    gpu.wind[2] = static_cast<float>(surface * south);
    // Inclination of the rain in the prevailing flow. Gusts affect the
    // curtains, but do not slide impacts across the water after contact.
    gpu.detail[3] = static_cast<float>(0.18 * east);
    gpu.wind[3] = static_cast<float>(0.18 * south);
    // Snow advects with the near-surface wind. The rain's slant columns
    // are shared with WaterRainRings in minecraft_water.hlsli.
    const double carry[2] = {surface * east * dt, surface * south * dt};
    for (int axis = 0; axis < 2; ++axis) {
        s.snow_fall[axis] = std::fmod(s.snow_fall[axis] + 0.8 * carry[axis], kWorldRtFallWrap);
    }
    s.snow_drop = std::fmod(s.snow_drop + 1.0 * dt, kWorldRtFallWrap);
    gpu.fall[0] = static_cast<float>(std::fmod(s.air[0], kWorldRtCloudDriftWrap));
    gpu.fall[1] = static_cast<float>(std::fmod(s.air[1], kWorldRtCloudDriftWrap));
    gpu.fall[2] = static_cast<float>(s.snow_fall[0]);
    gpu.fall[3] = static_cast<float>(s.snow_fall[1]);
    const double heading = std::atan2(south, east) + kCloudVeer;
    const double aloft = s.sky.wind * kCloudWindRatio
        * (std::isfinite(settings.cloud_wind) ? std::clamp(static_cast<double>(settings.cloud_wind), 0.0, 5.0) : 1.0);
    s.drift[0] = std::fmod(s.drift[0] + aloft * std::cos(heading) * dt, kWorldRtCloudDriftWrap);
    s.drift[1] = std::fmod(s.drift[1] + aloft * std::sin(heading) * dt, kWorldRtCloudDriftWrap);
    s.air[0] += aloft * std::cos(heading) * dt;
    s.air[1] += aloft * std::sin(heading) * dt;
    for (int axis = 0; axis < 2; ++axis) {
        s.cloud_delta[axis] += aloft * (axis == 0 ? std::cos(heading) : std::sin(heading)) * dt;
        s.wind_delta[axis] += carry[axis];
        gpu.displacement[axis] = static_cast<float>(s.cloud_delta[axis]);
        gpu.displacement[axis + 2] = static_cast<float>(s.wind_delta[axis]);
    }
    WorldRtCloudWeather& clouds = s.clouds;
    if (!s.cloud_clock_known) {
        s.cloud_clock = ticks / 20.0;
        s.cloud_clock_known = true;
    }
    s.cloud_clock += dt * kCloudTimeScale
        * (std::isfinite(settings.cloud_evolution) ? std::clamp(static_cast<double>(settings.cloud_evolution), 0.0, 4.0)
                                                  : 1.0);
    clouds.clock = s.cloud_clock;
    // Each day's field lies at its own place in the noise, which it keeps as
    // it moves from today's slot to yesterday's.
    const auto salt = [](const std::int64_t of) {
        const double golden = static_cast<double>(of) * 0.6180339887498949;
        return static_cast<float>(golden - std::floor(golden));
    };
    clouds.days[0] = salt(day - 1);
    clouds.days[1] = salt(day);
    const auto setting = [](const float value, const float low, const float high, const float fallback) {
        return std::isfinite(value) ? std::clamp(value, low, high) : fallback;
    };
    clouds.size = setting(settings.cloud_size, 0.5f, 2.0f, 1.0f);
    clouds.puffiness = setting(settings.cloud_puffiness, 0.25f, 1.8f, 1.0f);
    clouds.wisps = setting(settings.cloud_wisps, 0.0f, 2.0f, 1.0f);
    const double height = setting(settings.cloud_height_metres, -1500.0f, 3000.0f, 0.0f);
    const double thickness = setting(settings.cloud_thickness, 0.4f, 2.5f, 1.0f);
    // Each day's cumulus and sheets keep their own heights: in the morning
    // yesterday's fade as today's form, rather than the clouds sliding from
    // one height to the other.
    // Drops of 2 mm fall at about 6.5 m/s (Gunn and Kinzer 1949), so the
    // rain under the deck builds and ends over their fall from its base,
    // some 90 s from 600 m: when a shower ends, the deck opens on the last
    // of its rain, which the returning sun lights into a rainbow.
    s.rain_air += (s.rain_deck - s.rain_air) * (was_known ? 1.0 - std::exp(-dt / (rain_base / 6.5)) : 1.0);
    const double air_rate = s.rain_air * (5.0 + 25.0 * thunder);
    gpu.extinction[2] = air_rate > 1.0e-3 ? static_cast<float>(3.65e-4 * std::pow(air_rate, 0.63)) : 0.0f;
    // The storm grows over the existing banks before their coverage recedes.
    const double opening = std::clamp((deck - 0.30) / 0.70, 0.0, 1.0);
    const double open = 1.0 - opening * opening * (3.0 - 2.0 * opening);
    // Spectra's Cloud cover, Mid-level cover/type, High cloud cover/type, and
    // Thunderheads override apply cleanly across every cloud tier and storm deck.
    const double cover_bias = std::isfinite(settings.cloud_cover)
        ? std::clamp(static_cast<double>(settings.cloud_cover), -1.0, 1.0)
        : 0.0;
    const double sheet_bias = std::isfinite(settings.cloud_sheet_cover)
        ? std::clamp(static_cast<double>(settings.cloud_sheet_cover), -1.0, 1.0)
        : 0.0;
    const int sheet_style_override = std::clamp(settings.cloud_sheet_style, 0, 3);
    const int cirrus_style_override = std::clamp(settings.cirrus_style, 0, 4);
    const int anvil_override = std::clamp(settings.cloud_anvil, 0, 2);

    const auto cumulus_cover = [cover_bias, anvil_override](const Sky& from) {
        double base_cover = from.cumulus_cover;
        if (anvil_override == 2 && base_cover <= 0.01) {
            base_cover = 0.24;
        }
        if (base_cover > 0.0 || from.sheet_cover <= 0.0) {
            return std::clamp(base_cover + cover_bias, 0.0, 1.0);
        }
        return 0.0;
    };
    const auto sheet_cover = [cover_bias, sheet_bias, sheet_style_override](const Sky& from) {
        double base_cover = from.sheet_cover;
        if (sheet_style_override != 0 && base_cover <= 0.01) {
            base_cover = sheet_style_override == 1 ? 0.56 : 0.78;
        }
        const bool has_sheet = base_cover > 0.0 || sheet_bias > 0.0;
        if (!has_sheet) {
            return 0.0;
        }
        const double global_add = from.sheet_cover > 0.0 || sheet_style_override != 0 ? cover_bias : 0.0;
        return std::clamp(base_cover + global_add + sheet_bias, 0.0, 1.0);
    };
    const auto cumulus = [&](const Sky& from, const double share) {
        WorldRtCumulus out;
        out.base = static_cast<float>(std::max(from.cumulus_base + height, kLowestBase));
        double depth = from.cumulus_top - from.cumulus_base;
        double anvil = from.cumulus_anvil;
        if (anvil_override == 1) {
            anvil = 0.0;
            depth = std::min(depth, 1600.0);
        } else if (anvil_override == 2) {
            anvil = 0.92;
            depth = std::max(depth, 4600.0);
        }
        out.depth = static_cast<float>(depth * thickness);
        out.coverage = static_cast<float>(cumulus_cover(from) * share * open);
        out.anvil = static_cast<float>(anvil);
        return out;
    };
    clouds.cumulus[0] = cumulus(yesterday, 1.0 - turned);
    clouds.cumulus[1] = cumulus(today, turned);
    const auto sheet = [&](const Sky& from, const double share) {
        WorldRtCloudSheet out;
        double base_alt = from.sheet_base;
        double thick = from.sheet_thickness;
        double cell = from.sheet_cell;
        double style = from.sheet_style;
        if (sheet_style_override == 1) {
            base_alt = 3900.0;
            thick = 340.0;
            cell = 550.0;
            style = 0.0;
        } else if (sheet_style_override == 2) {
            base_alt = 3900.0;
            thick = 760.0;
            cell = 600.0;
            style = 0.5;
        } else if (sheet_style_override == 3) {
            base_alt = 1050.0;
            thick = 780.0;
            cell = 1100.0;
            style = 1.0;
        } else if (thick <= 0.0 && sheet_bias > 0.0) {
            // Raising Mid-level cover on a cumulus/cloudless preset adds
            // altocumulus at mid altitude automatically.
            base_alt = 3900.0;
            thick = 340.0;
            cell = 550.0;
            style = 0.0;
        }
        out.base = static_cast<float>(std::max(base_alt + height, kLowestBase));
        out.thickness = static_cast<float>(thick * thickness);
        out.coverage = static_cast<float>(sheet_cover(from) * share);
        out.cell = static_cast<float>(cell);
        out.style = static_cast<float>(style);
        return out;
    };
    clouds.sheets[0] = sheet(yesterday, (1.0 - turned) * open);
    clouds.sheets[1] = sheet(today, turned * open);
    clouds.sheets[2].base = static_cast<float>(std::max(rain_base + height, kLowestBase));
    clouds.sheets[2].thickness = static_cast<float>(
        (3100.0 + (tropopause - rain_base - 3100.0) * storm) * thickness);
    clouds.sheets[2].coverage = static_cast<float>(
        deck * std::clamp(1.0 + cover_bias, 0.0, 1.0));
    clouds.sheets[2].cell = 2000.0f;
    clouds.sheets[2].style = anvil_override == 1 ? 0.0f : anvil_override == 2 ? 0.85f : static_cast<float>(storm);

    double cirrus_base = s.sky.cirrus;
    double high_mix[3] = {s.sky.high[0], s.sky.high[1], s.sky.high[2]};
    if (cirrus_style_override == 1) {
        high_mix[0] = 0.92; high_mix[1] = 0.08; high_mix[2] = 0.00;
    } else if (cirrus_style_override == 2) {
        high_mix[0] = 0.18; high_mix[1] = 0.92; high_mix[2] = 0.00;
    } else if (cirrus_style_override == 3) {
        high_mix[0] = 0.15; high_mix[1] = 0.08; high_mix[2] = 0.92;
    } else if (cirrus_style_override == 4) {
        high_mix[0] = 0.82; high_mix[1] = 0.25; high_mix[2] = 0.35;
    }
    if (cirrus_style_override != 0 && cirrus_base < 0.20) {
        cirrus_base = 0.62;
    }
    clouds.cirrus = static_cast<float>(
        std::clamp(cirrus_base + setting(settings.cirrus_cover, -1.0f, 1.0f, 0.0f), 0.0, 1.0));
    for (int i = 0; i < 3; ++i) {
        clouds.high[i] = static_cast<float>(std::clamp(high_mix[i], 0.0, 1.0));
    }
    clouds.front_strength = static_cast<float>(std::clamp(s.sky.front_strength, 0.0, 1.0));
    // Cirrus at 7 to 12 km, higher in warm climates, and Spectra's height
    // added, above the cumulus.
    clouds.cirrus_altitude = static_cast<float>(std::clamp(
        std::clamp(8000.0 + 120.0 * kSkyCelsius, 7000.0, 12000.0) + setting(settings.cirrus_height_metres, -4000.0f,
            4000.0f, 0.0f), 4000.0, 16000.0));
    // Fair-weather cumulus droplets: liquid water ~0.34 g/m^3 at 15 um across
    // gives 3/2 LWC / (rho r) = 0.068 /m at full core density.
    clouds.extinction = 0.068f * setting(settings.cloud_density, 0.25f, 2.5f, 1.0f);
    // Same mean vertical column as cloudDeckAt, in metres times
    // extinction (1/m). Bohren's two-stream diffuse transmission.
    const double deck_cover = clouds.sheets[2].coverage;
    const double dense = static_cast<double>(clouds.extinction) * std::min(clouds.sheets[2].thickness, 3100.0f) * 0.5;
    const double deck_depth = dense * deck_cover / (1.0 + dense * (1.0 - deck_cover));
    clouds.under_deck = static_cast<float>(1.0 / (1.0 + (1.0 - 0.86) * deck_depth * 0.5));
    clouds.storm_deck = static_cast<float>(deck_cover);
    clouds.storm_thunder = static_cast<float>(storm * deck);
    clouds.drift[0] = s.drift[0];
    clouds.drift[1] = s.drift[1];
    clouds.air[0] = s.air[0];
    clouds.air[1] = s.air[1];
    clouds.heading = static_cast<float>(heading);
    // The air: the haze the sky's visibility gives (Koschmieder: 3.912 / V),
    // and the morning's fog.
    const double visibility = std::isfinite(input.visibility_km) ? std::clamp(input.visibility_km, 1.0, 400.0) : 59.4;
    // Both belong to air open to the sky. Under ground neither the sun nor
    // the sky lights it, and the morning's fog, which forms where the ground
    // cools to the open night sky, does not form: the air around the camera
    // is lit, and fogs, as much as Minecraft's sky light finds the camera's
    // block open, by the brightness the game gives that level
    // (LightTexture.getBrightness: f / (4 - 3f), f the level / 15), 0 deep
    // in a cave; it follows within half a second as the camera walks in. A
    // ray that ends under open sky crosses open air (world_rt_weather.glsl,
    // airLit).
    if (input.camera_sky_light >= 0) {
        const double level = std::clamp(input.camera_sky_light, 0, 15) / 15.0;
        const double brightness = level / (4.0 - 3.0 * level);
        s.air_open += (brightness - s.air_open) * (1.0 - std::exp(-dt / 0.5));
    } else {
        s.air_open = 1.0;
    }
    gpu.dome[2] = static_cast<float>(s.air_open);
    gpu.air[0] = static_cast<float>(3.912 / (visibility * 1000.0));
    gpu.air[1] = static_cast<float>(s.sky.fog * morning_fog(std::fmod(ticks - 6000.0, 24000.0)) * 3.912
        / std::clamp(static_cast<double>(settings.fog_visibility_metres), 20.0, 5000.0));
    gpu.air[2] = static_cast<float>(kFogBase);
    gpu.air[3] = static_cast<float>(kFogHeight);
    // The dome under the clouds, the light rain, snow, haze and fog
    // scatter: what shows between the clouds, and what their bases pass on
    // of the sky's and the body's light by Bohren's two-stream transmission
    // 1 / (1 + (1 - g) tau / 2), g = 0.86, over the layer's vertical
    // optical depth at a third of its full density. The share they cover
    // is the coverage the clouds are drawn with, Spectra's Cloud cover
    // added, by as much as they are opaque.
    if (clouds.extinction > 0.0f) {
        // Combine the two diffuse transmissions continuously. Switching the
        // source of the whole dome at 20% cover produced a visible light jump.
        const double clear_cover = std::max(cumulus_cover(s.sky), sheet_cover(s.sky)) * open;
        const double clear_thickness = std::max(s.sky.cumulus_cover > 0.0
            ? s.sky.cumulus_top - s.sky.cumulus_base : 0.0, s.sky.sheet_thickness);
        const double depth = static_cast<double>(clouds.extinction) * std::max(clear_thickness, 0.0) / 3.0;
        const double diffuse = 1.0 / (1.0 + (1.0 - 0.86) * depth * 0.5);
        const double shaded = clear_cover * (1.0 - std::exp(-depth));
        const double transmitted = (1.0 - shaded + shaded * diffuse) * clouds.under_deck;
        const double direct = (1.0 - shaded) * std::exp(-deck_depth);
        gpu.dome[0] = static_cast<float>(transmitted);
        gpu.dome[1] = static_cast<float>(std::max(transmitted - direct, 0.0) / 3.14159265358979);
    }
    // Where rain and snow fall (world_rt_precipitation.h).
    const WorldRtPrecipitationFrame map = prepare_world_rt_precipitation(world_generation, input.dimension_id_hash,
        input.camera_x, input.camera_y, input.camera_z, gpu.detail[1]);
    s.counters.frames_with_map += map.mapped ? 1u : 0u;
    s.counters.precipitation_columns_unknown = map.unknown_columns;
    s.counters.precipitation_tiles_lost = map.tiles_lost;
    s.counters.precipitation_replays = map.replays;
    gpu.map[0] = static_cast<std::int32_t>(kWorldRtPrecipitationMapSize);
    gpu.map[1] = map.near;
    gpu.map[2] = map.mapped ? 1 : 0;
    std::copy(std::begin(map.bounds), std::end(map.bounds), std::begin(gpu.map_bounds));
    // Rain and snow fall from the deck's base (m above sea level, 63). Over
    // a biome where the game lets none land, its drops evaporate in the dry
    // air below (world_rt_weather.glsl, virga): a drop's radius shrinks as
    // r dr/dt = (S - 1) G f_v (Rogers and Yau 1989, "A Short Course in
    // Cloud Physics", 7.2), and in the 25% humidity of vanilla's dry biomes
    // a 1 mm drop falls some 900 m before it is gone, farther than the deck
    // stands above them. As the game lets none land, they are gone halfway
    // down from the deck's base to sea level.
    gpu.layer[0] = static_cast<float>(63.0 + clouds.sheets[2].base);
    gpu.layer[1] = static_cast<float>(63.0 + 0.5 * clouds.sheets[2].base);
    gpu.layer[3] = static_cast<float>(s.snow_drop);
    s.strikes = {};
    s.bolt_sky = 0.0f;
    s.bolt_intensity_per_metre =
        std::clamp(settings.lightning_joules_per_metre, 1.0f, 10000.0f) * kBoltCandelaPerMetrePerJoule;
    if (s.frame.packet) {
        // The channels reach up to the clouds drawn, to the lowest base that
        // covers any sky as the shaders take it (world_rt_clouds.cpp); with
        // none, to the rain's.
        float drawn_base = std::numeric_limits<float>::max();
        for (const WorldRtCumulus& layer : s.clouds.cumulus) {
            if (layer.coverage > 0.0f) {
                drawn_base = std::min(drawn_base, layer.base);
            }
        }
        for (int index = 0; index < 3; ++index) {
            const WorldRtCloudSheet& drawn = s.clouds.sheets[index];
            if (drawn.coverage > 0.0f && drawn.thickness > 0.0f) {
                drawn_base = std::min(drawn_base, drawn.base - (index == 2 ? kWorldRtCloudDeckDrop : 0.0f));
            }
        }
        if (drawn_base == std::numeric_limits<float>::max()) {
            drawn_base = static_cast<float>(rain_base);
        }
        s.strikes = s.lightning.update(
            std::span<const R2WeatherBolt>(s.weather->bolts, s.frame.bolts), 63.0f + drawn_base);
        gpu.map[3] = static_cast<std::int32_t>(s.frame.bolts);
        // Over the brightest flash, the clouds glow (world_rt_clouds.glsl).
        for (std::uint32_t bolt = 0; bolt < s.frame.bolts; ++bolt) {
            const WorldRtBoltStrike& strike = s.strikes[bolt];
            if (!strike.steady && strike.brightness > gpu.lightning[3]) {
                const R2WeatherBolt& entry = s.weather->bolts[bolt];
                gpu.lightning[0] = entry.position[0];
                gpu.lightning[1] = entry.position[1] + 0.5f * kBoltDrawnLength;
                gpu.lightning[2] = entry.position[2];
                gpu.lightning[3] = strike.brightness;
            }
        }
        // The sky's share of each flash: haze, rain and snow, which scatter
        // beta of the light a metre, take the line's fluence pi I' / rho
        // (rho its distance) into beta I' / (4 rho) of radiance a metre, which
        // a sight ray passing some hundred metres off gathers to about beta
        // I' (within a factor of two as the rays and the strike's distance
        // vary), alike over the sky.
        const double beta = static_cast<double>(gpu.air[0]) + gpu.extinction[0] + gpu.extinction[1];
        for (const WorldRtBoltStrike& strike : s.strikes) {
            if (!strike.steady) {
                s.bolt_sky += static_cast<float>(beta * s.bolt_intensity_per_metre * strike.brightness);
            }
        }
        if (s.frame.bolts > 0) {
            for (int channel = 0; channel < 3; ++channel) {
                gpu.lightning_intensity[channel] =
                    s.bolt_intensity_per_metre * kBoltDrawnLength * kBoltColour[channel];
            }
        }
    }
    return s.frame;
}

WorldRtWeatherGpuData world_rt_weather_gpu_data() noexcept {
    return state().gpu;
}

WorldRtCloudWeather world_rt_cloud_weather() noexcept {
    return state().clouds;
}

// The wind's heading wanders about its mean as the large eddies pass: by a
// spread of 0.12 + 0.9 / (U + 2.5) rad (14 degrees at 4.5 m/s, 10 at 12;
// lighter winds wander more), in three sinusoids of 212, 88 and 37 s,
// whole numbers of turns an hour, so it repeats with the clock's hour.
namespace {

double wandering(const double wind, const double seconds) {
    constexpr double kTurns[3]{17.0, 41.0, 97.0};
    constexpr double kAmplitudes[3]{0.55, 0.35, 0.25};
    constexpr double kPhases[3]{1.3, 4.1, 2.2};
    // The sum's standard deviation, sqrt(sum a^2 / 2).
    constexpr double kDeviation = 0.4937;
    double sum = 0.0;
    for (int i = 0; i < 3; ++i) {
        sum += kAmplitudes[i] * std::sin(6.283185307179586 * kTurns[i] * seconds / 3600.0 + kPhases[i]);
    }
    return (0.12 + 0.9 / (std::max(wind, 0.0) + 2.5)) * sum / kDeviation;
}

}  // namespace

WorldRtSurfaceWind world_rt_surface_wind() noexcept {
    const State& s = state();
    WorldRtSurfaceWind wind;
    wind.speed = static_cast<float>(s.surface_wind);
    const double day = std::atan2(s.sky.heading_z, s.sky.heading_x);
    wind.swell_heading = static_cast<float>(day);
    wind.heading = static_cast<float>(day + wandering(s.surface_wind, s.clock));
    wind.seconds = s.clock;
    wind.rain = static_cast<float>(s.surface_rain);
    return wind;
}

VkDeviceAddress record_world_rt_weather(const std::uint32_t slot, const VkCommandBuffer cmd) noexcept {
    return record_world_rt_precipitation(slot, cmd);
}

WorldRtLightningFrame world_rt_lightning_frame() noexcept {
    const State& s = state();
    WorldRtLightningFrame frame;
    frame.strikes = s.strikes;
    frame.intensity_per_metre = s.bolt_intensity_per_metre;
    std::copy(std::begin(kBoltColour), std::end(kBoltColour), std::begin(frame.colour));
    for (int channel = 0; channel < 3; ++channel) {
        frame.sky[channel] = s.bolt_sky * kBoltColour[channel];
    }
    return frame;
}

void commit_world_rt_weather(const std::uint32_t slot) noexcept {
    State& s = state();
    s.cloud_delta[0] = s.cloud_delta[1] = 0.0;
    s.wind_delta[0] = s.wind_delta[1] = 0.0;
    s.elapsed = 0.0;
    commit_world_rt_precipitation(slot);
}

diag::WeatherCounters world_rt_weather_counters() noexcept {
    State& s = state();
    diag::WeatherCounters counters = s.counters;
    counters.packets_accepted = s.packets_accepted.load(std::memory_order_relaxed);
    counters.packets_rejected = s.packets_rejected.load(std::memory_order_relaxed);
    return counters;
}

void destroy_world_rt_weather(device::GpuRuntimeContext runtime) {
    State& s = state();
    destroy_world_rt_precipitation(runtime);
    s.weather = nullptr;
    s.strikes = {};
    s.bolt_sky = 0.0f;
    s.lightning.reset();
}

}  // namespace renderer::frame
