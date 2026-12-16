#include "frame/water_waves.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace renderer::frame {
namespace {

constexpr double kGravity = 9.81;
// The share of the clean surface's mean square slope, 0.003 + 0.00512 U
// (Cox and Munk 1954, "Measurement of the Roughness of the Sea Surface from
// Photographs of the Sun's Glitter", U the wind in m/s), that the waves carry,
// which is how rough the water looks: a third (owner, 11-24: "make the waves
// more subtle, but realistic"). The capillaries finer than the shortest
// band's 4 cm carry the rest, which no sample resolves.
constexpr double kSlopeShare = 0.35;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

double finite_or(const double value, const double fallback) {
    return std::isfinite(value) ? value : fallback;
}

double positive_modulo(const double value, const double period) {
    const double rest = std::fmod(value, period);
    return rest < 0.0 ? rest + period : rest;
}

}  // namespace

// The same spectrum as the GPU's (shaders/rtxpt/minecraft_water_waves.hlsl,
// WaveCurvature), whose sources are cited there: Phillips' saturation range,
// the Pierson-Moskowitz cut below the peak and JONSWAP's peak enhancement,
// falling past the capillary wavenumber.
double water_wave_curvature(const double k, const double wind) noexcept {
    if (!(k > 0.0) || !(wind > 0.0)) {
        return 0.0;
    }
    const double peak = 3.0 * kGravity / (wind * wind);
    const double ratio = std::sqrt(k / peak);
    const double sigma = ratio <= 1.0 ? 0.07 : 0.09;
    const double r = std::exp(-(ratio - 1.0) * (ratio - 1.0) / (2.0 * sigma * sigma));
    const double capillary = k / 363.0;
    return 0.5 * 0.0081 * std::exp(-1.25 * (peak / k) * (peak / k)) * std::pow(3.3, r) / (1.0 + capillary * capillary);
}

// The GPU draws each frequency's h0 with variance S(k) dk^2 W(k)^2 at a gain
// of 1, S = F(k) D(theta) / (2 pi k), F = B / k^3, and the slopes' variance
// sums k^2 over h0(k) and its mirror h0(-k): 2 sum k^2 S dk^2 W^2, which over
// the plane is 2 int int k^2 S W^2 dkx dkz = (1 / pi) int B(k) W(k)^2 d(ln k)
// (the spreading D integrates to 1 over the circle). Dimensionless, as slopes
// are. Within 3% of the variance of the tiles the GPU makes (the offline lab,
// tools/water-lab-spectral.py).
double water_wave_band_variance(const WaterWaveShape& shape, const double wind) noexcept {
    const double lowest = kTwoPi / shape.tile;
    const double highest = std::numbers::pi * static_cast<double>(kWaterWaveSize) / shape.tile;
    constexpr int kSteps = 400;
    const double step = std::log(highest / lowest) / kSteps;
    double sum = 0.0;
    for (int i = 0; i <= kSteps; ++i) {
        const double k = lowest * std::exp(step * i);
        const double wavelength = kTwoPi / k;
        const double shortest = std::pow(shape.shortest / wavelength, 6.0);
        const double longest = shape.longest > 0.0 ? std::pow(wavelength / shape.longest, 6.0) : 0.0;
        const double window = 1.0 / ((1.0 + shortest) * (1.0 + longest));
        const double weight = i == 0 || i == kSteps ? 0.5 : 1.0;
        sum += weight * water_wave_curvature(k, wind) * window * window;
    }
    return sum * step / std::numbers::pi;
}

WaterWaves make_water_waves(const double seconds, const float wind, const float heading, const float height,
    const double camera_x, const double camera_z) noexcept {
    WaterWaves out{};
    const double origin_x = std::floor(finite_or(camera_x, 0.0) / 64.0) * 64.0;
    const double origin_z = std::floor(finite_or(camera_z, 0.0) / 64.0) * 64.0;
    out.origin[0] = static_cast<float>(origin_x);
    out.origin[1] = static_cast<float>(origin_z);
    const double clock = std::fmod(std::max(finite_or(seconds, 0.0), 0.0), 3600.0);
    out.clock = static_cast<float>(clock);
    out.whole_seconds = static_cast<std::uint32_t>(std::min(std::floor(clock), 3599.0));
    out.second_fraction = static_cast<float>(std::clamp(clock - out.whole_seconds, 0.0, 1.0));
    const double wind_speed = std::clamp(finite_or(wind, 0.0), 1.0, 22.0);
    out.wind = static_cast<float>(wind_speed);
    out.heading = static_cast<float>(finite_or(heading, 0.0));

    double variance = 0.0;
    for (const WaterWaveShape& shape : kWaterWaveShapes) {
        variance += water_wave_band_variance(shape, wind_speed);
    }
    const double target = kSlopeShare * (0.003 + 0.00512 * wind_speed);
    const double gain = std::clamp(finite_or(height, 0.0), 0.0, 8.0);
    out.gain = variance > 0.0 ? static_cast<float>(std::sqrt(target / variance) * gain) : 0.0f;

    const double fall = kWaterFallSpeed * clock;
    for (std::uint32_t c = 0; c < kWaterWaveCascades; ++c) {
        const WaterWaveShape& shape = kWaterWaveShapes[c];
        const double cos_turn = std::cos(shape.turn);
        const double sin_turn = std::sin(shape.turn);
        // The tile's axes: u = x cos + z sin, v = -x sin + z cos.
        const auto into = [&](const double x, const double z, float* out_uv) {
            out_uv[0] = static_cast<float>(positive_modulo(x * cos_turn + z * sin_turn, shape.tile));
            out_uv[1] = static_cast<float>(positive_modulo(-x * sin_turn + z * cos_turn, shape.tile));
        };
        into(origin_x, origin_z, &out.shifts[c][0]);
        into(origin_x, origin_z + fall, &out.shifts[c][2]);
    }
    return out;
}

}  // namespace renderer::frame
