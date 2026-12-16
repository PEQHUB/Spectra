// The water's waves (frame/water_waves.h): the gain gives the slopes the
// calibrated share of the clean surface's variance; the band integral it is
// calibrated by is the variance of the lattice of frequencies the GPU draws
// (shaders/rtxpt/minecraft_water_waves.hlsl); a place lies at the same point
// of each tile whichever camera the shifts are given from; falling water's
// waves run down at the fall's speed; the clock's whole seconds and fraction
// make it up and wrap with its hour.

#include "frame/water_waves.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>

namespace {

using renderer::frame::WaterWaves;
using renderer::frame::WaterWaveShape;
using renderer::frame::kWaterWaveCascades;
using renderer::frame::kWaterWaveShapes;
using renderer::frame::kWaterWaveSize;

void require(const bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

double total_variance(const WaterWaves& waves) {
    double sum = 0.0;
    for (const WaterWaveShape& shape : kWaterWaveShapes) {
        sum += renderer::frame::water_wave_band_variance(shape, waves.wind);
    }
    return static_cast<double>(waves.gain) * waves.gain * sum;
}

// The slope variance of the lattice the GPU draws at a gain of 1: per
// frequency k (FFT order, the Nyquist row and column empty) its h0 and its
// mirror's, each of variance S(k) dk^2 W(k)^2, S = B / k^4 D(theta) / (2 pi),
// D Donelan and Banner's spreading at omega / omega_p = sqrt(k / k_p).
double lattice_variance(const WaterWaveShape& shape, const double wind) {
    const double pi = std::numbers::pi;
    const double peak = 3.0 * 9.81 / (wind * wind);
    const double dk = 2.0 * pi / shape.tile;
    const int n = static_cast<int>(kWaterWaveSize);
    double sum = 0.0;
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            if (row == n / 2 || column == n / 2 || (row == 0 && column == 0)) {
                continue;
            }
            const double kx = dk * (column < n / 2 ? column : column - n);
            const double kz = dk * (row < n / 2 ? row : row - n);
            const double k = std::hypot(kx, kz);
            const double wavelength = 2.0 * pi / k;
            const double shortest = std::pow(shape.shortest / wavelength, 6.0);
            const double longest = shape.longest > 0.0 ? std::pow(wavelength / shape.longest, 6.0) : 0.0;
            const double window = 1.0 / ((1.0 + shortest) * (1.0 + longest));
            const double ratio = std::sqrt(k / peak);
            const double beta = ratio < 0.95 ? 2.61 * std::pow(ratio, 1.3)
                : ratio < 1.6 ? 2.28 * std::pow(ratio, -1.3)
                : std::pow(10.0, -0.4 + 0.8393 * std::exp(-0.567 * std::log(ratio * ratio)));
            const double theta = std::atan2(kz, kx);
            const double c = std::cosh(std::min(beta * std::abs(theta), 40.0));
            const double spreading = beta / (2.0 * std::tanh(beta * pi) * c * c);
            const double density = renderer::frame::water_wave_curvature(k, wind) / (k * k * k * k) * spreading / (2.0 * pi);
            // h0(k) and its mirror's: the mirror's spreading is at theta + pi,
            // but over the whole lattice each frequency is the other's mirror.
            sum += 2.0 * k * k * density * dk * dk * window * window;
        }
    }
    return sum;
}

double in_tile(const double x, const double z, const WaterWaveShape& shape, const int axis) {
    const double u = axis == 0 ? x * std::cos(shape.turn) + z * std::sin(shape.turn)
                               : -x * std::sin(shape.turn) + z * std::cos(shape.turn);
    const double rest = std::fmod(u, shape.tile);
    return rest < 0.0 ? rest + shape.tile : rest;
}

// The distance (m) between two places in a periodic tile.
double apart(const double a, const double b, const double tile) {
    const double d = std::fmod(std::abs(a - b), tile);
    return std::min(d, tile - d);
}

}  // namespace

int main() {
    // The clean surface's slope variance (Cox and Munk 1954), 0.003 + 0.00512 U,
    // of which the waves carry a third; none at no height.
    const WaterWaves breeze = renderer::frame::make_water_waves(1000.0, 5.0f, 0.4f, 1.0f, 100.0, 100.0);
    const WaterWaves gale = renderer::frame::make_water_waves(1000.0, 12.0f, 0.4f, 1.0f, 100.0, 100.0);
    const WaterWaves flat = renderer::frame::make_water_waves(1000.0, 5.0f, 0.4f, 0.0f, 100.0, 100.0);
    require(std::abs(total_variance(breeze) - 0.35 * (0.003 + 0.00512 * 5.0)) < 1.0e-5, "a breeze's slope variance");
    require(std::abs(total_variance(gale) - 0.35 * (0.003 + 0.00512 * 12.0)) < 1.0e-5, "a gale's slope variance");
    require(flat.gain == 0.0f, "no height, no waves");

    // The band integral the gain is calibrated by is the variance of the
    // lattice of frequencies the GPU draws, within 4%.
    for (const double wind : {2.0, 5.0, 12.0}) {
        for (const WaterWaveShape& shape : kWaterWaveShapes) {
            const double integral = renderer::frame::water_wave_band_variance(shape, wind);
            const double lattice = lattice_variance(shape, wind);
            require(integral > 0.0 && std::abs(lattice / integral - 1.0) < 0.04, "the band integral is the lattice's variance");
        }
    }

    // A place lies at the same point of each tile, still or falling, whichever
    // camera's origin the shifts are given from.
    const WaterWaves near_camera = renderer::frame::make_water_waves(1234.5, 5.0f, 0.4f, 1.0f, 100.0, 100.0);
    const WaterWaves far_camera = renderer::frame::make_water_waves(1234.5, 5.0f, 0.4f, 1.0f, 1940.0, -770.0);
    require(near_camera.origin[0] != far_camera.origin[0], "the cameras have different origins");
    for (std::uint32_t c = 0; c < kWaterWaveCascades; ++c) {
        const WaterWaveShape& shape = kWaterWaveShapes[c];
        for (int axis = 0; axis < 2; ++axis) {
            for (int fall = 0; fall < 2; ++fall) {
                const auto place = [&](const WaterWaves& waves) {
                    return in_tile(130.0 - waves.origin[0], 125.0 - waves.origin[1], shape, axis)
                        + waves.shifts[c][2 * fall + axis];
                };
                require(apart(place(near_camera), place(far_camera), shape.tile) < 1.0e-3,
                    "a place's point in a tile is any camera's");
            }
        }
    }

    // Falling water's waves run down at the fall's speed: a tenth of a second
    // on, the longest tile's (unturned) frame is 0.443 m further down.
    const WaterWaves later = renderer::frame::make_water_waves(1234.6, 5.0f, 0.4f, 1.0f, 100.0, 100.0);
    require(apart(later.shifts[0][3] - near_camera.shifts[0][3], renderer::frame::kWaterFallSpeed * 0.1, kWaterWaveShapes[0].tile) < 1.0e-3,
        "falling water's waves run down at the fall's speed");

    // The clock's whole seconds and fraction make it up, and wrap with its hour.
    const WaterWaves wrapped = renderer::frame::make_water_waves(3600.0 * 5.0 + 1801.25, 5.0f, 0.4f, 1.0f, 0.0, 0.0);
    require(wrapped.whole_seconds == 1801u && std::abs(wrapped.second_fraction - 0.25f) < 1.0e-4f
            && std::abs(wrapped.clock - 1801.25f) < 1.0e-3f,
        "the clock's seconds wrap with its hour");
    return 0;
}
