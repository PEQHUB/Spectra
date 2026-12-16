#pragma once

#include <array>
#include <cstdint>

namespace renderer::frame {

// The water's waves: a wind sea made as the sea is, the FFT of its spectrum
// (Tessendorf 2001, "Simulating Ocean Water"), over kWaterWaveCascades
// periodic tiles, each a band of wavelengths, remade on the GPU every frame
// (rtxpt/water_wave_field.h, shaders/rtxpt/minecraft_water_waves.hlsl) from
// what this gives it: the wind, the weather's clock and the gain that sets
// the slopes' variance. The shading reads the tiles' slopes by each hit's
// footprint (shaders/rtxpt/minecraft_water.hlsli, WaterWaveSlope) and the
// water surface's mesh the longest tile's heights
// (shaders/rtxpt/minecraft_water_surface.hlsl), so what a ray sees and what it
// meets agree. A sum of 64 sines, the field before, interfered into contour
// rings and blobby glitter, too few waves for a wind sea's directions (owner,
// 11-26: "pattern, no fluidity, and no life"); the offline lab compares the
// two (tools/water-lab-spectral.py).
//
// Each cascade: its tile (m), the shortest and longest wavelengths of its
// band (m; 0 for none), how far its tile is turned from the world's axes
// (radians), how much faster than the deep-water relation it turns, and the
// gusts' channel that scales its waves (0 none; minecraft_water_waves.hlsl,
// GustField). The swell and wind sea from 3 m; the chop to 35 cm; the ripples
// to 4 cm in two tiles of other sizes and turns, so that neither's repeat
// shows. A single tile of 4.3 m for the ripples, tried before 11-24, repeated
// as a pattern. The longer waves turn 1.4 times as fast as the relation: true
// to a lake, they read as slow on a screen (owner, 11-24: "not fast
// enough"); the ripples at that pace changed every frame, a twinkle.
struct WaterWaveShape {
    double tile;
    double shortest;
    double longest;
    double turn;
    double time_scale;
    std::uint32_t gusts;
};
inline constexpr std::uint32_t kWaterWaveCascades = 4;
inline constexpr std::array<WaterWaveShape, kWaterWaveCascades> kWaterWaveShapes{{
    {200.0, 3.0, 0.0, 0.0, 1.4, 0},
    {24.3, 0.35, 3.0, 0.0, 1.4, 1},
    {6.1, 0.04, 0.35, 0.3, 1.0, 2},
    {4.4, 0.04, 0.35, -0.5, 1.0, 2},
}};
// Each tile's frequencies along a side (shaders/rtxpt/minecraft_water_waves.h,
// WATER_WAVE_SIZE).
inline constexpr std::uint32_t kWaterWaveSize = 512;
// The gusts' tile (m): their patches repeat no nearer.
inline constexpr double kWaterGustTile = 512.0;
// The speed (m/s) the gusts' patches drift downwind at.
inline constexpr double kWaterGustDrift = 0.6;
// The speed (m/s) at which falling water's surface carries its waves down:
// that of water fallen a block from rest, sqrt(2 g h), g = 9.81 m/s^2 and
// h = 1 m (shaders/rtxpt/minecraft_water.hlsli, FallingWaterNormal).
inline constexpr double kWaterFallSpeed = 4.43;

struct WaterWaves {
    // The point (m, east and south) the shading takes places from: the
    // camera's, snapped to 64 m, so a place within a few kilometres is a
    // small step from it in single precision.
    float origin[2]{};
    // The weather's clock (s) within its hour, which the waves repeat in and
    // the rivers' flow, the rain's rings and the falls' carry follow; its
    // whole seconds and their fraction, which the GPU takes the waves'
    // phases from exactly.
    float clock = 0.0f;
    std::uint32_t whole_seconds = 0;
    float second_fraction = 0.0f;
    // The wind at 10 m (m/s, 1 to 22) and the heading it blows toward
    // (radians from east toward south).
    float wind = 1.0f;
    float heading = 0.0f;
    // The gain on the spectrum's amplitudes that gives the waves their slope
    // variance; 0 for no waves.
    float gain = 0.0f;
    // Per cascade, where the origin lies in its turned tile (m, its axes),
    // and where a falling face's frame's origin lies, carried down by the
    // fall since the clock's hour began.
    float shifts[kWaterWaveCascades][4]{};
};

// The waves for a frame: the weather's clock (s), the wind at 10 m (m/s) and
// the heading it blows toward (radians from east toward south), the height
// the settings give them (1 is the default, 0 none), and the camera (m).
WaterWaves make_water_waves(double seconds, float wind, float heading, float height, double camera_x,
    double camera_z) noexcept;

// The wind sea's curvature spectrum B(k) at wavenumber k (rad/m) under a wind
// (m/s), dimensionless: the GPU's own (minecraft_water_waves.hlsl,
// WaveCurvature).
double water_wave_curvature(double k, double wind) noexcept;

// The slope variance (both axes, dimensionless) a cascade's band holds under
// a wind (m/s) at a gain of 1: twice the integral of k^2 S(k) over the band's
// window squared, S the spectrum over the plane, the spreading integrating to
// 1 over the circle, from the tile's longest wave to its Nyquist wavenumber.
double water_wave_band_variance(const WaterWaveShape& shape, double wind) noexcept;

}  // namespace renderer::frame
