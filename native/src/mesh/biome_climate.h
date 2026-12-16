#pragma once

#include <array>
#include <cstdint>

// Biome climate exactly as Minecraft 26.4 computes it: the noises its
// temperatures and tints read, and where its rain turns to snow.

namespace renderer::mesh {

class LegacyRandom;

// net.minecraft.world.level.levelgen.synth.SimplexNoise built as
// new SimplexNoise(random, true): its permutation drawn from `random`, which
// it advances as vanilla's constructor does.
class SimplexNoise {
public:
    explicit SimplexNoise(LegacyRandom& random) noexcept;
    // SimplexNoise.get(double, double), returning float.
    float get(double x, double y) const noexcept;

private:
    std::array<std::uint8_t, 256> perms_{};
    double offset_x_ = 0.0;
    double offset_y_ = 0.0;
};

// Biome.BIOME_INFO_NOISE: new SimplexNoise(new WorldgenRandom(new
// LegacyRandomSource(2345L)), true).
const SimplexNoise& biome_info_noise() noexcept;
// Biome.TEMPERATURE_NOISE, the same from seed 1234.
const SimplexNoise& temperature_noise() noexcept;
// Biome.FROZEN_TEMPERATURE_NOISE.get(x, y): NoiseStack of three SimplexNoise
// drawn in turn from one WorldgenRandom(LegacyRandomSource(3456L)), at
// frequencies 1, 0.5 and 0.25 with amplitudes 1/7, 2/7 and 4/7.
float frozen_temperature_noise(double x, double y) noexcept;

// One biome's climate (R2BiomeColor).
struct BiomeClimate {
    bool precipitation = false;  // Biome.hasPrecipitation()
    bool frozen = false;         // TemperatureModifier.FROZEN
    float temperature = 0.8f;    // Biome.getBaseTemperature()
    float downfall = 0.4f;
};

// The lowest block y of column (x, z) at which the biome's precipitation is
// snow (Biome.getPrecipitationAt with the level's sea level): from there up
// it snows, below it rains. kSnowEverywhere when it snows at every height,
// kSnowNowhere when it snows at none below the highest y a record holds.
// Only for a biome with precipitation.
inline constexpr int kSnowEverywhere = -8192;
inline constexpr int kSnowNowhere = 8191;
int lowest_snow_y(const BiomeClimate& biome, int x, int z, int sea_level) noexcept;

// A block column's precipitation record, as the precipitation map holds it
// (frame/world_rt_weather.h, shaders/world_rt_weather.glsl): bits 0-11 the
// height rain falls to (Level.getHeight(MOTION_BLOCKING)) + 2048, bits 12-25
// the lowest y snow falls at + 8192, bits 26-27 what falls there.
inline constexpr std::uint32_t kPrecipitationUnknown = 0;  // no column, or no fact
inline constexpr std::uint32_t kPrecipitationFalls = 1;    // rain below that y, snow from it
inline constexpr std::uint32_t kPrecipitationDry = 2;      // a biome without precipitation
inline constexpr std::uint32_t precipitation_record(
    const int height, const int lowest_snow, const std::uint32_t kind) noexcept {
    const auto clamp = [](const int value, const int low, const int high) {
        return value < low ? low : (value > high ? high : value);
    };
    return static_cast<std::uint32_t>(clamp(height, -2048, 2047) + 2048)
        | (static_cast<std::uint32_t>(clamp(lowest_snow, kSnowEverywhere, kSnowNowhere) + 8192) << 12)
        | (kind << 26);
}

// The cover of a run of block columns' records, as the precipitation map
// holds it after its records for each 4 x 4 cell of a chunk and for the
// chunk (frame/world_rt_weather.h, shaders/world_rt_weather.glsl), which a
// ray far from the camera reads:
//   v[0]: of all the run's columns, the share (of 255) that rain or snow
//         falls on (bits 0-7), that whose biome lets none fall (8-15), that
//         snow falls on at every height (16-23), and that whose snow starts
//         at a height (24-31);
//   v[1]: the lowest and highest y those snow lines start at (int16 each,
//         low bits first);
//   v[2]: the lowest and highest height rain falls to over its known
//         columns (int16 each; low past high where none is known);
//   v[3]: 0 for a cell; the chunk's tag for the chunk (the map's).
struct PrecipitationCover {
    std::uint32_t v[4]{};
};

// The cover of the `width` x `depth` columns of a chunk's records (index
// (z << 4) | x) from (x, z).
PrecipitationCover precipitation_cover(
    const std::uint32_t* records, int x, int z, int width, int depth) noexcept;

}  // namespace renderer::mesh
