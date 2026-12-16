#include "biome_climate.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace renderer::mesh {

// net.minecraft.world.level.levelgen.LegacyRandomSource (26.4): the
// java.util.Random LCG. setSeed: (seed ^ 0x5DEECE66D) & (2^48 - 1);
// next(bits): seed = (seed * 0x5DEECE66D + 0xB) & (2^48 - 1), return
// (int)(seed >> (48 - bits)). WorldgenRandom(LegacyRandomSource) forwards
// next(bits) to the wrapped source, so its draws are the wrapped source's.
class LegacyRandom {
public:
    explicit LegacyRandom(std::int64_t seed) noexcept
        : seed_((static_cast<std::uint64_t>(seed) ^ kMultiplier) & kMask) {}

    std::int32_t next(int bits) noexcept {
        seed_ = (seed_ * kMultiplier + kIncrement) & kMask;
        return static_cast<std::int32_t>(static_cast<std::uint32_t>(seed_ >> (48 - bits)));
    }

    // BitRandomSource.nextInt(int bound).
    std::int32_t next_int(std::int32_t bound) noexcept {
        if ((bound & (bound - 1)) == 0) {
            return static_cast<std::int32_t>(
                (static_cast<std::int64_t>(bound) * next(31)) >> 31);
        }
        for (;;) {
            const std::int32_t bits = next(31);
            const std::int32_t value = bits % bound;
            // Java int overflow of bits - value + (bound - 1) rejects the draw.
            if (static_cast<std::int64_t>(bits) - value + (bound - 1)
                <= std::numeric_limits<std::int32_t>::max()) {
                return value;
            }
        }
    }

    // BitRandomSource.nextDouble(): ((long)next(26) << 27) + next(27), times
    // 1.1102230246251565E-16 (2^-53).
    double next_double() noexcept {
        const std::int64_t high = next(26);
        const std::int64_t low = next(27);
        return static_cast<double>((high << 27) + low) * 1.1102230246251565E-16;
    }

private:
    static constexpr std::uint64_t kMultiplier = 0x5DEECE66DULL;
    static constexpr std::uint64_t kIncrement = 0xBULL;
    static constexpr std::uint64_t kMask = (std::uint64_t{1} << 48) - 1u;
    std::uint64_t seed_ = 0;
};

namespace {

// GradientNoise.GRADIENT entries 0..11 (SimplexNoise reduces the index mod 12).
constexpr int kGradient[12][3] = {
    {1, 1, 0}, {-1, 1, 0}, {1, -1, 0}, {-1, -1, 0},
    {1, 0, 1}, {-1, 0, 1}, {1, 0, -1}, {-1, 0, -1},
    {0, 1, 1}, {0, -1, 1}, {0, 1, -1}, {0, -1, -1}};

// SimplexNoise.getCornerNoise3D(index, x, y, z, base).
double corner_noise(int index, double x, double y, double z, double base) noexcept {
    double t = base - x * x - y * y - z * z;
    if (t < 0.0) {
        return 0.0;
    }
    t *= t;
    const int* gradient = kGradient[index];
    const double dot = static_cast<double>(gradient[0]) * x
        + static_cast<double>(gradient[1]) * y
        + static_cast<double>(gradient[2]) * z;
    return t * t * dot;
}

// Mth.floor(double).
int floor_to_int(double value) noexcept {
    const int truncated = static_cast<int>(value);
    return value < static_cast<double>(truncated) ? truncated - 1 : truncated;
}

}  // namespace

// GradientNoise(RandomSource, double scale) with scale 0.0 (SimplexNoise's
// boolean constructor): offsets are nextDouble() * scale, drawn even when
// the scale is zero, then perms[i] = i and for i in 0..255
// j = nextInt(256 - i) swaps perms[i] and perms[i + j].
SimplexNoise::SimplexNoise(LegacyRandom& random) noexcept {
    offset_x_ = random.next_double() * 0.0;
    offset_y_ = random.next_double() * 0.0;
    (void)random.next_double();  // offsetZ, unused by the 2D lookup
    for (int i = 0; i < 256; ++i) {
        perms_[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(i);
    }
    for (int i = 0; i < 256; ++i) {
        const int j = random.next_int(256 - i);
        std::swap(perms_[static_cast<std::size_t>(i)], perms_[static_cast<std::size_t>(i + j)]);
    }
}

// SimplexNoise.get(double, double) (26.4), Gustavson's 2D simplex noise with
// F2 = 0.5 * (sqrt(3) - 1), G2 = (3 - sqrt(3)) / 6, corner radius^2 0.5 and
// output scale 70; operations in the bytecode's order.
float SimplexNoise::get(double x, double y) const noexcept {
    static const double kSqrt3 = std::sqrt(3.0);
    static const double kF2 = 0.5 * (kSqrt3 - 1.0);
    static const double kG2 = (3.0 - kSqrt3) / 6.0;
    const auto permute = [this](int value) noexcept {
        return static_cast<int>(perms_[static_cast<std::size_t>(value & 255)]);
    };
    const double xx = x + offset_x_;
    const double yy = y + offset_y_;
    const double s = (xx + yy) * kF2;
    const int i = floor_to_int(xx + s);
    const int j = floor_to_int(yy + s);
    const double t = static_cast<double>(i + j) * kG2;
    const double x0 = xx - (static_cast<double>(i) - t);
    const double y0 = yy - (static_cast<double>(j) - t);
    const int i1 = x0 > y0 ? 1 : 0;
    const int j1 = x0 > y0 ? 0 : 1;
    const double x1 = x0 - static_cast<double>(i1) + kG2;
    const double y1 = y0 - static_cast<double>(j1) + kG2;
    const double x2 = x0 - 1.0 + 2.0 * kG2;
    const double y2 = y0 - 1.0 + 2.0 * kG2;
    const int ii = i & 255;
    const int jj = j & 255;
    const int gi0 = permute(ii + permute(jj)) % 12;
    const int gi1 = permute(ii + i1 + permute(jj + j1)) % 12;
    const int gi2 = permute(ii + 1 + permute(jj + 1)) % 12;
    const double n0 = corner_noise(gi0, x0, y0, 0.0, 0.5);
    const double n1 = corner_noise(gi1, x1, y1, 0.0, 0.5);
    const double n2 = corner_noise(gi2, x2, y2, 0.0, 0.5);
    return static_cast<float>(70.0 * (n0 + n1 + n2));
}

const SimplexNoise& biome_info_noise() noexcept {
    static LegacyRandom random(2345);
    static const SimplexNoise noise(random);
    return noise;
}

const SimplexNoise& temperature_noise() noexcept {
    static LegacyRandom random(1234);
    static const SimplexNoise noise(random);
    return noise;
}

namespace {

struct FrozenNoise {
    LegacyRandom random{3456};
    SimplexNoise layers[3]{SimplexNoise(random), SimplexNoise(random), SimplexNoise(random)};
};

}  // namespace

// NoiseStack.get(x, y): float value = 0; per layer, value += amplitude *
// noise.get(x * frequency, y * frequency), the product in float.
float frozen_temperature_noise(const double x, const double y) noexcept {
    static const FrozenNoise noise;
    constexpr double kFrequency[3] = {1.0, 0.5, 0.25};
    constexpr float kAmplitude[3] = {0.14285715f, 0.2857143f, 0.5714286f};
    float value = 0.0f;
    for (int layer = 0; layer < 3; ++layer) {
        value += kAmplitude[layer] * noise.layers[layer].get(x * kFrequency[layer], y * kFrequency[layer]);
    }
    return value;
}

namespace {

// Biome.TemperatureModifier.modifyTemperature (26.4): FROZEN keeps the base
// temperature but over the patches of open water its noises pick, 0.2.
float modified_temperature(const BiomeClimate& biome, const int x, const int z) noexcept {
    if (!biome.frozen) {
        return biome.temperature;
    }
    const double large =
        static_cast<double>(frozen_temperature_noise(static_cast<double>(x) * 0.05, static_cast<double>(z) * 0.05)
            * 7.0f);
    const double edge =
        static_cast<double>(biome_info_noise().get(static_cast<double>(x) * 0.2, static_cast<double>(z) * 0.2));
    if (large + edge < 0.3) {
        const double small = static_cast<double>(
            biome_info_noise().get(static_cast<double>(x) * 0.09, static_cast<double>(z) * 0.09));
        if (small < 0.8) {
            return 0.2f;
        }
    }
    return biome.temperature;
}

}  // namespace

// Biome.getHeightAdjustedTemperature (26.4), in float as Java evaluates it:
// above the snow level, seaLevel + 17, the air cools by 0.05 per 40 blocks,
// offset by TEMPERATURE_NOISE.get(x / 8, z / 8) * 8 blocks; at and below it
// the temperature is the modified one. Biome.warmEnoughToRain: 0.15 and up
// rains, below it snows. The cooling never turns back, so from the lowest
// snowing y up it snows. A biome below 0.15 snows at every height: vanilla's
// cold biomes are at 0.05 and below, which the 8 blocks of noise above the
// snow level cannot warm past 0.15.
int lowest_snow_y(const BiomeClimate& biome, const int x, const int z, const int sea_level) noexcept {
    const float adjusted = modified_temperature(biome, x, z);
    if (!std::isfinite(adjusted) || sea_level < -4096 || sea_level > 4096) {
        return kSnowNowhere;
    }
    if (adjusted < 0.15f) {
        return kSnowEverywhere;
    }
    const int snow_level = sea_level + 17;
    const float v = temperature_noise().get(
                        static_cast<double>(static_cast<float>(x) / 8.0f),
                        static_cast<double>(static_cast<float>(z) / 8.0f))
        * 8.0f;
    const auto cold = [&](const int y) {
        const float cooled = (v + static_cast<float>(y) - static_cast<float>(snow_level)) * 0.05f / 40.0f;
        return adjusted - cooled < 0.15f;
    };
    // The temperature reaches 0.15 near y = snow level + 800 (t - 0.15) - v;
    // the float steps settle the exact block.
    const double estimate = static_cast<double>(snow_level) + 800.0 * (static_cast<double>(adjusted) - 0.15)
        - static_cast<double>(v);
    int y = static_cast<int>(std::clamp(
        std::floor(estimate), static_cast<double>(snow_level + 1), static_cast<double>(kSnowNowhere)));
    while (y > snow_level + 1 && cold(y - 1)) {
        --y;
    }
    while (y < kSnowNowhere && !cold(y)) {
        ++y;
    }
    return cold(y) ? y : kSnowNowhere;
}

PrecipitationCover precipitation_cover(
    const std::uint32_t* const records, const int x, const int z, const int width, const int depth) noexcept {
    int falls = 0;
    int dry = 0;
    int everywhere = 0;
    int lined = 0;
    int line_low = kSnowNowhere;
    int line_high = kSnowEverywhere;
    int height_low = 32767;
    int height_high = -32768;
    for (int dz = 0; dz < depth; ++dz) {
        for (int dx = 0; dx < width; ++dx) {
            const std::uint32_t record = records[((z + dz) << 4) | (x + dx)];
            const std::uint32_t kind = record >> 26;
            if (kind == kPrecipitationUnknown) {
                continue;
            }
            const int height = static_cast<int>(record & 4095u) - 2048;
            height_low = std::min(height_low, height);
            height_high = std::max(height_high, height);
            if (kind == kPrecipitationDry) {
                ++dry;
                continue;
            }
            ++falls;
            const int snow = static_cast<int>((record >> 12) & 16383u) - 8192;
            if (snow <= kSnowEverywhere) {
                ++everywhere;
            } else if (snow < kSnowNowhere) {
                ++lined;
                line_low = std::min(line_low, snow);
                line_high = std::max(line_high, snow);
            }
        }
    }
    const int columns = width * depth;
    const auto share = [columns](const int count) {
        return static_cast<std::uint32_t>((255 * count + columns / 2) / columns);
    };
    const auto pair = [](const int low, const int high) {
        const auto pack = [](const int value) {
            return static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(
                std::clamp(value, -32768, 32767))));
        };
        return pack(low) | (pack(high) << 16);
    };
    PrecipitationCover cover;
    cover.v[0] = share(falls) | (share(dry) << 8) | (share(everywhere) << 16) | (share(lined) << 24);
    cover.v[1] = pair(line_low, line_high);
    cover.v[2] = pair(height_low, height_high);
    return cover;
}

}  // namespace renderer::mesh
