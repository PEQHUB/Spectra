#include "texture_mips.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace renderer::texture {
namespace {

// IEC 61966-2-1 (sRGB) transfer functions.
float linear_from_srgb(const float value) {
    return value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

float srgb_from_linear(const float value) {
    return value <= 0.0031308f ? value * 12.92f : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
}

std::uint8_t unorm8(const float value) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(value * 255.0f), 0L, 255L));
}

std::uint32_t level_size(const std::uint32_t size, const std::uint32_t level) {
    return std::max<std::uint32_t>(1u, size >> level);
}

// The part of the source texel [i, i + 1) that the destination span
// [lo, hi) covers, in source texels.
float overlap(const std::uint32_t i, const double lo, const double hi) {
    return static_cast<float>(std::max(
        0.0, std::min(static_cast<double>(i) + 1.0, hi) - std::max(static_cast<double>(i), lo)));
}

// Each level's texels hold sums over the level-0 texels they cover, built
// from the level above: a texel takes each texel of the level above in
// proportion to the area of it that its span covers, so every level holds
// the whole image once (a 5-texel row halves into spans of 2.5 texels, the
// middle texel half in each).
template <typename Sums>
std::vector<std::vector<Sums>> sum_levels(
    std::vector<Sums> level0, const std::uint32_t width, const std::uint32_t height) {
    const std::uint32_t levels = mip_level_count(width, height);
    std::vector<std::vector<Sums>> out;
    out.reserve(levels);
    out.push_back(std::move(level0));
    for (std::uint32_t level = 1; level < levels; ++level) {
        const std::uint32_t sw = level_size(width, level - 1);
        const std::uint32_t sh = level_size(height, level - 1);
        const std::uint32_t dw = level_size(width, level);
        const std::uint32_t dh = level_size(height, level);
        const std::vector<Sums>& source = out.back();
        std::vector<Sums> sums(static_cast<std::size_t>(dw) * dh);
        const double x_scale = static_cast<double>(sw) / dw;
        const double y_scale = static_cast<double>(sh) / dh;
        for (std::uint32_t y = 0; y < dh; ++y) {
            const double ylo = y * y_scale;
            const double yhi = (y + 1u) * y_scale;
            const std::uint32_t y0 = static_cast<std::uint32_t>(ylo);
            const std::uint32_t y1 = std::min(sh, static_cast<std::uint32_t>(std::ceil(yhi)));
            for (std::uint32_t x = 0; x < dw; ++x) {
                const double xlo = x * x_scale;
                const double xhi = (x + 1u) * x_scale;
                const std::uint32_t x0 = static_cast<std::uint32_t>(xlo);
                const std::uint32_t x1 = std::min(sw, static_cast<std::uint32_t>(std::ceil(xhi)));
                Sums& sum = sums[static_cast<std::size_t>(y) * dw + x];
                for (std::uint32_t sy = y0; sy < y1; ++sy) {
                    const float wy = overlap(sy, ylo, yhi);
                    for (std::uint32_t sx = x0; sx < x1; ++sx) {
                        const float weight = wy * overlap(sx, xlo, xhi);
                        if (weight > 0.0f) {
                            sum.add(source[static_cast<std::size_t>(sy) * sw + sx], weight);
                        }
                    }
                }
            }
        }
        out.push_back(std::move(sums));
    }
    return out;
}

struct ColourSums {
    float premultiplied[3]{};
    float alpha = 0.0f;
    float count = 0.0f;
    void add(const ColourSums& other, const float weight) {
        for (int c = 0; c < 3; ++c) {
            premultiplied[c] += other.premultiplied[c] * weight;
        }
        alpha += other.alpha * weight;
        count += other.count * weight;
    }
};

struct NormalSums {
    float normal[3]{};
    float ao = 0.0f;
    float height = 0.0f;
    float count = 0.0f;
    void add(const NormalSums& other, const float weight) {
        for (int c = 0; c < 3; ++c) {
            normal[c] += other.normal[c] * weight;
        }
        ao += other.ao * weight;
        height += other.height * weight;
        count += other.count * weight;
    }
};

constexpr int kMetalCodes = 26;  // 230-255

struct SpecularSums {
    float alpha_squared = 0.0f;
    float count = 0.0f;
    // G: dielectric F0 (0-229) and the count of each metal code.
    float dielectric_count = 0.0f;
    float dielectric_f0 = 0.0f;
    std::array<float, kMetalCodes> metal_count{};
    // B: porosity (0-64) and subsurface (65-255), within their classes.
    float porosity_count = 0.0f;
    float porosity = 0.0f;
    float subsurface_count = 0.0f;
    float subsurface = 0.0f;
    // A: emission with 255 as 0, and how many texels emit nothing at all.
    float emission = 0.0f;
    float dark_count = 0.0f;
    void add(const SpecularSums& other, const float weight) {
        alpha_squared += other.alpha_squared * weight;
        count += other.count * weight;
        dielectric_count += other.dielectric_count * weight;
        dielectric_f0 += other.dielectric_f0 * weight;
        for (int code = 0; code < kMetalCodes; ++code) {
            metal_count[static_cast<std::size_t>(code)] +=
                other.metal_count[static_cast<std::size_t>(code)] * weight;
        }
        porosity_count += other.porosity_count * weight;
        porosity += other.porosity * weight;
        subsurface_count += other.subsurface_count * weight;
        subsurface += other.subsurface * weight;
        emission += other.emission * weight;
        dark_count += other.dark_count * weight;
    }
};

}  // namespace

std::uint32_t mip_level_count(const std::uint32_t width, const std::uint32_t height) {
    std::uint32_t levels = 1;
    for (std::uint32_t size = std::max(width, height); size > 1; size >>= 1u) {
        ++levels;
    }
    return levels;
}

MipChain build_colour_mips(Rgba8Image level0) {
    MipChain chain;
    if (level0.width == 0 || level0.height == 0) {
        return chain;
    }
    const std::size_t texels = static_cast<std::size_t>(level0.width) * level0.height;
    std::vector<ColourSums> sums(texels);
    for (std::size_t i = 0; i < texels; ++i) {
        const std::uint8_t* const rgba = level0.texels.data() + i * 4u;
        const float alpha = static_cast<float>(rgba[3]) / 255.0f;
        for (int c = 0; c < 3; ++c) {
            sums[i].premultiplied[c] = linear_from_srgb(static_cast<float>(rgba[c]) / 255.0f) * alpha;
        }
        sums[i].alpha = alpha;
        sums[i].count = 1.0f;
    }
    const auto levels = sum_levels(std::move(sums), level0.width, level0.height);
    const std::uint32_t width = level0.width;
    const std::uint32_t height = level0.height;
    // Each texel's colour, linear and straight. A texel no visible texel
    // covers takes its texel's in the next level, coarsest first (pull-push),
    // and so the colour around it: the filtering across a cut-out's edge
    // blends that colour in, not the black a clear texel holds.
    std::vector<std::vector<std::array<float, 3>>> colours(levels.size());
    for (std::size_t level = levels.size(); level-- > 0;) {
        const std::uint32_t w = level_size(width, static_cast<std::uint32_t>(level));
        const std::uint32_t h = level_size(height, static_cast<std::uint32_t>(level));
        const bool coarser = level + 1 < levels.size();
        const std::uint32_t cw = coarser ? level_size(width, static_cast<std::uint32_t>(level + 1)) : 1u;
        const std::uint32_t ch = coarser ? level_size(height, static_cast<std::uint32_t>(level + 1)) : 1u;
        colours[level].resize(levels[level].size());
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * w + x;
                const ColourSums& sum = levels[level][i];
                std::array<float, 3>& colour = colours[level][i];
                if (sum.alpha > 0.0f) {
                    for (int c = 0; c < 3; ++c) {
                        colour[c] = std::clamp(sum.premultiplied[c] / sum.alpha, 0.0f, 1.0f);
                    }
                } else if (coarser) {
                    colour = colours[level + 1][static_cast<std::size_t>(y * ch / h) * cw + x * cw / w];
                } else {
                    colour = {0.0f, 0.0f, 0.0f};
                }
            }
        }
    }
    for (std::size_t i = 0; i < levels[0].size(); ++i) {
        std::uint8_t* const rgba = level0.texels.data() + i * 4u;
        if (rgba[3] == 0) {
            for (int c = 0; c < 3; ++c) {
                rgba[c] = unorm8(srgb_from_linear(colours[0][i][c]));
            }
        }
    }
    chain.reserve(levels.size());
    chain.push_back(std::move(level0));
    for (std::size_t level = 1; level < levels.size(); ++level) {
        Rgba8Image image;
        image.width = level_size(width, static_cast<std::uint32_t>(level));
        image.height = level_size(height, static_cast<std::uint32_t>(level));
        image.texels.resize(levels[level].size() * 4u);
        for (std::size_t i = 0; i < levels[level].size(); ++i) {
            const ColourSums& sum = levels[level][i];
            std::uint8_t* const rgba = image.texels.data() + i * 4u;
            for (int c = 0; c < 3; ++c) {
                rgba[c] = unorm8(srgb_from_linear(colours[level][i][c]));
            }
            rgba[3] = unorm8(sum.alpha / sum.count);
        }
        chain.push_back(std::move(image));
    }
    return chain;
}

MaterialMipChains build_material_mips(Rgba8Image normal0, Rgba8Image specular0) {
    MaterialMipChains out;
    std::vector<std::vector<NormalSums>> normal_levels;
    if (normal0.width > 0 && normal0.height > 0) {
        const std::size_t texels = static_cast<std::size_t>(normal0.width) * normal0.height;
        std::vector<NormalSums> sums(texels);
        for (std::size_t i = 0; i < texels; ++i) {
            const std::uint8_t* const rgba = normal0.texels.data() + i * 4u;
            NormalSums& sum = sums[i];
            float x = 0.0f;
            float y = 0.0f;
            if (rgba[0] != 0 || rgba[1] != 0) {
                x = static_cast<float>(rgba[0]) / 255.0f * 2.0f - 1.0f;
                y = static_cast<float>(rgba[1]) / 255.0f * 2.0f - 1.0f;
                const float length_squared = x * x + y * y;
                if (length_squared > 1.0f) {
                    const float scale = 1.0f / std::sqrt(length_squared);
                    x *= scale;
                    y *= scale;
                }
            }
            sum.normal[0] = x;
            sum.normal[1] = y;
            sum.normal[2] = std::sqrt(std::max(0.0f, 1.0f - x * x - y * y));
            sum.ao = static_cast<float>(rgba[2]) / 255.0f;
            sum.height = static_cast<float>(rgba[3]) / 255.0f;
            sum.count = 1.0f;
        }
        normal_levels = sum_levels(std::move(sums), normal0.width, normal0.height);
        const std::uint32_t width = normal0.width;
        const std::uint32_t height = normal0.height;
        out.normal.push_back(std::move(normal0));
        for (std::size_t level = 1; level < normal_levels.size(); ++level) {
            Rgba8Image image;
            image.width = level_size(width, static_cast<std::uint32_t>(level));
            image.height = level_size(height, static_cast<std::uint32_t>(level));
            image.texels.resize(normal_levels[level].size() * 4u);
            for (std::size_t i = 0; i < normal_levels[level].size(); ++i) {
                const NormalSums& sum = normal_levels[level][i];
                float n[3] = {sum.normal[0], sum.normal[1], sum.normal[2]};
                const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if (length > 1.0e-6f) {
                    for (float& component : n) {
                        component /= length;
                    }
                } else {
                    n[0] = n[1] = 0.0f;
                }
                std::uint8_t* const rgba = image.texels.data() + i * 4u;
                rgba[0] = unorm8(n[0] * 0.5f + 0.5f);
                rgba[1] = unorm8(n[1] * 0.5f + 0.5f);
                rgba[2] = unorm8(sum.ao / sum.count);
                rgba[3] = unorm8(sum.height / sum.count);
            }
            out.normal.push_back(std::move(image));
        }
    }

    if (specular0.width == 0 || specular0.height == 0) {
        return out;
    }
    const bool fold = !normal_levels.empty() && out.normal.front().width == specular0.width
        && out.normal.front().height == specular0.height;
    const std::size_t texels = static_cast<std::size_t>(specular0.width) * specular0.height;
    std::vector<SpecularSums> sums(texels);
    for (std::size_t i = 0; i < texels; ++i) {
        const std::uint8_t* const rgba = specular0.texels.data() + i * 4u;
        SpecularSums& sum = sums[i];
        const float roughness = 1.0f - static_cast<float>(rgba[0]) / 255.0f;
        const float alpha = roughness * roughness;
        sum.alpha_squared = alpha * alpha;
        sum.count = 1.0f;
        if (rgba[1] < 230) {
            sum.dielectric_count = 1.0f;
            // Code 0 gives no reflectance, which the shaders read as 0.04
            // (world_rt_material.glsl, pbrSpecularF0); the level averages it
            // as that.
            sum.dielectric_f0 = rgba[1] == 0 ? 0.04f * 255.0f : static_cast<float>(rgba[1]);
        } else {
            sum.metal_count[static_cast<std::size_t>(rgba[1] - 230)] = 1.0f;
        }
        if (rgba[2] <= 64) {
            sum.porosity_count = 1.0f;
            sum.porosity = static_cast<float>(rgba[2]);
        } else {
            sum.subsurface_count = 1.0f;
            sum.subsurface = static_cast<float>(rgba[2]);
        }
        sum.emission = rgba[3] == 255 ? 0.0f : static_cast<float>(rgba[3]);
        sum.dark_count = rgba[3] == 255 ? 1.0f : 0.0f;
    }
    const auto levels = sum_levels(std::move(sums), specular0.width, specular0.height);
    const std::uint32_t width = specular0.width;
    const std::uint32_t height = specular0.height;
    out.specular.push_back(std::move(specular0));
    for (std::size_t level = 1; level < levels.size(); ++level) {
        Rgba8Image image;
        image.width = level_size(width, static_cast<std::uint32_t>(level));
        image.height = level_size(height, static_cast<std::uint32_t>(level));
        image.texels.resize(levels[level].size() * 4u);
        for (std::size_t i = 0; i < levels[level].size(); ++i) {
            const SpecularSums& sum = levels[level][i];
            float alpha_squared = sum.alpha_squared / sum.count;
            if (fold) {
                const NormalSums& normal = normal_levels[level][i];
                const float r = std::min(
                    std::sqrt(normal.normal[0] * normal.normal[0] + normal.normal[1] * normal.normal[1]
                        + normal.normal[2] * normal.normal[2]) / normal.count,
                    1.0f);
                if (r < 1.0f - 1.0e-6f) {
                    const float kappa = (3.0f * r - r * r * r) / (1.0f - r * r);
                    alpha_squared = kappa > 0.0f ? alpha_squared + 2.0f / kappa : 1.0f;
                }
            }
            const float alpha = std::sqrt(std::min(alpha_squared, 1.0f));
            std::uint8_t* const rgba = image.texels.data() + i * 4u;
            rgba[0] = unorm8(1.0f - std::sqrt(alpha));
            int metal = -1;
            float most = sum.dielectric_count;
            for (int code = 0; code < kMetalCodes; ++code) {
                if (sum.metal_count[static_cast<std::size_t>(code)] > most) {
                    most = sum.metal_count[static_cast<std::size_t>(code)];
                    metal = code;
                }
            }
            rgba[1] = metal >= 0
                ? static_cast<std::uint8_t>(230 + metal)
                : static_cast<std::uint8_t>(std::min(229L, std::lround(sum.dielectric_f0 / sum.dielectric_count)));
            rgba[2] = sum.porosity_count >= sum.subsurface_count
                ? static_cast<std::uint8_t>(std::min(64L, std::lround(sum.porosity / sum.porosity_count)))
                : static_cast<std::uint8_t>(std::clamp(std::lround(sum.subsurface / sum.subsurface_count), 65L, 255L));
            rgba[3] = sum.dark_count >= sum.count
                ? std::uint8_t{255}
                : static_cast<std::uint8_t>(std::min(254L, std::lround(sum.emission / sum.count)));
        }
        out.specular.push_back(std::move(image));
    }
    return out;
}

MipChain build_relief_bounds(const Rgba8Image& normal0, const bool wraps) {
    MipChain chain;
    const std::uint32_t width = normal0.width;
    const std::uint32_t height = normal0.height;
    if (width == 0 || height == 0 || normal0.texels.size() != static_cast<std::size_t>(width) * height * 4u) {
        return chain;
    }
    std::vector<std::uint8_t> least(static_cast<std::size_t>(width) * height);
    std::vector<std::uint8_t> most(least.size());
    std::vector<float> mean(least.size());
    for (std::size_t i = 0; i < least.size(); ++i) {
        least[i] = static_cast<std::uint8_t>(255u - normal0.texels[i * 4u + 3u]);
        most[i] = least[i];
        mean[i] = static_cast<float>(least[i]);
    }
    const std::uint32_t levels = mip_level_count(width, height);
    chain.reserve(levels);
    for (std::uint32_t level = 0; level < levels; ++level) {
        const std::uint32_t w = level_size(width, level);
        const std::uint32_t h = level_size(height, level);
        if (level > 0) {
            // Each texel covers the 2x2 of the level above (one row or
            // column at an odd size's edge).
            const std::uint32_t sw = level_size(width, level - 1);
            const std::uint32_t sh = level_size(height, level - 1);
            std::vector<std::uint8_t> next_least(static_cast<std::size_t>(w) * h);
            std::vector<std::uint8_t> next_most(next_least.size());
            std::vector<float> next_mean(next_least.size());
            for (std::uint32_t y = 0; y < h; ++y) {
                for (std::uint32_t x = 0; x < w; ++x) {
                    std::uint8_t low = 255;
                    std::uint8_t high = 0;
                    float sum = 0.0f;
                    std::uint32_t count = 0;
                    for (std::uint32_t dy = 0; dy < 2; ++dy) {
                        for (std::uint32_t dx = 0; dx < 2; ++dx) {
                            const std::uint32_t sx = std::min(x * 2u + dx, sw - 1u);
                            const std::uint32_t sy = std::min(y * 2u + dy, sh - 1u);
                            const std::size_t i = static_cast<std::size_t>(sy) * sw + sx;
                            low = std::min(low, least[i]);
                            high = std::max(high, most[i]);
                            sum += mean[i];
                            ++count;
                        }
                    }
                    next_least[static_cast<std::size_t>(y) * w + x] = low;
                    next_most[static_cast<std::size_t>(y) * w + x] = high;
                    next_mean[static_cast<std::size_t>(y) * w + x] = sum / static_cast<float>(count);
                }
            }
            least = std::move(next_least);
            most = std::move(next_most);
            mean = std::move(next_mean);
        }
        Rgba8Image image{w, h, std::vector<std::uint8_t>(static_cast<std::size_t>(w) * h * 4u)};
        const auto at = [&](const std::int64_t x, const std::int64_t y) {
            const std::int64_t sx = wraps ? ((x % w) + w) % w : std::clamp<std::int64_t>(x, 0, w - 1);
            const std::int64_t sy = wraps ? ((y % h) + h) % h : std::clamp<std::int64_t>(y, 0, h - 1);
            return least[static_cast<std::size_t>(sy) * w + static_cast<std::size_t>(sx)];
        };
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                std::uint8_t around = 255;
                for (std::int64_t dy = -1; dy <= 1; ++dy) {
                    for (std::int64_t dx = -1; dx <= 1; ++dx) {
                        around = std::min(around, at(static_cast<std::int64_t>(x) + dx, static_cast<std::int64_t>(y) + dy));
                    }
                }
                const std::size_t i = static_cast<std::size_t>(y) * w + x;
                std::uint8_t* const rgba = image.texels.data() + i * 4u;
                rgba[0] = least[i];
                rgba[1] = around;
                rgba[2] = static_cast<std::uint8_t>(std::clamp(std::lround(mean[i]), 0L, 255L));
                rgba[3] = most[i];
            }
        }
        chain.push_back(std::move(image));
    }
    return chain;
}

}  // namespace renderer::texture
