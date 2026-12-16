#include "world_rt_glare.h"

#include <algorithm>
#include <cmath>

namespace renderer::frame {
namespace {

constexpr double kPi = 3.14159265358979323846;

// The glare's Gaussians double in width from kSigma0Degrees, ten of them, to
// 25.6 degrees.
constexpr double kSigma0Degrees = 0.05;
// The widest Gaussian that blurs the limited excess light (degrees).
constexpr double kCoreSigmaDegrees = 0.4;
// The narrowest Gaussian whose scatter has a colour (degrees): Coppens et al.
// 2006 measured at 3.5 and 10, and the Gaussians from 1.6 carry that range.
constexpr double kTintSigmaDegrees = 1.6;

}  // namespace

std::array<float, 3> world_rt_glare_tint(const float pigmentation) noexcept {
    constexpr std::array<std::array<float, 3>, 3> kGains{{{0.80f, 0.99f, 1.65f}, {1.06f, 0.94f, 1.46f},
        {1.23f, 0.90f, 1.33f}}};
    const float p = pigmentation < 0.0f ? 0.0f : pigmentation;
    const std::size_t lower = p < 0.5f ? 0 : 1;
    const float t = (p - 0.5f * static_cast<float>(lower)) / 0.5f;
    std::array<float, 3> gains{};
    for (std::size_t channel = 0; channel < 3; ++channel) {
        gains[channel] = kGains[lower][channel] + t * (kGains[lower + 1][channel] - kGains[lower][channel]);
    }
    return gains;
}

std::uint32_t world_rt_glare_levels(std::uint32_t width, std::uint32_t height) noexcept {
    std::uint32_t levels = 0;
    while (std::min(width, height) > 8 && levels < kWorldRtGlareLevels) {
        width = (width + 1) / 2;
        height = (height + 1) / 2;
        ++levels;
    }
    return levels >= 2 ? levels : 0;
}

// The CIE disability-glare function for 0.1 to 100 degrees (CIE 135/1999,
// Vos & van den Berg; psychov-research research/05 §4), in 1/sr with the angle
// t in degrees:
//   L_eq / E_gl = 10/t^3 + (5/t^2 + 0.1 p/t)(1 + (A/62.5)^4) + 2.5e-3 p,
// for an observer of age A (by default 30) and eye pigmentation p (by default
// 0.5, brown). Each pixel of excess light adds its solid angle times this,
// times the strength, to every other pixel. A power law is a mixture of
// Gaussians over their width s: t^-q = 4 pi / (2^(q/2) Gamma(q/2)) times the
// integral of a unit Gaussian of width s, times s^(2-q), over ln s. So a
// Gaussian standing for the widths from s0 to s1 (degrees) carries
// (pi/180)^2 (5 (1 + (A/62.5)^4) 2 pi ln(s1/s0) + 10 c1 (1/s0 - 1/s1)
// + 0.1 p (1 + (A/62.5)^4) c1 (s1 - s0)), c1 = 4 pi / (2^(3/2) Gamma(3/2)).
// The Gaussians have widths 0.05 2^k degrees, each standing for half an
// octave each side, the widest for the octave above it too. One under half
// a pixel is left out: its light stays in the pixel, which the display
// already shows at its peak, but for what spills next door (on rings of 0.1
// degrees a pixel or more, up to 18% of the veil within two pixels). Each of the rest is blurred where it has at
// least two samples per sigma (psychov-research research/10 §8): on the ring
// under four pixels, else on the coarsest level whose texels are at most half
// its width, by what the pyramid's own filters leave of its variance; one
// wider than the top level holds within four texels, over the whole top
// level. The mixture is the CIE function to within 3.4% from 0.2 to 20
// degrees at any resolution and field of view. The GPU's passes render a
// point of excess, at 1080p and 2160p, in portrait, through fields of 1 to
// 110 degrees, at 1.03 of the CIE function at 0.2 degrees, 1.01-1.02 from 0.5
// to 2 and 0.995-1.006 from 5 to 20, round to 3% and the same wherever the
// point lies to 0.1% (psychov-research research/data/glare_pyramid/
// gpu_accuracy.py). The constant term, 2.5e-3 p (light through the eye
// wall), is the same veil over the whole field from each pixel of excess
// times its solid angle: a sum over the pyramid's top level, whose texels
// each stand for 4^levels ring pixels, tinted as the wide scatter is.
WorldRtGlarePlan world_rt_glare_plan(
    const std::uint32_t levels,
    const float degrees_per_pixel,
    const float age,
    const float pigmentation,
    const float strength) noexcept {
    WorldRtGlarePlan plan;
    if (levels == 0 || !(degrees_per_pixel > 0.0f) || !(strength > 0.0f)) {
        return plan;
    }
    const double age_factor = 1.0 + std::pow(static_cast<double>(age) / 62.5, 4.0);
    const double per_square_degree = (kPi / 180.0) * (kPi / 180.0);
    const double c1 = 4.0 * kPi / (std::pow(2.0, 1.5) * 0.5 * std::sqrt(kPi));
    std::uint32_t near = 0;
    for (std::uint32_t component = 0; component < kWorldRtGlareComponents; ++component) {
        const double sigma = kSigma0Degrees * std::ldexp(1.0, static_cast<int>(component));
        const double low = sigma / std::sqrt(2.0);
        const double high = component + 1 == kWorldRtGlareComponents ? 2.0 * sigma : sigma * std::sqrt(2.0);
        const auto weight = static_cast<float>(strength * per_square_degree
            * (5.0 * age_factor * 2.0 * kPi * std::log(high / low) + 10.0 * c1 * (1.0 / low - 1.0 / high)
                + 0.1 * pigmentation * age_factor * c1 * (high - low)));
        const double pixels = sigma / degrees_per_pixel;
        if (pixels < 0.5) {
            continue;
        }
        const bool core = sigma <= kCoreSigmaDegrees * (1.0 + 1.0e-9);
        const bool tinted = sigma >= kTintSigmaDegrees * (1.0 - 1.0e-9);
        if (pixels < 1.0) {
            plan.direct_weight += weight;
            plan.direct_sigma = static_cast<float>(pixels);
            plan.direct_core = core;
            plan.direct_tinted = tinted;
        } else if (pixels < 4.0) {
            // Widths double, so at most two lie from one to four pixels.
            const std::uint32_t slot = std::min(near, 1u);
            plan.near_weight[slot] += weight;
            plan.near_sigma[slot] = static_cast<float>(pixels);
            plan.near_core[slot] = core;
            plan.near_tinted[slot] = tinted;
            near = slot + 1;
        } else {
            // The coarsest level whose texels, 2^(level + 1) ring pixels, are
            // at most half the width; widths double, so each has its own.
            const int wanted = static_cast<int>(std::floor(std::log2(pixels))) - 2;
            const auto level = static_cast<std::uint32_t>(std::min(wanted, static_cast<int>(levels) - 1));
            // The [1 3 3 1] step to level 0, the [1 5 10 10 5 1] steps on to
            // the level and the bilinear steps back up give a point the
            // variance 3/4 + 5/4 (4 + ... + 4^level) + 3/16 (2^2 + ... +
            // 2^(2 level + 2)) = (2/3) 4^(level + 1) - 7/6 ring pixels^2.
            const double pyramid = (2.0 / 3.0) * std::ldexp(1.0, 2 * static_cast<int>(level) + 2) - 7.0 / 6.0;
            const double texel = std::ldexp(1.0, static_cast<int>(level) + 1);
            const auto blur = static_cast<float>(std::sqrt(std::max(pixels * pixels - pyramid, 0.0)) / texel);
            if (wanted == static_cast<int>(level)) {
                // Under four of its texels, within the shader's apron.
                plan.level_weight[level] = weight;
                plan.level_sigma[level] = blur;
                plan.level_tinted[level] = tinted;
            } else {
                plan.wide_weight[plan.wide_count] = weight;
                plan.wide_sigma[plan.wide_count] = blur;
                plan.wide_tinted[plan.wide_count] = tinted;
                ++plan.wide_count;
                if (core) {
                    plan.wide_core = plan.wide_count;
                }
            }
            plan.top_level = std::max(plan.top_level, static_cast<std::int32_t>(level));
            if (core) {
                plan.core_levels = std::max(plan.core_levels, level + 1);
            }
        }
    }
    if (plan.top_level >= 0) {
        const double pixel = per_square_degree * degrees_per_pixel * degrees_per_pixel;
        plan.wide_weight[plan.wide_count] = static_cast<float>(
            strength * 2.5e-3 * pigmentation * pixel * std::ldexp(1.0, 2 * static_cast<int>(levels)));
        plan.wide_sigma[plan.wide_count] = 0.0f;
        plan.wide_tinted[plan.wide_count] = true;
        ++plan.wide_count;
    }
    return plan;
}

}  // namespace renderer::frame
