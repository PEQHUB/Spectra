// The texture store's format decoding and filtering math: .mcmeta animation
// as Minecraft 26.4 plays it, and mip chains whose expectations follow
// analytically from what each image encodes.

#include "texture/relief_from_normals.h"
#include "texture/texture_animation.h"
#include "texture/texture_mips.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(const bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

using renderer::texture::Rgba8Image;

Rgba8Image image(std::uint32_t width, std::uint32_t height, std::initializer_list<std::uint32_t> rgba) {
    Rgba8Image out{width, height, {}};
    for (const std::uint32_t texel : rgba) {
        out.texels.push_back(static_cast<std::uint8_t>(texel >> 24));
        out.texels.push_back(static_cast<std::uint8_t>(texel >> 16));
        out.texels.push_back(static_cast<std::uint8_t>(texel >> 8));
        out.texels.push_back(static_cast<std::uint8_t>(texel));
    }
    return out;
}

void test_animation() {
    using namespace renderer::texture;
    // A 16x48 strip with no size given: square frames of the shorter side,
    // three of them, listed out of order with their own times.
    const auto animation = parse_texture_animation(
        R"({"animation":{"frametime":2,"interpolate":true,"frames":[2,{"index":0,"time":5},1,7]}} // a comment)",
        16, 48);
    check(animation && animation->frame_width == 16 && animation->frame_height == 16
              && animation->image_frames == 3 && animation->frames.size() == 3 && animation->period == 9,
          "animation: frame size defaults to the shorter side and frames outside the image are dropped");
    // AnimationState.tick: frame 2 for ticks 0-1, frame 0 for 2-6, frame 1
    // for 7-8; the blend is subFrame / time.
    const TextureAnimationState at_four = texture_animation_state(*animation, 4);
    const TextureAnimationState at_nine = texture_animation_state(*animation, 9);
    check(at_four.frame == 0 && at_four.next == 1 && std::abs(at_four.blend - 0.4f) < 1e-6f
              && at_nine.frame == 2 && at_nine.blend == 0.0f,
          "animation: ticks step frames by their times and wrap after the period");
}

void test_colour_mips() {
    using namespace renderer::texture;
    // White and transparent black side by side: the mean keeps the white,
    // at half coverage, instead of greying it.
    const MipChain chain = build_colour_mips(image(2, 1, {0xFFFFFFFFu, 0x00000000u}));
    check(chain.size() == 2 && chain[1].texels[0] == 255 && chain[1].texels[1] == 255
              && chain[1].texels[2] == 255 && chain[1].texels[3] == 128,
          "colour mips: transparent texels lend no colour");
    // The clear texel takes the white around it, still clear: filtering
    // across a cut-out's edge drew black outlines on distant leaves and kelp.
    check(chain[0].texels[4] == 255 && chain[0].texels[5] == 255 && chain[0].texels[6] == 255
              && chain[0].texels[7] == 0,
          "colour mips: cut-out edges do not darken in the distance");
}

void test_material_mips() {
    using namespace renderer::texture;
    // Two normals tilted 60 degrees apart in x around z, on a mirror-smooth
    // texel pair (smoothness 255, alpha 0). Their mean has length
    // r = cos(30 deg); kappa = (3r - r^3) / (1 - r^2); alpha^2 = 2 / kappa.
    const float tilt = std::sin(3.14159265f / 6.0f);
    const auto encode = [](float v) { return static_cast<std::uint32_t>(std::lround((v * 0.5f + 0.5f) * 255.0f)); };
    const std::uint32_t left = (encode(-tilt) << 24) | (encode(0.0f) << 16) | 0xFFFFu;
    const std::uint32_t right = (encode(tilt) << 24) | (encode(0.0f) << 16) | 0xFFFFu;
    const MaterialMipChains chains = build_material_mips(
        image(2, 1, {left, right}), image(2, 1, {0xFF0000FFu, 0xFF0000FFu}));
    const double r = std::cos(3.14159265 / 6.0);
    const double kappa = (3.0 * r - r * r * r) / (1.0 - r * r);
    const double expected_smoothness = 1.0 - std::sqrt(std::sqrt(2.0 / kappa));
    const double smoothness = chains.specular.size() == 2 ? chains.specular[1].texels[0] / 255.0 : -1.0;
    check(chains.normal.size() == 2 && chains.normal[1].texels[0] == 128
              && std::abs(smoothness - expected_smoothness) < 1.5 / 255.0,
          "material mips: the length averaged normals lose widens GGX alpha by 2 / kappa");

    // Iron (230) beside two dielectrics: the level keeps the dielectrics'
    // class and mean F0, never a code between them; emission averages with
    // 255 read as 0.
    const MaterialMipChains classes = build_material_mips(
        Rgba8Image{},
        image(3, 1, {0x00E600FFu, 0x000A00FEu, 0x001400FEu}));
    // (0 + 254 + 254) / 3 = 169.3.
    check(classes.specular.size() == 2 && classes.specular[1].texels[1] == 15
              && classes.specular[1].texels[3] == 169,
          "material mips: F0 classes do not mix and emission keeps its power");

    // An odd row halves into spans of 2.5 texels: the middle texel counts half
    // in each, so the last level is the row's mean, 254 / 5 = 50.8.
    const MaterialMipChains odd = build_material_mips(
        Rgba8Image{},
        image(5, 1, {0x000A0000u, 0x000A0000u, 0x000A00FEu, 0x000A0000u, 0x000A0000u}));
    check(odd.specular.size() == 3 && odd.specular[2].texels[3] == 51,
          "material mips: a texel two spans share counts once in their level's mean");
}

// A surface that tiles every metre: its height (m) at (u, v) metres, and the
// normal map a pack would hold for it at `size` x `size` texels over
// `world_m` metres (R, G the normal's x, y at 0-255, B 255, A as given).
double test_surface_height(const double u, const double v) {
    constexpr double kPi = 3.14159265358979323846;
    // Waves of 6 to 9 cycles to a metre: the detail relief keeps whole.
    return 0.01 * std::sin(2.0 * kPi * 6.0 * u) * std::cos(2.0 * kPi * 8.0 * v)
        + 0.005 * std::cos(2.0 * kPi * (7.0 * u + 6.0 * v));
}

// The same waves on a bowl that does not wrap at the image's edges, as the
// normals of a pack's texture do not: a slope that runs from -0.4 to 0.4 across
// a block leaves a jump of 0.8 at each seam.
double test_surface_height_on_bowl(const double u, const double v) {
    return test_surface_height(u, v) + 0.4 * ((u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5));
}

Rgba8Image test_surface_normals(const std::uint32_t size, const std::uint8_t alpha, const bool bowl = false,
    const double world_m = 1.0) {
    Rgba8Image out{size, size, {}};
    const double step = 1.0e-5;
    const auto height = bowl ? test_surface_height_on_bowl : test_surface_height;
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const double u = (x + 0.5) / size * world_m;
            const double v = (y + 0.5) / size * world_m;
            const double slope_u = (height(u + step, v) - height(u - step, v)) / (2.0 * step);
            const double slope_v = (height(u, v + step) - height(u, v - step)) / (2.0 * step);
            const double length = std::sqrt(1.0 + slope_u * slope_u + slope_v * slope_v);
            const auto encode = [](const double value) {
                return static_cast<std::uint8_t>(std::lround((value * 0.5 + 0.5) * 255.0));
            };
            out.texels.push_back(encode(-slope_u / length));
            out.texels.push_back(encode(-slope_v / length));
            out.texels.push_back(255);
            out.texels.push_back(alpha);
        }
    }
    return out;
}

void test_relief_from_normals() {
    using namespace renderer::texture;
    // The slopes of a tiling surface integrate back to it, up to a height
    // taken from its highest point: its alpha, a share of the depth below it,
    // follows the surface's own heights to within the normals' 8 bits.
    for (const std::uint32_t size : {32u, 256u}) {
        Rgba8Image map = test_surface_normals(size, 255);
        check(normal_frames_lack_height({map}), "relief: a map with alpha 255 throughout has no height");
        check(derive_height_from_normals(map, kReliefReferenceDepth), "relief: sloped normals give heights");
        double highest = -1.0;
        std::vector<double> expected;
        for (std::uint32_t y = 0; y < size; ++y) {
            for (std::uint32_t x = 0; x < size; ++x) {
                expected.push_back(test_surface_height((x + 0.5) / size, (y + 0.5) / size));
                highest = std::max(highest, expected.back());
            }
        }
        double worst = 0.0;
        double sum = 0.0;
        std::uint8_t least = 255;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const double share = (highest - expected[i]) / kReliefReferenceDepth;
            const double want = 255.0 * (1.0 - share);
            const double error = std::abs(map.texels[i * 4 + 3] - want);
            worst = std::max(worst, error);
            sum += error;
            least = std::min(least, map.texels[i * 4 + 3]);
        }
        check(!normal_frames_lack_height({map}) && least < 255, "relief: derived heights are written to alpha");
        check(worst < 6.0 && sum / static_cast<double>(expected.size()) < 2.0,
              "relief: integrated heights follow the surface they were the slopes of");
    }
    // Normals that do not wrap at the image's edges, as a pack's do not, leave
    // no ridge along them: the waves come back from the bowl they ride, at the
    // seam as in the middle.
    for (const std::uint32_t size : {64u, 256u}) {
        Rgba8Image map = test_surface_normals(size, 255, true);
        check(derive_height_from_normals(map, kReliefReferenceDepth), "relief: normals that do not wrap give heights");
        std::vector<double> difference;
        double highest = -1.0;
        for (std::uint32_t y = 0; y < size; ++y) {
            for (std::uint32_t x = 0; x < size; ++x) {
                highest = std::max(highest, test_surface_height((x + 0.5) / size, (y + 0.5) / size));
            }
        }
        double mean = 0.0;
        for (std::uint32_t y = 0; y < size; ++y) {
            for (std::uint32_t x = 0; x < size; ++x) {
                const double share = (highest - test_surface_height((x + 0.5) / size, (y + 0.5) / size)) / kReliefReferenceDepth;
                difference.push_back(map.texels[(static_cast<std::size_t>(y) * size + x) * 4 + 3] - 255.0 * (1.0 - share));
                mean += difference.back();
            }
        }
        mean /= static_cast<double>(difference.size());
        double worst = 0.0;
        for (const double value : difference) {
            worst = std::max(worst, std::abs(value - mean));
        }
        check(worst < 6.0, "relief: heights do not ring along the edges of a map that does not wrap");
    }
    // A 6x6 m stitched CTM repeat sheet (192x192, not a power of two) integrates
    // at its own size back to the surface it holds the slopes of, across the
    // block borders inside it and across its outer edge.
    {
        Rgba8Image sheet = test_surface_normals(192, 255, false, 6.0);
        check(derive_height_from_normals(sheet, kReliefReferenceDepth, 6.0f, 6.0f),
              "relief: 6x6 stitched CTM sheet (192x192) derives heights");
        double highest = -1.0;
        std::vector<double> expected(192u * 192u);
        for (std::uint32_t y = 0; y < 192; ++y) {
            for (std::uint32_t x = 0; x < 192; ++x) {
                const double h = test_surface_height((x + 0.5) / 192.0 * 6.0, (y + 0.5) / 192.0 * 6.0);
                expected[static_cast<std::size_t>(y) * 192 + x] = h;
                highest = std::max(highest, h);
            }
        }
        double worst = 0.0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const double share = (highest - expected[i]) / kReliefReferenceDepth;
            const double want = 255.0 * (1.0 - std::clamp(share, 0.0, 1.0));
            worst = std::max(worst, std::abs(sheet.texels[i * 4 + 3] - want));
        }
        check(worst < 6.0, "relief: 6x6 stitched CTM sheet matches the surface across all tile borders");
    }
    // Waves longer than half a metre are no texture's bumps: a dune a sheet's
    // slopes lean along, 6 cycles over 6 m and 5 cm high, leaves the sheet flat.
    {
        constexpr double kPi = 3.14159265358979323846;
        Rgba8Image dune{192, 192, {}};
        for (std::uint32_t y = 0; y < 192; ++y) {
            for (std::uint32_t x = 0; x < 192; ++x) {
                const double slope = 0.05 * 2.0 * kPi * std::cos(2.0 * kPi * (x + 0.5) / 192.0);
                const double length = std::sqrt(1.0 + slope * slope);
                dune.texels.push_back(static_cast<std::uint8_t>(std::lround((-slope / length * 0.5 + 0.5) * 255.0)));
                dune.texels.push_back(128);
                dune.texels.push_back(255);
                dune.texels.push_back(255);
            }
        }
        check(!derive_height_from_normals(dune, kReliefReferenceDepth, 6.0f, 6.0f) && normal_frames_lack_height({dune}),
              "relief: waves over half a metre long are left out");
    }
    // Flat normals and tiny (< 4) images leave a map as it was.
    Rgba8Image flat{16, 16, std::vector<std::uint8_t>(16 * 16 * 4)};
    for (std::size_t i = 0; i < flat.texels.size(); i += 4) {
        flat.texels[i] = 128;
        flat.texels[i + 1] = 128;
        flat.texels[i + 2] = 255;
        flat.texels[i + 3] = 255;
    }
    check(!derive_height_from_normals(flat, kReliefReferenceDepth) && normal_frames_lack_height({flat}),
          "relief: flat normals give no heights");
    Rgba8Image tiny{2, 2, std::vector<std::uint8_t>(2 * 2 * 4, 255)};
    check(!derive_height_from_normals(tiny, kReliefReferenceDepth) && normal_frames_lack_height({tiny}),
          "relief: a tiny image under 4 texels is left alone");
}

}  // namespace

int main() {
    test_animation();
    test_colour_mips();
    test_material_mips();
    test_relief_from_normals();
    if (g_failures == 0) {
        std::printf("native_texture_store_tests: all passed\n");
        return 0;
    }
    std::printf("native_texture_store_tests: %d failure(s)\n", g_failures);
    return 1;
}
