#pragma once

#include <array>
#include <cstdint>

namespace renderer::frame {

// PsychoVisual's glare pyramid has at most this many levels
// (shaders/world_rt_present.comp, kGlareLevels).
inline constexpr std::uint32_t kWorldRtGlareLevels = 10;
// The glare's Gaussians, 0.05 2^k degrees wide.
inline constexpr std::uint32_t kWorldRtGlareComponents = 10;

// The glare's Gaussians for one ring (world_rt_glare_plan). Each pyramid level
// holds at most one, blurred there by `level_sigma` texels (0 weight for
// none); the narrowest are blurred on the ring itself: one under a pixel wide
// directly, and up to two from one to four pixels wide separably. Widths are
// sigmas in ring pixels.
struct WorldRtGlarePlan {
    float direct_weight = 0.0f;
    float direct_sigma = 0.0f;
    std::array<float, 2> near_weight{};
    std::array<float, 2> near_sigma{};
    // Whether the ring's Gaussians blur the limited excess light (0.4 degrees
    // or narrower) and take the scatter's colour (1.6 degrees or wider): a
    // wide field of view on a small ring brings wider ones under four pixels.
    bool direct_core = false;
    bool direct_tinted = false;
    std::array<bool, 2> near_core{};
    std::array<bool, 2> near_tinted{};
    std::array<float, kWorldRtGlareLevels> level_weight{};
    std::array<float, kWorldRtGlareLevels> level_sigma{};
    // The Gaussians too wide for the top level at four texels (a narrow field
    // of view, as through a spyglass), narrowest first: each blurred directly
    // over the whole top level by `wide_sigma` of its texels. The first
    // `wide_core` of them blur the limited excess light. Last, of width 0,
    // the CIE function's constant term: the same veil everywhere, the sum
    // over the pyramid's top level times the weight.
    std::array<float, kWorldRtGlareComponents + 1> wide_weight{};
    std::array<float, kWorldRtGlareComponents + 1> wide_sigma{};
    std::uint32_t wide_count = 0;
    std::uint32_t wide_core = 0;
    // Which of the levels' and the wide Gaussians are 1.6 degrees or wider,
    // where the eye's scatter has a colour (world_rt_glare_tint).
    std::array<bool, kWorldRtGlareLevels> level_tinted{};
    std::array<bool, kWorldRtGlareComponents + 1> wide_tinted{};
    // The highest level that holds a Gaussian, -1 for none.
    std::int32_t top_level = -1;
    // Levels 0 to core_levels - 1 hold the Gaussians of at most 0.4 degrees,
    // which blur the limited excess light, and no wider ones but the top
    // level's wide Gaussians past wide_core.
    std::uint32_t core_levels = 0;
};

// The glare pyramid's level count for a ring: halving until the smallest side
// is at most 8 texels, at most kWorldRtGlareLevels; 0 below two levels.
std::uint32_t world_rt_glare_levels(std::uint32_t width, std::uint32_t height) noexcept;

// The scatter's colour at 1.6 degrees and wider, gains on linear BT.709 that
// keep luminance, for an eye of pigmentation p (CIE p): Coppens, Franssen &
// van den Berg 2006's straylight spectra at 3.5 and 10 degrees, at the
// primaries' dominant wavelengths (611, 549, 464 nm) and age 30: (0.80, 0.99,
// 1.65) at p 0, (1.06, 0.94, 1.46) at 0.5, (1.23, 0.90, 1.33) at 1, linear in
// p between and beyond (psychov-research research/audit/J-glare-appearance.md
// §3). White light's wide veil turns 0.03 u'v' towards purple.
std::array<float, 3> world_rt_glare_tint(float pigmentation) noexcept;

// The glare's Gaussians for a ring with `levels` pyramid levels and
// `degrees_per_pixel` at its centre: the CIE disability-glare function for an
// observer of `age` years and eye pigmentation `pigmentation` (CIE p), times
// `strength`, as Gaussians whose widths double from 0.05 degrees, each placed
// where it has at least two samples per sigma.
WorldRtGlarePlan world_rt_glare_plan(
    std::uint32_t levels,
    float degrees_per_pixel,
    float age,
    float pigmentation,
    float strength) noexcept;

}  // namespace renderer::frame
