#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace renderer::sky {

// The Prague sky model: Wilkie, Vevoda, Bashford-Rogers, Hosek, Iser,
// Kolarova, Ruben-Ozcan and Krivanek 2021, "A fitted radiance and attenuation
// model for realistic atmospheres", ACM Trans. Graph. 40(4): 138. The sky's
// spectral radiance is a rank-9 sum of products of piecewise-linear functions
// of the angle to the sun and of a zenith angle, times an emphasis function,
// fitted for each sun elevation, visibility and ground albedo. Its reference
// implementation (native/third_party/pragueskymodel, Apache-2.0, used by the
// tests only) reads the same dataset. The shaders evaluate the model for every
// ray (shaders/world_rt_sky.glsl); prague_sky_radiance is the same evaluation
// on the CPU.

// The dataset's 40 nm channels the renderer uses: 360-760 nm, where the CIE
// 1931 observer is tabulated (CIE 015:2018 from 360 nm). The model's first
// channel, 320-360 nm, lies outside it.
constexpr int kPragueFirstChannel = 1;
constexpr int kPragueChannels = 10;
constexpr double kPragueChannelStart = 320.0;  // nm
constexpr double kPragueChannelWidth = 40.0;   // nm
constexpr int kPragueRank = 9;
// One break's coefficients in a configuration: every channel's rank terms.
constexpr std::uint32_t kPragueRowFloats = kPragueChannels * kPragueRank;

// The reference evaluates the model 50 m above the ground it is given
// (SAFETY_ALTITUDE) on a planet of radius 6378 km (PLANET_RADIUS) under an
// atmosphere 100 km deep (ATMOSPHERE_WIDTH). Its transmittance measures a
// ray by the distance along the ground to where it leaves the atmosphere,
// over DIST_TO_EDGE at most.
constexpr double kPragueObserverAltitude = 50.0;    // m
constexpr double kPraguePlanetRadius = 6378000.0;   // m
constexpr double kPragueAtmosphereDepth = 100000.0;  // m
constexpr double kPragueDistanceToEdge = 1571524.413613;  // m

// The transmittance's rank.
constexpr int kPragueTransmittanceRank = 12;

// The dataset's ground albedo the sky uses: its node 1/3, the one nearest to
// vegetated land. Snow and the biomes' albedo come later.
constexpr double kPragueGroundAlbedo = 1.0 / 3.0;

struct PragueSky {
    // Configuration nodes: sun elevations (degrees) and visibilities (km).
    std::vector<double> elevations;
    std::vector<double> visibilities;
    // The buffer the shaders read, float32. First the breaks (radians) of the
    // functions of the angle to the sun, of the zenith angle and of the
    // emphasis; then, from blocks_offset, one block of block_floats per
    // visibility and elevation (block) at the albedo node 1/3.
    //
    // The dataset stores each channel's functions in turn. A block here holds
    // the same coefficients regrouped by break, so that one ray's lookups read
    // a few contiguous rows: sun[break][channel][rank] from the block's start,
    // zenith[break][channel][rank] from block_zenith_offset and
    // emphasis[break][channel] from block_emphasis_offset. The values are the
    // dataset's own, decoded from half floats (the zenith functions divided
    // by their stored scale, as the reference does); nothing is derived from
    // them. This is the model's memory layout, not a table of its results.
    std::vector<float> values;
    std::uint32_t sun_breaks = 0;
    std::uint32_t zenith_breaks = 0;
    std::uint32_t emphasis_breaks = 0;
    std::uint32_t blocks_offset = 0;
    std::uint32_t block_floats = 0;
    std::uint32_t block_zenith_offset = 0;
    std::uint32_t block_emphasis_offset = 0;

    // Then the transmittance (the reference's readTransmittance) that the
    // sun's and the moon's light meets on its way down: of rays from the
    // observer, 50 m up, out of the top of the atmosphere. The dataset
    // gives it as a rank-12 sum of products of a function of where a ray
    // ends (its altitude and its distance along the ground, the U
    // coefficients) and one of the configuration (visibility, observer
    // altitude and channel, the V coefficients). The discs' rays end at the
    // top of the atmosphere, U's last altitude node, at one of
    // transmittance_distances distance nodes, and the observer, 50 m up,
    // falls between two altitude nodes. For every visibility at those two
    // altitudes the buffer holds one block (transmittance_block): at each
    // distance node, each used channel's rank-12 sum of U's row times V's
    // coefficients, summed when loaded. That is the reference's own sum,
    // regrouped, not a table of the model's results: the reference
    // interpolates U's rows between distance nodes before the sum, which is
    // the same as interpolating the sums.
    std::vector<double> transmittance_visibilities;
    double transmittance_altitude_factor = 0.0;
    std::uint32_t transmittance_distances = 0;
    std::uint32_t transmittance_blocks_offset = 0;

    std::uint32_t block(std::size_t visibility, std::size_t elevation) const {
        return blocks_offset
            + static_cast<std::uint32_t>(visibility * elevations.size() + elevation) * block_floats;
    }

    // altitude: 0 for the observer's lower altitude node, 1 for the upper.
    // The block's sums at distance node d start d * kPragueChannels on.
    std::uint32_t transmittance_block(std::size_t visibility, std::size_t altitude) const {
        return transmittance_blocks_offset
            + static_cast<std::uint32_t>(visibility * 2 + altitude) * transmittance_distances
                * static_cast<std::uint32_t>(kPragueChannels);
    }
};

enum class PragueLoadStatus : std::uint8_t {
    loaded,
    // No file at the path.
    missing,
    // The file ended early, holds a value out of range, or memory ran out.
    unreadable,
    // A dataset this evaluation does not cover: other channels or ranks,
    // radiance above the ground, or no albedo node at 1/3.
    unsupported,
    // The loader was asked to stop.
    stopped,
};

// Reads the dataset's radiance and transmittance parts (the format of the
// reference's readRadiance and readTransmittance). Never throws; anything but
// loaded leaves out empty.
PragueLoadStatus load_prague_sky(
    const std::filesystem::path& path,
    PragueSky& out,
    const std::atomic<bool>* stop) noexcept;

// The reference's getInterpolationParameter: the break below a value (clamped
// to the breaks) and the fraction of the way to the next.
struct PragueInterpolation {
    std::size_t index = 0;
    double factor = 0.0;
};
PragueInterpolation prague_interpolation(double value, const std::vector<double>& breaks);

// The configurations a sun elevation (degrees) and a visibility (km) fall
// between, interpolated as the reference does (visibility outermost; a factor
// under 1e-6 skips its upper node): each block's offset in PragueSky::values
// and its weight. A weight of 0 leaves the block out.
struct PragueConfigurations {
    std::array<std::uint32_t, 4> blocks{};
    std::array<double, 4> weights{};
};
PragueConfigurations prague_configurations(
    const PragueSky& sky,
    double elevation_degrees,
    double visibility);

// The reference's altitude correction of the view direction: seen from 50 m
// above the ground, the zenith functions take the angle of view + c up.
double prague_view_correction();

// The reference's shadow direction for a sun below the horizon: the direction
// to the sun turned 90 degrees up towards the zenith. Its zenith functions
// measure their angle from it while the sun is below the horizon (y up).
std::array<double, 3> prague_shadow_direction(const std::array<double, 3>& sun);

// The sky's spectral radiance in each channel (W m^-2 sr^-1 nm^-1) along a
// unit view direction, for a sun in a unit direction (y up), from the
// configurations of its elevation: the shaders' evaluation, which reads the
// buffer as they do.
std::array<double, kPragueChannels> prague_sky_radiance(
    const PragueSky& sky,
    const PragueConfigurations& configurations,
    const std::array<double, 3>& view,
    const std::array<double, 3>& sun);

// The transmittance configurations a visibility (km) falls between, at the
// observer's two altitude nodes, interpolated as the reference does
// (visibility outermost, then altitude): each block's offset in
// PragueSky::values and its weight. The second and fourth blocks are the
// upper altitude node's. A weight of 0 leaves the block out.
PragueConfigurations prague_transmittance_configurations(const PragueSky& sky, double visibility);

// The transmittance in each channel from the observer to space along a unit
// direction above the horizon (y up), as the reference's transmittance
// computes it for an unbounded distance: the shaders' evaluation, which reads
// the buffer as they do.
std::array<double, kPragueChannels> prague_transmittance(
    const PragueSky& sky,
    const PragueConfigurations& configurations,
    const std::array<double, 3>& view);

}  // namespace renderer::sky
