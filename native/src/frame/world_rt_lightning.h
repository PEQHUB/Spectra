#pragma once

// The lightning Spectra draws in place of vanilla's: each strike's channel as
// a fractal from the cloud base to where the game strikes, its flicker, and
// the lines and lights the frame draws it and lights the world with.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "r2/r2_packet.h"

namespace renderer::frame {

// One straight piece of a channel, world space (m).
struct WorldRtBoltSegment {
    float a[3]{};
    float b[3]{};
    // The light it gives per metre, relative to the main channel's.
    float intensity = 1.0f;
};

// A channel: the main one first, from the cloud to the ground, then its
// branches, which only a strike's first flash lights.
struct WorldRtBoltShape {
    std::vector<WorldRtBoltSegment> segments;
    std::size_t main_count = 0;
};

// Between neighbouring short pieces a natural channel turns about 16 degrees
// at every scale (Hill 1968, "Analysis of irregular paths of lightning
// channels", J. Geophys. Res. 73): the midpoint displacement's spread, each
// of the two directions across a piece, in lengths of the piece.
inline constexpr double kBoltTortuosity = 0.0475;
// The channel from the cloud to the ground, at least as tall as vanilla's
// (128 m), at most 1500 m.
inline constexpr float kBoltMinHeight = 128.0f;
inline constexpr float kBoltMaxHeight = 1500.0f;
inline constexpr std::size_t kBoltMaxSegments = 1536;

// The channel of the strike at `strike` whose first flash's seed is `seed`,
// hanging from the world height `cloud_base`.
WorldRtBoltShape make_world_rt_bolt_shape(std::uint64_t seed, const float (&strike)[3], float cloud_base);

// A strike's flashes: a first return stroke radiates about four times what a
// later one does, which follows the first's channel and mostly lights no
// branch (Guo and Krider 1982, J. Geophys. Res. 87: first strokes 1.0e6 W/m,
// later ones 2.5e5; Schonland et al. 1935).
inline constexpr float kBoltLaterStroke = 0.25f;

// One strike as the frame shows it.
struct WorldRtBoltStrike {
    const WorldRtBoltShape* shape = nullptr;
    // Its light now relative to a first stroke's: 1, kBoltLaterStroke or 0.
    float brightness = 0.0f;
    // Whether this flash is the first, which lights the branches.
    bool first = false;
    // Whether Hide Lightning Flashes is on: the channel stands, dim and
    // steady, as vanilla's does, and gives no light.
    bool steady = false;
    // Names the strike while it lasts, below R2_WEATHER_MAX_BOLTS.
    std::uint32_t id = 0;
};

// The strikes of the frames' weather packets, each kept by where it strikes:
// its channel from the first seed seen (a real strike's later flashes follow
// it; vanilla draws a new shape each time) and how many flashes it has made.
class WorldRtLightning {
public:
    // The frame's strikes, up to R2_WEATHER_MAX_BOLTS; a strike no longer in
    // the packet is forgotten.
    std::span<const WorldRtBoltStrike> update(std::span<const R2WeatherBolt> bolts, float cloud_base);
    void reset();

private:
    struct Known {
        std::array<float, 3> position{};
        WorldRtBoltShape shape;
        std::uint32_t flashes = 0;
        bool lit = false;
        bool seen = false;
        bool used = false;
    };
    std::array<Known, R2_WEATHER_MAX_BOLTS> known_{};
    std::array<WorldRtBoltStrike, R2_WEATHER_MAX_BOLTS> strikes_{};
};

// A point light standing for a stretch of the main channel: what a stretch
// gives, its intensity per metre times its length (cd), at its middle.
struct WorldRtBoltLight {
    float position[3]{};
    float intensity = 0.0f;
};

inline constexpr std::size_t kBoltLightsPerStrike = 12;

// The lights for one channel of `intensity_per_metre` cd/m: stretches short
// near the ground, whose light they shape, and longer toward the cloud.
std::array<WorldRtBoltLight, kBoltLightsPerStrike> world_rt_bolt_lights(
    const WorldRtBoltShape& shape, float intensity_per_metre);

inline constexpr std::size_t kBoltMaxLights = R2_WEATHER_MAX_BOLTS * kBoltLightsPerStrike;
// The pieces of each main channel as a ray off water or glass meets it.
inline constexpr std::size_t kBoltChannelPieces = 64;
inline constexpr std::size_t kBoltMaxChannelPoints = R2_WEATHER_MAX_BOLTS * (kBoltChannelPieces + 1);

// The light of the frame's flashes for the path tracer: the lights, each
// named from frame to frame (below 16 + R2_WEATHER_MAX_BOLTS *
// kBoltLightsPerStrike and at least 16), and each lit strike's main channel
// as a line of points, xyz and the intensity of each metre to the next point
// (cd), 0 at a line's last.
struct WorldRtBoltEmission {
    struct Light {
        std::uint32_t key = 0;
        float position[3]{};
        float intensity = 0.0f;
    };
    std::array<Light, kBoltMaxLights> lights{};
    std::uint32_t light_count = 0;
    std::array<std::array<float, 4>, kBoltMaxChannelPoints> points{};
    std::uint32_t point_count = 0;
    // The light's colour at unit luminance.
    float colour[3]{1.0f, 1.0f, 1.0f};
};

// None from a strike dark now or standing under Hide Lightning Flashes.
void world_rt_bolt_emission(
    std::span<const WorldRtBoltStrike> strikes, float intensity_per_metre, WorldRtBoltEmission& emission);

// The frame's camera as its rays leave it (RTXPT's pinhole), without jitter,
// at the output the strikes are drawn on.
struct WorldRtBoltView {
    float origin[3]{};
    float right[3]{1.0f, 0.0f, 0.0f};
    float up[3]{0.0f, 1.0f, 0.0f};
    float forward[3]{0.0f, 0.0f, 1.0f};
    float tan_half_fov_y = 1.0f;
    float aspect = 1.0f;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

// A piece on screen as the pass draws it (shaders/world_rt_bolt.comp): its
// ends in output pixels, their view depths (m, along the camera's forward
// axis), the luminance at its middle line (cd/m^2) and the spread across it
// (pixels, a Gaussian's sigma).
struct WorldRtBoltDrawSegment {
    float ends[4]{};
    float depths[2]{};
    float luminance = 0.0f;
    float sigma = 0.0f;
};
static_assert(sizeof(WorldRtBoltDrawSegment) == 32, "world_rt_bolt.comp's Segment changed");

// A tile of the output and the pieces that reach it, `count` indices from
// `first`.
struct WorldRtBoltDrawTile {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
};

inline constexpr std::uint32_t kBoltTileSize = 16;
inline constexpr std::size_t kBoltMaxDrawSegments = 2 * kBoltMaxSegments;
inline constexpr std::size_t kBoltMaxDrawIndices = 1u << 17;
inline constexpr std::size_t kBoltMaxDrawTiles = 1u << 14;
// The luminous channel's width (m) as its light spreads on a near view.
inline constexpr double kBoltLuminousWidth = 0.1;
// The least spread across a piece on screen (pixels), which keeps a distant
// one unbroken.
inline constexpr float kBoltMinSigma = 0.7f;
// The most (pixels), which bounds the work of a strike beside the camera.
inline constexpr float kBoltMaxSigma = 16.0f;
// What a channel standing under Hide Lightning Flashes shows of a first
// flash's light.
inline constexpr float kBoltSteadyShare = 0.02f;

// The pieces and tiles of a frame's strikes, reused from frame to frame.
struct WorldRtBoltDraw {
    std::vector<WorldRtBoltDrawSegment> segments;
    std::vector<WorldRtBoltDrawTile> tiles;
    std::vector<std::uint32_t> indices;
    // Pieces a frame's caps left out.
    std::uint32_t dropped = 0;
    // The tiles' lists while they are made.
    std::vector<std::vector<std::uint32_t>> bins;
};

// Projects the strikes' lit pieces onto `view`, each line carrying the light
// its piece sends toward the camera, energy kept at any distance, and sorts
// them into tiles. A channel fades into its cloud over its top 15%.
void world_rt_bolt_draw(const WorldRtBoltView& view, std::span<const WorldRtBoltStrike> strikes,
    float intensity_per_metre, WorldRtBoltDraw& draw);

}  // namespace renderer::frame
