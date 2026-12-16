#include "world_rt_lightning.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace renderer::frame {
namespace {

constexpr double kPi = 3.14159265358979323846;
// The channel's finest pieces (m): the main channel's and the branches'.
constexpr double kMainPiece = 3.0;
constexpr double kBranchPiece = 4.0;
// Interior points stay this far above the strike (m).
constexpr double kAboveGround = 1.0;

struct V3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};
V3 operator+(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(const V3& a, const double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double length(const V3& a) { return std::sqrt(dot(a, a)); }
V3 normalized(const V3& a) {
    const double n = length(a);
    return n > 0.0 ? a * (1.0 / n) : V3{0.0, -1.0, 0.0};
}

// SplitMix64 (Steele, Lea and Flood 2014), the same shape from the same seed.
struct Random {
    std::uint64_t state = 0;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    // Box and Muller.
    double normal() {
        const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
        return radius * std::cos(2.0 * kPi * uniform());
    }
};

// Two unit directions across `axis`.
void across(const V3& axis, V3& u, V3& v) {
    const V3 helper = std::fabs(axis.x) < 0.9 ? V3{1.0, 0.0, 0.0} : V3{0.0, 0.0, 1.0};
    u = normalized(cross(axis, helper));
    v = cross(axis, u);
}

// The points from a (left out) to b, midpoint after midpoint moved across
// each piece until no piece is longer than `piece`.
void subdivide(Random& random, const V3& a, const V3& b, const double piece, const double floor_y,
    std::vector<V3>& points) {
    const V3 chord = b - a;
    const double size = length(chord);
    if (size <= piece) {
        points.push_back(b);
        return;
    }
    V3 u;
    V3 v;
    across(normalized(chord), u, v);
    const double spread = kBoltTortuosity * size;
    // Drawn in order: C++ leaves the order of a call's arguments open.
    const double along_u = random.normal() * spread;
    const double along_v = random.normal() * spread;
    V3 middle = (a + b) * 0.5 + u * along_u + v * along_v;
    middle.y = std::max(middle.y, floor_y);
    subdivide(random, a, middle, piece, floor_y, points);
    subdivide(random, middle, b, piece, floor_y, points);
}

std::vector<V3> path(Random& random, const V3& from, const V3& to, const double piece, const double floor_y) {
    std::vector<V3> points{from};
    subdivide(random, from, to, piece, floor_y, points);
    return points;
}

WorldRtBoltSegment segment(const V3& a, const V3& b, const double intensity) {
    WorldRtBoltSegment out;
    out.a[0] = static_cast<float>(a.x);
    out.a[1] = static_cast<float>(a.y);
    out.a[2] = static_cast<float>(a.z);
    out.b[0] = static_cast<float>(b.x);
    out.b[1] = static_cast<float>(b.y);
    out.b[2] = static_cast<float>(b.z);
    out.intensity = static_cast<float>(intensity);
    return out;
}

// A branch's direction: the channel's, turned `least` to `most` radians to
// one side, kept heading down.
V3 branch_direction(Random& random, const V3& along, const double least, const double most) {
    V3 u;
    V3 v;
    across(along, u, v);
    const double around = 2.0 * kPi * random.uniform();
    const double turn = least + (most - least) * random.uniform();
    const V3 side = u * std::cos(around) + v * std::sin(around);
    V3 direction = along * std::cos(turn) + side * std::sin(turn);
    if (direction.y > -0.15) {
        direction = along * std::cos(turn) - side * std::sin(turn);
    }
    direction.y = std::min(direction.y, -0.15);
    return normalized(direction);
}

// The channel's way about point i of `points`, some eight pieces either side.
V3 heading_at(const std::vector<V3>& points, const std::size_t i) {
    const std::size_t from = i >= 8 ? i - 8 : 0;
    const std::size_t to = std::min(i + 8, points.size() - 1);
    return normalized(points[to] - points[from]);
}

// Adds a branch's pieces, fading to 30% of `intensity` at its tip, where
// they all fit.
bool add_branch(WorldRtBoltShape& shape, const std::vector<V3>& points, const double intensity) {
    const std::size_t pieces = points.size() - 1;
    if (shape.segments.size() + pieces > kBoltMaxSegments) {
        return false;
    }
    for (std::size_t i = 0; i < pieces; ++i) {
        const double along = pieces > 1 ? static_cast<double>(i) / static_cast<double>(pieces - 1) : 0.0;
        shape.segments.push_back(segment(points[i], points[i + 1], intensity * (1.0 - 0.7 * along)));
    }
    return true;
}

}  // namespace

WorldRtBoltShape make_world_rt_bolt_shape(const std::uint64_t seed, const float (&strike)[3], const float cloud_base) {
    Random random{seed};
    const V3 ground{strike[0], strike[1], strike[2]};
    const double height = std::clamp(static_cast<double>(cloud_base) - ground.y,
        static_cast<double>(kBoltMinHeight), static_cast<double>(kBoltMaxHeight));
    const double floor_y = ground.y + kAboveGround;
    // Where the channel leaves the cloud, up to a quarter of its height off
    // the strike's vertical.
    const double offset = 0.25 * height * random.uniform();
    const double bearing = 2.0 * kPi * random.uniform();
    const V3 top{ground.x + offset * std::cos(bearing), ground.y + height, ground.z + offset * std::sin(bearing)};

    WorldRtBoltShape shape;
    const std::vector<V3> main = path(random, top, ground, kMainPiece, floor_y);
    shape.segments.reserve(kBoltMaxSegments);
    for (std::size_t i = 0; i + 1 < main.size(); ++i) {
        shape.segments.push_back(segment(main[i], main[i + 1], 1.0));
    }
    shape.main_count = shape.segments.size();

    const int branches = 6 + static_cast<int>(7.0 * random.uniform());
    for (int branch = 0; branch < branches; ++branch) {
        const double wanted = ground.y + height * (0.12 + 0.78 * random.uniform());
        std::size_t from = 0;
        for (std::size_t i = 1; i + 1 < main.size(); ++i) {
            if (std::fabs(main[i].y - wanted) < std::fabs(main[from].y - wanted)) {
                from = i;
            }
        }
        const V3 start = main[from];
        const V3 direction = branch_direction(random, heading_at(main, from), 25.0 * kPi / 180.0, 60.0 * kPi / 180.0);
        const double above = std::max(start.y - ground.y, 0.0);
        const double share = random.uniform();
        const double reach = std::clamp((0.1 + 0.3 * share * share) * above, 8.0, 350.0);
        V3 end = start + direction * reach;
        end.y = std::max(end.y, ground.y + 4.0);
        const double intensity = 0.1 + 0.15 * random.uniform();
        const std::vector<V3> points = path(random, start, end, kBranchPiece, floor_y);
        if (!add_branch(shape, points, intensity)) {
            return shape;
        }
        if (reach <= 60.0 || points.size() < 8) {
            continue;
        }
        const int forks = 1 + static_cast<int>(3.0 * random.uniform());
        for (int fork = 0; fork < forks; ++fork) {
            const double along = (1.0 + 4.0 * random.uniform()) / 6.0;
            const std::size_t at = static_cast<std::size_t>(along * static_cast<double>(points.size() - 1));
            const V3 fork_start = points[at];
            const V3 fork_direction =
                branch_direction(random, heading_at(points, at), 25.0 * kPi / 180.0, 55.0 * kPi / 180.0);
            const double fork_reach =
                std::clamp((0.2 + 0.25 * random.uniform()) * reach * (1.0 - along), 6.0, 120.0);
            V3 fork_end = fork_start + fork_direction * fork_reach;
            fork_end.y = std::max(fork_end.y, ground.y + 4.0);
            const double here = intensity * (1.0 - 0.7 * along);
            if (!add_branch(shape, path(random, fork_start, fork_end, kMainPiece, floor_y), 0.5 * here)) {
                return shape;
            }
        }
    }
    return shape;
}

std::span<const WorldRtBoltStrike> WorldRtLightning::update(
    const std::span<const R2WeatherBolt> bolts, const float cloud_base) {
    for (Known& known : known_) {
        known.seen = false;
    }
    const std::size_t count = std::min<std::size_t>(bolts.size(), known_.size());
    std::array<Known*, R2_WEATHER_MAX_BOLTS> of{};
    for (std::size_t i = 0; i < count; ++i) {
        for (Known& known : known_) {
            if (known.used && !known.seen && std::equal(known.position.begin(), known.position.end(), bolts[i].position)) {
                known.seen = true;
                of[i] = &known;
                break;
            }
        }
    }
    for (Known& known : known_) {
        known.used = known.used && known.seen;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const R2WeatherBolt& bolt = bolts[i];
        if (of[i] == nullptr) {
            for (Known& known : known_) {
                if (!known.used) {
                    std::copy(std::begin(bolt.position), std::end(bolt.position), known.position.begin());
                    const std::uint64_t seed = (static_cast<std::uint64_t>(bolt.seedHigh) << 32) | bolt.seedLow;
                    known.shape = make_world_rt_bolt_shape(seed, bolt.position, cloud_base);
                    known.flashes = 0;
                    known.lit = false;
                    known.used = true;
                    known.seen = true;
                    of[i] = &known;
                    break;
                }
            }
        }
        Known& known = *of[i];
        const bool lit = bolt.brightness > 0.0f;
        if (lit && !known.lit) {
            ++known.flashes;
        }
        known.lit = lit;
        WorldRtBoltStrike& strike = strikes_[i];
        strike.shape = &known.shape;
        strike.steady = bolt.hiddenFlashes != 0.0f;
        strike.id = static_cast<std::uint32_t>(of[i] - known_.data());
        strike.first = known.flashes <= 1;
        strike.brightness = !lit ? 0.0f : strike.first ? 1.0f : kBoltLaterStroke;
    }
    return std::span<const WorldRtBoltStrike>(strikes_.data(), count);
}

void WorldRtLightning::reset() {
    for (Known& known : known_) {
        known = Known{};
    }
}

std::array<WorldRtBoltLight, kBoltLightsPerStrike> world_rt_bolt_lights(
    const WorldRtBoltShape& shape, const float intensity_per_metre) {
    std::array<WorldRtBoltLight, kBoltLightsPerStrike> lights{};
    if (shape.main_count == 0) {
        return lights;
    }
    const float ground = shape.segments[shape.main_count - 1].b[1];
    const float height = std::max(shape.segments[0].a[1] - ground, 1.0f);
    std::array<double, kBoltLightsPerStrike> lengths{};
    std::array<V3, kBoltLightsPerStrike> centres{};
    for (std::size_t i = 0; i < shape.main_count; ++i) {
        const WorldRtBoltSegment& piece = shape.segments[i];
        const V3 a{piece.a[0], piece.a[1], piece.a[2]};
        const V3 b{piece.b[0], piece.b[1], piece.b[2]};
        const V3 middle = (a + b) * 0.5;
        // Stretch k ends at (k / N)^2 of the height.
        const double share = std::clamp((middle.y - ground) / height, 0.0, 1.0);
        const std::size_t k = std::min(
            static_cast<std::size_t>(std::sqrt(share) * static_cast<double>(kBoltLightsPerStrike)),
            kBoltLightsPerStrike - 1);
        const double size = length(b - a);
        lengths[k] += size;
        centres[k] = centres[k] + middle * size;
    }
    for (std::size_t k = 0; k < kBoltLightsPerStrike; ++k) {
        if (lengths[k] > 0.0) {
            const V3 centre = centres[k] * (1.0 / lengths[k]);
            lights[k].position[0] = static_cast<float>(centre.x);
            lights[k].position[1] = static_cast<float>(centre.y);
            lights[k].position[2] = static_cast<float>(centre.z);
            lights[k].intensity = static_cast<float>(lengths[k]) * intensity_per_metre;
        }
    }
    return lights;
}

namespace {

// The share of a piece's light that shows: a channel fades into its cloud over
// the top 15% of its height.
double bolt_fade(const WorldRtBoltShape& shape, const double y) {
    const double top = shape.segments[0].a[1];
    const double ground = shape.segments[shape.main_count - 1].b[1];
    return std::clamp((1.0 - (y - ground) / std::max(top - ground, 1.0)) / 0.15, 0.0, 1.0);
}

}  // namespace

void world_rt_bolt_emission(const std::span<const WorldRtBoltStrike> strikes, const float intensity_per_metre,
    WorldRtBoltEmission& emission) {
    emission.light_count = 0;
    emission.point_count = 0;
    for (const WorldRtBoltStrike& strike : strikes.first(std::min<std::size_t>(strikes.size(), R2_WEATHER_MAX_BOLTS))) {
        if (strike.steady || !(strike.brightness > 0.0f) || strike.shape == nullptr || strike.shape->main_count == 0) {
            continue;
        }
        const WorldRtBoltShape& shape = *strike.shape;
        const float per_metre = intensity_per_metre * strike.brightness;
        const auto lights = world_rt_bolt_lights(shape, per_metre);
        for (std::size_t k = 0; k < lights.size(); ++k) {
            if (!(lights[k].intensity > 0.0f)) {
                continue;
            }
            WorldRtBoltEmission::Light& light = emission.lights[emission.light_count++];
            light.key = 16u + strike.id * static_cast<std::uint32_t>(kBoltLightsPerStrike)
                + static_cast<std::uint32_t>(k);
            std::copy(std::begin(lights[k].position), std::end(lights[k].position), std::begin(light.position));
            light.intensity = lights[k].intensity;
        }
        const std::size_t pieces = std::min(kBoltChannelPieces, shape.main_count);
        for (std::size_t i = 0; i <= pieces; ++i) {
            const float* at = i < pieces ? shape.segments[i * shape.main_count / pieces].a
                                         : shape.segments[shape.main_count - 1].b;
            std::array<float, 4>& point = emission.points[emission.point_count++];
            point = {at[0], at[1], at[2], 0.0f};
        }
        for (std::size_t i = emission.point_count - pieces - 1; i + 1 < emission.point_count; ++i) {
            const double middle = 0.5 * (static_cast<double>(emission.points[i][1]) + emission.points[i + 1][1]);
            emission.points[i][3] = static_cast<float>(per_metre * bolt_fade(shape, middle));
        }
    }
}

namespace {

// Lays a piece into the tiles its spread reaches.
void bin(WorldRtBoltDraw& draw, std::vector<std::uint32_t>& touched, const std::uint32_t tiles_x,
    const std::uint32_t tiles_y, const std::uint32_t index) {
    const WorldRtBoltDrawSegment& piece = draw.segments[index];
    const double pad = 3.0 * piece.sigma + 1.0;
    const double size = kBoltTileSize;
    const double reach = pad + 0.5 * size * std::numbers::sqrt2;
    const auto tile = [size](const double value, const std::uint32_t count) {
        return static_cast<std::uint32_t>(std::clamp(std::floor(value / size), 0.0, static_cast<double>(count - 1)));
    };
    const std::uint32_t from_x = tile(std::min(piece.ends[0], piece.ends[2]) - pad, tiles_x);
    const std::uint32_t to_x = tile(std::max(piece.ends[0], piece.ends[2]) + pad, tiles_x);
    const std::uint32_t from_y = tile(std::min(piece.ends[1], piece.ends[3]) - pad, tiles_y);
    const std::uint32_t to_y = tile(std::max(piece.ends[1], piece.ends[3]) + pad, tiles_y);
    const double dx = static_cast<double>(piece.ends[2]) - piece.ends[0];
    const double dy = static_cast<double>(piece.ends[3]) - piece.ends[1];
    const double squared = dx * dx + dy * dy;
    for (std::uint32_t y = from_y; y <= to_y; ++y) {
        for (std::uint32_t x = from_x; x <= to_x; ++x) {
            // The tile's centre off the piece.
            const double cx = (x + 0.5) * size - piece.ends[0];
            const double cy = (y + 0.5) * size - piece.ends[1];
            const double t = squared > 0.0 ? std::clamp((cx * dx + cy * dy) / squared, 0.0, 1.0) : 0.0;
            if (std::hypot(cx - t * dx, cy - t * dy) > reach) {
                continue;
            }
            std::vector<std::uint32_t>& list = draw.bins[static_cast<std::size_t>(y) * tiles_x + x];
            if (list.empty()) {
                touched.push_back(y * tiles_x + x);
            }
            list.push_back(index);
        }
    }
}

}  // namespace

void world_rt_bolt_draw(const WorldRtBoltView& view, const std::span<const WorldRtBoltStrike> strikes,
    const float intensity_per_metre, WorldRtBoltDraw& draw) {
    draw.segments.clear();
    draw.tiles.clear();
    draw.indices.clear();
    draw.dropped = 0;
    if (view.width == 0 || view.height == 0 || !(view.tan_half_fov_y > 0.0f) || !(view.aspect > 0.0f)) {
        return;
    }
    const std::uint32_t tiles_x = (view.width + kBoltTileSize - 1) / kBoltTileSize;
    const std::uint32_t tiles_y = (view.height + kBoltTileSize - 1) / kBoltTileSize;
    draw.bins.resize(static_cast<std::size_t>(tiles_x) * tiles_y);
    std::vector<std::uint32_t> touched;
    // The angle an output pixel at the middle of the view spans (rad).
    const double pixel = 2.0 * view.tan_half_fov_y / view.height;
    constexpr double kNear = 0.2;
    for (const WorldRtBoltStrike& strike : strikes) {
        if (strike.shape == nullptr || strike.shape->main_count == 0
            || (!strike.steady && !(strike.brightness > 0.0f))) {
            continue;
        }
        const WorldRtBoltShape& shape = *strike.shape;
        const std::size_t count = strike.first || strike.steady ? shape.segments.size() : shape.main_count;
        const double brightness = strike.steady ? kBoltSteadyShare : strike.brightness;
        for (std::size_t i = 0; i < count; ++i) {
            const WorldRtBoltSegment& piece = shape.segments[i];
            const double fade = bolt_fade(shape, 0.5 * (static_cast<double>(piece.a[1]) + piece.b[1]));
            if (!(fade > 0.0)) {
                continue;
            }
            const auto to_view = [&view](const float (&p)[3]) {
                const V3 d{static_cast<double>(p[0]) - view.origin[0], static_cast<double>(p[1]) - view.origin[1],
                    static_cast<double>(p[2]) - view.origin[2]};
                return V3{dot(d, V3{view.right[0], view.right[1], view.right[2]}),
                    dot(d, V3{view.up[0], view.up[1], view.up[2]}),
                    dot(d, V3{view.forward[0], view.forward[1], view.forward[2]})};
            };
            V3 a = to_view(piece.a);
            V3 b = to_view(piece.b);
            if (a.z < kNear && b.z < kNear) {
                continue;
            }
            if (a.z < kNear) {
                a = a + (b - a) * ((kNear - a.z) / (b.z - a.z));
            } else if (b.z < kNear) {
                b = b + (a - b) * ((kNear - b.z) / (a.z - b.z));
            }
            const auto to_screen = [&view](const V3& p, float& x, float& y) {
                x = static_cast<float>((p.x / (p.z * view.tan_half_fov_y * view.aspect) + 1.0) * 0.5 * view.width);
                y = static_cast<float>((1.0 - p.y / (p.z * view.tan_half_fov_y)) * 0.5 * view.height);
            };
            WorldRtBoltDrawSegment out;
            to_screen(a, out.ends[0], out.ends[1]);
            to_screen(b, out.ends[2], out.ends[3]);
            out.depths[0] = static_cast<float>(a.z);
            out.depths[1] = static_cast<float>(b.z);
            const double distance = std::max(length((a + b) * 0.5), kNear);
            out.sigma = static_cast<float>(std::clamp<double>(
                0.5 * kBoltLuminousWidth / (distance * pixel), kBoltMinSigma, kBoltMaxSigma));
            // A line of I' cd/m at distance r lights a pixel row across it
            // with I' / (r theta) of luminance, spread over the Gaussian.
            const double line = intensity_per_metre * brightness * piece.intensity * fade / (distance * pixel);
            out.luminance = static_cast<float>(line / (out.sigma * std::sqrt(2.0 * kPi)));
            const double pad = 3.0 * out.sigma + 1.0;
            if (std::max(out.ends[0], out.ends[2]) + pad < 0.0
                || std::min(out.ends[0], out.ends[2]) - pad > view.width
                || std::max(out.ends[1], out.ends[3]) + pad < 0.0
                || std::min(out.ends[1], out.ends[3]) - pad > view.height) {
                continue;
            }
            if (draw.segments.size() >= kBoltMaxDrawSegments) {
                ++draw.dropped;
                continue;
            }
            draw.segments.push_back(out);
            bin(draw, touched, tiles_x, tiles_y, static_cast<std::uint32_t>(draw.segments.size() - 1));
        }
    }
    std::sort(touched.begin(), touched.end());
    for (const std::uint32_t key : touched) {
        std::vector<std::uint32_t>& list = draw.bins[key];
        if (draw.tiles.size() < kBoltMaxDrawTiles && draw.indices.size() + list.size() <= kBoltMaxDrawIndices) {
            draw.tiles.push_back({key % tiles_x, key / tiles_x, static_cast<std::uint32_t>(draw.indices.size()),
                static_cast<std::uint32_t>(list.size())});
            draw.indices.insert(draw.indices.end(), list.begin(), list.end());
        } else {
            draw.dropped += static_cast<std::uint32_t>(list.size());
        }
        list.clear();
    }
}

}  // namespace renderer::frame
