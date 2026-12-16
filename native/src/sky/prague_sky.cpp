// Portions of this file are translated from the Prague sky model's reference
// implementation (PragueSkyModel.cpp), Copyright 2022 Charles University,
// under the Apache License 2.0 (LICENSES/Apache-2.0.txt). Changes: the
// dataset is read into one buffer laid out for the GPU and validated as it is
// read; each translated part names the reference function it follows.
#include "prague_sky.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <system_error>

namespace renderer::sky {
namespace {

// Counts past which a dataset is taken as corrupt rather than read. The
// model's full dataset has 6 visibilities, 4 albedos, 22 altitudes, 30
// elevations, 55 channels and 275 breaks at most.
constexpr std::int32_t kMaxCount = 4096;

// The reference skips the upper node of an interpolation whose factor is
// under 1e-6 (PragueSkyModel::interpolate).
constexpr double kNegligibleFactor = 1.0e-6;

// Blocks start on 32-byte boundaries, the GPU's memory sector.
std::uint32_t whole_sectors(const std::uint32_t floats) {
    return (floats + 7u) & ~7u;
}

// The reference's doubleFromHalf, bit for bit.
double double_from_half(const std::uint16_t half) {
    std::uint32_t high = static_cast<std::uint32_t>(half & 0x8000u) << 16;
    std::uint16_t magnitude = static_cast<std::uint16_t>(half & 0x7FFFu);
    if (magnitude != 0) {
        high |= 0x3F000000u << (magnitude >= 0x7C00u ? 1u : 0u);
        for (; magnitude < 0x400u; magnitude = static_cast<std::uint16_t>(magnitude << 1), high -= 0x100000u) {
        }
        high += static_cast<std::uint32_t>(magnitude) << 10;
    }
    const std::uint64_t bits = static_cast<std::uint64_t>(high) << 32;
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

template <typename T>
bool read_values(std::istream& in, T* values, const std::size_t count) {
    in.read(reinterpret_cast<char*>(values), static_cast<std::streamsize>(count * sizeof(T)));
    return static_cast<std::size_t>(in.gcount()) == count * sizeof(T);
}

bool read_count(std::istream& in, const std::int32_t minimum, std::int32_t& count) {
    return read_values(in, &count, 1) && count >= minimum && count <= kMaxCount;
}

bool finite_and_ascending(const std::vector<double>& values) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i]) || (i > 0 && !(values[i] > values[i - 1]))) {
            return false;
        }
    }
    return true;
}

// A count, then that many doubles, finite and ascending as the reference's
// interpolation needs them.
bool read_ascending(std::istream& in, const std::int32_t minimum, std::vector<double>& values) {
    std::int32_t count = 0;
    if (!read_count(in, minimum, count)) {
        return false;
    }
    values.resize(static_cast<std::size_t>(count));
    return read_values(in, values.data(), values.size()) && finite_and_ascending(values);
}

// count floats, widened as the reference's readTransmittance does, finite and
// ascending.
bool read_ascending_floats(std::istream& in, const std::int32_t count, std::vector<double>& values) {
    std::vector<float> stored(static_cast<std::size_t>(count));
    if (!read_values(in, stored.data(), stored.size())) {
        return false;
    }
    values.assign(stored.begin(), stored.end());
    return finite_and_ascending(values);
}

bool skip_bytes(std::istream& in, const std::uint64_t bytes) {
    in.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
    return static_cast<bool>(in);
}

std::uint16_t half_at(const std::vector<std::uint8_t>& bytes, const std::size_t at) {
    std::uint16_t value = 0;
    std::memcpy(&value, bytes.data() + at, sizeof(value));
    return value;
}

// The transmittance part, after the radiance (readTransmittance): the counts
// of distance nodes, of altitude nodes of where a ray ends, of visibilities
// and of observer altitudes, and the rank; the observer altitudes and the
// visibilities (floats); U, per observer altitude, distance node and end
// altitude node, rank floats; V, per visibility, observer altitude and
// channel, rank floats. PragueSky says what the buffer keeps of them.
PragueLoadStatus read_prague_transmittance(
    std::istream& in,
    const std::int32_t channels,
    PragueSky& sky) {
    std::int32_t distances = 0;
    std::int32_t ends = 0;
    std::int32_t visibility_count = 0;
    std::int32_t altitude_count = 0;
    std::int32_t rank = 0;
    std::vector<double> altitudes;
    if (!read_count(in, 1, distances)
        || !read_count(in, 1, ends)
        || !read_count(in, 1, visibility_count)
        || !read_count(in, 1, altitude_count)
        || !read_count(in, 1, rank)
        || !read_ascending_floats(in, altitude_count, altitudes)
        || !read_ascending_floats(in, visibility_count, sky.transmittance_visibilities)) {
        return PragueLoadStatus::unreadable;
    }
    if (rank != kPragueTransmittanceRank) {
        return PragueLoadStatus::unsupported;
    }
    // The observer, 50 m up, between two altitude nodes as
    // getInterpolationParameter places it; the upper node is the lower one
    // above the last.
    const PragueInterpolation observer = prague_interpolation(kPragueObserverAltitude, altitudes);
    const std::array<std::size_t, 2> observer_nodes{
        observer.index,
        std::min(observer.index + 1, altitudes.size() - 1)};
    const std::size_t row_floats = static_cast<std::size_t>(kPragueTransmittanceRank);
    const std::size_t distance_count = static_cast<std::size_t>(distances);
    sky.transmittance_altitude_factor = observer.factor;
    sky.transmittance_distances = static_cast<std::uint32_t>(distances);
    sky.transmittance_blocks_offset = whole_sectors(static_cast<std::uint32_t>(sky.values.size()));
    sky.values.resize(
        sky.transmittance_blocks_offset
            + sky.transmittance_visibilities.size() * 2 * distance_count * static_cast<std::size_t>(kPragueChannels),
        0.0f);

    // U: of the rays that end at the top of the atmosphere, the last end
    // altitude node, every distance node's row at both observer nodes.
    std::vector<float> u(observer_nodes.size() * distance_count * row_floats);
    const std::streampos u_start = in.tellg();
    if (u_start == std::streampos(-1)) {
        return PragueLoadStatus::unreadable;
    }
    const std::size_t end_count = static_cast<std::size_t>(ends);
    for (std::size_t slot = 0; slot < observer_nodes.size(); ++slot) {
        for (std::size_t distance = 0; distance < distance_count; ++distance) {
            const std::uint64_t row =
                (static_cast<std::uint64_t>(observer_nodes[slot]) * distance_count + distance) * end_count
                + (end_count - 1);
            in.seekg(u_start + static_cast<std::streamoff>(row * row_floats * sizeof(float)));
            float* const out = u.data() + (slot * distance_count + distance) * row_floats;
            if (!in || !read_values(in, out, row_floats)) {
                return PragueLoadStatus::unreadable;
            }
        }
    }
    const std::uint64_t u_floats = static_cast<std::uint64_t>(altitude_count) * distance_count * end_count * row_floats;
    in.seekg(u_start + static_cast<std::streamoff>(u_floats * sizeof(float)));

    // V, whole (a few thousand floats): the used channels at both observer
    // nodes for every visibility.
    const std::size_t channel_count = static_cast<std::size_t>(channels);
    const std::size_t altitude_nodes = static_cast<std::size_t>(altitude_count);
    std::vector<float> v(sky.transmittance_visibilities.size() * altitude_nodes * channel_count * row_floats);
    if (!in || !read_values(in, v.data(), v.size())) {
        return PragueLoadStatus::unreadable;
    }
    // The blocks: each distance node's row of U at the block's observer node
    // times V's coefficients there, summed in double precision.
    for (std::size_t visibility = 0; visibility < sky.transmittance_visibilities.size(); ++visibility) {
        for (std::size_t slot = 0; slot < observer_nodes.size(); ++slot) {
            float* const block = sky.values.data() + sky.transmittance_block(visibility, slot);
            for (std::size_t channel = 0; channel < static_cast<std::size_t>(kPragueChannels); ++channel) {
                const float* const coefficients = v.data()
                    + ((visibility * altitude_nodes + observer_nodes[slot]) * channel_count
                        + static_cast<std::size_t>(kPragueFirstChannel) + channel)
                    * row_floats;
                for (std::size_t distance = 0; distance < distance_count; ++distance) {
                    const float* const row = u.data() + (slot * distance_count + distance) * row_floats;
                    double sum = 0.0;
                    for (std::size_t term = 0; term < row_floats; ++term) {
                        sum += static_cast<double>(row[term]) * static_cast<double>(coefficients[term]);
                    }
                    block[distance * static_cast<std::size_t>(kPragueChannels) + channel] = static_cast<float>(sum);
                }
            }
        }
    }
    return PragueLoadStatus::loaded;
}

PragueLoadStatus read_prague_sky(
    std::istream& in,
    PragueSky& sky,
    const std::atomic<bool>* stop) {
    // The metadata, in readRadiance's order.
    std::vector<double> albedos;
    std::vector<double> altitudes;
    std::int32_t channels = 0;
    double channel_start = 0.0;
    double channel_width = 0.0;
    std::int32_t rank = 0;
    std::vector<double> sun_breaks;
    std::vector<double> zenith_breaks;
    std::vector<double> emphasis_breaks;
    if (!read_ascending(in, 1, sky.visibilities)
        || !read_ascending(in, 1, albedos)
        || !read_ascending(in, 1, altitudes)
        || !read_ascending(in, 1, sky.elevations)
        || !read_count(in, 1, channels)
        || !read_values(in, &channel_start, 1)
        || !read_values(in, &channel_width, 1)
        || !read_count(in, 1, rank)
        || !read_ascending(in, 2, sun_breaks)
        || !read_ascending(in, 2, zenith_breaks)
        || !read_ascending(in, 2, emphasis_breaks)) {
        return PragueLoadStatus::unreadable;
    }
    if (channels < kPragueFirstChannel + kPragueChannels
        || channel_start != kPragueChannelStart
        || channel_width != kPragueChannelWidth
        || rank != kPragueRank) {
        return PragueLoadStatus::unsupported;
    }
    // The observer 50 m up must sit on one altitude node, which the reference
    // then uses alone.
    const PragueInterpolation altitude = prague_interpolation(kPragueObserverAltitude, altitudes);
    if (!(altitude.factor < kNegligibleFactor)) {
        return PragueLoadStatus::unsupported;
    }
    const auto albedo_node = std::find_if(albedos.begin(), albedos.end(), [](const double albedo) {
        return std::abs(albedo - kPragueGroundAlbedo) < 1.0e-6;
    });
    if (albedo_node == albedos.end()) {
        return PragueLoadStatus::unsupported;
    }
    const std::size_t albedo = static_cast<std::size_t>(albedo_node - albedos.begin());

    const std::uint32_t sun_count = static_cast<std::uint32_t>(sun_breaks.size());
    const std::uint32_t zenith_count = static_cast<std::uint32_t>(zenith_breaks.size());
    const std::uint32_t emphasis_count = static_cast<std::uint32_t>(emphasis_breaks.size());
    sky.sun_breaks = sun_count;
    sky.zenith_breaks = zenith_count;
    sky.emphasis_breaks = emphasis_count;
    sky.blocks_offset = whole_sectors(sun_count + zenith_count + emphasis_count);
    sky.block_zenith_offset = sun_count * kPragueRowFloats;
    sky.block_emphasis_offset = (sun_count + zenith_count) * kPragueRowFloats;
    sky.block_floats = whole_sectors(
        sky.block_emphasis_offset + emphasis_count * static_cast<std::uint32_t>(kPragueChannels));
    const std::size_t blocks = sky.visibilities.size() * sky.elevations.size();
    sky.values.assign(sky.blocks_offset + blocks * sky.block_floats, 0.0f);
    std::size_t at = 0;
    for (const std::vector<double>* breaks : {&sun_breaks, &zenith_breaks, &emphasis_breaks}) {
        for (const double value : *breaks) {
            sky.values[at++] = static_cast<float>(value);
        }
    }

    // The coefficients: per configuration (channel innermost, then elevation,
    // altitude, albedo and visibility) and rank, the sun function's half
    // floats, the zenith function's scale (double) and half floats; then the
    // emphasis function's half floats.
    const std::uint64_t configuration_bytes =
        (static_cast<std::uint64_t>(sun_count + zenith_count) * 2u + 8u) * static_cast<std::uint64_t>(rank)
        + static_cast<std::uint64_t>(emphasis_count) * 2u;
    const std::uint64_t elevation_bytes = configuration_bytes * static_cast<std::uint64_t>(channels);
    std::vector<std::uint8_t> configuration(static_cast<std::size_t>(configuration_bytes));
    for (std::size_t visibility = 0; visibility < sky.visibilities.size(); ++visibility) {
        for (std::size_t albedo_index = 0; albedo_index < albedos.size(); ++albedo_index) {
            for (std::size_t altitude_index = 0; altitude_index < altitudes.size(); ++altitude_index) {
                if (albedo_index != albedo || altitude_index != altitude.index) {
                    if (!skip_bytes(in, elevation_bytes * sky.elevations.size())) {
                        return PragueLoadStatus::unreadable;
                    }
                    continue;
                }
                for (std::size_t elevation = 0; elevation < sky.elevations.size(); ++elevation) {
                    if (stop != nullptr && stop->load(std::memory_order_relaxed)) {
                        return PragueLoadStatus::stopped;
                    }
                    float* const block = sky.values.data() + sky.block(visibility, elevation);
                    for (std::int32_t channel = 0; channel < channels; ++channel) {
                        const std::int32_t used = channel - kPragueFirstChannel;
                        if (used < 0 || used >= kPragueChannels) {
                            if (!skip_bytes(in, configuration_bytes)) {
                                return PragueLoadStatus::unreadable;
                            }
                            continue;
                        }
                        if (!read_values(in, configuration.data(), configuration.size())) {
                            return PragueLoadStatus::unreadable;
                        }
                        std::size_t byte = 0;
                        for (std::int32_t term = 0; term < rank; ++term) {
                            const std::size_t lane = static_cast<std::size_t>(used * kPragueRank + term);
                            for (std::uint32_t i = 0; i < sun_count; ++i, byte += 2) {
                                block[i * kPragueRowFloats + lane] =
                                    static_cast<float>(double_from_half(half_at(configuration, byte)));
                            }
                            double scale = 0.0;
                            std::memcpy(&scale, configuration.data() + byte, sizeof(scale));
                            byte += sizeof(scale);
                            if (!std::isfinite(scale) || scale == 0.0) {
                                return PragueLoadStatus::unreadable;
                            }
                            for (std::uint32_t i = 0; i < zenith_count; ++i, byte += 2) {
                                block[sky.block_zenith_offset + i * kPragueRowFloats + lane] =
                                    static_cast<float>(double_from_half(half_at(configuration, byte)) / scale);
                            }
                        }
                        for (std::uint32_t i = 0; i < emphasis_count; ++i, byte += 2) {
                            block[sky.block_emphasis_offset + i * kPragueChannels + static_cast<std::uint32_t>(used)] =
                                static_cast<float>(double_from_half(half_at(configuration, byte)));
                        }
                    }
                }
            }
        }
    }
    const PragueLoadStatus transmittance = read_prague_transmittance(in, channels, sky);
    if (transmittance != PragueLoadStatus::loaded) {
        return transmittance;
    }
    for (const float value : sky.values) {
        if (!std::isfinite(value)) {
            return PragueLoadStatus::unreadable;
        }
    }
    return PragueLoadStatus::loaded;
}

// The reference's getInterpolationParameter, over breaks of either precision.
template <typename T>
PragueInterpolation interpolation(const double value, const T* breaks, const std::size_t count) {
    const double clamped =
        std::clamp(value, static_cast<double>(breaks[0]), static_cast<double>(breaks[count - 1]));
    const T* next = std::upper_bound(
        breaks + 1,
        breaks + count,
        clamped,
        [](const double query, const T node) { return query < static_cast<double>(node); });
    PragueInterpolation result{};
    result.index = static_cast<std::size_t>(next - breaks) - 1;
    if (next != breaks + count) {
        const double below = static_cast<double>(*(next - 1));
        result.factor = (clamped - below) / (static_cast<double>(*next) - below);
    }
    return result;
}

std::array<double, 3> normalized(const std::array<double, 3>& v) {
    const double length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return {v[0] / length, v[1] / length, v[2] / length};
}

// The angle between unit vectors, accurate near 0 and pi where acos of their
// dot product is not: 2 atan(|a - b| / |a + b|).
double unit_angle(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    const double sx = a[0] + b[0];
    const double sy = a[1] + b[1];
    const double sz = a[2] + b[2];
    return 2.0 * std::atan2(std::sqrt(dx * dx + dy * dy + dz * dz), std::sqrt(sx * sx + sy * sy + sz * sz));
}

// The reference's evalPL: the piecewise-linear function between two
// coefficients.
double piecewise_linear(const float low, const float high, const double factor) {
    return (static_cast<double>(high) - static_cast<double>(low)) * factor + static_cast<double>(low);
}

// toTransmittanceParams and isectToAltitudeDistance for a ray from the
// observer, r0 = R + 50 m from the earth's centre, in a unit direction above
// the horizon: it leaves the atmosphere (radius R + 100 km) after
// t = sqrt(r0^2 mu^2 + D) - r0 mu, mu the direction's cosine to the zenith and
// D = (R + 100 km)^2 - r0^2, which D / (r0 mu + sqrt(r0^2 mu^2 + D)) gives
// without the cancellation. The point it leaves at lies (h t, r0 + mu t) from
// the centre, h the direction's horizontal length; R times the angle at the
// centre is its distance along the ground, its parameter the fourth root of
// that over DIST_TO_EDGE, at most 1. Returns the parameter's fourth power, u.
double transmittance_distance(const std::array<double, 3>& view) {
    const double mu = std::clamp(view[1], 0.0, 1.0);
    const double horizontal = std::sqrt(view[0] * view[0] + view[2] * view[2]);
    const double r0 = kPraguePlanetRadius + kPragueObserverAltitude;
    const double top = kPraguePlanetRadius + kPragueAtmosphereDepth;
    const double d = (top - r0) * (top + r0);
    const double b = r0 * mu;
    const double t = d / (b + std::sqrt(b * b + d));
    const double angle = std::atan2(horizontal * t, r0 + mu * t);
    return std::min(angle * kPraguePlanetRadius / kPragueDistanceToEdge, 1.0);
}

}  // namespace

PragueLoadStatus load_prague_sky(
    const std::filesystem::path& path,
    PragueSky& out,
    const std::atomic<bool>* stop) noexcept {
    out = PragueSky{};
    try {
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error)) {
            return PragueLoadStatus::missing;
        }
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return PragueLoadStatus::unreadable;
        }
        PragueSky sky;
        const PragueLoadStatus status = read_prague_sky(in, sky, stop);
        if (status == PragueLoadStatus::loaded) {
            out = std::move(sky);
        }
        return status;
    } catch (...) {
        out = PragueSky{};
        return PragueLoadStatus::unreadable;
    }
}

PragueInterpolation prague_interpolation(const double value, const std::vector<double>& breaks) {
    if (breaks.empty()) {
        return {};
    }
    return interpolation(value, breaks.data(), breaks.size());
}

PragueConfigurations prague_configurations(
    const PragueSky& sky,
    const double elevation_degrees,
    const double visibility) {
    PragueConfigurations configurations{};
    if (sky.elevations.empty() || sky.visibilities.empty()) {
        return configurations;
    }
    const PragueInterpolation v = prague_interpolation(visibility, sky.visibilities);
    const PragueInterpolation e = prague_interpolation(elevation_degrees, sky.elevations);
    const double fv = v.factor < kNegligibleFactor ? 0.0 : v.factor;
    const double fe = e.factor < kNegligibleFactor ? 0.0 : e.factor;
    const std::size_t v1 = std::min(v.index + 1, sky.visibilities.size() - 1);
    const std::size_t e1 = std::min(e.index + 1, sky.elevations.size() - 1);
    // lerp(lerp(R00, R01, fe), lerp(R10, R11, fe), fv), expanded.
    configurations.blocks = {
        sky.block(v.index, e.index),
        sky.block(v.index, e1),
        sky.block(v1, e.index),
        sky.block(v1, e1)};
    configurations.weights = {
        (1.0 - fv) * (1.0 - fe),
        (1.0 - fv) * fe,
        fv * (1.0 - fe),
        fv * fe};
    return configurations;
}

double prague_view_correction() {
    // computeParameters: sqrt(d^2 - R^2) / d with d = R + 50 m, the distance
    // from the earth's centre to the shifted viewpoint.
    const double distance = kPraguePlanetRadius + kPragueObserverAltitude;
    return std::sqrt(distance * distance - kPraguePlanetRadius * kPraguePlanetRadius) / distance;
}

std::array<double, 3> prague_shadow_direction(const std::array<double, 3>& sun) {
    // computeParameters: (cos(e + pi/2) cos(az), cos(e + pi/2) sin(az),
    // sin(e + pi/2)), z up, for a sun at elevation e and azimuth az; here
    // -sin(e) times the sun's horizontal direction plus cos(e) up.
    const double horizontal = std::sqrt(sun[0] * sun[0] + sun[2] * sun[2]);
    if (!(horizontal > 0.0)) {
        return {1.0, 0.0, 0.0};
    }
    return {-sun[1] * sun[0] / horizontal, horizontal, -sun[1] * sun[2] / horizontal};
}

std::array<double, kPragueChannels> prague_sky_radiance(
    const PragueSky& sky,
    const PragueConfigurations& configurations,
    const std::array<double, 3>& view,
    const std::array<double, 3>& sun) {
    std::array<double, kPragueChannels> radiance{};
    if (sky.values.empty()) {
        return radiance;
    }
    // computeParameters at the origin: gamma the angle to the sun, zero the
    // zenith angle of the altitude-corrected view and alpha, while the sun is
    // below the horizon, that view's angle to the shadow direction instead.
    const std::array<double, 3> up{0.0, 1.0, 0.0};
    const std::array<double, 3> corrected =
        normalized({view[0], view[1] + prague_view_correction(), view[2]});
    const double gamma = unit_angle(view, sun);
    const double zero = unit_angle(corrected, up);
    const double alpha = sun[1] < 0.0 ? unit_angle(corrected, prague_shadow_direction(sun)) : zero;
    const float* const breaks = sky.values.data();
    const PragueInterpolation g = interpolation(gamma, breaks, sky.sun_breaks);
    const PragueInterpolation a = interpolation(alpha, breaks + sky.sun_breaks, sky.zenith_breaks);
    const PragueInterpolation z =
        interpolation(zero, breaks + sky.sun_breaks + sky.zenith_breaks, sky.emphasis_breaks);
    // At the last break the factor is 0 and the row itself stands in for the
    // next.
    const std::size_t sun_next = g.index + 1 < sky.sun_breaks ? kPragueRowFloats : 0;
    const std::size_t zenith_next = a.index + 1 < sky.zenith_breaks ? kPragueRowFloats : 0;
    const std::size_t emphasis_next = z.index + 1 < sky.emphasis_breaks ? kPragueChannels : 0;
    for (std::size_t k = 0; k < configurations.blocks.size(); ++k) {
        const double weight = configurations.weights[k];
        if (!(weight > 0.0)) {
            continue;
        }
        // The reference's reconstruct for each channel, as the shaders take
        // it: the rank-9 sums at the four pairs of breaks around gamma and
        // alpha (the frame's tables, shaders/world_rt_sky_tables.comp),
        // interpolated bilinearly, which is the reference's sum of the
        // interpolated functions.
        const float* const block = sky.values.data() + configurations.blocks[k];
        const float* const sun_row = block + g.index * kPragueRowFloats;
        const float* const zenith_row = block + sky.block_zenith_offset + a.index * kPragueRowFloats;
        const float* const emphasis_row = block + sky.block_emphasis_offset + z.index * kPragueChannels;
        for (std::size_t channel = 0; channel < static_cast<std::size_t>(kPragueChannels); ++channel) {
            const auto sums = [&](const std::size_t sun_offset, const std::size_t zenith_offset) {
                double value = 0.0;
                for (std::size_t term = 0; term < static_cast<std::size_t>(kPragueRank); ++term) {
                    const std::size_t lane = channel * kPragueRank + term;
                    value += static_cast<double>(sun_row[sun_offset + lane])
                        * static_cast<double>(zenith_row[zenith_offset + lane]);
                }
                return value;
            };
            const auto between = [](const double from, const double to, const double factor) {
                return (to - from) * factor + from;
            };
            const double low = between(sums(0, 0), sums(sun_next, 0), g.factor);
            const double high = between(sums(0, zenith_next), sums(sun_next, zenith_next), g.factor);
            const double sum = between(low, high, a.factor);
            const double emphasis =
                piecewise_linear(emphasis_row[channel], emphasis_row[emphasis_next + channel], z.factor);
            radiance[channel] += weight * std::max(sum * emphasis, 0.0);
        }
    }
    return radiance;
}

PragueConfigurations prague_transmittance_configurations(const PragueSky& sky, const double visibility) {
    PragueConfigurations configurations{};
    if (sky.transmittance_visibilities.empty()) {
        return configurations;
    }
    // transmittance: the visibility between the transmittance's own nodes,
    // the upper one only for a factor above 0 (no 1e-6 threshold here);
    // interpolateTrans: the observer's altitude between its two nodes.
    const PragueInterpolation v = prague_interpolation(visibility, sky.transmittance_visibilities);
    const std::size_t v1 = std::min(v.index + 1, sky.transmittance_visibilities.size() - 1);
    const double fv = v.factor;
    const double fa = sky.transmittance_altitude_factor;
    // lerp(lerp(T00, T01, fa), lerp(T10, T11, fa), fv), expanded.
    configurations.blocks = {
        sky.transmittance_block(v.index, 0),
        sky.transmittance_block(v.index, 1),
        sky.transmittance_block(v1, 0),
        sky.transmittance_block(v1, 1)};
    configurations.weights = {
        (1.0 - fv) * (1.0 - fa),
        (1.0 - fv) * fa,
        fv * (1.0 - fa),
        fv * fa};
    return configurations;
}

std::array<double, kPragueChannels> prague_transmittance(
    const PragueSky& sky,
    const PragueConfigurations& configurations,
    const std::array<double, 3>& view) {
    std::array<double, kPragueChannels> transmittance{};
    const std::size_t distances = sky.transmittance_distances;
    if (sky.values.empty() || distances == 0) {
        return transmittance;
    }
    // getInterpolationParameterTrans(parameter, distances, 4): the node
    // below the parameter and nonlerp's factor, (u - a^4) / (b^4 - a^4)
    // between the nodes' parameters a and b; 0 at the last node.
    const double u = transmittance_distance(view);
    const double parameter = std::sqrt(std::sqrt(u));
    const std::size_t index =
        std::min(static_cast<std::size_t>(parameter * static_cast<double>(distances)), distances - 1);
    double factor = 0.0;
    if (index + 1 < distances) {
        const double a = static_cast<double>(index) / static_cast<double>(distances);
        const double b = static_cast<double>(index + 1) / static_cast<double>(distances);
        factor = std::clamp((u - a * a * a * a) / (b * b * b * b - a * a * a * a), 0.0, 1.0);
    }
    const std::size_t next = index + 1 < distances ? static_cast<std::size_t>(kPragueChannels) : 0;
    // reconstructTrans: each configuration's rank-12 sum at the two distance
    // nodes, interpolated and not below 0; the blocks hold the sums. The
    // dataset stores the transmittance's square root, so the interpolated
    // sum is squared.
    std::array<double, kPragueChannels> root{};
    for (std::size_t k = 0; k < configurations.blocks.size(); ++k) {
        const double weight = configurations.weights[k];
        if (!(weight > 0.0)) {
            continue;
        }
        const float* const sums =
            sky.values.data() + configurations.blocks[k] + index * static_cast<std::size_t>(kPragueChannels);
        for (std::size_t channel = 0; channel < root.size(); ++channel) {
            const double sum = (1.0 - factor) * static_cast<double>(sums[channel])
                + factor * static_cast<double>(sums[next + channel]);
            root[channel] += weight * std::max(sum, 0.0);
        }
    }
    for (std::size_t channel = 0; channel < root.size(); ++channel) {
        transmittance[channel] = root[channel] * root[channel];
    }
    return transmittance;
}

}  // namespace renderer::sky
