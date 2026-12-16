#include "bright_stars.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "../material/cie_colour.h"

namespace renderer::sky {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadiansPerDegree = kPi / 180.0;

// Willmer 2018, "The Absolute Magnitude of the Sun in Several Filters", ApJS
// 236: 47, table 3: the sun's apparent magnitude in Johnson V (Vega system).
constexpr double kSunV = -26.76;

// The cell a unit direction in the equatorial frame falls in: the face of
// its largest component, by its sign, and the other two over it, in order,
// as the row's and the column's coordinates; the same in the shaders
// (world_rt_sky.glsl, brightStarCell).
std::uint32_t cube_cell(const std::array<double, 3>& e) {
    const double ax = std::abs(e[0]);
    const double ay = std::abs(e[1]);
    const double az = std::abs(e[2]);
    std::uint32_t face = 0;
    double column = 0.0;
    double row = 0.0;
    if (ax >= ay && ax >= az) {
        face = e[0] > 0.0 ? 0u : 1u;
        column = e[1] / ax;
        row = e[2] / ax;
    } else if (ay >= az) {
        face = e[1] > 0.0 ? 2u : 3u;
        column = e[0] / ay;
        row = e[2] / ay;
    } else {
        face = e[2] > 0.0 ? 4u : 5u;
        column = e[0] / az;
        row = e[1] / az;
    }
    const auto index = [](const double t) {
        return std::min(
            static_cast<std::uint32_t>(std::max((t * 0.5 + 0.5) * kBrightStarCells, 0.0)), kBrightStarCells - 1u);
    };
    return (face * kBrightStarCells + index(row)) * kBrightStarCells + index(column);
}

std::array<double, 3> normalised(const std::array<double, 3>& v) {
    const double length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return {v[0] / length, v[1] / length, v[2] / length};
}

}  // namespace

BrightStarTable bright_star_table(const std::array<double, 3>& sun_xyz) {
    const std::span<const BrightStar> catalogue = bright_star_catalogue();
    constexpr std::size_t kCells = 6u * kBrightStarCells * kBrightStarCells;
    std::vector<std::vector<std::uint32_t>> filed(kCells);
    BrightStarTable table;
    table.vectors.reserve(catalogue.size() * 8u);
    const std::array<double, 3> sun = material::rec709_from_xyz(sun_xyz[0], sun_xyz[1], sun_xyz[2]);
    const double reach = kBrightStarReachDegrees * kRadiansPerDegree;
    for (std::size_t index = 0; index < catalogue.size(); ++index) {
        const BrightStar& star = catalogue[index];
        const double alpha = static_cast<double>(star.right_ascension) / 10.0 / 86400.0 * 2.0 * kPi;
        const double delta = static_cast<double>(star.declination) / 3600.0 * kRadiansPerDegree;
        const std::array<double, 3> place{
            std::cos(delta) * std::cos(alpha), std::cos(delta) * std::sin(alpha), std::sin(delta)};
        // Filed where its centre falls and where the edge of its reach and a
        // ring half way out do, 16 and 8 points round: the cells are wider
        // than the reach, so it meets no cell those all miss but by its very
        // edge, where the spread has fallen past e^-6.
        const std::array<double, 3> east = normalised(
            std::abs(place[2]) < 0.9 ? std::array<double, 3>{-place[1], place[0], 0.0}
                                     : std::array<double, 3>{0.0, -place[2], place[1]});
        const std::array<double, 3> north{
            place[1] * east[2] - place[2] * east[1],
            place[2] * east[0] - place[0] * east[2],
            place[0] * east[1] - place[1] * east[0]};
        std::array<std::uint32_t, 25> cells{};
        std::size_t count = 0;
        const auto file = [&](const std::array<double, 3>& direction) {
            const std::uint32_t cell = cube_cell(direction);
            if (std::find(cells.begin(), cells.begin() + static_cast<std::ptrdiff_t>(count), cell)
                == cells.begin() + static_cast<std::ptrdiff_t>(count)) {
                cells[count++] = cell;
            }
        };
        file(place);
        for (const auto& [radius, points] : {std::pair{reach, 16}, std::pair{0.5 * reach, 8}}) {
            for (int point = 0; point < points; ++point) {
                const double phi = 2.0 * kPi * static_cast<double>(point) / static_cast<double>(points);
                const double across = std::sin(radius);
                std::array<double, 3> direction{};
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    direction[axis] = std::cos(radius) * place[axis]
                        + across * (std::cos(phi) * east[axis] + std::sin(phi) * north[axis]);
                }
                file(direction);
            }
        }
        for (std::size_t k = 0; k < count; ++k) {
            filed[cells[k]].push_back(static_cast<std::uint32_t>(index));
        }
        // Its light above the atmosphere, its V magnitude's against the
        // sun's, coloured by its black body.
        const double luminance = sun_xyz[1] * std::pow(10.0, -0.4 * (static_cast<double>(star.v) / 100.0 - kSunV));
        const std::array<double, 3> body =
            material::planckian_xyz(std::clamp(black_body_kelvin(static_cast<double>(star.b_minus_v) / 100.0), 1000.0, 40000.0));
        const double scale = luminance / body[1];
        const std::array<double, 3> light =
            material::rec709_from_xyz(body[0] * scale, luminance, body[2] * scale);
        table.vectors.insert(table.vectors.end(), {
            static_cast<float>(place[0]), static_cast<float>(place[1]), static_cast<float>(place[2]), 0.0f,
            static_cast<float>(std::max(light[0], 0.0) / sun[0]),
            static_cast<float>(std::max(light[1], 0.0) / sun[1]),
            static_cast<float>(std::max(light[2], 0.0) / sun[2]), 0.0f});
    }
    table.words.resize(2u * kCells);
    for (std::size_t cell = 0; cell < kCells; ++cell) {
        table.words[2u * cell] = static_cast<std::uint32_t>(table.words.size());
        table.words[2u * cell + 1u] = static_cast<std::uint32_t>(filed[cell].size());
        table.words.insert(table.words.end(), filed[cell].begin(), filed[cell].end());
    }
    return table;
}

}  // namespace renderer::sky
