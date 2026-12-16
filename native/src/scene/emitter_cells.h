#pragma once

// Where a masked emitter glows (section_hit_blob.h, GpuEmitterCell): its
// glowing texels, merged into rectangles of its UVs
// (section_proxy_resources.cpp, append_masked_emitter), cut along each of
// its triangles, corners 0, 1, 2 and 0, 2, 3, into triangles of their own. A
// triangle's UVs are affine in its barycentrics, as the hit shaders
// interpolate them (HitUv), so a cell covers the very texels its rectangle
// does, and one light of the quad's draws its glow as the quad's many
// rectangles each had been one light.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "section_hit_blob.h"

namespace renderer::scene {

// A rectangle of a quad's UVs that glows alike: its bounds, and what it
// gives off as a GpuEmitterCell does.
struct EmitterGlowRectangle {
    double u0 = 0.0;
    double v0 = 0.0;
    double u1 = 0.0;
    double v1 = 0.0;
    std::int32_t colour = 0;
    float luminance = 0.0f;
};

namespace emitter_cells_detail {

using Point = std::array<double, 2>;

// The part of a convex polygon on the side of the line through a and b
// where side * cross(b - a, p - a) is not negative (Sutherland and Hodgman
// 1974, one edge's pass).
inline std::vector<Point> clipped(const std::vector<Point>& polygon, const Point& a, const Point& b, const double side) {
    const auto distance = [&](const Point& p) {
        return side * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]));
    };
    std::vector<Point> kept;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        const Point& from = polygon[i];
        const Point& to = polygon[(i + 1) % polygon.size()];
        const double d_from = distance(from);
        const double d_to = distance(to);
        if (d_from >= 0.0) {
            kept.push_back(from);
        }
        if ((d_from > 0.0 && d_to < 0.0) || (d_from < 0.0 && d_to > 0.0)) {
            const double t = d_from / (d_from - d_to);
            kept.push_back(Point{from[0] + t * (to[0] - from[0]), from[1] + t * (to[1] - from[1])});
        }
    }
    return kept;
}

inline std::uint32_t unorm16(const double value) {
    return static_cast<std::uint32_t>(std::lround(std::clamp(value, 0.0, 1.0) * 65535.0));
}

}  // namespace emitter_cells_detail

// The cells of an emitter quad whose corners have the UVs `uv` and that
// glows over `rectangles`, as a block GpuEmitterCellsHeader heads: empty
// where no rectangle covers any of its triangles.
inline std::vector<std::byte> emitter_cell_block(
    const double (&uv)[4][2], const std::span<const EmitterGlowRectangle> rectangles) {
    using namespace emitter_cells_detail;
    GpuEmitterCellsHeader header{};
    std::vector<GpuEmitterCell> cells[2];
    for (int triangle = 0; triangle < 2; ++triangle) {
        const Point w0{uv[0][0], uv[0][1]};
        const Point w1{uv[1 + triangle][0], uv[1 + triangle][1]};
        const Point w2{uv[2 + triangle][0], uv[2 + triangle][1]};
        const double d1[2] = {w1[0] - w0[0], w1[1] - w0[1]};
        const double d2[2] = {w2[0] - w0[0], w2[1] - w0[1]};
        const double determinant = d1[0] * d2[1] - d1[1] * d2[0];
        if (!(std::abs(determinant) > 1.0e-12)) {
            continue;
        }
        const double side = determinant > 0.0 ? 1.0 : -1.0;
        double covered = 0.0;
        std::vector<double> running;
        for (const EmitterGlowRectangle& rectangle : rectangles) {
            if (!(rectangle.luminance > 0.0f)) {
                continue;
            }
            std::vector<Point> polygon = {
                {rectangle.u0, rectangle.v0}, {rectangle.u1, rectangle.v0},
                {rectangle.u1, rectangle.v1}, {rectangle.u0, rectangle.v1}};
            polygon = clipped(polygon, w0, w1, side);
            polygon = clipped(polygon, w1, w2, side);
            polygon = clipped(polygon, w2, w0, side);
            // A fan of the convex part, each corner as its barycentrics.
            for (std::size_t k = 1; k + 1 < polygon.size(); ++k) {
                GpuEmitterCell cell{};
                double b[3][2]{};
                const Point* const corners[3] = {&polygon[0], &polygon[k], &polygon[k + 1]};
                for (int corner = 0; corner < 3; ++corner) {
                    const double q[2] = {(*corners[corner])[0] - w0[0], (*corners[corner])[1] - w0[1]};
                    const std::uint32_t b1 = unorm16((q[0] * d2[1] - q[1] * d2[0]) / determinant);
                    const std::uint32_t b2 = unorm16((d1[0] * q[1] - d1[1] * q[0]) / determinant);
                    cell.corners[corner] = b1 | (b2 << 16);
                    b[corner][0] = static_cast<double>(b1) / 65535.0;
                    b[corner][1] = static_cast<double>(b2) / 65535.0;
                }
                // Its part of the triangle, whose barycentrics span 1/2, as
                // its stored corners hold it.
                const double part = std::abs((b[1][0] - b[0][0]) * (b[2][1] - b[0][1])
                    - (b[2][0] - b[0][0]) * (b[1][1] - b[0][1]));
                if (!(part > 0.0)) {
                    continue;
                }
                covered += part;
                running.push_back(covered);
                cell.colour = rectangle.colour;
                cell.luminance = rectangle.luminance;
                cells[triangle].push_back(cell);
            }
        }
        if (cells[triangle].empty()) {
            continue;
        }
        for (std::size_t k = 0; k < running.size(); ++k) {
            cells[triangle][k].cumulative = static_cast<float>(running[k] / covered);
        }
        cells[triangle].back().cumulative = 1.0f;
        header.count[triangle] = static_cast<std::uint32_t>(cells[triangle].size());
        header.covered[triangle] = static_cast<float>(covered);
    }
    if (cells[0].empty() && cells[1].empty()) {
        return {};
    }
    std::vector<std::byte> block(sizeof(header) + (cells[0].size() + cells[1].size()) * sizeof(GpuEmitterCell));
    std::memcpy(block.data(), &header, sizeof(header));
    std::byte* at = block.data() + sizeof(header);
    for (const std::vector<GpuEmitterCell>& triangle_cells : cells) {
        if (!triangle_cells.empty()) {
            std::memcpy(at, triangle_cells.data(), triangle_cells.size() * sizeof(GpuEmitterCell));
            at += triangle_cells.size() * sizeof(GpuEmitterCell);
        }
    }
    return block;
}

}  // namespace renderer::scene
