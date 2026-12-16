#include "cie_colour.h"

#include <cmath>
#include <cstddef>

namespace renderer::material {
namespace {

// CODATA 2018: the second radiation constant hc/k (m K).
constexpr double kSecondRadiationConstant = 1.438776877e-2;

// ITU-R BT.709-6: the primaries' and the D65 white's chromaticities (x, y).
constexpr double kRec709Primaries[3][2] = {{0.640, 0.330}, {0.300, 0.600}, {0.150, 0.060}};
constexpr double kD65[2] = {0.3127, 0.3290};

using Matrix3 = std::array<std::array<double, 3>, 3>;

Matrix3 inverse(const Matrix3& m) {
    const double c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    const double c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    const double c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    const double determinant = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    Matrix3 result{};
    result[0][0] = c00 / determinant;
    result[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / determinant;
    result[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / determinant;
    result[1][0] = c01 / determinant;
    result[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / determinant;
    result[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / determinant;
    result[2][0] = c02 / determinant;
    result[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / determinant;
    result[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / determinant;
    return result;
}

// SMPTE RP 177-1993: the XYZ of each primary, scaled so that rgb (1, 1, 1)
// is the white at Y = 1, are the columns of the matrix from rgb to XYZ.
const Matrix3& rec709_from_xyz_matrix() {
    static const Matrix3 matrix = [] {
        Matrix3 primaries{};
        for (int primary = 0; primary < 3; ++primary) {
            const double x = kRec709Primaries[primary][0];
            const double y = kRec709Primaries[primary][1];
            primaries[0][primary] = x / y;
            primaries[1][primary] = 1.0;
            primaries[2][primary] = (1.0 - x - y) / y;
        }
        const double white[3] = {kD65[0] / kD65[1], 1.0, (1.0 - kD65[0] - kD65[1]) / kD65[1]};
        const Matrix3 to_primaries = inverse(primaries);
        Matrix3 xyz_from_rgb{};
        for (int primary = 0; primary < 3; ++primary) {
            const double scale = to_primaries[primary][0] * white[0]
                + to_primaries[primary][1] * white[1]
                + to_primaries[primary][2] * white[2];
            for (int row = 0; row < 3; ++row) {
                xyz_from_rgb[row][primary] = primaries[row][primary] * scale;
            }
        }
        return inverse(xyz_from_rgb);
    }();
    return matrix;
}

Matrix3 product(const Matrix3& a, const Matrix3& b) {
    Matrix3 result{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            for (int k = 0; k < 3; ++k) {
                result[row][column] += a[row][k] * b[k][column];
            }
        }
    }
    return result;
}

std::array<double, 3> applied(const Matrix3& m, const std::array<double, 3>& v) {
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]};
}

// The XYZ, at Y = 1, of a white at chromaticity xy.
std::array<double, 3> white_xyz(const std::array<double, 2>& xy) {
    return {xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]};
}

// CIE 1960 uv from CIE 1931 xy, and back (CIE 15:2004, section 8.1).
std::array<double, 2> uv_from_xy(const std::array<double, 2>& xy) {
    const double denominator = -2.0 * xy[0] + 12.0 * xy[1] + 3.0;
    return {4.0 * xy[0] / denominator, 6.0 * xy[1] / denominator};
}

std::array<double, 2> xy_from_uv(const std::array<double, 2>& uv) {
    const double denominator = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
    return {3.0 * uv[0] / denominator, 2.0 * uv[1] / denominator};
}

}  // namespace

double linear_from_srgb(const double encoded) {
    return encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
}

// Wyman, Sloan and Shirley 2013, "Simple Analytic Approximations to the CIE
// XYZ Color Matching Functions", JCGT 2(2): 1-11, listing 1.
std::array<double, 3> cie_1931_xyz(const double wave) {
    const double x1 = (wave - 442.0) * (wave < 442.0 ? 0.0624 : 0.0374);
    const double x2 = (wave - 599.8) * (wave < 599.8 ? 0.0264 : 0.0323);
    const double x3 = (wave - 501.1) * (wave < 501.1 ? 0.0490 : 0.0382);
    const double y1 = (wave - 568.8) * (wave < 568.8 ? 0.0213 : 0.0247);
    const double y2 = (wave - 530.9) * (wave < 530.9 ? 0.0613 : 0.0322);
    const double z1 = (wave - 437.0) * (wave < 437.0 ? 0.0845 : 0.0278);
    const double z2 = (wave - 459.0) * (wave < 459.0 ? 0.0385 : 0.0725);
    return {
        0.362 * std::exp(-0.5 * x1 * x1)
            + 1.056 * std::exp(-0.5 * x2 * x2)
            - 0.065 * std::exp(-0.5 * x3 * x3),
        0.821 * std::exp(-0.5 * y1 * y1) + 0.286 * std::exp(-0.5 * y2 * y2),
        1.217 * std::exp(-0.5 * z1 * z1) + 0.681 * std::exp(-0.5 * z2 * z2)};
}

double planck_relative_radiance(const double nanometres, const double kelvin) {
    const double metres = nanometres * 1.0e-9;
    return 1.0
        / (std::pow(metres, 5.0) * std::expm1(kSecondRadiationConstant / (metres * kelvin)));
}

std::array<double, 3> rec709_from_xyz(const double x, const double y, const double z) {
    return applied(rec709_from_xyz_matrix(), {x, y, z});
}

std::array<double, 3> planckian_xyz(const double kelvin) {
    // Summed per nanometre over the observer's 360-830 nm.
    std::array<double, 3> xyz{};
    for (int step = 360; step < 830; ++step) {
        const double nanometres = static_cast<double>(step) + 0.5;
        const double radiance = planck_relative_radiance(nanometres, kelvin);
        const std::array<double, 3> observer = cie_1931_xyz(nanometres);
        for (int axis = 0; axis < 3; ++axis) {
            xyz[static_cast<std::size_t>(axis)] += radiance * observer[static_cast<std::size_t>(axis)];
        }
    }
    return xyz;
}

std::array<double, 2> planckian_xy(const double kelvin) {
    const std::array<double, 3> xyz = planckian_xyz(kelvin);
    const double sum = xyz[0] + xyz[1] + xyz[2];
    return {xyz[0] / sum, xyz[1] / sum};
}

// CIE 15:2004, section 3.1, equations 3.3 and 3.4.
std::array<double, 2> daylight_xy(const double kelvin) {
    const double t = kelvin;
    const double x = t <= 7000.0
        ? -4.6070e9 / (t * t * t) + 2.9678e6 / (t * t) + 0.09911e3 / t + 0.244063
        : -2.0064e9 / (t * t * t) + 1.9018e6 / (t * t) + 0.24748e3 / t + 0.237040;
    return {x, -3.000 * x * x + 2.870 * x - 0.275};
}

std::array<double, 2> offset_by_duv(
    const std::array<double, 2>& xy,
    const double kelvin,
    const double duv) {
    if (duv == 0.0) {
        return xy;
    }
    // The locus's tangent by a central difference of a thousandth of the
    // temperature, and its normal on the green side (v rising).
    const std::array<double, 2> low = uv_from_xy(planckian_xy(kelvin * 0.999));
    const std::array<double, 2> high = uv_from_xy(planckian_xy(kelvin * 1.001));
    double normal_u = -(high[1] - low[1]);
    double normal_v = high[0] - low[0];
    if (normal_v < 0.0) {
        normal_u = -normal_u;
        normal_v = -normal_v;
    }
    const double length = std::hypot(normal_u, normal_v);
    const std::array<double, 2> uv = uv_from_xy(xy);
    return xy_from_uv({uv[0] + duv * normal_u / length, uv[1] + duv * normal_v / length});
}

std::optional<std::array<std::array<double, 3>, 3>> cat16_rec709_to_d65(const std::array<double, 2>& source_xy) {
    if (!(source_xy[0] > 0.0 && source_xy[1] > 0.0 && source_xy[0] + source_xy[1] < 1.0)) {
        return std::nullopt;
    }
    // Li et al. 2017, "Comprehensive color solutions: CAM16, CAT16, and
    // CAM16-UCS", Color Research & Application 42(6):703-718: M16, CAT16's
    // sharpened cone space from XYZ.
    static constexpr Matrix3 kCat16 = {{
        {0.401288, 0.650173, -0.051461},
        {-0.250268, 1.204414, 0.045854},
        {-0.002079, 0.048952, 0.953127}}};
    // Full adaptation (D = 1): von Kries scaling in that space, of whites at
    // Y = 1, so the source white keeps its luminance and becomes D65's.
    const std::array<double, 3> source = applied(kCat16, white_xyz(source_xy));
    if (!(source[0] > 0.0 && source[1] > 0.0 && source[2] > 0.0)) {
        return std::nullopt;
    }
    const std::array<double, 3> destination = applied(kCat16, white_xyz({kD65[0], kD65[1]}));
    Matrix3 scale{};
    for (int axis = 0; axis < 3; ++axis) {
        scale[axis][axis] = destination[static_cast<std::size_t>(axis)] / source[static_cast<std::size_t>(axis)];
    }
    const Matrix3& rec709_from_xyz_m = rec709_from_xyz_matrix();
    return product(
        product(product(rec709_from_xyz_m, inverse(kCat16)), product(scale, kCat16)),
        inverse(rec709_from_xyz_m));
}

}  // namespace renderer::material
