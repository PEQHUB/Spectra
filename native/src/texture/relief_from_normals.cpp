#include "texture/relief_from_normals.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>

namespace renderer::texture {
namespace {

using Complex = std::complex<double>;

// An image over this many texels (2048 x 2048) is left flat: its transforms
// would hold hundreds of megabytes, and no block's texture is that large.
constexpr std::size_t kMostTexels = std::size_t{1} << 22;
// Slopes of a normal that leans further than this are cut (z of 0.2, 79 degrees),
// as a texel the map stores edge-on has no finite slope.
constexpr double kLeastNormalZ = 0.2;
// The band of heights a texture's slopes integrate to that is kept, in cycles
// per metre: nothing below 2 (waves over half a metre long are not a texture's
// bumps; whole blocks would sink below their neighbours), all of it from 4
// (25 cm waves, a block's pits and cracks), a smooth step between. A normal
// map's slope over a wave is its height over the wave's length, so the heights
// of the waves kept stand a few centimetres at most, which is the scale the
// pack's own shading implies. Everything above 4 cycles/m is kept down to the
// texel, so the relief is as fine as the texture.
constexpr double kDroppedCyclesPerMetre = 2.0;
constexpr double kKeptCyclesPerMetre = 4.0;

bool is_power_of_two(const std::size_t count) {
    return count != 0 && (count & (count - 1)) == 0;
}

// An in-place radix-2 transform of `count` values `stride` apart.
void radix_two(Complex* values, const std::size_t count, const std::size_t stride, const bool inverse) {
    for (std::size_t i = 1, j = 0; i < count; ++i) {
        std::size_t bit = count >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i * stride], values[j * stride]);
        }
    }
    for (std::size_t length = 2; length <= count; length <<= 1) {
        const double angle = 2.0 * std::numbers::pi / static_cast<double>(length) * (inverse ? 1.0 : -1.0);
        const Complex step(std::cos(angle), std::sin(angle));
        const std::size_t half = length / 2;
        for (std::size_t start = 0; start < count; start += length) {
            Complex turn(1.0, 0.0);
            for (std::size_t k = 0; k < half; ++k) {
                const Complex a = values[(start + k) * stride];
                const Complex b = values[(start + k + half) * stride] * turn;
                values[(start + k) * stride] = a + b;
                values[(start + k + half) * stride] = a - b;
                turn *= step;
            }
        }
    }
}

// The transform of a line of any length `count`: radix-2 for a power of two,
// else Bluestein's chirp-z (a convolution with a chirp, which two radix-2
// transforms of the next power of two over 2 * count - 1 make), so that a
// stitched sheet of 6 blocks, 192 texels, is transformed at its own size
// rather than resampled onto another.
class LineTransform {
public:
    explicit LineTransform(const std::size_t count) : count_(count) {
        if (is_power_of_two(count)) {
            return;
        }
        padded_ = 1;
        while (padded_ < 2 * count - 1) {
            padded_ <<= 1;
        }
        chirp_.resize(count);
        for (std::size_t k = 0; k < count; ++k) {
            // k^2 modulo 2 * count keeps the angle exact for long lines.
            const std::size_t square = (k * k) % (2 * count);
            const double angle = -std::numbers::pi * static_cast<double>(square) / static_cast<double>(count);
            chirp_[k] = Complex(std::cos(angle), std::sin(angle));
        }
        kernel_.assign(padded_, Complex(0.0, 0.0));
        kernel_[0] = std::conj(chirp_[0]);
        for (std::size_t k = 1; k < count; ++k) {
            kernel_[k] = kernel_[padded_ - k] = std::conj(chirp_[k]);
        }
        radix_two(kernel_.data(), padded_, 1, false);
        scratch_.resize(padded_);
    }

    // In place, `count` values `stride` apart; the inverse is unscaled.
    void run(Complex* values, const std::size_t stride, const bool inverse) {
        if (padded_ == 0) {
            radix_two(values, count_, stride, inverse);
            return;
        }
        // The inverse as the conjugate of the forward transform of the conjugate.
        for (std::size_t k = 0; k < count_; ++k) {
            const Complex v = inverse ? std::conj(values[k * stride]) : values[k * stride];
            scratch_[k] = v * chirp_[k];
        }
        std::fill(scratch_.begin() + static_cast<std::ptrdiff_t>(count_), scratch_.end(), Complex(0.0, 0.0));
        radix_two(scratch_.data(), padded_, 1, false);
        for (std::size_t k = 0; k < padded_; ++k) {
            scratch_[k] *= kernel_[k];
        }
        radix_two(scratch_.data(), padded_, 1, true);
        const double scale = 1.0 / static_cast<double>(padded_);
        for (std::size_t k = 0; k < count_; ++k) {
            const Complex v = scratch_[k] * scale * chirp_[k];
            values[k * stride] = inverse ? std::conj(v) : v;
        }
    }

private:
    std::size_t count_;
    std::size_t padded_ = 0;  // 0 for a power of two
    std::vector<Complex> chirp_;
    std::vector<Complex> kernel_;
    std::vector<Complex> scratch_;
};

void transform_2d(std::vector<Complex>& grid, const std::size_t width, const std::size_t height, const bool inverse) {
    LineTransform across(width);
    for (std::size_t y = 0; y < height; ++y) {
        across.run(&grid[y * width], 1, inverse);
    }
    LineTransform down(height);
    for (std::size_t x = 0; x < width; ++x) {
        down.run(&grid[x], width, inverse);
    }
    if (inverse) {
        const double scale = 1.0 / static_cast<double>(width * height);
        for (Complex& value : grid) {
            value *= scale;
        }
    }
}

// The wave number of frequency `k` of `count` over `world_metres` (rad/m), 0 at
// the Nyquist frequency, whose sign a real signal does not fix.
double wave_number(const std::size_t k, const std::size_t count, const double world_metres) {
    if (2 * k == count) {
        return 0.0;
    }
    const double signed_k = k < count / 2 ? static_cast<double>(k) : static_cast<double>(k) - static_cast<double>(count);
    return 2.0 * std::numbers::pi * signed_k / world_metres;
}

// The transform of the smooth part of a field that does not wrap: the Fourier
// integration takes the field to repeat at its edges, and a pack's normals do
// not, the rows of a texture lean otherwise at its top than at its bottom. The
// jump across each seam would ring through every wave, so that the integrated
// heights stood in a long ridge and a long valley along each block's edge.
// This is the field's jump across them over the Laplacian's symbol (Moisan,
// "Periodic Plus Smooth Image Decomposition", 2011); the field less it wraps.
std::vector<Complex> smooth_component_transform(
    const std::vector<Complex>& field, const std::size_t width, const std::size_t height) {
    std::vector<Complex> smooth(field.size());
    for (std::size_t x = 0; x < width; ++x) {
        const Complex across = field[(height - 1) * width + x] - field[x];
        smooth[x] += across;
        smooth[(height - 1) * width + x] -= across;
    }
    for (std::size_t y = 0; y < height; ++y) {
        const Complex across = field[y * width + width - 1] - field[y * width];
        smooth[y * width] += across;
        smooth[y * width + width - 1] -= across;
    }
    transform_2d(smooth, width, height, false);
    for (std::size_t ky = 0; ky < height; ++ky) {
        for (std::size_t kx = 0; kx < width; ++kx) {
            const double symbol = 2.0 * std::cos(2.0 * std::numbers::pi * static_cast<double>(kx) / static_cast<double>(width))
                + 2.0 * std::cos(2.0 * std::numbers::pi * static_cast<double>(ky) / static_cast<double>(height)) - 4.0;
            smooth[ky * width + kx] = (kx == 0 && ky == 0) ? Complex(0.0, 0.0) : smooth[ky * width + kx] / symbol;
        }
    }
    return smooth;
}

}  // namespace

bool normal_frames_lack_height(const std::vector<Rgba8Image>& frames) {
    for (const Rgba8Image& frame : frames) {
        for (std::size_t i = 3; i < frame.texels.size(); i += 4) {
            if (frame.texels[i] != 255) {
                return false;
            }
        }
    }
    return true;
}

bool derive_height_from_normals(
    Rgba8Image& normal, const float depth_metres, const float world_width_m, const float world_height_m) {
    const std::uint32_t width = normal.width;
    const std::uint32_t height = normal.height;
    if (width < 4 || height < 4 || !(depth_metres > 0.0f) || !(world_width_m > 0.0f) || !(world_height_m > 0.0f)
        || normal.texels.size() != static_cast<std::size_t>(width) * height * 4
        || static_cast<std::size_t>(width) * height > kMostTexels) {
        return false;
    }

    // Per-texel slopes (-x / z, -y / z) in one complex field, at the image's own size.
    std::vector<Complex> slopes(static_cast<std::size_t>(width) * height);
    double strongest = 0.0;
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::uint8_t* texel = &normal.texels[(static_cast<std::size_t>(y) * width + x) * 4];
            double nx = texel[0] / 255.0 * 2.0 - 1.0;
            double ny = texel[1] / 255.0 * 2.0 - 1.0;
            const double flat = nx * nx + ny * ny;
            if (flat > 1.0) {
                nx /= std::sqrt(flat);
                ny /= std::sqrt(flat);
            }
            const double nz = std::max(std::sqrt(std::max(1.0 - nx * nx - ny * ny, 0.0)), kLeastNormalZ);
            const double su = -nx / nz;
            const double sv = -ny / nz;
            slopes[static_cast<std::size_t>(y) * width + x] = Complex(su, sv);
            strongest = std::max(strongest, std::max(std::abs(su), std::abs(sv)));
        }
    }
    if (!(strongest > 1.0e-3)) {
        return false;
    }

    // Both slope fields in one transform, less what does not wrap at their
    // edges, then each told apart by the symmetry of a real signal's, and the
    // surface whose slopes are nearest:
    // H = (-i wu P - i wv Q) / (wu^2 + wv^2), no mean slope (DC of 0).
    const std::vector<Complex> smooth = smooth_component_transform(slopes, width, height);
    transform_2d(slopes, width, height, false);
    for (std::size_t i = 0; i < slopes.size(); ++i) {
        slopes[i] -= smooth[i];
    }
    std::vector<Complex> surface(slopes.size());
    for (std::size_t ky = 0; ky < height; ++ky) {
        for (std::size_t kx = 0; kx < width; ++kx) {
            const double wu = wave_number(kx, width, static_cast<double>(world_width_m));
            const double wv = wave_number(ky, height, static_cast<double>(world_height_m));
            const double denominator = wu * wu + wv * wv;
            if (denominator == 0.0) {
                continue;
            }
            const double cycles_per_m = std::sqrt(denominator) / (2.0 * std::numbers::pi);
            const double along = std::clamp(
                (cycles_per_m - kDroppedCyclesPerMetre) / (kKeptCyclesPerMetre - kDroppedCyclesPerMetre),
                0.0, 1.0);
            const double gain = along * along * (3.0 - 2.0 * along);
            const Complex here = slopes[ky * width + kx];
            const Complex mirrored = std::conj(slopes[((height - ky) % height) * width + (width - kx) % width]);
            const Complex p = (here + mirrored) * 0.5;
            const Complex q = (here - mirrored) * Complex(0.0, -0.5);
            surface[ky * width + kx] = (Complex(0.0, -wu) * p + Complex(0.0, -wv) * q) * (gain / denominator);
        }
    }
    transform_2d(surface, width, height, true);

    // Heights (m) at the texels' own centres: alpha 255 at the highest, lower
    // by the depth below it over `depth_metres`, clamped at 0.
    double highest = -1.0e30;
    for (const Complex& value : surface) {
        highest = std::max(highest, value.real());
    }
    std::vector<std::uint8_t> alpha(surface.size());
    bool shows = false;
    for (std::size_t i = 0; i < surface.size(); ++i) {
        const double share = (highest - surface[i].real()) / static_cast<double>(depth_metres);
        const long step = std::lround(255.0 * (1.0 - std::clamp(share, 0.0, 1.0)));
        alpha[i] = static_cast<std::uint8_t>(step);
        shows |= step < 255;
    }
    if (!shows) {
        return false;
    }
    for (std::size_t i = 0; i < alpha.size(); ++i) {
        normal.texels[i * 4 + 3] = alpha[i];
    }
    return true;
}

}  // namespace renderer::texture
