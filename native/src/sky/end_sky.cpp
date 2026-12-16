#include "end_sky.h"

#include <algorithm>
#include <cstddef>
#include <vector>

#include "../asset/png_image.h"
#include "../asset/resource_pack_stack.h"
#include "../material/cie_colour.h"
#include "../scene/section_hit_blob.h"

namespace renderer::sky {

std::optional<EndSkyGrid> end_sky_grid(const asset::ResourcePackStack& stack) noexcept {
    try {
        const std::optional<std::vector<std::uint8_t>> bytes = stack.load_texture_png("minecraft:environment/end_sky");
        if (!bytes.has_value() || bytes->empty()) {
            return std::nullopt;
        }
        const asset::PngImage image = asset::load_png_rgba_from_memory(bytes->data(), bytes->size());
        if (!image.valid()) {
            return std::nullopt;
        }
        constexpr double kVertexColour = 40.0 / 255.0;
        const double white = scene::emitter_luminance(15);
        const std::size_t width = static_cast<std::size_t>(image.width);
        const std::size_t height = static_cast<std::size_t>(image.height);
        // The radiance one texel shows: its colour times the vertex colour,
        // over the black behind it by its alpha.
        const auto texel = [&](const std::size_t x, const std::size_t y, double out[3]) {
            const std::uint8_t* rgba = image.rgba.data() + (y * width + x) * 4u;
            const double alpha = rgba[3] / 255.0;
            for (int channel = 0; channel < 3; ++channel) {
                out[channel] = white * alpha * material::linear_from_srgb(rgba[channel] / 255.0 * kVertexColour);
            }
        };
        std::vector<double> sums(kEndSkyCells * kEndSkyCells * 3u, 0.0);
        std::vector<std::uint32_t> counts(kEndSkyCells * kEndSkyCells, 0u);
        for (std::size_t y = 0; y < height; ++y) {
            const std::size_t row = std::min<std::size_t>((2u * y + 1u) * kEndSkyCells / (2u * height), kEndSkyCells - 1u);
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t column =
                    std::min<std::size_t>((2u * x + 1u) * kEndSkyCells / (2u * width), kEndSkyCells - 1u);
                double radiance[3];
                texel(x, y, radiance);
                const std::size_t cell = row * kEndSkyCells + column;
                for (int channel = 0; channel < 3; ++channel) {
                    sums[cell * 3u + channel] += radiance[channel];
                }
                ++counts[cell];
            }
        }
        EndSkyGrid grid{};
        for (std::size_t row = 0; row < kEndSkyCells; ++row) {
            for (std::size_t column = 0; column < kEndSkyCells; ++column) {
                const std::size_t cell = row * kEndSkyCells + column;
                double radiance[3];
                if (counts[cell] > 0) {
                    for (int channel = 0; channel < 3; ++channel) {
                        radiance[channel] = sums[cell * 3u + channel] / counts[cell];
                    }
                } else {
                    // A texture under 64 texels a side: the texel nearest the
                    // cell's centre, as vanilla's nearest sampling takes it.
                    texel(std::min(((2u * column + 1u) * width) / (2u * kEndSkyCells), width - 1u),
                        std::min(((2u * row + 1u) * height) / (2u * kEndSkyCells), height - 1u), radiance);
                }
                for (int channel = 0; channel < 3; ++channel) {
                    grid.cells[cell * 4u + channel] = static_cast<float>(radiance[channel]);
                }
                grid.cells[cell * 4u + 3u] = 1.0f;
            }
        }
        return grid;
    } catch (...) {
        return std::nullopt;
    }
}

}  // namespace renderer::sky
