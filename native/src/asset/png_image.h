#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Asset pipeline (north_star.md §2.1): native reads resource-pack textures
// DIRECTLY. This is the lowest layer - decode a resource-pack PNG to 8-bit RGBA.
// No Vulkan dependency so it is unit-testable on the CPU; the material/upload
// layer turns a PngImage into the DLSS-D diffuse/specular/normal guide surfaces.

namespace renderer::asset {

struct PngImage {
    int width = 0;
    int height = 0;
    // width*height*4 bytes, row-major, top-left origin, 8-bit non-premultiplied RGBA.
    std::vector<std::uint8_t> rgba;

    bool valid() const {
        return width > 0 && height > 0 &&
               rgba.size() == static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u;
    }
};

// Decode a PNG file to 8-bit RGBA (forces 4 channels). Throws std::runtime_error
// on missing/corrupt input (fail-closed; callers never receive a half-built image).
PngImage load_png_rgba(const std::string& path);

// Decode a PNG already in memory (e.g. read out of a pack archive) to 8-bit RGBA.
PngImage load_png_rgba_from_memory(const std::uint8_t* data, std::size_t size);

}  // namespace renderer::asset
