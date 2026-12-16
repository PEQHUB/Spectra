#include "png_image.h"

#include <stdexcept>
#include <string>

// stb_image is the PNG decoder (public domain; pinned - see
// native/third_party/stb/STB_PINNED_COMMIT.txt). Resource packs are PNG by the
// Minecraft spec, so restrict the decoder to PNG. The implementation lives in
// this single translation unit. stb is not /W4-clean, so silence its warnings
// locally without relaxing the project's strict flags elsewhere.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "stb_image.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace renderer::asset {
namespace {

PngImage adopt_stbi_rgba(stbi_uc* pixels, int width, int height, const std::string& source) {
    if (pixels == nullptr) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error("png decode failed (" + source + "): " +
                                 (reason != nullptr ? reason : "unknown"));
    }
    PngImage image;
    image.width = width;
    image.height = height;
    const std::size_t bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u;
    image.rgba.assign(pixels, pixels + bytes);
    stbi_image_free(pixels);
    return image;
}

}  // namespace

PngImage load_png_rgba(const std::string& path) {
    int width = 0;
    int height = 0;
    int channels_in_file = 0;
    stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels_in_file, 4);
    return adopt_stbi_rgba(pixels, width, height, path);
}

PngImage load_png_rgba_from_memory(const std::uint8_t* data, std::size_t size) {
    if (data == nullptr || size == 0) {
        throw std::runtime_error("png decode failed (memory): empty buffer");
    }
    int width = 0;
    int height = 0;
    int channels_in_file = 0;
    stbi_uc* pixels = stbi_load_from_memory(
        data, static_cast<int>(size), &width, &height, &channels_in_file, 4);
    return adopt_stbi_rgba(pixels, width, height, "memory");
}

}  // namespace renderer::asset
