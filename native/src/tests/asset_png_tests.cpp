#include "asset/png_image.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

// stb_image_write is test-only: it lets us build a known image, encode a real
// PNG, and prove load_png_rgba round-trips it byte-for-byte (PNG is lossless).
#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

void append_to_vector(void* context, void* data, int size) {
    auto* out = static_cast<std::vector<std::uint8_t>*>(context);
    auto* bytes = static_cast<std::uint8_t*>(data);
    out->insert(out->end(), bytes, bytes + size);
}

}  // namespace

int main() {
    // 2x2 RGBA, deliberately including a non-opaque alpha (128) to prove the
    // alpha channel survives the round-trip (no premultiply, no clobber).
    const std::uint8_t source[16] = {
        255, 0,   0,   255,   0,   255, 0,   255,
        0,   0,   255, 255,   255, 255, 0,   128,
    };

    // --- memory round-trip (the in-archive pack path) ---
    std::vector<std::uint8_t> encoded;
    const int wrote_mem = stbi_write_png_to_func(append_to_vector, &encoded, 2, 2, 4, source, 2 * 4);
    check(wrote_mem != 0 && !encoded.empty(), "encode PNG to memory");

    const renderer::asset::PngImage from_memory =
        renderer::asset::load_png_rgba_from_memory(encoded.data(), encoded.size());
    check(from_memory.width == 2 && from_memory.height == 2, "memory decode dimensions");
    check(from_memory.valid(), "memory decode buffer size invariant");
    bool memory_pixels_match = (from_memory.rgba.size() == 16);
    for (std::size_t i = 0; memory_pixels_match && i < 16; ++i) {
        memory_pixels_match = from_memory.rgba[i] == source[i];
    }
    check(memory_pixels_match, "memory decode pixels round-trip");

    // --- file round-trip (the on-disk pack path) ---
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "radser2_asset_png_test.png";
    const int wrote_file = stbi_write_png(tmp.string().c_str(), 2, 2, 4, source, 2 * 4);
    check(wrote_file != 0, "write PNG file");

    const renderer::asset::PngImage from_file = renderer::asset::load_png_rgba(tmp.string());
    check(from_file.width == 2 && from_file.height == 2 && from_file.valid(), "file decode dimensions");
    bool file_pixels_match = (from_file.rgba.size() == 16);
    for (std::size_t i = 0; file_pixels_match && i < 16; ++i) {
        file_pixels_match = from_file.rgba[i] == source[i];
    }
    check(file_pixels_match, "file decode pixels round-trip");

    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    if (g_failures == 0) {
        std::printf("native_asset_png_tests: all passed\n");
        return 0;
    }
    std::printf("native_asset_png_tests: %d failure(s)\n", g_failures);
    return 1;
}
