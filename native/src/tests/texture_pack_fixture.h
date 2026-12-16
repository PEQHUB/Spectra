#pragma once

// A directory resource pack a test writes, and texture stores over it that
// load on the CPU alone (no uploads).

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "asset/resource_pack_stack.h"
#include "texture/texture_store.h"

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace renderer::tests {

class TexturePackFixture {
public:
    TexturePackFixture()
        : root_(std::filesystem::temp_directory_path()
              / ("r2-texture-pack-"
                  + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        std::filesystem::create_directories(root_);
    }
    ~TexturePackFixture() {
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }
    TexturePackFixture(const TexturePackFixture&) = delete;
    TexturePackFixture& operator=(const TexturePackFixture&) = delete;

    // The texture's PNG ("minecraft:block/stone", or "block/stone" in
    // minecraft), its texels 0xAARRGGBB row by row.
    void texture(const std::string& texture_id, int width, int height, const std::vector<std::uint32_t>& argb) const {
        const std::size_t colon = texture_id.find(':');
        const std::string space = colon == std::string::npos ? "minecraft" : texture_id.substr(0, colon);
        const std::string path = colon == std::string::npos ? texture_id : texture_id.substr(colon + 1);
        png("assets/" + space + "/textures/" + path + ".png", width, height, argb);
    }

    // A PNG anywhere in the pack, by its path from the pack's root.
    void png(const std::string& relative, int width, int height, const std::vector<std::uint32_t>& argb) const {
        const std::filesystem::path file = root_ / relative;
        std::filesystem::create_directories(file.parent_path());
        std::vector<unsigned char> rgba;
        for (const std::uint32_t texel : argb) {
            rgba.push_back(static_cast<unsigned char>(texel >> 16));
            rgba.push_back(static_cast<unsigned char>(texel >> 8));
            rgba.push_back(static_cast<unsigned char>(texel));
            rgba.push_back(static_cast<unsigned char>(texel >> 24));
        }
        if (stbi_write_png(file.string().c_str(), width, height, 4, rgba.data(), width * 4) == 0) {
            throw std::runtime_error("texture pack fixture could not write a PNG");
        }
    }

    // Any file of the pack, by its path from the pack's root.
    void file(const std::string& relative, const std::vector<std::uint8_t>& bytes) const {
        const std::filesystem::path path = root_ / relative;
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary).write(
            reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    std::shared_ptr<const asset::ResourcePackStack> packs() const {
        auto packs = std::make_shared<asset::ResourcePackStack>();
        asset::ResourcePackSource source;
        source.pack_id = "test-pack";
        source.kind = asset::ResourceSourceKind::Directory;
        source.layers = {{asset::ResourceSourceKind::Directory, root_.string(), "", 0}};
        packs->set_sources({source});
        return packs;
    }

    std::shared_ptr<texture::TextureStore> store() const {
        return std::make_shared<texture::TextureStore>(packs(), nullptr);
    }

private:
    std::filesystem::path root_;
};

}  // namespace renderer::tests
