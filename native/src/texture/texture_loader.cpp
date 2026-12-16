#include "texture_loader.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string_view>
#include <utility>

#include "asset/ctm_rules.h"
#include "asset/png_image.h"
#include "asset/properties_file.h"
#include "asset/resource_pack_stack.h"
#include "texture/relief_from_normals.h"

namespace renderer::texture {
namespace {

// Larger images are left out and counted: 64 Mi texels is a 4096x16384
// animation strip, 256 MiB decoded.
constexpr std::uint64_t kMaxImageTexels = 64ull * 1024 * 1024;

std::optional<Rgba8Image> decode(const std::shared_ptr<const std::vector<std::uint8_t>>& bytes) {
    if (!bytes || bytes->empty()) {
        return std::nullopt;
    }
    try {
        asset::PngImage png = asset::load_png_rgba_from_memory(bytes->data(), bytes->size());
        if (!png.valid()
            || static_cast<std::uint64_t>(png.width) * static_cast<std::uint64_t>(png.height) > kMaxImageTexels) {
            return std::nullopt;
        }
        return Rgba8Image{static_cast<std::uint32_t>(png.width), static_cast<std::uint32_t>(png.height),
            std::move(png.rgba)};
    } catch (...) {
        return std::nullopt;
    }
}


Rgba8Image crop(const Rgba8Image& image, std::uint32_t x0, std::uint32_t y0, std::uint32_t width, std::uint32_t height) {
    Rgba8Image out{width, height, std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height * 4u)};
    for (std::uint32_t y = 0; y < height; ++y) {
        const std::uint8_t* const row = image.texels.data() + ((static_cast<std::size_t>(y0) + y) * image.width + x0) * 4u;
        std::copy(row, row + static_cast<std::size_t>(width) * 4u, out.texels.data() + static_cast<std::size_t>(y) * width * 4u);
    }
    return out;
}

// The frames of an image as its animation cuts them, one per layer.
std::vector<Rgba8Image> frames_of(const Rgba8Image& image, std::uint32_t frame_width, std::uint32_t frame_height) {
    std::vector<Rgba8Image> frames;
    const std::uint32_t columns = image.width / frame_width;
    const std::uint32_t rows = image.height / frame_height;
    frames.reserve(static_cast<std::size_t>(columns) * rows);
    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t column = 0; column < columns; ++column) {
            frames.push_back(crop(image, column * frame_width, row * frame_height, frame_width, frame_height));
        }
    }
    return frames;
}

std::string mcmeta_text(const std::optional<std::vector<std::uint8_t>>& bytes) {
    return bytes ? std::string(bytes->begin(), bytes->end()) : std::string();
}

// A map's frames: its own .mcmeta's; else, when it is the albedo's image at
// another scale, the albedo's frames at that scale, playing with them; else
// the whole map, still.
struct CutImage {
    std::vector<Rgba8Image> frames;
    std::optional<TextureAnimation> animation;
    std::uint32_t frame_width = 0;
    std::uint32_t frame_height = 0;
};

std::optional<CutImage> cut_map(
    const Rgba8Image& image,
    const std::string& mcmeta,
    const Rgba8Image& albedo_image,
    const std::optional<TextureAnimation>& albedo_animation) {
    CutImage cut;
    bool malformed = false;
    cut.animation = parse_texture_animation(mcmeta, image.width, image.height, &malformed);
    if (malformed) {
        return std::nullopt;
    }
    if (cut.animation) {
        cut.frame_width = cut.animation->frame_width;
        cut.frame_height = cut.animation->frame_height;
    } else if (albedo_animation && image.width * albedo_image.height == image.height * albedo_image.width
               && (image.width * albedo_animation->frame_width) % albedo_image.width == 0
               && (image.height * albedo_animation->frame_height) % albedo_image.height == 0) {
        cut.frame_width = image.width * albedo_animation->frame_width / albedo_image.width;
        cut.frame_height = image.height * albedo_animation->frame_height / albedo_image.height;
        cut.animation = albedo_animation;
        cut.animation->frame_width = cut.frame_width;
        cut.animation->frame_height = cut.frame_height;
    } else {
        cut.frame_width = image.width;
        cut.frame_height = image.height;
    }
    if (cut.frame_width == 0 || cut.frame_height == 0) {
        return std::nullopt;
    }
    cut.frames = frames_of(image, cut.frame_width, cut.frame_height);
    return cut;
}

// LabPBR 1.2 stored F0 as its square root; 1.3 stores it linearly
// (shaderLABS LabPBR Material Standard, version history).
void specular_from_lab_pbr_12(Rgba8Image& image) {
    for (std::size_t i = 1; i < image.texels.size(); i += 4) {
        const std::uint8_t code = image.texels[i];
        if (code < 230) {
            const double root = code / 255.0;
            image.texels[i] = static_cast<std::uint8_t>(std::lround(root * root * 255.0));
        }
    }
}

// A normal map whose blue holds the normal's z, as tangent-space normal
// maps outside LabPBR do, carries no material AO: LabPBR would read it as
// occlusion and darken the texture. Judged on the texels tilted enough for
// z to differ from full AO; blue is z encoded either as (z + 1) / 2 or z.
bool blue_is_normal_z(const std::vector<Rgba8Image>& frames) {
    std::uint64_t tilted = 0;
    std::uint64_t matches = 0;
    for (const Rgba8Image& frame : frames) {
        for (std::size_t i = 0; i + 3 < frame.texels.size(); i += 4) {
            const std::uint8_t* const rgba = frame.texels.data() + i;
            if (rgba[0] == 0 && rgba[1] == 0) {
                continue;
            }
            const double x = rgba[0] / 255.0 * 2.0 - 1.0;
            const double y = rgba[1] / 255.0 * 2.0 - 1.0;
            const double z = std::sqrt(std::max(0.0, 1.0 - x * x - y * y));
            if (z > 0.97) {
                continue;
            }
            ++tilted;
            const double blue = rgba[2] / 255.0;
            matches += std::abs(blue - (z * 0.5 + 0.5)) < 6.0 / 255.0 || std::abs(blue - z) < 6.0 / 255.0;
        }
    }
    return tilted >= 64 && matches * 20 >= tilted * 19;
}

bool is_ctm_tile_id(const std::string& texture_id) {
    const std::size_t colon = texture_id.find(':');
    const std::string_view path = colon == std::string::npos
        ? std::string_view(texture_id)
        : std::string_view(texture_id).substr(colon + 1);
    return path.starts_with("continuity_reserved/");
}

// Whether a normal map's heights (alpha) jump across its wrap seam far more
// than they step between neighbouring texels inside it, as on a tile of a
// multi-block sheet, which does not wrap onto itself. A seamless texture whose
// grout or bevel the seam splits has opposite normals on its two edges and
// the same height on both, and wraps. False without heights: those the
// normals' slopes integrate to are periodic (relief_from_normals.h).
bool height_seam_breaks(const std::vector<Rgba8Image>& frames) {
    if (frames.empty() || normal_frames_lack_height(frames)) {
        return false;
    }
    const Rgba8Image& f = frames.front();
    if (f.width < 4 || f.height < 4 || f.texels.size() != static_cast<std::size_t>(f.width) * f.height * 4u) {
        return false;
    }
    const auto height = [&](const std::uint32_t x, const std::uint32_t y) {
        return static_cast<int>(f.texels[(static_cast<std::size_t>(y) * f.width + x) * 4u + 3u]);
    };
    double seam_x = 0.0;
    double inside_x = 0.0;
    for (std::uint32_t y = 0; y < f.height; ++y) {
        seam_x += std::abs(height(0, y) - height(f.width - 1u, y));
        for (std::uint32_t x = 0; x + 1u < f.width; ++x) {
            inside_x += std::abs(height(x, y) - height(x + 1u, y));
        }
    }
    seam_x /= static_cast<double>(f.height);
    inside_x /= static_cast<double>(f.height) * static_cast<double>(f.width - 1u);
    double seam_y = 0.0;
    double inside_y = 0.0;
    for (std::uint32_t x = 0; x < f.width; ++x) {
        seam_y += std::abs(height(x, 0) - height(x, f.height - 1u));
        for (std::uint32_t y = 0; y + 1u < f.height; ++y) {
            inside_y += std::abs(height(x, y) - height(x, y + 1u));
        }
    }
    seam_y /= static_cast<double>(f.width);
    inside_y /= static_cast<double>(f.width) * static_cast<double>(f.height - 1u);
    return seam_x > 3.0 * inside_x + 8.0 || seam_y > 3.0 * inside_y + 8.0;
}

std::string texture_path(const std::string& texture_id, std::string_view suffix, std::string_view extension) {
    const std::size_t colon = texture_id.find(':');
    const std::string name_space = colon == std::string::npos ? "minecraft" : texture_id.substr(0, colon);
    const std::string path = colon == std::string::npos ? texture_id : texture_id.substr(colon + 1);
    // A connected-texture tile (asset/ctm_rules.h) reads from optifine/,
    // as Continuity's ResourceRedirectHandler reads it.
    constexpr std::string_view kTilePath = "continuity_reserved/";
    if (path.starts_with(kTilePath)) {
        return "assets/" + name_space + "/optifine/" + path.substr(kTilePath.size()) + std::string(suffix)
            + std::string(extension);
    }
    return "assets/" + name_space + "/textures/" + path + std::string(suffix) + std::string(extension);
}

LoadedImage to_image(std::vector<Rgba8Image> frames, const CutImage& cut, std::uint32_t pack_rank, bool colour) {
    LoadedImage image;
    image.frame_width = cut.frame_width;
    image.frame_height = cut.frame_height;
    image.animation = cut.animation;
    image.pack_rank = pack_rank;
    image.layers.reserve(frames.size());
    for (Rgba8Image& frame : frames) {
        image.layers.push_back(colour ? build_colour_mips(std::move(frame)) : MipChain{std::move(frame)});
    }
    return image;
}

}  // namespace

Rgba8Image missing_texture() {
    constexpr std::uint32_t kSize = 16;
    Rgba8Image image{kSize, kSize, std::vector<std::uint8_t>(kSize * kSize * 4u)};
    for (std::uint32_t y = 0; y < kSize; ++y) {
        for (std::uint32_t x = 0; x < kSize; ++x) {
            const bool magenta = (x < kSize / 2) != (y < kSize / 2);
            std::uint8_t* const rgba = image.texels.data() + (y * kSize + x) * 4u;
            rgba[0] = magenta ? 248 : 0;
            rgba[2] = magenta ? 248 : 0;
            rgba[3] = 255;
        }
    }
    return image;
}

PackMaterialSettings PackMaterialSettings::read(const asset::ResourcePackStack& packs) {
    PackMaterialSettings settings;
    const std::uint32_t pack_count = packs.pack_count();
    settings.format_by_pack.assign(pack_count, Format::LabPbr13);
    for (std::uint32_t rank = 0; rank < pack_count; ++rank) {
        const auto bytes = packs.read_pack_asset(rank, "assets/minecraft/optifine/texture.properties");
        if (!bytes) {
            continue;
        }
        const asset::PropertiesFile file =
            asset::PropertiesFile::parse(std::string_view(reinterpret_cast<const char*>(bytes->data()), bytes->size()));
        if (file.get("format") == std::optional<std::string_view>("lab-pbr/1.2")) {
            settings.format_by_pack[rank] = Format::LabPbr12;
        }
    }
    if (const auto bytes = packs.read_asset_shared("assets/minecraft/optifine/emissive.properties")) {
        const asset::PropertiesFile file =
            asset::PropertiesFile::parse(std::string_view(reinterpret_cast<const char*>(bytes->data()), bytes->size()));
        if (const auto suffix = file.get("suffix.emissive")) {
            settings.emissive_suffix = std::string(*suffix);
        }
    }
    return settings;
}

LoadedTexture load_texture(
    const asset::ResourcePackStack& packs,
    const PackMaterialSettings& settings,
    const std::string& texture_id) {
    LoadedTexture texture;
    const asset::LocatedAsset albedo_file = packs.locate_asset(texture_path(texture_id, "", ".png"));
    std::optional<Rgba8Image> albedo_image = decode(albedo_file.bytes);
    std::optional<TextureAnimation> albedo_animation;
    if (albedo_image) {
        bool malformed = false;
        albedo_animation = parse_texture_animation(
            mcmeta_text(packs.read_pack_asset(albedo_file.pack_rank, texture_path(texture_id, "", ".png.mcmeta"))),
            albedo_image->width, albedo_image->height, &malformed);
        // SpriteLoader: a sprite whose metadata does not load is missing.
        if (malformed) {
            albedo_image.reset();
        }
    }
    texture.unreadable_images += albedo_file.bytes && !albedo_image;
    if (!albedo_image) {
        texture.missing = true;
        CutImage cut;
        cut.frame_width = cut.frame_height = 16;
        texture.albedo = to_image({missing_texture()}, cut, 0, true);
        return texture;
    }

    CutImage albedo_cut;
    albedo_cut.animation = albedo_animation;
    albedo_cut.frame_width = albedo_animation ? albedo_animation->frame_width : albedo_image->width;
    albedo_cut.frame_height = albedo_animation ? albedo_animation->frame_height : albedo_image->height;
    std::vector<Rgba8Image> albedo_frames = frames_of(*albedo_image, albedo_cut.frame_width, albedo_cut.frame_height);
    for (const Rgba8Image& frame : albedo_frames) {
        for (std::size_t i = 3; i < frame.texels.size(); i += 4) {
            texture.alpha_cutout |= frame.texels[i] == 0;
            texture.alpha_translucent |= frame.texels[i] > 0 && frame.texels[i] < 255;
        }
    }

    // A material image of the albedo's pack or a higher one, cut into frames.
    const auto load_map = [&](std::string_view suffix, bool* from_radser2_materials) -> std::optional<std::pair<CutImage, std::uint32_t>> {
        const asset::LocatedAsset file = packs.locate_asset(texture_path(texture_id, suffix, ".png"));
        if (!file.bytes) {
            return std::nullopt;
        }
        if (file.pack_rank < albedo_file.pack_rank) {
            ++texture.rejected_maps;
            return std::nullopt;
        }
        const std::optional<Rgba8Image> image = decode(file.bytes);
        std::optional<CutImage> cut = image
            ? cut_map(*image, mcmeta_text(packs.read_pack_asset(file.pack_rank, texture_path(texture_id, suffix, ".png.mcmeta"))),
                *albedo_image, albedo_animation)
            : std::nullopt;
        if (!cut) {
            ++texture.unreadable_images;
            return std::nullopt;
        }
        if (from_radser2_materials != nullptr) {
            *from_radser2_materials = file.radser2_materials;
        }
        return std::make_pair(std::move(*cut), file.pack_rank);
    };

    std::optional<std::pair<CutImage, std::uint32_t>> normal = load_map("_n", nullptr);
    std::optional<std::pair<CutImage, std::uint32_t>> specular = load_map("_s", &texture.specular_from_radser2_materials);
    // Red and green both 0 encode no normal (x = y = -1 is longer than a
    // unit vector): packs leave it under clear albedo. It reads as flat, as
    // the mip levels already take it (texture_mips.cpp), so filtering never
    // mixes it in as a normal lying in the surface.
    if (normal) {
        for (Rgba8Image& frame : normal->first.frames) {
            for (std::size_t i = 0; i + 3 < frame.texels.size(); i += 4) {
                if (frame.texels[i] == 0 && frame.texels[i + 1] == 0) {
                    frame.texels[i] = 128;
                    frame.texels[i + 1] = 128;
                }
            }
        }
    }
    if (normal && blue_is_normal_z(normal->first.frames)) {
        for (Rgba8Image& frame : normal->first.frames) {
            for (std::size_t i = 2; i < frame.texels.size(); i += 4) {
                frame.texels[i] = 255;
            }
        }
    }
    // A CTM tile (e.g. a tile of a 6x6 repeat sheet), or heights that break
    // at the wrap seam, do not wrap onto itself.
    texture.non_tiling = is_ctm_tile_id(texture_id) || (normal && height_seam_breaks(normal->first.frames));
    // A normal map with no height anywhere shows the relief its slopes imply,
    // where its texture is opaque: a cut-out or a pane has no surface to
    // march into.
    if (normal && !texture.alpha_cutout && !texture.alpha_translucent && normal_frames_lack_height(normal->first.frames)) {
        for (Rgba8Image& frame : normal->first.frames) {
            texture.relief_derived |= derive_height_from_normals(frame, kReliefReferenceDepth);
        }
    }
    if (specular && specular->second < settings.format_by_pack.size()
        && settings.format_by_pack[specular->second] == PackMaterialSettings::Format::LabPbr12) {
        for (Rgba8Image& frame : specular->first.frames) {
            specular_from_lab_pbr_12(frame);
        }
    }
    // Normal and specular frames go through their mips together where they
    // pair up (same frame count and size), so the normals' spread widens the
    // specular lobe; otherwise each alone.
    const bool paired = normal && specular && normal->first.frames.size() == specular->first.frames.size()
        && normal->first.frame_width == specular->first.frame_width
        && normal->first.frame_height == specular->first.frame_height;
    if (normal) {
        std::uint8_t least_alpha = 255;
        for (const Rgba8Image& frame : normal->first.frames) {
            for (std::size_t i = 3; i < frame.texels.size(); i += 4) {
                least_alpha = std::min(least_alpha, frame.texels[i]);
            }
        }
        texture.relief_depth = static_cast<std::uint8_t>(255 - least_alpha);
        texture.normal = to_image({}, normal->first, normal->second, false);
        // Ultra carves by a static map's heights: the pack's own, and those
        // its slopes imply where the setting asks (R2_SETTING_RELIEF_FROM_NORMALS).
        if (texture.relief_depth != 0 && normal->first.frames.size() == 1 && !texture.alpha_cutout
            && !texture.alpha_translucent) {
            texture.relief_bounds.frame_width = normal->first.frame_width;
            texture.relief_bounds.frame_height = normal->first.frame_height;
            texture.relief_bounds.pack_rank = normal->second;
            texture.relief_bounds.layers.push_back(build_relief_bounds(normal->first.frames.front(), !texture.non_tiling));
        }
    }
    if (specular) {
        texture.specular = to_image({}, specular->first, specular->second, false);
    }
    const std::size_t normal_layers = normal ? normal->first.frames.size() : 0;
    const std::size_t specular_layers = specular ? specular->first.frames.size() : 0;
    for (std::size_t layer = 0; layer < std::max(normal_layers, specular_layers); ++layer) {
        Rgba8Image n = layer < normal_layers ? std::move(normal->first.frames[layer]) : Rgba8Image{};
        Rgba8Image s = layer < specular_layers ? std::move(specular->first.frames[layer]) : Rgba8Image{};
        if (!paired) {
            if (layer < normal_layers) {
                texture.normal.layers.push_back(build_material_mips(std::move(n), Rgba8Image{}).normal);
            }
            if (layer < specular_layers) {
                texture.specular.layers.push_back(build_material_mips(Rgba8Image{}, std::move(s)).specular);
            }
            continue;
        }
        MaterialMipChains chains = build_material_mips(std::move(n), std::move(s));
        texture.normal.layers.push_back(std::move(chains.normal));
        texture.specular.layers.push_back(std::move(chains.specular));
    }

    if (!settings.emissive_suffix.empty()) {
        if (std::optional<std::pair<CutImage, std::uint32_t>> emissive = load_map(settings.emissive_suffix, nullptr)) {
            std::vector<Rgba8Image> frames = std::move(emissive->first.frames);
            texture.emissive = to_image(std::move(frames), emissive->first, emissive->second, true);
        }
    }
    texture.albedo = to_image(std::move(albedo_frames), albedo_cut, albedo_file.pack_rank, true);
    return texture;
}

LoadedTexture load_ctm_repeat_sheet(
    const asset::ResourcePackStack& packs,
    const PackMaterialSettings& settings,
    const asset::CtmRule& rule) {
    const std::uint32_t grid_w = static_cast<std::uint32_t>(std::max(rule.width, 0));
    const std::uint32_t grid_h = static_cast<std::uint32_t>(std::max(rule.height, 0));
    const std::size_t tile_count = static_cast<std::size_t>(grid_w) * grid_h;
    if (grid_w == 0 || grid_h == 0 || rule.tiles.size() != tile_count) {
        return load_texture(packs, settings, "radser2:missing");
    }

    auto blit = [](Rgba8Image& dst, const Rgba8Image& src, std::uint32_t dst_x, std::uint32_t dst_y) {
        for (std::uint32_t y = 0; y < src.height; ++y) {
            const std::uint8_t* from = src.texels.data() + static_cast<std::size_t>(y) * src.width * 4u;
            std::uint8_t* to = dst.texels.data() + ((static_cast<std::size_t>(dst_y) + y) * dst.width + dst_x) * 4u;
            std::copy(from, from + static_cast<std::size_t>(src.width) * 4u, to);
        }
    };

    struct TileRaw {
        Rgba8Image albedo;
        std::uint32_t albedo_rank = 0;
        std::optional<Rgba8Image> normal;
        std::uint32_t normal_rank = 0;
        std::optional<Rgba8Image> specular;
        std::uint32_t specular_rank = 0;
        bool specular_radser2 = false;
        std::optional<Rgba8Image> emissive;
        std::uint32_t emissive_rank = 0;
    };

    std::vector<TileRaw> tiles(tile_count);
    std::uint32_t tw = 0;
    std::uint32_t th = 0;
    std::uint32_t nw = 0;
    std::uint32_t nh = 0;
    std::uint32_t sw = 0;
    std::uint32_t sh = 0;
    std::uint32_t ew = 0;
    std::uint32_t eh = 0;
    bool any_normal = false;
    bool any_specular = false;
    bool any_emissive = false;
    bool all_specular_radser2 = true;
    LoadedTexture texture;

    for (std::size_t i = 0; i < tile_count; ++i) {
        const std::string id = asset::texture_id(rule.tiles[i].texture);
        const asset::LocatedAsset afile = packs.locate_asset(texture_path(id, "", ".png"));
        std::optional<Rgba8Image> aimg = decode(afile.bytes);
        if (!aimg) {
            return load_texture(packs, settings, asset::texture_id(rule.tiles[0].texture));
        }
        bool malformed = false;
        const std::optional<TextureAnimation> anim = parse_texture_animation(
            mcmeta_text(packs.read_pack_asset(afile.pack_rank, texture_path(id, "", ".png.mcmeta"))),
            aimg->width, aimg->height, &malformed);
        if (malformed) {
            return load_texture(packs, settings, asset::texture_id(rule.tiles[0].texture));
        }
        Rgba8Image frame0 = anim ? crop(*aimg, 0, 0, anim->frame_width, anim->frame_height) : std::move(*aimg);
        if (tw == 0) {
            tw = frame0.width;
            th = frame0.height;
        } else if (frame0.width != tw || frame0.height != th) {
            return load_texture(packs, settings, asset::texture_id(rule.tiles[0].texture));
        }
        tiles[i].albedo = std::move(frame0);
        tiles[i].albedo_rank = afile.pack_rank;

        auto load_tile_map = [&](std::string_view suffix, std::uint32_t& out_rank, bool* out_r2) -> std::optional<Rgba8Image> {
            const asset::LocatedAsset mf = packs.locate_asset(texture_path(id, suffix, ".png"));
            if (!mf.bytes || mf.pack_rank < afile.pack_rank) {
                return std::nullopt;
            }
            std::optional<Rgba8Image> mimg = decode(mf.bytes);
            if (!mimg) {
                return std::nullopt;
            }
            std::optional<CutImage> cut = cut_map(*mimg,
                mcmeta_text(packs.read_pack_asset(mf.pack_rank, texture_path(id, suffix, ".png.mcmeta"))),
                tiles[i].albedo, std::nullopt);
            if (!cut || cut->frames.empty()) {
                return std::nullopt;
            }
            out_rank = mf.pack_rank;
            if (out_r2 != nullptr) {
                *out_r2 = mf.radser2_materials;
            }
            return std::move(cut->frames[0]);
        };

        if (auto nimg = load_tile_map("_n", tiles[i].normal_rank, nullptr)) {
            if (nw == 0) {
                nw = nimg->width;
                nh = nimg->height;
            }
            if (nimg->width == nw && nimg->height == nh) {
                tiles[i].normal = std::move(*nimg);
                any_normal = true;
            }
        }
        if (auto simg = load_tile_map("_s", tiles[i].specular_rank, &tiles[i].specular_radser2)) {
            if (sw == 0) {
                sw = simg->width;
                sh = simg->height;
            }
            if (simg->width == sw && simg->height == sh) {
                if (tiles[i].specular_rank < settings.format_by_pack.size()
                    && settings.format_by_pack[tiles[i].specular_rank] == PackMaterialSettings::Format::LabPbr12) {
                    specular_from_lab_pbr_12(*simg);
                }
                tiles[i].specular = std::move(*simg);
                any_specular = true;
                all_specular_radser2 &= tiles[i].specular_radser2;
            }
        }
        if (!settings.emissive_suffix.empty()) {
            if (auto eimg = load_tile_map(settings.emissive_suffix, tiles[i].emissive_rank, nullptr)) {
                if (ew == 0) {
                    ew = eimg->width;
                    eh = eimg->height;
                }
                if (eimg->width == ew && eimg->height == eh) {
                    tiles[i].emissive = std::move(*eimg);
                    any_emissive = true;
                }
            }
        }
    }

    const std::uint32_t sheet_w = tw * grid_w;
    const std::uint32_t sheet_h = th * grid_h;
    if (sheet_w == 0 || sheet_h == 0 || sheet_w > 2048 || sheet_h > 2048) {
        return load_texture(packs, settings, asset::texture_id(rule.tiles[0].texture));
    }

    Rgba8Image sheet_albedo{sheet_w, sheet_h, std::vector<std::uint8_t>(static_cast<std::size_t>(sheet_w) * sheet_h * 4u, 255)};
    for (std::uint32_t ty = 0; ty < grid_h; ++ty) {
        for (std::uint32_t tx = 0; tx < grid_w; ++tx) {
            blit(sheet_albedo, tiles[static_cast<std::size_t>(ty) * grid_w + tx].albedo, tx * tw, ty * th);
        }
    }
    for (std::size_t i = 3; i < sheet_albedo.texels.size(); i += 4) {
        texture.alpha_cutout |= sheet_albedo.texels[i] == 0;
        texture.alpha_translucent |= sheet_albedo.texels[i] > 0 && sheet_albedo.texels[i] < 255;
    }

    std::optional<Rgba8Image> sheet_normal;
    if (any_normal && nw * grid_w <= 2048 && nh * grid_h <= 2048) {
        const std::uint32_t snw = nw * grid_w;
        const std::uint32_t snh = nh * grid_h;
        Rgba8Image img{snw, snh, std::vector<std::uint8_t>(static_cast<std::size_t>(snw) * snh * 4u)};
        for (std::size_t i = 0; i < img.texels.size(); i += 4) {
            img.texels[i] = 128;
            img.texels[i + 1] = 128;
            img.texels[i + 2] = 255;
            img.texels[i + 3] = 255;
        }
        for (std::uint32_t ty = 0; ty < grid_h; ++ty) {
            for (std::uint32_t tx = 0; tx < grid_w; ++tx) {
                const auto& tile = tiles[static_cast<std::size_t>(ty) * grid_w + tx];
                if (tile.normal) {
                    blit(img, *tile.normal, tx * nw, ty * nh);
                }
            }
        }
        for (std::size_t i = 0; i + 3 < img.texels.size(); i += 4) {
            if (img.texels[i] == 0 && img.texels[i + 1] == 0) {
                img.texels[i] = 128;
                img.texels[i + 1] = 128;
            }
        }
        if (blue_is_normal_z({img})) {
            for (std::size_t i = 2; i < img.texels.size(); i += 4) {
                img.texels[i] = 255;
            }
        }
        if (!texture.alpha_cutout && !texture.alpha_translucent && normal_frames_lack_height({img})) {
            texture.relief_derived = derive_height_from_normals(
                img, kReliefReferenceDepth, static_cast<float>(grid_w), static_cast<float>(grid_h));
        }
        std::uint8_t least_alpha = 255;
        for (std::size_t i = 3; i < img.texels.size(); i += 4) {
            least_alpha = std::min(least_alpha, img.texels[i]);
        }
        texture.relief_depth = static_cast<std::uint8_t>(255 - least_alpha);
        // The sheet wraps onto itself as its tiles do across blocks.
        if (texture.relief_depth != 0 && !texture.alpha_cutout && !texture.alpha_translucent) {
            texture.relief_bounds.frame_width = img.width;
            texture.relief_bounds.frame_height = img.height;
            texture.relief_bounds.layers.push_back(build_relief_bounds(img, true));
        }
        sheet_normal = std::move(img);
    }

    std::optional<Rgba8Image> sheet_specular;
    if (any_specular && sw * grid_w <= 2048 && sh * grid_h <= 2048) {
        const std::uint32_t ssw = sw * grid_w;
        const std::uint32_t ssh = sh * grid_h;
        Rgba8Image img{ssw, ssh, std::vector<std::uint8_t>(static_cast<std::size_t>(ssw) * ssh * 4u, 0)};
        for (std::size_t i = 3; i < img.texels.size(); i += 4) {
            img.texels[i] = 255;
        }
        for (std::uint32_t ty = 0; ty < grid_h; ++ty) {
            for (std::uint32_t tx = 0; tx < grid_w; ++tx) {
                const auto& tile = tiles[static_cast<std::size_t>(ty) * grid_w + tx];
                if (tile.specular) {
                    blit(img, *tile.specular, tx * sw, ty * sh);
                }
            }
        }
        texture.specular_from_radser2_materials = all_specular_radser2;
        sheet_specular = std::move(img);
    }

    if (sheet_normal && sheet_specular
        && sheet_normal->width == sheet_specular->width && sheet_normal->height == sheet_specular->height) {
        texture.normal.frame_width = sheet_normal->width;
        texture.normal.frame_height = sheet_normal->height;
        texture.specular.frame_width = sheet_specular->width;
        texture.specular.frame_height = sheet_specular->height;
        MaterialMipChains chains = build_material_mips(std::move(*sheet_normal), std::move(*sheet_specular));
        texture.normal.layers.push_back(std::move(chains.normal));
        texture.specular.layers.push_back(std::move(chains.specular));
    } else {
        if (sheet_normal) {
            texture.normal.frame_width = sheet_normal->width;
            texture.normal.frame_height = sheet_normal->height;
            texture.normal.layers.push_back(build_material_mips(std::move(*sheet_normal), Rgba8Image{}).normal);
        }
        if (sheet_specular) {
            texture.specular.frame_width = sheet_specular->width;
            texture.specular.frame_height = sheet_specular->height;
            texture.specular.layers.push_back(build_material_mips(Rgba8Image{}, std::move(*sheet_specular)).specular);
        }
    }

    if (any_emissive && ew * grid_w <= 2048 && eh * grid_h <= 2048) {
        const std::uint32_t sew = ew * grid_w;
        const std::uint32_t seh = eh * grid_h;
        Rgba8Image img{sew, seh, std::vector<std::uint8_t>(static_cast<std::size_t>(sew) * seh * 4u, 0)};
        for (std::uint32_t ty = 0; ty < grid_h; ++ty) {
            for (std::uint32_t tx = 0; tx < grid_w; ++tx) {
                const auto& tile = tiles[static_cast<std::size_t>(ty) * grid_w + tx];
                if (tile.emissive) {
                    blit(img, *tile.emissive, tx * ew, ty * eh);
                }
            }
        }
        CutImage ecut;
        ecut.frame_width = sew;
        ecut.frame_height = seh;
        texture.emissive = to_image({std::move(img)}, ecut, tiles[0].emissive_rank, true);
    }

    CutImage acut;
    acut.frame_width = sheet_w;
    acut.frame_height = sheet_h;
    texture.albedo = to_image({std::move(sheet_albedo)}, acut, tiles[0].albedo_rank, true);
    texture.non_tiling = false;
    texture.wrap_sheet = true;
    return texture;
}

}  // namespace renderer::texture
