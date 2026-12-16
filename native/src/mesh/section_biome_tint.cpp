#include "section_biome_tint.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "r2/r2_packet.h"

namespace renderer::mesh {
namespace {

int local_block(int block_coord, int section_coord) {
    return std::clamp(block_coord - section_coord * 16, 0, 15);
}

bool contains(const std::string& text, const char* needle) {
    return text.find(needle) != std::string::npos;
}

std::optional<int> tint_kind_for_name(const std::string& name) {
    if (contains(name, "water") || contains(name, "kelp") || contains(name, "seagrass")) {
        return static_cast<int>(R2_BIOME_TINT_WATER);
    }
    if (contains(name, "leaves") || contains(name, "foliage") || contains(name, "vine")) {
        return static_cast<int>(R2_BIOME_TINT_FOLIAGE);
    }
    if (contains(name, "grass") || contains(name, "fern") || contains(name, "sugar_cane")) {
        return static_cast<int>(R2_BIOME_TINT_GRASS);
    }
    return std::nullopt;
}

int clamp_channel(int value) {
    return value < 0 ? 0 : (value > 255 ? 255 : value);
}

std::int32_t pack_rgb(int r, int g, int b) {
    return (clamp_channel(r) << 16) | (clamp_channel(g) << 8) | clamp_channel(b);
}

// Parse an integer block-state property out of the canonical "a=1,b=2,..." variant key.
int property_int(const std::string& variant_key, const std::string& key, int fallback) {
    const std::string needle = key + "=";
    std::size_t pos = 0;
    while ((pos = variant_key.find(needle, pos)) != std::string::npos) {
        if (pos == 0 || variant_key[pos - 1] == ',') {
            const std::size_t start = pos + needle.size();
            const std::size_t comma = variant_key.find(',', start);
            const std::string value = variant_key.substr(
                start, comma == std::string::npos ? std::string::npos : comma - start);
            try {
                return std::stoi(value);
            } catch (...) {
                return fallback;
            }
        }
        pos += needle.size();
    }
    return fallback;
}

}  // namespace

std::optional<std::int32_t> special_block_tint(const std::string& block_name,
                                               const std::string& variant_key) {
    // Constant tints (independent of biome).
    if (contains(block_name, "spruce_leaves")) return 0x619961;
    if (contains(block_name, "birch_leaves")) return 0x80A755;
    if (contains(block_name, "lily_pad")) return 0x208030;
    if (contains(block_name, "attached_melon_stem") || contains(block_name, "attached_pumpkin_stem")) {
        return 0xE0C71C;  // a fully grown stem
    }
    // Parameterized tints.
    if (contains(block_name, "melon_stem") || contains(block_name, "pumpkin_stem")) {
        const int age = property_int(variant_key, "age", 0);  // 0..7
        return pack_rgb(age * 32, 255 - age * 8, age * 4);
    }
    if (contains(block_name, "redstone_wire")) {
        const int power = property_int(variant_key, "power", 0);  // 0..15
        const float f = static_cast<float>(power) / 15.0f;
        const float rf = f * 0.6f + (power > 0 ? 0.4f : 0.3f);
        const float gf = std::clamp(f * f * 0.7f - 0.5f, 0.0f, 1.0f);
        const float bf = std::clamp(f * f * 0.6f - 0.7f, 0.0f, 1.0f);
        return pack_rgb(static_cast<int>(rf * 255.0f),
                        static_cast<int>(gf * 255.0f),
                        static_cast<int>(bf * 255.0f));
    }
    return std::nullopt;
}

std::optional<std::int32_t> block_tint_color(const seam::DecodedSection& section,
                                             const std::string& block_name,
                                             const int lx,
                                             const int ly,
                                             const int lz) {
    if (const std::optional<std::int32_t> special = special_block_tint(block_name, "")) {
        return special;
    }
    const std::optional<int> kind = tint_kind_for_name(block_name);
    if (!kind.has_value() || !section.has_biome_tint_colors()) {
        return std::nullopt;
    }
    return static_cast<std::int32_t>(section.biome_tint_color(lx >> 2, ly >> 2, lz >> 2, *kind));
}

scene::TintColorSource make_section_biome_tint_source(
    const seam::DecodedSection& section,
    const seam::DecodedBlockStateRegistry* registry) {
    // What each palette entry tints with: a constant or block-state tint, else
    // the biome colour its block name selects.
    struct PaletteTint {
        std::optional<std::int32_t> special;
        std::optional<int> kind;
    };
    std::vector<PaletteTint> palette(section.block_palette.size());
    if (registry != nullptr) {
        for (std::size_t index = 0; index < palette.size(); ++index) {
            const seam::BlockStateEntry* entry = registry->lookup(section.block_palette[index]);
            if (entry != nullptr) {
                palette[index].special = special_block_tint(entry->block_name, entry->variant_key);
                palette[index].kind = tint_kind_for_name(entry->block_name);
            }
        }
    }
    // By texture handle: the biome colour the texture name selects, for blocks
    // whose name selects none. -2: not looked at yet; -1: none.
    std::vector<std::int8_t> texture_kinds;
    return [&section, palette = std::move(palette), texture_kinds = std::move(texture_kinds)](
        int tint_index,
        int block_x,
        int block_y,
        int block_z,
        renderer::asset::TextureHandle texture) mutable -> std::optional<std::int32_t> {
        if (tint_index < 0) {
            return std::nullopt;
        }
        const int lx = local_block(block_x, section.key.sectionX);
        const int ly = local_block(block_y, section.key.sectionY);
        const int lz = local_block(block_z, section.key.sectionZ);
        const std::size_t cell = (static_cast<std::size_t>(ly) << 8)
            | (static_cast<std::size_t>(lz) << 4) | static_cast<std::size_t>(lx);
        const std::size_t palette_index = section.block_indices[cell];
        const PaletteTint tint = palette_index < palette.size() ? palette[palette_index] : PaletteTint{};
        // Constant / parameterized (non-biome) tints take priority over the colormap, so e.g.
        // spruce/birch leaves use their fixed colors instead of the biome foliage color.
        if (tint.special.has_value()) {
            return tint.special;
        }
        if (!section.has_biome_tint_colors()) {
            return std::nullopt;
        }
        std::optional<int> tint_kind = tint.kind;
        if (!tint_kind.has_value()) {
            if (texture >= texture_kinds.size()) {
                texture_kinds.resize(static_cast<std::size_t>(texture) + 1u, std::int8_t{-2});
            }
            if (texture_kinds[texture] == -2) {
                const std::optional<int> kind = tint_kind_for_name(renderer::asset::texture_id(texture));
                texture_kinds[texture] = static_cast<std::int8_t>(kind.value_or(-1));
            }
            if (texture_kinds[texture] >= 0) {
                tint_kind = texture_kinds[texture];
            }
        }
        if (!tint_kind.has_value()) {
            return std::nullopt;
        }
        return static_cast<std::int32_t>(section.biome_tint_color(lx >> 2, ly >> 2, lz >> 2, *tint_kind));
    };
}

}  // namespace renderer::mesh
