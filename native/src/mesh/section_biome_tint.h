#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "scene/baked_section_geometry.h"
#include "seam/block_state_registry_decoder.h"
#include "seam/decoded_section.h"

namespace renderer::mesh {

// Constant or block-state-parameterized tints that are NOT driven by the biome colormap:
// spruce/birch leaves (fixed colors, not biome foliage), lily pad, melon/pumpkin stems (by
// age), attached stems, and redstone wire (by power). Returns nullopt for blocks that use
// the grass/foliage/water biome colormaps (or carry no tint). `variant_key` is the block's
// canonical "name=value,..." property string.
std::optional<std::int32_t> special_block_tint(const std::string& block_name,
                                               const std::string& variant_key);

// The tint a block's default state takes at a cell of the section (local
// coordinates), as its tinted quads there would: a connected-texture
// overlay's tintBlock. Nullopt for none.
std::optional<std::int32_t> block_tint_color(const seam::DecodedSection& section,
                                             const std::string& block_name,
                                             int lx,
                                             int ly,
                                             int lz);

// Tints of one section. What each palette entry tints with is worked out once
// here, so no quad scans block names; a block whose name selects no biome
// colour falls back to the one its texture name selects.
scene::TintColorSource make_section_biome_tint_source(
    const seam::DecodedSection& section,
    const seam::DecodedBlockStateRegistry* registry = nullptr);

}  // namespace renderer::mesh
