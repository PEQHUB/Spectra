#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "texture_animation.h"
#include "texture_mips.h"

namespace renderer::asset {
class ResourcePackStack;
struct CtmRule;
}

// A texture and its material images, read from the selected packs and made
// ready to upload: frames cut as Minecraft 26.4 cuts them, every image in
// LabPBR 1.3 encoding whatever its pack declared, and mip chains built.

namespace renderer::texture {

// What the selected packs say about their material maps, read once per
// resource generation.
struct PackMaterialSettings {
    // optifine/texture.properties "format" of each pack (by pack rank), as
    // OptiFine and Iris read it: "lab-pbr/1.3" by default.
    enum class Format : std::uint8_t { LabPbr13, LabPbr12 };
    std::vector<Format> format_by_pack;
    // optifine/emissive.properties "suffix.emissive" of the highest pack that
    // has one; empty means no emissive layers (OptiFine and Continuity have
    // no default).
    std::string emissive_suffix;

    static PackMaterialSettings read(const asset::ResourcePackStack& packs);
};

// One image: its frames as array layers, each a full mip chain.
struct LoadedImage {
    std::uint32_t frame_width = 0;
    std::uint32_t frame_height = 0;
    std::vector<MipChain> layers;
    // The frames' timing; none for one static frame. Layer i is image frame i.
    std::optional<TextureAnimation> animation;
    std::uint32_t pack_rank = 0;
    bool valid() const { return !layers.empty(); }
};

struct LoadedTexture {
    // Always valid: the missing-texture checkerboard stands in for a texture
    // that is absent or unreadable.
    LoadedImage albedo;
    // Optional, each from the albedo's pack or a higher one, so a lower PBR
    // pack's maps never pair with a higher pack's different albedo.
    LoadedImage normal;
    LoadedImage specular;
    LoadedImage emissive;
    bool missing = false;
    // Any texel fully transparent / partly transparent, over every frame.
    bool alpha_cutout = false;
    bool alpha_translucent = false;
    // From RADSER2's own material maps (R2_SOURCE_RADSER2_MATERIALS), whose
    // emission only marks which texels of an emitting block glow.
    bool specular_from_radser2_materials = false;
    // The normal map's deepest relief over every frame (LabPBR height,
    // alpha): 255 less its least alpha, 0 for none or no normal map.
    std::uint8_t relief_depth = 0;
    // The normal map's heights are worked out from its slopes
    // (relief_from_normals.h), its pack giving none.
    bool relief_derived = false;
    // What Ultra's carving marches through (build_relief_bounds): for a
    // static normal map with heights, the pack's own or its slopes', one
    // layer.
    LoadedImage relief_bounds;
    // The texture does not wrap across its own edges (e.g. a CTM repeat tile
    // whose neighbors are different textures), so relief must clamp at its
    // border rather than wrapping to the opposite side.
    bool non_tiling = false;
    // The texture is a stitched multi-block CTM repeat sheet whose entire
    // [0, 1] x [0, 1] domain wraps seamlessly across block boundaries.
    bool wrap_sheet = false;
    // Counts for the status counters.
    std::uint32_t unreadable_images = 0;
    std::uint32_t rejected_maps = 0;
};

// MissingTextureAtlasSprite.generateMissingImage, what Minecraft draws for a
// texture it does not have: 16x16, magenta (0xF800F8) and black quarters.
Rgba8Image missing_texture();

// `texture_id` is "namespace:path" under textures/ ("minecraft:block/stone").
LoadedTexture load_texture(
    const asset::ResourcePackStack& packs,
    const PackMaterialSettings& settings,
    const std::string& texture_id);

// Loads and stitches all width * height tiles of a CtmMethod::Repeat rule into
// one contiguous wrapping image (and integrates normal-to-height across the
// entire W x H sheet at once so adjacent blocks have zero height/normal seam).
LoadedTexture load_ctm_repeat_sheet(
    const asset::ResourcePackStack& packs,
    const PackMaterialSettings& settings,
    const asset::CtmRule& rule);

}  // namespace renderer::texture
