#pragma once

#include <array>
#include <functional>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Asset pipeline (north_star.md §2.1): native resolves resource-pack block models
// itself. This layer turns a model id into a fully-resolved model: parent chain
// merged, "#name" texture references chased to real texture ids. Geometry baking
// (element faces -> world quads with UVs, the FaceBakery-equivalent) is a separate
// step layered on top of this. Pure data + a loader callback => CPU unit-testable.

namespace renderer::asset {

enum class CubeFace { Down, Up, North, South, West, East };

struct BlockModelFace {
    // Final resolved texture id (e.g. "minecraft:block/stone"), or "" if a "#ref"
    // could not be resolved against the merged textures map.
    std::string texture;
    bool force_translucent = false;
    // The reference exactly as written in the model (e.g. "#all"), kept for diagnostics.
    std::string texture_ref;
    // [u1, v1, u2, v2] in 0..16 texture space (v down). Defaults to the element face
    // extent; uv_explicit records whether the model specified it.
    std::array<float, 4> uv{0.0f, 0.0f, 16.0f, 16.0f};
    bool uv_explicit = false;
    int tintindex = -1;             // -1 = untinted; >=0 = biome tint index
    int rotation = 0;               // 0/90/180/270 (parsed; applied during geometry bake)
    std::optional<CubeFace> cullface;
};

// Per-element geometric rotation (model "rotation"): rotate the element's box about
// `origin` around a single `axis` by `angle` degrees. As of 25w46a the angle is no longer
// restricted to multiples of 22.5. `rescale` scales the two perpendicular axes by
// a matrix-derived factor so rotated elements still meet the block edges.
struct ElementRotation {
    std::array<float, 3> origin{8.0f, 8.0f, 8.0f};   // model space, 0..16
    char axis = 'y';                                 // 'x' | 'y' | 'z'
    float angle = 0.0f;                              // degrees
    bool rescale = false;
};

struct BlockModelElement {
    std::array<float, 3> from{0.0f, 0.0f, 0.0f};   // model space, 0..16
    std::array<float, 3> to{16.0f, 16.0f, 16.0f};
    std::map<CubeFace, BlockModelFace> faces;
    std::optional<ElementRotation> rotation;        // applied during geometry bake
    // Its "light_emission", 0..15: Minecraft draws its faces as if lit at
    // that level whatever its block's light (cross_emissive: an open
    // eyeblossom's eyes, a firefly bush's fireflies).
    std::uint8_t light_emission = 0;
};

struct BlockModelTexture {
    std::string sprite_or_reference;
    bool force_translucent = false;
};

struct ResolvedBlockModel {
    std::map<std::string, BlockModelTexture> textures;   // merged name -> value (may still be a "#ref")
    std::vector<BlockModelElement> elements;        // inherited from nearest ancestor that defines them
};

// Returns the raw JSON text for a model id (e.g. "minecraft:block/cube" or
// "block/cube"), or std::nullopt if the model does not exist.
using ModelSource = std::function<std::optional<std::string>(const std::string& model_id)>;

struct BlockModelResolutionCache;

struct BlockModelResolutionCacheStats {
    std::uint64_t merged_hit_count = 0;
    std::uint64_t merged_uncached_lookup_count = 0;
    std::uint64_t merged_store_count = 0;
};

std::shared_ptr<BlockModelResolutionCache> make_block_model_resolution_cache();
BlockModelResolutionCacheStats block_model_resolution_cache_stats(
    const std::shared_ptr<BlockModelResolutionCache>& cache);

// Resolve a block model: walk the parent chain, merge textures (child wins),
// inherit elements from the nearest ancestor that defines them, and chase every
// face "#name" texture reference through the merged textures map. Throws
// std::runtime_error on malformed JSON, a missing model/parent, or a parent cycle.
ResolvedBlockModel resolve_block_model(const std::string& model_id, const ModelSource& source);

ResolvedBlockModel resolve_block_model_cached(
    const std::string& model_id,
    const ModelSource& source,
    const std::shared_ptr<BlockModelResolutionCache>& cache);

}  // namespace renderer::asset
