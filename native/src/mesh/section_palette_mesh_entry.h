#pragma once

#include "asset/ctm_rules.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "asset/model_geometry.h"
#include "mesh/section_mesher.h"
#include "mesh/section_model_occlusion.h"
#include "seam/decoded_section.h"

namespace renderer::mesh {

struct FlatOcclusionCache {
    std::vector<std::pair<std::uint32_t, bool>> entries;

    std::optional<bool> find(std::uint32_t block_state_id) const {
        for (const auto& entry : entries) {
            if (entry.first == block_state_id) {
                return entry.second;
            }
        }
        return std::nullopt;
    }

    void store(std::uint32_t block_state_id, bool occludes) {
        for (auto& entry : entries) {
            if (entry.first == block_state_id) {
                entry.second = occludes;
                return;
            }
        }
        entries.emplace_back(block_state_id, occludes);
    }
};

struct PaletteMeshEntry {
    std::uint32_t block_state_id = 0;
    std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> baked_quads;
    struct WeightedBakedAlternative {
        std::uint32_t weight = 1;
        std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> baked_quads;
    };
    struct WeightedBakedGroup {
        std::uint32_t choice_group = 0;
        std::vector<WeightedBakedAlternative> alternatives;
    };
    std::vector<WeightedBakedGroup> weighted_baked_groups;
    std::optional<FluidCell> fluid;
    std::uint8_t light_emission = 0;  // Minecraft getLightEmission()
    // The black-body group the light is given off in (material/black_body_emitters.h).
    std::int32_t emitter_group = 0;
    // Glows only where emission maps mark (scene::kWorldRtFlagEmissionMasked).
    bool emission_masked = false;
    bool occludes = false;
    // What an opaque model lies on of its cell's faces, in the native asset
    // table the mesh reads; null for none.
    const ModelFaceCover* face_cover = nullptr;
    // FluidRenderer.getHeight leaves the cell out of a corner's average:
    // BlockState.isSolid from the registry, or a full-cube model without it.
    bool solid = false;
    // Faces (bit per CubeFace) skipped against a neighbour of the same
    // block; the name lives in the native asset table the mesh reads.
    std::uint8_t skip_own_faces = 0;
    const std::string* block_name = nullptr;
    // The connected-texture rules its quads meet (asset/ctm_rules.h), in the
    // native asset table the mesh reads; null for none.
    const renderer::asset::CtmStateRules* ctm = nullptr;
    // For a connected-texture rule on a neighbouring cell: a full-cube model
    // (the stand-in for a full collision shape), and the overlay rules that
    // match it as a block (asset::CtmNeighbourMatches, null for none), from
    // the native asset table the mesh reads.
    bool full_cube = false;
    const renderer::asset::CtmNeighbourMatches* ctm_neighbour = nullptr;
};

}  // namespace renderer::mesh
