#include "section_mesher.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

#include "asset/model_application_transform.h"
#include "block_render_resolver.h"
#include "section_biome_tint.h"
#include "section_fluid_mesher.h"
#include "section_model_occlusion.h"
#include "section_neighbor_context.h"
#include "section_palette_mesh_entry.h"
#include "scene/native_asset_mesh_table.h"

namespace renderer::mesh {
namespace {

constexpr std::size_t kInitialMeshQuadReserveLimit = 4096;

void reserve_baked_quads(std::vector<renderer::asset::BakedQuad>& quads,
                         std::size_t additional) {
    if (additional == 0u) {
        return;
    }
    const std::size_t required = quads.size() + additional;
    if (quads.capacity() >= required) {
        return;
    }
    const std::size_t doubled = quads.capacity() == 0u
        ? required
        : quads.capacity() * 2u;
    quads.reserve(std::max(required, doubled));
}

bool is_unrotated_model_application(
    const renderer::asset::ModelApplication& application) {
    return renderer::asset::model_application_is_identity(application);
}

bool model_application_has_weighted_choice(
    const renderer::asset::ModelApplication& application) {
    return application.choice_group != 0u && application.choice_count > 1u;
}

bool applications_have_weighted_choices(
    const std::vector<renderer::asset::ModelApplication>& applications) {
    return std::any_of(
        applications.begin(),
        applications.end(),
        model_application_has_weighted_choice);
}

std::int64_t global_block_coord(std::int32_t section_coord, int local_coord) {
    return static_cast<std::int64_t>(section_coord) * 16 + local_coord;
}

std::int64_t java_long_from_u64(std::uint64_t value) {
    return std::bit_cast<std::int64_t>(value);
}

std::int32_t java_int_product(std::int32_t lhs, std::int32_t rhs) {
    return std::bit_cast<std::int32_t>(
        static_cast<std::uint32_t>(lhs) * static_cast<std::uint32_t>(rhs));
}

std::int32_t java_int_add(std::int32_t lhs, std::int32_t rhs) {
    return std::bit_cast<std::int32_t>(
        static_cast<std::uint32_t>(lhs) + static_cast<std::uint32_t>(rhs));
}

std::int32_t java_int_sub(std::int32_t lhs, std::int32_t rhs) {
    return std::bit_cast<std::int32_t>(
        static_cast<std::uint32_t>(lhs) - static_cast<std::uint32_t>(rhs));
}

std::int64_t java_long_product(std::int64_t lhs, std::int64_t rhs) {
    return java_long_from_u64(
        static_cast<std::uint64_t>(lhs) * static_cast<std::uint64_t>(rhs));
}

std::int64_t minecraft_block_seed(std::int64_t block_x, std::int64_t block_y, std::int64_t block_z) {
    const std::int32_t x = static_cast<std::int32_t>(block_x);
    const std::int32_t y = static_cast<std::int32_t>(block_y);
    const std::int32_t z = static_cast<std::int32_t>(block_z);
    std::int64_t seed =
        static_cast<std::int64_t>(java_int_product(x, 3129871))
        ^ java_long_product(static_cast<std::int64_t>(z), 116129781LL)
        ^ static_cast<std::int64_t>(y);
    seed = java_long_from_u64(
        static_cast<std::uint64_t>(
            java_long_product(java_long_product(seed, seed), 42317861LL))
        + static_cast<std::uint64_t>(java_long_product(seed, 11LL)));
    return seed >> 16;
}

std::uint64_t minecraft_legacy_random_seed(std::int64_t seed) {
    constexpr std::uint64_t multiplier = 25214903917ull;
    constexpr std::uint64_t mask = (1ull << 48u) - 1ull;
    return (static_cast<std::uint64_t>(seed) ^ multiplier) & mask;
}

std::int32_t minecraft_legacy_random_next(std::uint64_t& seed, int bits) {
    constexpr std::uint64_t multiplier = 25214903917ull;
    constexpr std::uint64_t increment = 11ull;
    constexpr std::uint64_t mask = (1ull << 48u) - 1ull;
    seed = (seed * multiplier + increment) & mask;
    return static_cast<std::int32_t>(seed >> (48 - bits));
}

std::uint32_t minecraft_legacy_random_next_int(std::uint64_t& seed, std::uint32_t bound) {
    if (bound == 0u) {
        return 0u;
    }
    const std::int32_t signed_bound = bound > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())
        ? std::numeric_limits<std::int32_t>::max()
        : static_cast<std::int32_t>(bound);
    if ((signed_bound & (signed_bound - 1)) == 0) {
        return static_cast<std::uint32_t>(
            (static_cast<std::int64_t>(signed_bound)
                * minecraft_legacy_random_next(seed, 31)) >> 31);
    }

    std::int32_t sample = 0;
    std::int32_t modulo = 0;
    do {
        sample = minecraft_legacy_random_next(seed, 31);
        modulo = sample % signed_bound;
    } while (
        java_int_add(java_int_sub(sample, modulo), signed_bound - 1) < 0);
    return static_cast<std::uint32_t>(modulo);
}

std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> bake_application_quads(
    const renderer::asset::ModelApplication& application,
    const renderer::asset::ModelSource& source,
    const std::shared_ptr<BlockRenderResolverCache>& block_render_cache) {
    using renderer::asset::BakedQuad;
    using renderer::asset::ResolvedBlockModel;
    using renderer::asset::bake_block_model;

    if (application.model.empty()) {
        return std::make_shared<const std::vector<BakedQuad>>();
    }
    const std::shared_ptr<const std::vector<BakedQuad>> base_quads =
        resolve_cached_baked_model(
            block_render_cache,
            application.model,
            [&application, &source, &block_render_cache] {
                const ResolvedBlockModel resolved =
                    resolve_cached_resolved_block_model(
                        block_render_cache,
                        application.model,
                        source);
                return std::make_shared<const std::vector<BakedQuad>>(
                    bake_block_model(resolved));
            });
    if (base_quads == nullptr) {
        throw std::runtime_error("block model bake failed: " + application.model);
    }
    if (base_quads->empty() || is_unrotated_model_application(application)) {
        return base_quads;
    }

    std::vector<BakedQuad> application_quads = *base_quads;
    renderer::asset::apply_model_application_transform(application_quads, application);
    return std::make_shared<const std::vector<BakedQuad>>(std::move(application_quads));
}

std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> bake_applications(
    const std::vector<renderer::asset::ModelApplication>& applications,
    const renderer::asset::ModelSource& source,
    const std::shared_ptr<BlockRenderResolverCache>& block_render_cache) {
    using renderer::asset::BakedQuad;

    std::vector<BakedQuad> out;
    std::shared_ptr<const std::vector<BakedQuad>> direct_single_application;
    bool composing_applications = false;
    const auto start_composing = [&]() {
        if (composing_applications) {
            return;
        }
        if (direct_single_application != nullptr) {
            reserve_baked_quads(out, direct_single_application->size());
            out.insert(out.end(),
                       direct_single_application->begin(),
                       direct_single_application->end());
            direct_single_application.reset();
        }
        composing_applications = true;
    };

    for (const renderer::asset::ModelApplication& application : applications) {
        if (model_application_has_weighted_choice(application)) {
            continue;
        }
        const std::shared_ptr<const std::vector<BakedQuad>> application_quads =
            bake_application_quads(application, source, block_render_cache);
        if (application_quads == nullptr || application_quads->empty()) {
            continue;
        }
        if (is_unrotated_model_application(application)) {
            if (!composing_applications && direct_single_application == nullptr) {
                direct_single_application = application_quads;
                continue;
            }
            start_composing();
            reserve_baked_quads(out, application_quads->size());
            out.insert(out.end(), application_quads->begin(), application_quads->end());
            continue;
        }

        start_composing();
        reserve_baked_quads(out, application_quads->size());
        out.insert(out.end(), application_quads->begin(), application_quads->end());
    }
    if (!composing_applications) {
        return direct_single_application;
    }
    if (out.empty()) {
        return nullptr;
    }
    return std::make_shared<const std::vector<BakedQuad>>(std::move(out));
}

std::vector<PaletteMeshEntry::WeightedBakedGroup> bake_weighted_application_groups(
    const std::vector<renderer::asset::ModelApplication>& applications,
    const renderer::asset::ModelSource& source,
    const std::shared_ptr<BlockRenderResolverCache>& block_render_cache) {
    std::vector<PaletteMeshEntry::WeightedBakedGroup> groups;
    for (std::size_t i = 0; i < applications.size();) {
        const renderer::asset::ModelApplication& application = applications[i];
        const bool weighted = model_application_has_weighted_choice(application);
        const std::uint32_t choice_group = weighted ? application.choice_group : 0u;
        std::size_t next = i + 1u;
        if (weighted) {
            while (next < applications.size()
                   && applications[next].choice_group == choice_group) {
                ++next;
            }
        }

        PaletteMeshEntry::WeightedBakedGroup group{};
        group.choice_group = choice_group;
        group.alternatives.reserve(next - i);
        for (std::size_t j = i; j < next; ++j) {
            group.alternatives.push_back(
                PaletteMeshEntry::WeightedBakedAlternative{
                    std::max(1u, applications[j].weight),
                    bake_application_quads(applications[j], source, block_render_cache)});
        }
        groups.push_back(std::move(group));
        i = next;
    }
    return groups;
}

bool weighted_groups_guarantee_full_cube_occlusion(
    const std::vector<PaletteMeshEntry::WeightedBakedGroup>& groups) {
    return std::any_of(
        groups.begin(),
        groups.end(),
        [](const PaletteMeshEntry::WeightedBakedGroup& group) {
            return !group.alternatives.empty()
                && std::all_of(
                    group.alternatives.begin(),
                    group.alternatives.end(),
                    [](const PaletteMeshEntry::WeightedBakedAlternative& alternative) {
                        return alternative.baked_quads != nullptr
                            && section_exact_full_cube(*alternative.baked_quads);
                    });
        });
}

std::vector<PaletteMeshEntry> build_palette_model_entries(
    const std::vector<std::uint32_t>& block_palette,
    const BlockModelResolver& resolver,
    const renderer::asset::ModelSource& source,
    const std::shared_ptr<BlockRenderResolverCache>& block_render_cache) {

    std::vector<PaletteMeshEntry> palette_entries(block_palette.size());
    for (std::size_t p = 0; p < block_palette.size(); ++p) {
        PaletteMeshEntry& entry = palette_entries[p];
        entry.block_state_id = block_palette[p];
        const std::optional<std::vector<renderer::asset::ModelApplication>> applications =
            resolver(entry.block_state_id);
        if (!applications.has_value() || applications->empty()) {
            continue;
        }
        if (applications_have_weighted_choices(*applications)) {
            try {
                entry.weighted_baked_groups =
                    bake_weighted_application_groups(
                        *applications,
                        source,
                        block_render_cache);
            } catch (...) {
                throw;
            }
            entry.occludes = weighted_groups_guarantee_full_cube_occlusion(
                entry.weighted_baked_groups);
            entry.solid = entry.occludes;
            continue;
        }

        try {
            entry.baked_quads = resolve_cached_baked_block_model(
                block_render_cache,
                entry.block_state_id,
                [&applications, &source, &block_render_cache] {
                    return bake_applications(*applications, source, block_render_cache);
                });
            entry.occludes =
                entry.baked_quads != nullptr && section_exact_full_cube(*entry.baked_quads);
            entry.solid = entry.occludes;
        } catch (...) {
            throw;
        }
        if (!entry.baked_quads) throw std::runtime_error("block-model-bake-failed");
    }
    return palette_entries;
}

std::vector<PaletteMeshEntry> build_palette_model_entries(
    const std::vector<std::uint32_t>& block_palette,
    const renderer::scene::NativeAssetMeshTable& native_asset_mesh_table) {

    std::vector<PaletteMeshEntry> palette_entries(block_palette.size());
    for (std::size_t p = 0; p < block_palette.size(); ++p) {
        PaletteMeshEntry& entry = palette_entries[p];
        entry.block_state_id = block_palette[p];
        const renderer::scene::NativePreparedBlockStateMesh* prepared =
            native_asset_mesh_table.lookup(entry.block_state_id);
        if (prepared == nullptr) throw std::runtime_error("prepared-block-state-missing");
        // A bad model contributes neither faces nor occlusion. The fluid
        // resolver still receives the actual state of a waterlogged cell.
        if (prepared->failed) continue;
        entry.baked_quads = prepared->baked_quads;
        entry.light_emission = prepared->light_emission;
        entry.emitter_group = prepared->emitter_group;
        entry.emission_masked = prepared->emission_masked;
        entry.occludes = prepared->occludes;
        entry.face_cover = prepared->face_cover.get();
        entry.solid = prepared->solid;
        entry.skip_own_faces = prepared->skip_own_faces;
        entry.block_name = &prepared->block_name;
        entry.ctm = prepared->ctm.get();
        entry.full_cube = prepared->full_cube;
        entry.ctm_neighbour = prepared->ctm_neighbour.get();
        entry.weighted_baked_groups.reserve(prepared->weighted_groups.size());
        for (const renderer::scene::NativePreparedWeightedGroup& prepared_group :
             prepared->weighted_groups) {
            PaletteMeshEntry::WeightedBakedGroup group{};
            group.choice_group = prepared_group.choice_group;
            group.alternatives.reserve(prepared_group.alternatives.size());
            for (const renderer::scene::NativePreparedWeightedAlternative& prepared_alternative :
                 prepared_group.alternatives) {
                group.alternatives.push_back(
                    PaletteMeshEntry::WeightedBakedAlternative{
                        prepared_alternative.weight,
                        prepared_alternative.baked_quads});
            }
            entry.weighted_baked_groups.push_back(std::move(group));
        }
    }
    return palette_entries;
}

// One part of a weighted model as Minecraft draws it (a palette entry's
// group, or the native asset table's for a halo cell), from `random_seed`.
template <typename Group>
const std::vector<renderer::asset::BakedQuad>* select_weighted_quads(const Group& group, std::uint64_t& random_seed) {
    if (group.alternatives.empty()) {
        return nullptr;
    }
    if (group.choice_group == 0u || group.alternatives.size() == 1u) {
        return group.alternatives.front().baked_quads.get();
    }

    std::uint64_t total_weight = 0;
    for (const auto& alternative : group.alternatives) {
        total_weight += std::max(1u, alternative.weight);
    }
    const std::uint32_t bounded_total_weight = total_weight == 0u
        ? 1u
        : static_cast<std::uint32_t>(
            std::min<std::uint64_t>(
                total_weight,
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())));
    std::uint32_t draw = minecraft_legacy_random_next_int(random_seed, bounded_total_weight);
    for (const auto& alternative : group.alternatives) {
        const std::uint32_t weight = std::max(1u, alternative.weight);
        if (draw < weight) {
            return alternative.baked_quads.get();
        }
        draw -= weight;
    }
    return group.alternatives.front().baked_quads.get();
}

const std::vector<renderer::asset::BakedQuad>* select_weighted_group_quads(
    const PaletteMeshEntry::WeightedBakedGroup& group,
    std::uint64_t& random_seed) {
    return select_weighted_quads(group, random_seed);
}

bool block_state_occludes(std::uint32_t block_state_id,
                          const BlockModelResolver& resolver,
                          const renderer::asset::ModelSource& source,
                          FlatOcclusionCache& occlusion_cache,
                          const std::shared_ptr<BlockRenderResolverCache>& block_render_cache,
                          const renderer::scene::NativeAssetMeshTable* native_asset_mesh_table) {
    if (const std::optional<bool> cached = occlusion_cache.find(block_state_id);
        cached.has_value()) {
        return *cached;
    }

    if (native_asset_mesh_table != nullptr) {
        const renderer::scene::NativePreparedBlockStateMesh* prepared =
            native_asset_mesh_table->lookup(block_state_id);
        if (prepared != nullptr) {
            occlusion_cache.store(block_state_id, prepared->occludes);
            return prepared->occludes;
        }
    }

    bool occludes = false;
    try {
        const std::optional<std::vector<renderer::asset::ModelApplication>> applications =
            resolver(block_state_id);
        if (applications.has_value() && !applications->empty()
            && !applications_have_weighted_choices(*applications)) {
            const std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> quads =
                resolve_cached_baked_block_model(
                    block_render_cache,
                    block_state_id,
                    [&applications, &source, &block_render_cache] {
                        return bake_applications(*applications, source, block_render_cache);
                    });
            occludes = quads != nullptr && section_exact_full_cube(*quads);
        }
    } catch (...) {
        occludes = false;
    }
    occlusion_cache.store(block_state_id, occludes);
    return occludes;
}

// What a connected-texture rule asks of a cell's neighbours: for a linked
// rule, how many of the two blocks below it are its own block
// (asset::CtmBelow); for the connecting methods and the overlays, the
// blocks around it (asset::CtmNeighbour). The section and its one-cell halo
// show a cell's block; two below the bottom row is unseen.
struct CtmCellContext {
    const renderer::seam::DecodedSection* section = nullptr;
    const std::vector<PaletteMeshEntry>* palette = nullptr;
    const renderer::scene::NativeAssetMeshTable* table = nullptr;
    const std::string* block = nullptr;
    std::uint32_t state = 0;
    int x = 0;
    int y = 0;
    int z = 0;
    // The 27 blocks at offsets -1 to 1 around the cell, each looked up the
    // first time a rule asks (bit (dy + 1) * 9 + (dz + 1) * 3 + dx + 1 of
    // `known`), with the model whose quads ctm_shows reads.
    struct Neighbour {
        renderer::asset::CtmNeighbour facts;
        const PaletteMeshEntry* entry = nullptr;
        const renderer::scene::NativePreparedBlockStateMesh* prepared = nullptr;
    };
    mutable std::array<Neighbour, 27> neighbours{};
    mutable std::uint32_t known = 0;
};

renderer::asset::CtmBelow ctm_below(const void* context) {
    const CtmCellContext& c = *static_cast<const CtmCellContext*>(context);
    renderer::asset::CtmBelow below;
    for (int depth = 1; depth <= 2; ++depth) {
        const int qy = c.y - depth;
        const std::string* name = nullptr;
        if (qy >= 0) {
            const std::uint16_t p = c.section->block_indices[static_cast<std::size_t>(section_cell_index(c.x, qy, c.z))];
            if (p < c.palette->size()) {
                name = (*c.palette)[p].block_name;
            }
        } else if (const std::optional<std::uint32_t> state = boundary_block_state(*c.section, c.x, qy, c.z);
                   state.has_value()) {
            if (const renderer::scene::NativePreparedBlockStateMesh* prepared = c.table->lookup(*state)) {
                name = &prepared->block_name;
            }
        }
        if (name == nullptr) {
            below.cut = true;
            break;
        }
        if (*name != *c.block) {
            break;
        }
        ++below.same;
    }
    return below;
}

// asset::CtmQuadPlace::neighbour: the block at offset from the cell, from
// the section or its halo, looked up once a cell; unseen outside them, or
// where the native asset table lacks its state.
void ctm_neighbour(const void* context, const std::int32_t offset[3], renderer::asset::CtmNeighbour& out) {
    const CtmCellContext& c = *static_cast<const CtmCellContext*>(context);
    if (std::abs(offset[0]) > 1 || std::abs(offset[1]) > 1 || std::abs(offset[2]) > 1) {
        out = {};
        return;
    }
    const int slot = (offset[1] + 1) * 9 + (offset[2] + 1) * 3 + (offset[0] + 1);
    CtmCellContext::Neighbour& n = c.neighbours[static_cast<std::size_t>(slot)];
    if (((c.known >> slot) & 1u) == 0) {
        c.known |= 1u << slot;
        n = {};
        n.facts.model = &n;
        const int qx = c.x + offset[0];
        const int qy = c.y + offset[1];
        const int qz = c.z + offset[2];
        if (qx >= 0 && qx < kSectionSize && qy >= 0 && qy < kSectionSize && qz >= 0 && qz < kSectionSize) {
            const std::uint16_t p =
                c.section->block_indices[static_cast<std::size_t>(section_cell_index(qx, qy, qz))];
            if (p < c.palette->size()) {
                const PaletteMeshEntry& entry = (*c.palette)[p];
                n.entry = &entry;
                n.facts.seen = true;
                n.facts.state = entry.block_state_id;
                n.facts.block = entry.block_name;
                n.facts.solid_render = entry.occludes;
                n.facts.full_collision = entry.full_cube;
                n.facts.matches = entry.ctm_neighbour;
            }
        } else if (const std::optional<std::uint32_t> boundary = boundary_block_state(*c.section, qx, qy, qz);
                   boundary.has_value() && c.table != nullptr) {
            if (const renderer::scene::NativePreparedBlockStateMesh* prepared = c.table->lookup(*boundary)) {
                n.prepared = prepared;
                n.facts.seen = true;
                n.facts.state = *boundary;
                n.facts.block = &prepared->block_name;
                n.facts.solid_render = prepared->occludes;
                n.facts.full_collision = prepared->full_cube;
                n.facts.matches = prepared->ctm_neighbour.get();
            }
        }
    }
    out = n.facts;
}

// asset::CtmQuadPlace::shows: whether the neighbour's quads lit from `face`
// show one of `sprites` (SpriteCalculator.getSprites: of a weighted model,
// the parts Minecraft draws from a random seeded with 42).
bool ctm_shows(const void*, const renderer::asset::CtmNeighbour& neighbour, int face,
    const renderer::asset::TextureHandle* sprites, std::size_t count) {
    const auto* n = static_cast<const CtmCellContext::Neighbour*>(neighbour.model);
    if (n == nullptr) {
        return false;
    }
    const auto shows = [&](const std::vector<renderer::asset::BakedQuad>* quads) {
        return quads != nullptr
            && std::any_of(quads->begin(), quads->end(), [&](const renderer::asset::BakedQuad& quad) {
                   return std::binary_search(sprites, sprites + count, quad.texture)
                       && static_cast<int>(renderer::asset::ctm_light_face(quad)) == face;
               });
    };
    std::uint64_t seed = minecraft_legacy_random_seed(42);
    if (n->entry != nullptr) {
        if (shows(n->entry->baked_quads.get())) {
            return true;
        }
        for (const PaletteMeshEntry::WeightedBakedGroup& group : n->entry->weighted_baked_groups) {
            if (shows(select_weighted_quads(group, seed))) {
                return true;
            }
        }
        return false;
    }
    if (n->prepared != nullptr) {
        if (shows(n->prepared->baked_quads.get())) {
            return true;
        }
        for (const renderer::scene::NativePreparedWeightedGroup& group : n->prepared->weighted_groups) {
            if (shows(select_weighted_quads(group, seed))) {
                return true;
            }
        }
    }
    return false;
}

// A connected-texture overlay (QuadUtil.emitOverlayQuad): the tile on a unit
// square over the face, its texture upright as on an unturned cube face,
// tinted by `tint` (an RGB colour, -1 for none), culled by that face, cut
// out.
// Two quads in one plane would hit at random, so the n-th overlay of a face
// lies n/1024 of a block out from it; rays leave an opaque surface 1/500 of
// a block out (kRayOriginOffset), past it.
renderer::asset::BakedQuad ctm_overlay_quad(const renderer::asset::BakedQuad& base, renderer::asset::CubeFace face,
    renderer::asset::TextureHandle tile, std::uint32_t layer, std::int32_t tint) {
    using renderer::asset::CubeFace;
    // Corners (left top, left bottom, right bottom, right top) of each face,
    // in 1/16ths of the cell, as Fabric's QuadEmitter.square lays them.
    static constexpr float kCorners[6][4][3] = {
        {{0, 0, 16}, {0, 0, 0}, {16, 0, 0}, {16, 0, 16}},          // down
        {{0, 16, 0}, {0, 16, 16}, {16, 16, 16}, {16, 16, 0}},      // up
        {{16, 16, 0}, {16, 0, 0}, {0, 0, 0}, {0, 16, 0}},          // north
        {{0, 16, 16}, {0, 0, 16}, {16, 0, 16}, {16, 16, 16}},      // south
        {{0, 16, 0}, {0, 0, 0}, {0, 0, 16}, {0, 16, 16}},          // west
        {{16, 16, 16}, {16, 0, 16}, {16, 0, 0}, {16, 16, 0}},      // east
    };
    static constexpr float kUvs[4][2] = {{0, 0}, {0, 1}, {1, 1}, {1, 0}};
    static constexpr float kNormals[6][3] = {{0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {-1, 0, 0}, {1, 0, 0}};
    const float lift = 16.0f / 1024.0f * static_cast<float>(layer + 1u);
    const int f = static_cast<int>(face);
    renderer::asset::BakedQuad overlay = base;
    overlay.texture = tile;
    overlay.tintindex = -1;
    overlay.tint_color = tint;
    overlay.face = face;
    overlay.cullface = face;
    overlay.force_translucent = false;
    overlay.force_cutout = true;
    overlay.normal = {kNormals[f][0], kNormals[f][1], kNormals[f][2]};
    for (int corner = 0; corner < 4; ++corner) {
        for (int axis = 0; axis < 3; ++axis) {
            overlay.vertices[corner].position[axis] = kCorners[f][corner][axis] + kNormals[f][axis] * lift;
        }
        overlay.vertices[corner].uv[0] = kUvs[corner][0];
        overlay.vertices[corner].uv[1] = kUvs[corner][1];
    }
    return overlay;
}

void place_quad_in_cell(renderer::asset::BakedQuad& quad, int x, int y, int z) {
    for (renderer::asset::BakedVertex& vertex : quad.vertices) {
        vertex.position[0] = static_cast<float>(x) + vertex.position[0] / 16.0f;
        vertex.position[1] = static_cast<float>(y) + vertex.position[1] / 16.0f;
        vertex.position[2] = static_cast<float>(z) + vertex.position[2] / 16.0f;
    }
}

struct SectionMeshBuildState {
    SectionMesh mesh;
    SectionMeshStats stats;
    const SectionMeshStream* stream = nullptr;

    void reserve_additional_quads(std::size_t additional) {
        if (additional == 0u) {
            return;
        }
        if (stream != nullptr) {
            if (stream->reserve_quads != nullptr) {
                stream->reserve_quads(stream->context, stats.emitted_quad_count + additional);
            }
            return;
        }
        reserve_baked_quads(mesh.quads, additional);
    }

    void emit_quad(renderer::asset::BakedQuad&& quad) {
        if (stream != nullptr) {
            if (stream->append_quad != nullptr) {
                stream->append_quad(stream->context, std::move(quad));
            }
        } else {
            mesh.quads.push_back(std::move(quad));
        }
        ++stats.emitted_quad_count;
    }

    void emit_quad_at_cell(const renderer::asset::BakedQuad& quad, int x, int y, int z,
                           std::uint8_t light_emission, std::int32_t emitter_group,
                           bool emission_masked) {
        if (stream != nullptr && stream->append_quad_at_cell != nullptr) {
            stream->append_quad_at_cell(
                stream->context, quad, x, y, z, light_emission, emitter_group, emission_masked);
            ++stats.emitted_quad_count;
            return;
        }

        renderer::asset::BakedQuad placed = quad;
        place_quad_in_cell(placed, x, y, z);
        placed.light_emission = light_emission;
        placed.emitter_group = emitter_group;
        placed.emission_masked = emission_masked;
        emit_quad(std::move(placed));
    }
};

}  // namespace

SectionMeshBuildState mesh_section_impl(
    const renderer::seam::DecodedSection& section,
    const BlockModelResolver& resolver,
    const renderer::asset::ModelSource& source,
    const FluidResolver& fluid_resolver,
    std::shared_ptr<BlockRenderResolverCache> block_render_cache,
    const renderer::scene::NativeAssetMeshTable* native_asset_mesh_table,
    const SectionMeshStream* stream) {
    using renderer::asset::BakedQuad;

    SectionMeshBuildState out;
    out.stream = stream;
    static const std::vector<PaletteMeshEntry> empty_palette_entries;
    std::vector<PaletteMeshEntry> native_asset_palette_entries;
    std::shared_ptr<const std::vector<PaletteMeshEntry>> shared_palette_entries;
    const std::vector<PaletteMeshEntry>* palette_entries_ptr =
        &empty_palette_entries;
    if (native_asset_mesh_table != nullptr) {
        // Generation-scoped asset table entries are immutable and already baked.
        // Build only the section-local palette index -> prepared-entry table.
        native_asset_palette_entries =
            build_palette_model_entries(section.block_palette, *native_asset_mesh_table);
        palette_entries_ptr = &native_asset_palette_entries;
    } else {
        // Fallback for tests and legacy callers without a prepared scene table:
        // resolve + bake once per palette shape and resource-generation cache.
        // It has no block-state registry, so its quads carry no light emission.
        shared_palette_entries =
            resolve_cached_palette_mesh_entries(
                block_render_cache,
                section.block_palette,
                [&section, &resolver, &source, &block_render_cache] {
                    return std::make_shared<const std::vector<PaletteMeshEntry>>(
                        build_palette_model_entries(
                            section.block_palette,
                            resolver,
                            source,
                            block_render_cache));
                });
        palette_entries_ptr =
            shared_palette_entries != nullptr ? shared_palette_entries.get()
                                              : &empty_palette_entries;
    }
    const std::vector<PaletteMeshEntry>& palette_entries = *palette_entries_ptr;
    const std::size_t palette_size = palette_entries.size();
    const renderer::asset::CtmRules* const ctm_rules =
        native_asset_mesh_table != nullptr ? native_asset_mesh_table->ctm_rules() : nullptr;
    std::uint64_t ctm_tiled_quads = 0;
    std::uint64_t ctm_unsupported_quads = 0;
    std::uint64_t ctm_linked_cut_quads = 0;
    std::vector<std::optional<FluidCell>> palette_fluids;
    bool has_any_fluid = false;
    if (fluid_resolver) {
        palette_fluids.resize(palette_size);
        for (std::size_t p = 0; p < palette_size; ++p) {
            palette_fluids[p] = fluid_resolver(palette_entries[p].block_state_id);
            has_any_fluid = has_any_fluid || palette_fluids[p].has_value();
        }
    }
    FlatOcclusionCache occlusion_by_block_state;
    occlusion_by_block_state.entries.reserve(palette_size);
    for (const PaletteMeshEntry& entry : palette_entries) {
        occlusion_by_block_state.store(entry.block_state_id, entry.occludes);
    }

    // Neighbor queries the fluid mesher needs, resolving section-local coords that may be
    // one step outside [0,16) on up to three axes through the section's halo. Missing or
    // malformed neighbor data is transparent: keep the boundary visible.
    auto fluid_at = [&](int qx, int qy, int qz) -> std::optional<FluidCell> {
        if (qx >= 0 && qx < kSectionSize && qy >= 0 && qy < kSectionSize &&
            qz >= 0 && qz < kSectionSize) {
            const std::uint16_t p =
                section.block_indices[static_cast<std::size_t>(section_cell_index(qx, qy, qz))];
            return p < palette_fluids.size() ? palette_fluids[p]
                                             : std::optional<FluidCell>{};
        }
        const std::optional<std::uint32_t> boundary = boundary_block_state(section, qx, qy, qz);
        if (boundary.has_value() && fluid_resolver) {
            return fluid_resolver(*boundary);
        }
        return std::nullopt;
    };
    auto occludes_at = [&](int qx, int qy, int qz) -> bool {
        if (qx >= 0 && qx < kSectionSize && qy >= 0 && qy < kSectionSize &&
            qz >= 0 && qz < kSectionSize) {
            const std::uint16_t p =
                section.block_indices[static_cast<std::size_t>(section_cell_index(qx, qy, qz))];
            return p < palette_size && palette_entries[p].occludes;
        }
        const std::optional<std::uint32_t> boundary = boundary_block_state(section, qx, qy, qz);
        return boundary.has_value() &&
               block_state_occludes(
                   *boundary,
                   resolver,
                   source,
                   occlusion_by_block_state,
                   block_render_cache,
                   native_asset_mesh_table);
    };
    auto solid_at = [&](int qx, int qy, int qz) -> bool {
        if (qx >= 0 && qx < kSectionSize && qy >= 0 && qy < kSectionSize &&
            qz >= 0 && qz < kSectionSize) {
            const std::uint16_t p =
                section.block_indices[static_cast<std::size_t>(section_cell_index(qx, qy, qz))];
            return p < palette_size && palette_entries[p].solid;
        }
        const std::optional<std::uint32_t> boundary = boundary_block_state(section, qx, qy, qz);
        if (boundary.has_value() && native_asset_mesh_table != nullptr) {
            if (const renderer::scene::NativePreparedBlockStateMesh* prepared =
                    native_asset_mesh_table->lookup(*boundary)) {
                return !prepared->failed && prepared->solid;
            }
        }
        return boundary.has_value() && occludes_at(qx, qy, qz);
    };

    auto face_cover_at = [&](int qx, int qy, int qz) -> const ModelFaceCover* {
        if (qx >= 0 && qx < kSectionSize && qy >= 0 && qy < kSectionSize &&
            qz >= 0 && qz < kSectionSize) {
            const std::uint16_t p =
                section.block_indices[static_cast<std::size_t>(section_cell_index(qx, qy, qz))];
            return p < palette_size ? palette_entries[p].face_cover : nullptr;
        }
        const std::optional<std::uint32_t> boundary = boundary_block_state(section, qx, qy, qz);
        if (boundary.has_value() && native_asset_mesh_table != nullptr) {
            if (const renderer::scene::NativePreparedBlockStateMesh* prepared =
                    native_asset_mesh_table->lookup(*boundary)) {
                return prepared->face_cover.get();
            }
        }
        return nullptr;
    };

    std::vector<BakedQuad> fluid_quad_scratch;
    // A cell's quads, when its layers are bound before they are emitted.
    std::vector<BakedQuad> cell_quads;
    if (has_any_fluid) {
        fluid_quad_scratch.reserve(6);
    }

    // Per palette entry: the faces its quads cull across, over every weighted
    // alternative; with every quad culled across a face, a cell whose
    // neighbours hide those faces emits nothing, whichever alternative its
    // position picks.
    std::vector<std::uint8_t> palette_cull_faces(palette_size, 0);
    std::vector<std::uint8_t> palette_all_culled(palette_size, 0);
    for (std::size_t p = 0; p < palette_size; ++p) {
        const PaletteMeshEntry& entry = palette_entries[p];
        bool all_culled = true;
        const auto scan = [&](const std::vector<BakedQuad>& quads) {
            for (const BakedQuad& quad : quads) {
                if (quad.cullface.has_value()) {
                    palette_cull_faces[p] |= static_cast<std::uint8_t>(1u << static_cast<unsigned>(*quad.cullface));
                } else {
                    all_culled = false;
                }
            }
        };
        if (entry.baked_quads != nullptr) {
            scan(*entry.baked_quads);
        } else {
            for (const PaletteMeshEntry::WeightedBakedGroup& group : entry.weighted_baked_groups) {
                for (const PaletteMeshEntry::WeightedBakedAlternative& alternative : group.alternatives) {
                    if (alternative.baked_quads != nullptr) {
                        scan(*alternative.baked_quads);
                    }
                }
            }
        }
        palette_all_culled[p] = all_culled ? 1 : 0;
    }

    // What hides each cell face, as bit masks over rows of 16 cells along x:
    // which cells occlude, and the six boundary layers from the neighbour
    // face slices (a missing or short slice hides nothing). Also which cells
    // emit anything, and which hold a model whose every quad culls across a
    // face: with all six neighbours occluding, such a cell emits nothing.
    std::vector<std::uint8_t> palette_emits(palette_size, 0);
    std::vector<std::uint8_t> palette_closed(palette_size, 0);
    for (std::size_t p = 0; p < palette_size; ++p) {
        const PaletteMeshEntry& entry = palette_entries[p];
        const bool fluid_cell = has_any_fluid && palette_fluids[p].has_value();
        palette_emits[p] = (entry.baked_quads != nullptr && !entry.baked_quads->empty())
                || !entry.weighted_baked_groups.empty()
                || fluid_cell
            ? 1
            : 0;
        palette_closed[p] = palette_all_culled[p] != 0 && !fluid_cell ? 1 : 0;
    }
    std::array<std::uint16_t, 256> occluding_rows{};
    std::array<std::uint16_t, 256> emitting_rows{};
    std::array<std::uint16_t, 256> closed_rows{};
    for (std::size_t row = 0; row < occluding_rows.size(); ++row) {
        std::uint32_t occluding = 0;
        std::uint32_t emitting = 0;
        std::uint32_t closed = 0;
        for (std::size_t x = 0; x < static_cast<std::size_t>(kSectionSize); ++x) {
            const std::uint16_t pi = section.block_indices[(row << 4) | x];
            if (pi < palette_size) {
                occluding |= static_cast<std::uint32_t>(palette_entries[pi].occludes) << x;
                emitting |= static_cast<std::uint32_t>(palette_emits[pi]) << x;
                closed |= static_cast<std::uint32_t>(palette_closed[pi]) << x;
            }
        }
        occluding_rows[row] = static_cast<std::uint16_t>(occluding);
        emitting_rows[row] = static_cast<std::uint16_t>(emitting);
        closed_rows[row] = static_cast<std::uint16_t>(closed);
    }
    // A boundary neighbour is looked up only for a section cell that emits a
    // quad culled toward it: other neighbour states never reach the asset
    // table or the resolver.
    const auto inside_cell = [](const std::size_t face, const std::size_t cell) {
        const std::size_t a = cell >> 4;
        const std::size_t b = cell & 15u;
        switch (face) {
        case 0: return cell;                          // down: y = 0, (z, x)
        case 1: return (std::size_t{15} << 8) | cell; // up: y = 15
        case 2: return (a << 8) | b;                  // north: z = 0, (y, x)
        case 3: return (a << 8) | (std::size_t{15} << 4) | b;
        case 4: return (a << 8) | (b << 4);           // west: x = 0, (y, z)
        default: return (a << 8) | (b << 4) | 15u;    // east: x = 15
        }
    };
    std::array<std::array<std::uint16_t, 16>, 6> occluding_boundary{};
    for (std::size_t face = 0; face < occluding_boundary.size(); ++face) {
        const renderer::seam::DecodedNeighborCells& slice = section.neighbor_faces[face];
        if (!slice.present) {
            continue;
        }
        const std::size_t cells = std::min<std::size_t>(slice.block_state_ids.size(), 256u);
        std::optional<std::uint32_t> previous_state;
        bool previous_occludes = false;
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const std::uint16_t inside = section.block_indices[inside_cell(face, cell)];
            if (inside >= palette_size || palette_emits[inside] == 0
                || ((palette_cull_faces[inside] >> face) & 1u) == 0) {
                continue;
            }
            const std::uint32_t state = slice.block_state_ids[cell];
            if (previous_state != state) {
                previous_state = state;
                previous_occludes = block_state_occludes(
                    state,
                    resolver,
                    source,
                    occlusion_by_block_state,
                    block_render_cache,
                    native_asset_mesh_table);
            }
            if (previous_occludes) {
                occluding_boundary[face][cell >> 4] |= static_cast<std::uint16_t>(1u << (cell & 15u));
            }
        }
    }
    // A fluid cell away from the section boundary, capped by the same fluid
    // and with the same fluid or an occluding block on every other side,
    // emits no fluid quads (append_fluid_cell_quads would find none).
    const auto fluid_cell_enclosed = [&](const std::size_t row, const int x, const FluidKind kind) {
        const std::size_t y = row >> 4;
        const std::size_t z = row & 15u;
        if (x < 1 || x > kSectionSize - 2 || y < 1 || y > 14u || z < 1 || z > 14u) {
            return false;
        }
        const std::size_t cell = (row << 4) | static_cast<std::size_t>(x);
        const auto same_fluid = [&](const std::size_t neighbour) {
            const std::uint16_t p = section.block_indices[neighbour];
            return p < palette_fluids.size() && palette_fluids[p].has_value()
                && palette_fluids[p]->kind == kind;
        };
        const auto covered = [&](const std::size_t neighbour) {
            const std::uint16_t p = section.block_indices[neighbour];
            return same_fluid(neighbour) || (p < palette_size && palette_entries[p].occludes);
        };
        return same_fluid(cell + 256) && covered(cell - 256) && covered(cell - 16)
            && covered(cell + 16) && covered(cell - 1) && covered(cell + 1);
    };
    // Per CubeFace: the cells of row (y, z) whose neighbour across that face
    // occludes.
    const auto hidden_masks = [&](const int y, const int z) {
        const std::size_t row = (static_cast<std::size_t>(y) << 4) | static_cast<std::size_t>(z);
        const std::uint32_t self = occluding_rows[row];
        return std::array<std::uint32_t, 6>{
            y > 0 ? occluding_rows[row - 16] : occluding_boundary[0][static_cast<std::size_t>(z)],
            y < kSectionSize - 1 ? occluding_rows[row + 16]
                                 : occluding_boundary[1][static_cast<std::size_t>(z)],
            z > 0 ? occluding_rows[row - 1] : occluding_boundary[2][static_cast<std::size_t>(y)],
            z < kSectionSize - 1 ? occluding_rows[row + 1]
                                 : occluding_boundary[3][static_cast<std::size_t>(y)],
            ((self << 1) | ((occluding_boundary[4][static_cast<std::size_t>(y)] >> z) & 1u)) & 0xFFFFu,
            (self >> 1) | (((occluding_boundary[5][static_cast<std::size_t>(y)] >> z) & 1u) << 15),
        };
    };
    // Bit f: of the faces the cell's entry skips against its own block
    // (Block.shouldRenderFace via skipRendering: glass beside glass), the
    // ones whose neighbour across CubeFace f is that block and skips the
    // opposite face. Without the native asset table there are no names and
    // nothing is skipped.
    const auto own_block_faces = [&](const int x, const int y, const int z, const PaletteMeshEntry& entry) {
        std::uint32_t faces = 0;
        for (int face = 0; face < 6 && entry.block_name != nullptr; ++face) {
            if (((entry.skip_own_faces >> face) & 1u) == 0) {
                continue;
            }
            const std::array<int, 3> d = section_face_offset(static_cast<renderer::asset::CubeFace>(face));
            const int qx = x + d[0];
            const int qy = y + d[1];
            const int qz = z + d[2];
            const std::string* name = nullptr;
            std::uint8_t neighbour_skips = 0;
            if (qx >= 0 && qx < kSectionSize && qy >= 0 && qy < kSectionSize && qz >= 0 && qz < kSectionSize) {
                const std::uint16_t p = section.block_indices[static_cast<std::size_t>(section_cell_index(qx, qy, qz))];
                if (p < palette_size) {
                    name = palette_entries[p].block_name;
                    neighbour_skips = palette_entries[p].skip_own_faces;
                }
            } else if (const std::optional<std::uint32_t> state = boundary_block_state(section, qx, qy, qz);
                       state.has_value() && native_asset_mesh_table != nullptr) {
                if (const renderer::scene::NativePreparedBlockStateMesh* prepared =
                        native_asset_mesh_table->lookup(*state)) {
                    name = &prepared->block_name;
                    neighbour_skips = prepared->skip_own_faces;
                }
            }
            // Panes and bars skip a side only when both connect across it
            // (IronBarsBlock.skipRendering): the neighbour must skip back.
            if (name != nullptr && *name == *entry.block_name && ((neighbour_skips >> (face ^ 1)) & 1u) != 0) {
                faces |= 1u << face;
            }
        }
        return faces;
    };
    // Per row: the emitting cells, less the closed ones all six neighbours
    // hide.
    const auto pending_cells = [&](const std::size_t row, const std::array<std::uint32_t, 6>& hidden) {
        const std::uint32_t enclosed =
            hidden[0] & hidden[1] & hidden[2] & hidden[3] & hidden[4] & hidden[5];
        return static_cast<std::uint32_t>(emitting_rows[row]) & ~(closed_rows[row] & enclosed);
    };
    // Room for two quads per pending cell; the output grows past that when
    // it must.
    std::size_t pending_cell_count = 0;
    for (int y = 0; y < kSectionSize; ++y) {
        for (int z = 0; z < kSectionSize; ++z) {
            const std::size_t row = (static_cast<std::size_t>(y) << 4) | static_cast<std::size_t>(z);
            pending_cell_count += static_cast<std::size_t>(std::popcount(pending_cells(row, hidden_masks(y, z))));
        }
    }
    out.reserve_additional_quads(std::min(pending_cell_count * 2u, kInitialMeshQuadReserveLimit));

    // One context for the section's cells, its neighbours forgotten at each.
    CtmCellContext ctm_cell_context{&section, &palette_entries, native_asset_mesh_table};
    for (int y = 0; y < kSectionSize; ++y) {
        for (int z = 0; z < kSectionSize; ++z) {
            const std::size_t row = (static_cast<std::size_t>(y) << 4) | static_cast<std::size_t>(z);
            const std::array<std::uint32_t, 6> hidden = hidden_masks(y, z);
            // Cells in x order, as LevelChunkSection stores them.
            for (std::uint32_t pending = pending_cells(row, hidden); pending != 0; pending &= pending - 1) {
                const int x = std::countr_zero(pending);
                const std::uint16_t pi = section.block_indices[(row << 4) | static_cast<std::size_t>(x)];
                const PaletteMeshEntry& entry = palette_entries[pi];
                const std::optional<FluidCell>& fluid =
                    pi < palette_fluids.size() ? palette_fluids[pi] : entry.fluid;
                if (has_any_fluid && fluid.has_value()) {
                    const FluidCell& fluid_cell = *fluid;
                    if (!fluid_cell_enclosed(row, x, fluid_cell.kind)) {
                        fluid_quad_scratch.clear();
                        append_fluid_cell_quads(x, y, z, fluid_cell, fluid_at, occludes_at, solid_at, face_cover_at,
                                                fluid_quad_scratch);
                        // A liquid block's emission is its fluid's; a waterlogged
                        // block's belongs to its model, not the water.
                        const std::uint8_t fluid_emission =
                            fluid_cell.replace_model ? entry.light_emission : std::uint8_t{0};
                        const std::int32_t fluid_emitter_group =
                            fluid_cell.replace_model ? entry.emitter_group : 0;
                        for (BakedQuad& fluid_quad : fluid_quad_scratch) {
                            out.emit_quad_at_cell(
                                fluid_quad, x, y, z, fluid_emission, fluid_emitter_group, false);
                        }
                    }
                    if (fluid_cell.replace_model) {
                        continue;
                    }
                }
                // Bit f: the neighbour across CubeFace f occludes.
                std::uint32_t hidden_faces = 0;
                for (std::size_t face = 0; face < hidden.size(); ++face) {
                    hidden_faces |= ((hidden[face] >> x) & 1u) << face;
                }
                if (entry.skip_own_faces != 0) {
                    hidden_faces |= own_block_faces(x, y, z, entry);
                }
                if (palette_all_culled[pi] != 0
                    && (palette_cull_faces[pi] & ~hidden_faces) == 0) {
                    continue;  // every quad is hidden by an occluding neighbour
                }
                ctm_cell_context.block = entry.block_name;
                ctm_cell_context.state = entry.block_state_id;
                ctm_cell_context.x = x;
                ctm_cell_context.y = y;
                ctm_cell_context.z = z;
                ctm_cell_context.known = 0;
                const renderer::asset::CtmQuadPlace ctm_place{
                    static_cast<std::int32_t>(global_block_coord(section.key.sectionX, x)),
                    static_cast<std::int32_t>(global_block_coord(section.key.sectionY, y)),
                    static_cast<std::int32_t>(global_block_coord(section.key.sectionZ, z)),
                    entry.block_state_id,
                    entry.block_name,
                    ctm_below,
                    &ctm_cell_context,
                    ctm_neighbour,
                    ctm_shows};
                // A cell of more than one model, or whose quads a connected
                // texture changes, binds its layers once they are all known
                // (asset::bind_layers): a multipart's sheet over a top, an
                // overlay over the face it lies on. A single model's were
                // bound with it.
                const bool gather = entry.baked_quads == nullptr || entry.ctm != nullptr;
                cell_quads.clear();
                const auto put = [&](const BakedQuad& quad) {
                    if (gather) {
                        cell_quads.push_back(quad);
                    } else {
                        out.emit_quad_at_cell(
                            quad, x, y, z, entry.light_emission, entry.emitter_group, entry.emission_masked);
                    }
                };
                const auto emit_cell_quads =
                    [&](const std::vector<BakedQuad>& model_quads) {
                        for (const BakedQuad& quad : model_quads) {
                            if (quad.cullface.has_value()
                                && ((hidden_faces >> static_cast<unsigned>(*quad.cullface)) & 1u) != 0) {
                                continue;  // hidden by an occluding neighbour
                            }
                            // Continuity's processing (CtmBlockStateModel)
                            // runs on the quads the cull test keeps.
                            if (entry.ctm != nullptr && ctm_rules != nullptr
                                && entry.ctm->find(quad.texture) != nullptr) {
                                const renderer::asset::CtmApplied applied =
                                    ctm_rules->apply(*entry.ctm, quad, ctm_place);
                                ctm_unsupported_quads += applied.met_unsupported ? 1u : 0u;
                                ctm_linked_cut_quads += applied.linked_cut ? 1u : 0u;
                                // The overlays' face, where a rule laid any.
                                const renderer::asset::CubeFace overlay_face = applied.overlays.empty()
                                    ? quad.face
                                    : renderer::asset::ctm_light_face(quad);
                                if (!applied.overlays.empty()
                                    && ((hidden_faces >> static_cast<unsigned>(overlay_face)) & 1u) == 0) {
                                    for (std::size_t i = 0; i < applied.overlays.size(); ++i) {
                                        const renderer::asset::CtmOverlay& overlay = applied.overlays[i];
                                        std::int32_t tint = -1;
                                        if (overlay.tint_block != nullptr) {
                                            if (const std::optional<std::int32_t> color =
                                                    block_tint_color(section, *overlay.tint_block, x, y, z)) {
                                                tint = *color & 0xFFFFFF;
                                            }
                                        }
                                        ++ctm_tiled_quads;
                                        put(ctm_overlay_quad(
                                            quad, overlay_face, overlay.texture, static_cast<std::uint32_t>(i), tint));
                                    }
                                }
                                // A compact rule cut the quad (Continuity
                                // emits the pieces and discards it).
                                if (!applied.pieces.empty()) {
                                    for (const BakedQuad& piece : applied.pieces) {
                                        ++ctm_tiled_quads;
                                        put(piece);
                                    }
                                    continue;
                                }
                                if (applied.texture != quad.texture) {
                                    ++ctm_tiled_quads;
                                    BakedQuad tiled = quad;
                                    if (applied.repeat_sheet != renderer::asset::kNoTexture
                                        && (applied.repeat_width > 1 || applied.repeat_height > 1)) {
                                        tiled.texture = applied.repeat_sheet;
                                        const float inv_w = 1.0f / static_cast<float>(applied.repeat_width);
                                        const float inv_h = 1.0f / static_cast<float>(applied.repeat_height);
                                        for (auto& vertex : tiled.vertices) {
                                            vertex.uv[0] = (static_cast<float>(applied.repeat_x) + vertex.uv[0]) * inv_w;
                                            vertex.uv[1] = (static_cast<float>(applied.repeat_y) + vertex.uv[1]) * inv_h;
                                        }
                                    } else {
                                        tiled.texture = applied.texture;
                                    }
                                    put(tiled);
                                    continue;
                                }
                            }
                            put(quad);
                        }
                    };

                if (entry.baked_quads != nullptr) {
                    emit_cell_quads(*entry.baked_quads);
                } else if (!entry.weighted_baked_groups.empty()) {
                    std::uint64_t random_seed =
                        minecraft_legacy_random_seed(
                            minecraft_block_seed(
                                global_block_coord(section.key.sectionX, x),
                                global_block_coord(section.key.sectionY, y),
                                global_block_coord(section.key.sectionZ, z)));
                    for (const PaletteMeshEntry::WeightedBakedGroup& group : entry.weighted_baked_groups) {
                        const std::vector<BakedQuad>* group_quads =
                            select_weighted_group_quads(group, random_seed);
                        if (group_quads != nullptr && !group_quads->empty()) {
                            emit_cell_quads(*group_quads);
                        }
                    }
                }
                if (gather && !cell_quads.empty()) {
                    // A light's quads are no layers (BakedQuad::layer).
                    if (entry.light_emission == 0) {
                        renderer::asset::bind_layers(cell_quads);
                    }
                    for (const BakedQuad& quad : cell_quads) {
                        out.emit_quad_at_cell(
                            quad, x, y, z, entry.light_emission, entry.emitter_group, entry.emission_masked);
                    }
                }
            }
        }
    }
    if (ctm_rules != nullptr) {
        ctm_rules->add_quad_counts(ctm_tiled_quads, ctm_unsupported_quads, ctm_linked_cut_quads);
    }
    return out;
}

SectionMesh mesh_section(const renderer::seam::DecodedSection& section,
                         const BlockModelResolver& resolver,
                         const renderer::asset::ModelSource& source,
                         const FluidResolver& fluid_resolver,
                         std::shared_ptr<BlockRenderResolverCache> block_render_cache,
                         const renderer::scene::NativeAssetMeshTable* native_asset_mesh_table) {
    return std::move(mesh_section_impl(
        section,
        resolver,
        source,
        fluid_resolver,
        std::move(block_render_cache),
        native_asset_mesh_table,
        nullptr).mesh);
}

SectionMeshStats stream_section_mesh(
    const renderer::seam::DecodedSection& section,
    const BlockModelResolver& resolver,
    const renderer::asset::ModelSource& source,
    const SectionMeshStream& stream,
    const FluidResolver& fluid_resolver,
    std::shared_ptr<BlockRenderResolverCache> block_render_cache,
    const renderer::scene::NativeAssetMeshTable* native_asset_mesh_table) {
    return mesh_section_impl(
        section,
        resolver,
        source,
        fluid_resolver,
        std::move(block_render_cache),
        native_asset_mesh_table,
        &stream).stats;
}

}  // namespace renderer::mesh
