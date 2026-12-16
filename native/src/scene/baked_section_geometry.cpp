#include "model_material_classification.h"
#include "baked_section_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "geometry_payload_hash.h"
#include "section_geometry.h"
#include "texture/texture_store.h"
#include "world_rt_material_layout.h"

namespace renderer::scene {

namespace {

// 64-bit FNV-1a over the texture id: the quad's stable material id.
std::uint64_t texture_material_id(const std::string& texture) {
    if (texture.empty()) {
        return 0;
    }
    std::uint64_t hash = 1469598103934665603ull;
    for (const char c : texture) {
        hash ^= static_cast<std::uint8_t>(c);
        hash *= 1099511628211ull;
    }
    return hash;
}

int block_cell_from_inside_point(float value) {
    return std::clamp(static_cast<int>(std::floor(value)), 0, 15);
}

std::array<int, 3> tint_block_position(
    const renderer::asset::BakedQuad& quad,
    int section_x,
    int section_y,
    int section_z) {
    std::array<float, 3> center{};
    for (const renderer::asset::BakedVertex& vertex : quad.vertices) {
        center[0] += vertex.position[0];
        center[1] += vertex.position[1];
        center[2] += vertex.position[2];
    }
    center[0] = center[0] * 0.25f - quad.normal[0] * 0.01f;
    center[1] = center[1] * 0.25f - quad.normal[1] * 0.01f;
    center[2] = center[2] * 0.25f - quad.normal[2] * 0.01f;

    return {
        section_x * 16 + block_cell_from_inside_point(center[0]),
        section_y * 16 + block_cell_from_inside_point(center[1]),
        section_z * 16 + block_cell_from_inside_point(center[2]),
    };
}

std::array<int, 3> tint_block_position_at_cell(
    int section_x,
    int section_y,
    int section_z,
    int cell_x,
    int cell_y,
    int cell_z) {
    return {
        section_x * 16 + std::clamp(cell_x, 0, 15),
        section_y * 16 + std::clamp(cell_y, 0, 15),
        section_z * 16 + std::clamp(cell_z, 0, 15),
    };
}

std::size_t grown_capacity(std::size_t current, std::size_t required) {
    if (current >= required) {
        return current;
    }
    const std::size_t doubled = current == 0u ? required : current * 2u;
    return std::max(required, doubled);
}

template <typename T>
void reserve_vector_total(std::vector<T>& values, std::size_t required) {
    if (values.capacity() < required) {
        values.reserve(grown_capacity(values.capacity(), required));
    }
}

// One distinct texture of the section: its store slot and what the store
// knows of it.
struct SectionTexture {
    std::uint64_t material_id = 0;
    bool ice = false;
    std::int32_t finish = 0;
    std::int32_t slot = -1;
    std::uint32_t flags = 0;
};

// Each texture handle's index among a section's textures, one table a
// thread, all -1 between sections: a section sets and clears only its own
// textures' entries instead of sizing a table to the highest handle it meets.
// A second section built on the thread while one is (none is) gets its own.
struct TextureIndexTable {
    std::vector<std::int32_t> index_by_handle;
    std::vector<renderer::asset::TextureHandle> set;
    bool claimed = false;
};

class TextureIndex {
public:
    TextureIndex() {
        thread_local TextureIndexTable shared;
        if (!shared.claimed) {
            shared.claimed = true;
            table_ = &shared;
        } else {
            owned_ = std::make_unique<TextureIndexTable>();
            table_ = owned_.get();
        }
    }
    TextureIndex(TextureIndex&& other) noexcept
        : table_(std::exchange(other.table_, nullptr)), owned_(std::move(other.owned_)) {}
    TextureIndex& operator=(TextureIndex&&) = delete;
    TextureIndex(const TextureIndex&) = delete;
    TextureIndex& operator=(const TextureIndex&) = delete;
    ~TextureIndex() {
        if (table_ == nullptr) {
            return;
        }
        for (const renderer::asset::TextureHandle handle : table_->set) {
            table_->index_by_handle[handle] = -1;
        }
        table_->set.clear();
        if (owned_ == nullptr) {
            table_->claimed = false;
        }
    }

    // The handle's entry, -1 while the section has no index for it.
    std::int32_t& at(const renderer::asset::TextureHandle handle) {
        if (handle >= table_->index_by_handle.size()) {
            table_->index_by_handle.resize(static_cast<std::size_t>(handle) + 1u, -1);
        }
        return table_->index_by_handle[handle];
    }
    // Before an entry is set: it is cleared when the section is done.
    void will_set(const renderer::asset::TextureHandle handle) { table_->set.push_back(handle); }

private:
    TextureIndexTable* table_ = nullptr;
    std::unique_ptr<TextureIndexTable> owned_;
};

struct BakedSectionGeometryBuildState {
    WorldRtSectionPayload geometry;
    TintColorSource tint_color_source;
    std::shared_ptr<texture::TextureStore> textures;
    // The section's distinct textures, found by handle.
    std::vector<SectionTexture> section_textures;
    TextureIndex texture_index;
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float origin_z = 0.0f;
    int section_x = 0;
    int section_y = 0;
    int section_z = 0;
};

void reserve_geometry_quads(BakedSectionGeometryBuildState& state, std::size_t total_quad_capacity) {
    reserve_vector_total(
        state.geometry.vertices,
        total_quad_capacity * static_cast<std::size_t>(kWorldRtVertexFloatsPerQuad));
    reserve_vector_total(
        state.geometry.uvs,
        total_quad_capacity * static_cast<std::size_t>(kWorldRtUvFloatsPerQuad));
    reserve_vector_total(
        state.geometry.materials,
        total_quad_capacity * static_cast<std::size_t>(kWorldRtMaterialIntsPerQuad));
    reserve_vector_total(state.geometry.material_ids, total_quad_capacity);
}

// The section entry of a texture, made on its first quad.
const SectionTexture& section_texture(
    BakedSectionGeometryBuildState& state,
    const renderer::asset::TextureHandle handle) {
    std::int32_t& index = state.texture_index.at(handle);
    if (index < 0) {
        SectionTexture entry{};
        const auto& id = renderer::asset::texture_id(handle);
        entry.material_id = texture_material_id(id);
        // Classify once per section texture. Custom namespaces stay neutral.
        constexpr std::string_view prefix = "minecraft:block/";
        if (id.starts_with(prefix)) {
            const auto name = std::string_view(id).substr(prefix.size());
            entry.ice = name == "ice" || name.starts_with("frosted_ice_");
            if (name.starts_with("polished_") || name.ends_with("_glazed_terracotta")) {
                entry.finish = 3;
            } else if (name.ends_with("_leaves") || name.ends_with("_leaves_opaque")) {
                entry.finish = 2;
            } else if (name.ends_with("_planks") || name.ends_with("_log") || name.ends_with("_log_top")
                || name.starts_with("grass_block_") || name == "short_grass" || name.starts_with("tall_grass_")) {
                entry.finish = 1;
            }
        }
        if (state.textures) {
            const std::uint32_t slot = state.textures->acquire(handle);
            entry.slot = static_cast<std::int32_t>(slot);
            entry.flags = state.textures->facts(slot).flags;
            state.geometry.texture_slots.push_back(slot);
        }
        state.texture_index.will_set(handle);
        state.section_textures.push_back(entry);
        index = static_cast<std::int32_t>(state.section_textures.size() - 1u);
    }
    return state.section_textures[static_cast<std::size_t>(index)];
}

// Whether a layer quad, whose corners begin at `vertex_base`, lies on the quad
// emitted just before it as the binding put it there (asset::bind_layers):
// that quad opaque, its corners the layer's less the lift, in the same order,
// so that a point of the one is the same point of the other, at either's UVs.
// Else (the cull test left the layer without its quad) the layer stays a
// cut-out of its own.
bool layer_lies_on_previous(const BakedSectionGeometryBuildState& state, const std::size_t vertex_base) {
    const WorldRtSectionPayload& geometry = state.geometry;
    if (geometry.quad_count <= 0 || vertex_base < 12u || geometry.vertices.size() < vertex_base + 12u) {
        return false;
    }
    const std::size_t previous = static_cast<std::size_t>(geometry.quad_count - 1);
    const std::int32_t flags = geometry.materials[previous * kWorldRtMaterialIntsPerQuad + kWorldRtMaterialFlags];
    constexpr std::int32_t kNotOpaque =
        kWorldRtFlagCutout | kWorldRtFlagTranslucent | kWorldRtFlagFluid | kWorldRtFlagLight | kWorldRtFlagLayer;
    if ((flags & kNotOpaque) != 0
        || geometry.materials[previous * kWorldRtMaterialIntsPerQuad + kWorldRtMaterialAlphaCutoff] != 0) {
        return false;
    }
    // The lift is 1/2048 of a block (asset/model_geometry.cpp).
    constexpr float kTolerance = 1.0f / 1024.0f;
    for (std::size_t i = 0; i < 12u; ++i) {
        if (std::abs(geometry.vertices[vertex_base + i] - geometry.vertices[vertex_base - 12u + i]) > kTolerance) {
            return false;
        }
    }
    return true;
}

void append_geometry_quad_impl(BakedSectionGeometryBuildState& state,
                               const renderer::asset::BakedQuad& quad,
                               const int cell_x,
                               const int cell_y,
                               const int cell_z,
                               const bool place_from_model_cell,
                               const std::int32_t state_light_emission,
                               const std::int32_t emitter_group,
                               const bool emission_masked) {
    // The block state's light, or the quad's element's where that is the
    // higher (BlockModelElement::light_emission).
    const std::int32_t light_emission = std::max<std::int32_t>(state_light_emission, quad.element_emission);
    const std::size_t quad_vertex_base = state.geometry.vertices.size();
    std::array<float, kWorldRtVertexFloatsPerQuad> positions{};
    std::array<float, kWorldRtUvFloatsPerQuad> corner_uvs{};
    for (std::size_t corner = 0; corner < quad.vertices.size(); ++corner) {
        const renderer::asset::BakedVertex& vertex = quad.vertices[corner];
        float* position = positions.data() + corner * 3u;
        if (place_from_model_cell) {
            position[0] = state.origin_x + static_cast<float>(cell_x) + vertex.position[0] / 16.0f;
            position[1] = state.origin_y + static_cast<float>(cell_y) + vertex.position[1] / 16.0f;
            position[2] = state.origin_z + static_cast<float>(cell_z) + vertex.position[2] / 16.0f;
        } else {
            position[0] = state.origin_x + vertex.position[0];
            position[1] = state.origin_y + vertex.position[1];
            position[2] = state.origin_z + vertex.position[2];
        }
        corner_uvs[corner * 2u] = vertex.uv[0];
        corner_uvs[corner * 2u + 1u] = vertex.uv[1];
    }
    state.geometry.vertices.insert(state.geometry.vertices.end(), positions.begin(), positions.end());
    state.geometry.uvs.insert(state.geometry.uvs.end(), corner_uvs.begin(), corner_uvs.end());
    const std::int32_t direction_code = face_direction_code_from_quad_vertices(
        state.geometry.vertices.data() + quad_vertex_base,
        state.geometry.vertices.size() - quad_vertex_base);
    const SectionTexture& texture = section_texture(state, quad.texture);
    const bool sampled = texture.slot >= 0;
    const bool partial_alpha = (texture.flags & texture::kTextureFlagTranslucent) != 0;
    const auto classification = classify_model_material(sampled,
        (texture.flags & texture::kTextureFlagCutout) != 0 || (quad.force_cutout && partial_alpha),
        partial_alpha && !quad.force_cutout,
        quad.force_translucent);
    std::int32_t flags = classification.flags | (texture.finish << kWorldRtRoughnessShift);
    if (texture.ice && (flags & kWorldRtFlagTranslucent) != 0) flags |= kWorldRtFlagIce;
    std::int32_t layer = classification.layer;
    std::int32_t alpha_cutoff = classification.alpha_cutoff;
    if (quad.layer && light_emission == 0 && layer_lies_on_previous(state, quad_vertex_base)) {
        flags = (flags & ~(kWorldRtFlagCutout | kWorldRtFlagTranslucent)) | kWorldRtFlagLayer;
        alpha_cutoff = 0;
        layer = state.geometry.materials[
            static_cast<std::size_t>(state.geometry.quad_count - 1) * kWorldRtMaterialIntsPerQuad + kWorldRtMaterialLayer];
    }
    if (light_emission > 0) {
        flags |= kWorldRtFlagLight | (emission_masked ? kWorldRtFlagEmissionMasked : 0);
    }
    if ((quad.fluid_kind & kWorldRtFluidKindMask) != kWorldRtFluidNone) {
        flags |= kWorldRtFlagFluid;
    }
    std::int32_t tint_color = 0xFFFFFF;
    if (quad.tint_color >= 0) {
        tint_color = quad.tint_color & 0xFFFFFF;
    } else if (quad.tintindex >= 0) {
        const std::array<int, 3> block_pos = place_from_model_cell
            ? tint_block_position_at_cell(
                state.section_x,
                state.section_y,
                state.section_z,
                cell_x,
                cell_y,
                cell_z)
            : tint_block_position(quad, state.section_x, state.section_y, state.section_z);
        std::optional<std::int32_t> resolved_tint;
        if (state.tint_color_source) {
            resolved_tint =
                state.tint_color_source(
                    quad.tintindex,
                    block_pos[0],
                    block_pos[1],
                    block_pos[2],
                    quad.texture);
        }
        if (resolved_tint.has_value()) {
            tint_color = *resolved_tint & 0xFFFFFF;
        }
    }
    append_world_rt_material_record(
        WorldRtMaterialRecord{
            .flags = flags,
            .light_emission = light_emission,
            .layer = layer,
            .sprite_index = texture.slot,
            .sprite_hash = static_cast<std::int32_t>(texture.material_id & 0x7FFFFFFFu),
            .tint_color = tint_color,
            .alpha_cutoff = alpha_cutoff,
            .source_face = direction_code,
            .quad_direction = direction_code,
            .tint_index = quad.tintindex,
            .fluid_kind = quad.fluid_kind,
            .emitter_group = light_emission > 0 ? emitter_group : 0},
        state.geometry.materials);
    state.geometry.material_ids.push_back(texture.material_id);
    ++state.geometry.quad_count;
}

void append_geometry_quad(BakedSectionGeometryBuildState& state,
                          const renderer::asset::BakedQuad& quad) {
    append_geometry_quad_impl(
        state, quad, 0, 0, 0, false, quad.light_emission, quad.emitter_group, quad.emission_masked);
}

void append_geometry_quad_at_cell(BakedSectionGeometryBuildState& state,
                                  const renderer::asset::BakedQuad& quad,
                                  const int cell_x,
                                  const int cell_y,
                                  const int cell_z,
                                  const std::uint8_t light_emission,
                                  const std::int32_t emitter_group,
                                  const bool emission_masked) {
    append_geometry_quad_impl(
        state, quad, cell_x, cell_y, cell_z, true, light_emission, emitter_group, emission_masked);
}

WorldRtSectionPayload finish_geometry(BakedSectionGeometryBuildState& state) {
    WorldRtSectionPayload& geometry = state.geometry;
    geometry.available = geometry.quad_count > 0;
    geometry.emitter_manifest =
        build_section_emitter_manifest(geometry.vertices, geometry.materials, geometry.quad_count);
    geometry.textures = state.textures;
    geometry.blas_hash = geometry_blas_hash(geometry.vertices, geometry.quad_count);
    geometry.payload_hash = geometry_hash(
        geometry.vertices,
        geometry.uvs,
        geometry.materials,
        geometry.material_ids,
        state.textures ? state.textures->id() : 0u,
        geometry.quad_count);
    return std::move(geometry);
}

void stream_reserve_quads(void* context, std::size_t total_quad_capacity) {
    reserve_geometry_quads(
        *static_cast<BakedSectionGeometryBuildState*>(context),
        total_quad_capacity);
}

void stream_append_quad(void* context, const renderer::asset::BakedQuad& quad) {
    append_geometry_quad(*static_cast<BakedSectionGeometryBuildState*>(context), quad);
}

void stream_append_quad_at_cell(
    void* context,
    const renderer::asset::BakedQuad& quad,
    const int cell_x,
    const int cell_y,
    const int cell_z,
    const std::uint8_t light_emission,
    const std::int32_t emitter_group,
    const bool emission_masked) {
    append_geometry_quad_at_cell(
        *static_cast<BakedSectionGeometryBuildState*>(context),
        quad,
        cell_x,
        cell_y,
        cell_z,
        light_emission,
        emitter_group,
        emission_masked);
}

BakedSectionGeometryBuildState start_build(
    const std::string& section_key,
    const int section_x,
    const int section_y,
    const int section_z,
    std::shared_ptr<texture::TextureStore> textures,
    const TintColorSource& tint_color_source) {
    BakedSectionGeometryBuildState state{};
    state.geometry.section_key = section_key;
    state.tint_color_source = tint_color_source;
    state.textures = std::move(textures);
    state.origin_x = static_cast<float>(section_x * 16);
    state.origin_y = static_cast<float>(section_y * 16);
    state.origin_z = static_cast<float>(section_z * 16);
    state.section_x = section_x;
    state.section_y = section_y;
    state.section_z = section_z;
    return state;
}

}  // namespace

std::size_t baked_section_geometry_world_rt_payload_size() noexcept {
    return sizeof(WorldRtSectionPayload);
}

WorldRtSectionPayload build_section_geometry_from_baked_quads(
    const std::string& section_key,
    int section_x,
    int section_y,
    int section_z,
    const std::vector<renderer::asset::BakedQuad>& quads,
    std::shared_ptr<texture::TextureStore> textures,
    const TintColorSource& tint_color_source) {
    BakedSectionGeometryBuildState state = start_build(
        section_key, section_x, section_y, section_z, std::move(textures), tint_color_source);
    reserve_geometry_quads(state, quads.size());
    for (const renderer::asset::BakedQuad& quad : quads) {
        append_geometry_quad(state, quad);
    }
    return finish_geometry(state);
}

WorldRtSectionPayload build_section_geometry_from_baked_quad_stream(
    const std::string& section_key,
    int section_x,
    int section_y,
    int section_z,
    void* producer_context,
    BakedSectionGeometryProducer producer,
    std::shared_ptr<texture::TextureStore> textures,
    const TintColorSource& tint_color_source) {
    BakedSectionGeometryBuildState state = start_build(
        section_key, section_x, section_y, section_z, std::move(textures), tint_color_source);
    if (producer != nullptr) {
        const BakedSectionGeometryStream stream{
            &state,
            stream_reserve_quads,
            stream_append_quad,
            stream_append_quad_at_cell};
        producer(producer_context, stream);
    }
    return finish_geometry(state);
}

}  // namespace renderer::scene
