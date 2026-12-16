#ifndef NATIVE_RENDERER_SCENE_BAKED_SECTION_GEOMETRY_H
#define NATIVE_RENDERER_SCENE_BAKED_SECTION_GEOMETRY_H

#include <string>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "asset/model_geometry.h"          // renderer::asset::BakedQuad
#include "world_rt_section_payload.h"

// Convert the native mesher's BakedQuad output into the WORLD RT section
// payload consumed by the GPU machinery.

namespace renderer::texture {
class TextureStore;
}

namespace renderer::scene {

using TintColorSource =
    std::function<std::optional<std::int32_t>(
        int tint_index,
        int block_x,
        int block_y,
        int block_z,
        renderer::asset::TextureHandle texture)>;

// Out-of-line ABI sentinel for the by-value WORLD section payload boundary.
// Callers compare this with their local sizeof before invoking a builder so an
// incrementally stale translation unit fails clearly instead of overwriting its
// hidden return-object storage.
std::size_t baked_section_geometry_world_rt_payload_size() noexcept;

struct BakedSectionGeometryStream {
    void* context = nullptr;
    void (*reserve_quads)(void* context, std::size_t total_quad_capacity) = nullptr;
    // A placed quad, carrying its own light_emission.
    void (*append_quad)(void* context, const renderer::asset::BakedQuad& quad) = nullptr;
    // A model quad at a cell, with the cell's block-state emission, 0..15,
    // its black-body group (asset::BakedQuad::emitter_group), and whether it
    // glows only where emission maps mark.
    void (*append_quad_at_cell)(
        void* context,
        const renderer::asset::BakedQuad& quad,
        int cell_x,
        int cell_y,
        int cell_z,
        std::uint8_t light_emission,
        std::int32_t emitter_group,
        bool emission_masked) = nullptr;
};

using BakedSectionGeometryProducer =
    void (*)(void* context, const BakedSectionGeometryStream& stream);

// Build a payload from a section's baked quads. BakedQuad positions are section-local
// [0,16] block units; this adds the section world origin (section*16) so the BLAS
// carries world-space vertices under the existing identity TLAS transform, matching
// build_section_packet_geometry. With a texture store each quad's texture is its
// slot there (loaded on first use; an unresolved #ref or an unreadable PNG reads as
// the missing-texture checkerboard); without one a quad shows that checkerboard
// too (world_rt_material.glsl, missingTextureAlbedo).
// Block/sky lightmap fields remain zero; a quad with light emission (the engine's
// level for its block state) gets the material light flag and level.
// available is false when there are no quads.
WorldRtSectionPayload build_section_geometry_from_baked_quads(
    const std::string& section_key,
    int section_x,
    int section_y,
    int section_z,
    const std::vector<renderer::asset::BakedQuad>& quads,
    std::shared_ptr<texture::TextureStore> textures = nullptr,
    const TintColorSource& tint_color_source = TintColorSource{});

WorldRtSectionPayload build_section_geometry_from_baked_quad_stream(
    const std::string& section_key,
    int section_x,
    int section_y,
    int section_z,
    void* producer_context,
    BakedSectionGeometryProducer producer,
    std::shared_ptr<texture::TextureStore> textures,
    const TintColorSource& tint_color_source);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_BAKED_SECTION_GEOMETRY_H
