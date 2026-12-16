#include "palette_section_admission.h"
#include "palette_section_surface_preflight.h"

#include <algorithm>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "asset/model_geometry.h"
#include "mesh/block_render_resolver.h"
#include "mesh/section_biome_tint.h"
#include "mesh/section_model_occlusion.h"
#include "scene/baked_section_geometry.h"
#include "scene/native_asset_mesh_table.h"
#include "scene/section_admission_status.h"
#include "seam/packet_text.h"
#include "texture/texture_store.h"

namespace renderer::mesh {
namespace {


std::uint64_t elapsed_micros(const std::chrono::steady_clock::time_point& started) {
    return static_cast<std::uint64_t>(std::max<std::int64_t>(
        0,
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count()));
}

struct GeometryStreamAdapter {
    const scene::BakedSectionGeometryStream* geometry_stream = nullptr;
};

void reserve_geometry_stream_quads(void* context, std::size_t total_quad_capacity) {
    const auto& adapter = *static_cast<GeometryStreamAdapter*>(context);
    if (adapter.geometry_stream != nullptr && adapter.geometry_stream->reserve_quads != nullptr) {
        adapter.geometry_stream->reserve_quads(
            adapter.geometry_stream->context,
            total_quad_capacity);
    }
}

void append_geometry_stream_quad(void* context, renderer::asset::BakedQuad&& quad) {
    const auto& adapter = *static_cast<GeometryStreamAdapter*>(context);
    if (adapter.geometry_stream != nullptr && adapter.geometry_stream->append_quad != nullptr) {
        adapter.geometry_stream->append_quad(adapter.geometry_stream->context, quad);
    }
}

void append_geometry_stream_quad_at_cell(
    void* context,
    const renderer::asset::BakedQuad& quad,
    const int cell_x,
    const int cell_y,
    const int cell_z,
    const std::uint8_t light_emission,
    const std::int32_t emitter_group,
    const bool emission_masked) {
    const auto& adapter = *static_cast<GeometryStreamAdapter*>(context);
    if (adapter.geometry_stream != nullptr
        && adapter.geometry_stream->append_quad_at_cell != nullptr) {
        adapter.geometry_stream->append_quad_at_cell(
            adapter.geometry_stream->context,
            quad,
            cell_x,
            cell_y,
            cell_z,
            light_emission,
            emitter_group,
            emission_masked);
    }
}

void populate_palette_section_status(
    scene::NativeSectionAdmission& admission,
    const seam::DecodedSection& section) {
    const int quad_count = admission.geometry.quad_count;
    admission.available = admission.geometry.available;

    scene::SectionAdmissionStatus& status = admission.status;
    status.available = admission.geometry.available;
    status.dimension = renderer::seam::packet_dimension_hash_text(section.key.dimensionIdHash);
    status.section_key = admission.geometry.section_key;
    status.native_hash = admission.geometry.payload_hash;
    status.triangle_count = quad_count * 2;
    admission.vertex_byte_count = quad_count * 4 * scene::kSectionAdmissionVertexStrideBytes;
    admission.index_byte_count = 0;
    scene::update_world_rt_payload_world_bounds(status, admission.geometry);
}

scene::NativeSectionAdmission unavailable_palette_section_admission(
    const seam::DecodedSection& section,
    scene::SectionSurfaceResolution resolution = scene::SectionSurfaceResolution::Unresolved) {
    scene::NativeSectionAdmission admission{};
    admission.surface_resolution = resolution;
    admission.geometry.section_key = renderer::seam::packet_section_key_text(section.key);
    admission.geometry.available = false;
    populate_palette_section_status(admission, section);
    return admission;
}

struct PaletteSectionGeometryProducerContext {
    const seam::DecodedSection* section = nullptr;
    const BlockModelResolver* resolver = nullptr;
    const asset::ModelSource* model_source = nullptr;
    const scene::NativeAssetMeshTable* native_asset_mesh_table = nullptr;
    FluidResolver fluid_resolver;
    std::shared_ptr<BlockRenderResolverCache> block_render_cache;
    PaletteSectionAdmissionTimings* timings = nullptr;
};

void produce_palette_section_geometry(
    void* context,
    const scene::BakedSectionGeometryStream& geometry_stream) {
    auto& producer = *static_cast<PaletteSectionGeometryProducerContext*>(context);
    GeometryStreamAdapter adapter{&geometry_stream};
    const SectionMeshStream mesh_stream{
        &adapter,
        reserve_geometry_stream_quads,
        append_geometry_stream_quad,
        append_geometry_stream_quad_at_cell};
    const auto mesh_started = std::chrono::steady_clock::now();
    stream_section_mesh(
        *producer.section,
        *producer.resolver,
        *producer.model_source,
        mesh_stream,
        producer.fluid_resolver,
        std::move(producer.block_render_cache),
        producer.native_asset_mesh_table);
    if (producer.timings != nullptr) {
        producer.timings->mesh_micros = elapsed_micros(mesh_started);
    }
}

}  // namespace

std::function<bool(asset::TextureHandle texture)> texture_emission_marks(
    std::shared_ptr<texture::TextureStore> textures) {
    if (textures == nullptr) {
        return {};
    }
    return [textures = std::move(textures)](const asset::TextureHandle texture) {
        const texture::TextureFacts& facts = textures->facts(textures->acquire(texture));
        return (facts.flags & texture::kTextureFlagRadser2Specular) != 0u || facts.specular_emits;
    };
}

scene::NativeSectionAdmission build_palette_section_admission(
    const seam::DecodedSection& section,
    const BlockModelResolver& resolver,
    const asset::ModelSource& model_source,
    std::shared_ptr<texture::TextureStore> textures,
    const scene::TintColorSource& tint_color_source,
    const seam::DecodedBlockStateRegistry* block_state_registry,
    std::shared_ptr<BlockRenderResolverCache> block_render_cache,
    PaletteSectionAdmissionTimings* timings,
    const BlockStatesSource& blockstates_source,
    std::shared_ptr<scene::NativeAssetMeshTableCache> native_asset_mesh_cache,
    const std::uint64_t resource_generation) {
    const std::size_t geometry_payload_size =
        scene::baked_section_geometry_world_rt_payload_size();
    if (geometry_payload_size != sizeof(scene::WorldRtSectionPayload)) {
        throw std::runtime_error(
            "WORLD RT section payload ABI mismatch; clean native rebuild required "
            "(palette=" + std::to_string(sizeof(scene::WorldRtSectionPayload))
            + ", geometry=" + std::to_string(geometry_payload_size) + ")");
    }
    const FluidResolver fluid_resolver = block_state_registry != nullptr
        ? make_fluid_resolver(*block_state_registry)
        : FluidResolver{};
    if (block_state_registry) {
        for (auto id : section.block_palette) {
            const auto* entry = block_state_registry->lookup(id);
            if (entry && entry->has_fluid() && (!fluid_resolver || !fluid_resolver(id)))
                throw std::runtime_error("block-state-fluid-intent-unimplemented");
        }
    }
    const scene::TintColorSource section_tint_source =
        tint_color_source ? tint_color_source : make_section_biome_tint_source(section, block_state_registry);

    scene::NativeSectionAdmission admission{};
    const SurfacePreflight surface_preflight =
        preflight_section_surface(section, block_state_registry);
    if (surface_preflight.kind == SurfacePreflightKind::Empty) {
        return unavailable_palette_section_admission(section,
            scene::SectionSurfaceResolution::Empty);
    }

    if (surface_preflight.kind == SurfacePreflightKind::Invisible) {
        return unavailable_palette_section_admission(section,
            scene::SectionSurfaceResolution::Invisible);
    }
    std::optional<scene::NativeAssetMeshTable> native_asset_mesh_table;
    if (block_state_registry != nullptr && blockstates_source && model_source) {
        native_asset_mesh_table =
                scene::build_native_asset_mesh_table(
                    scene::NativeAssetMeshTableBuildInput{
                        block_state_registry->registry_generation,
                        resource_generation,
                        block_state_registry,
                        collect_native_asset_mesh_table_block_state_ids(section),
                        blockstates_source,
                        model_source,
                        std::move(native_asset_mesh_cache),
                        texture_emission_marks(textures),
                        textures != nullptr ? textures->ctm_rules() : nullptr});
    }
    bool omitted = false;
    if (native_asset_mesh_table && native_asset_mesh_table->stats().failed_state_count != 0) {
        // A palette can retain unused states. Count only occupied cells,
        // and visit the indices only for sections containing a bad state.
        std::vector<bool> failed;
        for (std::size_t i = 0; i < section.block_palette.size(); ++i) {
            const auto* model = native_asset_mesh_table->lookup(section.block_palette[i]);
            if (!model || !model->failed) continue;
            if (failed.empty()) failed.resize(section.block_palette.size());
            failed[i] = true;
        }
        if (!failed.empty()) {
            for (const auto index : section.block_indices) {
                if (index >= failed.size() || !failed[index]) continue;
                omitted = true;
                if (timings && timings->omitted_cells++ == 0) {
                    const auto* model = native_asset_mesh_table->lookup(section.block_palette[index]);
                    timings->first_missing_model = model->block_name + " reason=" + model->blocker;
                }
            }
        }
    }
    const scene::NativeAssetMeshTable* native_asset_mesh_table_ptr =
        native_asset_mesh_table.has_value() ? &*native_asset_mesh_table : nullptr;

    std::optional<SectionMesh> verified_preflight_mesh;
    if (surface_preflight.kind == SurfacePreflightKind::CandidateSealedFullSection) {
        const auto occlusion_preflight_started = std::chrono::steady_clock::now();
        if (preflight_sealed_section_occlusion_verified(
                surface_preflight,
                resolver,
                model_source,
                block_render_cache,
                native_asset_mesh_table_ptr)) {
            if (timings != nullptr) {
                timings->mesh_micros = elapsed_micros(occlusion_preflight_started);
            }
            return unavailable_palette_section_admission(section,
                scene::SectionSurfaceResolution::Occluded);
        }

        const auto mesh_started = std::chrono::steady_clock::now();
        verified_preflight_mesh = mesh_section(
            section,
            resolver,
            model_source,
            fluid_resolver,
            block_render_cache,
            native_asset_mesh_table_ptr);
        if (timings != nullptr) {
            timings->mesh_micros = elapsed_micros(mesh_started);
        }
        if (verified_preflight_mesh->quads.empty()) {
            return unavailable_palette_section_admission(section,
                omitted ? scene::SectionSurfaceResolution::Omitted
                : native_asset_mesh_table_ptr ? scene::SectionSurfaceResolution::BakedEmpty
                    : scene::SectionSurfaceResolution::Unresolved);
        }
    }

    PaletteSectionGeometryProducerContext producer_context{
        &section,
        &resolver,
        &model_source,
        native_asset_mesh_table_ptr,
        fluid_resolver,
        std::move(block_render_cache),
        timings};
    const auto geometry_started = std::chrono::steady_clock::now();
    if (verified_preflight_mesh.has_value()) {
        admission.geometry = scene::build_section_geometry_from_baked_quads(
            renderer::seam::packet_section_key_text(section.key),
            section.key.sectionX,
            section.key.sectionY,
            section.key.sectionZ,
            verified_preflight_mesh->quads,
            std::move(textures),
            section_tint_source);
    } else {
        admission.geometry = scene::build_section_geometry_from_baked_quad_stream(
            renderer::seam::packet_section_key_text(section.key),
            section.key.sectionX,
            section.key.sectionY,
            section.key.sectionZ,
            &producer_context,
            produce_palette_section_geometry,
            std::move(textures),
            section_tint_source);
    }
    if (timings != nullptr) {
        timings->geometry_micros = elapsed_micros(geometry_started);
    }
    populate_palette_section_status(admission, section);
    if (admission.available) admission.surface_resolution = scene::SectionSurfaceResolution::Geometry;
    else if (omitted)
        admission.surface_resolution = scene::SectionSurfaceResolution::Omitted;
    else if (native_asset_mesh_table_ptr)
        admission.surface_resolution = scene::SectionSurfaceResolution::BakedEmpty;
    return admission;
}

}  // namespace renderer::mesh
