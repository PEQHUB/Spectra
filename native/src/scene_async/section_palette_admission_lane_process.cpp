#include "scene_async/section_palette_admission_lane.h"

#include <chrono>
#include <exception>
#include <optional>
#include <utility>

#include "asset/block_state_definition.h"
#include "frame/section_visible_latency.h"
#include "mesh/block_render_resolver.h"
#include "mesh/palette_section_admission.h"
#include "scene/terrain_store.h"
#include "seam/block_state_registry_decoder.h"
#include "seam/decoded_section.h"

namespace renderer::scene_async {

namespace {

std::uint64_t elapsed_micros(
    const std::chrono::steady_clock::time_point started) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started)
            .count());
}

bool should_log_count(const std::uint64_t count) {
    return count <= 4 || (count & (count - 1)) == 0;
}

}  // namespace

bool SectionPaletteAdmissionLane::process_compile_claim(
    const SectionCompileClaim& claim) {
    const auto started = std::chrono::steady_clock::now();
    if (terrain_store_ == nullptr || !compile_journal_.claim_current(claim)) {
        return false;
    }
    const renderer::seam::TerrainWorkRank effective_rank = claim.terrain_work_rank;

    std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry> registry_snapshot;
    std::shared_ptr<const renderer::asset::ResourcePackStack> resource_stack_snapshot;
    std::shared_ptr<renderer::mesh::BlockRenderResolverCache> block_render_cache_snapshot;
    std::shared_ptr<renderer::scene::NativeAssetMeshTableCache>
        native_asset_mesh_cache_snapshot;
    std::shared_ptr<renderer::texture::TextureStore> textures_snapshot;
    {
        std::lock_guard<std::mutex> lock(assets_mutex_);
        if (registry_snapshot_ == nullptr
            || resource_stack_snapshot_ == nullptr
            || resource_stack_snapshot_->empty()) {
            return false;
        }
        if (resource_generation_stale_locked(claim.resource_generation)) {
            return false;
        }
        if (!assets_ready_for_generation_locked(claim.resource_generation)) {
            return false;
        }
        registry_snapshot = registry_snapshot_;
        resource_stack_snapshot = resource_stack_snapshot_;
        block_render_cache_snapshot = block_render_cache_snapshot_;
        native_asset_mesh_cache_snapshot = native_asset_mesh_cache_snapshot_;
        textures_snapshot = textures_snapshot_;
    }

    // The section, its six neighbour faces and its biome tints, from the
    // terrain store at this mesh revision.
    auto decoded_section = std::make_shared<renderer::seam::DecodedSection>();
    if (!terrain_store_->build_mesh_input(claim.terrain_key, claim.sequence_id, *decoded_section)) {
        return false;
    }

    const renderer::mesh::BlockStatesSource blockstates_source =
        resource_stack_snapshot->blockstates_source();
    const renderer::mesh::BlockModelResolver resolver =
        renderer::mesh::make_block_render_resolver(
            *registry_snapshot,
            blockstates_source,
            block_render_cache_snapshot);
    renderer::mesh::PaletteSectionAdmissionTimings build_timings{};
    renderer::scene::NativeSectionAdmission admission =
        renderer::mesh::build_palette_section_admission(
            *decoded_section,
            resolver,
            resource_stack_snapshot->model_source(),
            std::move(textures_snapshot),
            renderer::scene::TintColorSource{},
            registry_snapshot.get(),
            block_render_cache_snapshot,
            &build_timings,
            blockstates_source,
            native_asset_mesh_cache_snapshot,
            claim.resource_generation);
    if (!admission.available) {
        const ContentProbe content_probe =
            probe_content(*decoded_section, *registry_snapshot);
        const UnavailableKind unavailable_kind =
            classify_unavailable(content_probe, admission.surface_resolution);
        std::atomic<std::uint64_t>& counter =
            unavailable_counter(unavailable_kind);
        const std::uint64_t probe_count =
            counter.fetch_add(1, std::memory_order_relaxed) + 1;
        if (should_log_count(probe_count)) {
            const AssetProbe probe =
                probe_assets(*decoded_section, *registry_snapshot, *resource_stack_snapshot);
            log_line("NATIVE_RENDERER_SECTION_PALETTE_UNAVAILABLE_PROBE count="
                + std::to_string(probe_count)
                + " reason=" + unavailable_kind_name(unavailable_kind)
                + " section=" + claim.section_key
                + " palette=" + std::to_string(probe.palette_count)
                + " contentNonAirCells=" + std::to_string(content_probe.non_air_cells)
                + " contentMissingRegistryCells=" + std::to_string(content_probe.missing_registry_cells)
                + " contentInvalidPaletteCells=" + std::to_string(content_probe.invalid_palette_cells)
                + " nonAirCells=" + std::to_string(probe.non_air_cells)
                + " registryMissingPalette=" + std::to_string(probe.registry_missing_palette)
                + " airPalette=" + std::to_string(probe.air_palette)
                + " nonAirPalette=" + std::to_string(probe.non_air_palette)
                + " blockstatesPresent=" + std::to_string(probe.blockstates_present)
                + " blockstatesMissing=" + std::to_string(probe.blockstates_missing)
                + " applicationsPresent=" + std::to_string(probe.applications_present)
                + " applicationsMissing=" + std::to_string(probe.applications_missing)
                + " firstNonAir=" + probe.first_non_air_block
                + " firstMissingBlockstates=" + probe.first_missing_blockstates
                + " firstMissingApplication=" + probe.first_missing_application);
        }
    }

    const std::uint64_t elapsed = elapsed_micros(started);
    if (!compile_journal_.claim_current(claim)) {
        return false;
    }
    if (!admission.available
        && admission.surface_resolution == renderer::scene::SectionSurfaceResolution::Unresolved) {
        omit_section(claim, "section-geometry-unresolved");
        return true;
    }
    const auto disposition = admission.available ? SectionCompileFinishDisposition::satisfied
        : SectionCompileFinishDisposition::resolved_no_surface;
    // The journal records the result before the mesh is queued. Publication
    // takes an admission only while the journal still holds its revision, so
    // a mesh queued after a newer change or a removal is skipped, never shown.
    const SectionCompileFinishResult completion =
        compile_journal_.finish(claim, disposition);
    if (completion != SectionCompileFinishResult::satisfied
        && completion != SectionCompileFinishResult::resolved_no_surface) {
        return true;  // superseded or removed while meshing
    }
    if (completion == SectionCompileFinishResult::resolved_no_surface) {
        terrain_store_->resolve_without_surface(claim.terrain_key, claim.sequence_id,
            claim.world_generation, claim.resource_generation);
    }
    if (build_timings.omitted_cells != 0) {
        const auto prior = omitted_blocks_.fetch_add(build_timings.omitted_cells, std::memory_order_relaxed);
        if (prior == 0 || (prior & (prior - 1)) == 0) {
            log_line("NATIVE_RENDERER_BLOCK_OMITTED section=" + claim.identity_key
                + " cells=" + std::to_string(build_timings.omitted_cells)
                + " first=" + build_timings.first_missing_model);
        }
    }
    meshed_section_count_.fetch_add(1, std::memory_order_relaxed);
    note_mesh_micros(elapsed);
    if (completion == SectionCompileFinishResult::resolved_no_surface
        && config_.visible_latency != nullptr) {
        config_.visible_latency->removed(claim.identity_key);  // nothing to show
    }
    SectionPaletteReadyAdmission ready_admission{};
    ready_admission.admission = std::move(admission);
    ready_admission.dimension = claim.dimension;
    ready_admission.section_key = claim.section_key;
    ready_admission.identity_key = claim.identity_key;
    ready_admission.sequence_id = claim.sequence_id;
    ready_admission.world_generation = claim.world_generation;
    ready_admission.journal_revision = claim.journal_revision;
    ready_admission.resource_generation = claim.resource_generation;
    ready_admission.section_generation = decoded_section->section_generation;
    ready_admission.terrain_work_rank = effective_rank;
    ready_admission.elapsed_micros = elapsed;
    ready_admission.mesh_micros = build_timings.mesh_micros;
    ready_admission.geometry_micros = build_timings.geometry_micros;
    // This worker holds a ready-queue slot (worker_main), so the push waits
    // only while the queue's primitive or byte budget is full. It refuses
    // only when a newer mesh of this section is already queued or the lane
    // is stopping.
    const SectionPaletteReadyQueuePushResult ready =
        ready_queue_.push(std::move(ready_admission), true);
    if (!ready.accepted) {
        discarded_mesh_count_.fetch_add(1, std::memory_order_relaxed);
    }
    if (should_log_count(ready.ready_total_count)) {
        log_line("NATIVE_RENDERER_SECTION_PALETTE_READY count="
            + std::to_string(ready.ready_total_count)
            + " section=" + claim.section_key
            + " ready=" + std::to_string(ready.ready_count)
            + " micros=" + std::to_string(elapsed));
    }
    return true;
}

SectionPaletteAdmissionLane::ContentProbe SectionPaletteAdmissionLane::probe_content(
    const renderer::seam::DecodedSection& section,
    const renderer::seam::DecodedBlockStateRegistry& registry) const {

    ContentProbe probe{};
    for (const std::uint16_t palette_index : section.block_indices) {
        if (palette_index >= section.block_palette.size()) {
            ++probe.invalid_palette_cells;
            continue;
        }
        const std::uint32_t block_state_id = section.block_palette[palette_index];
        const renderer::seam::BlockStateEntry* entry = registry.lookup(block_state_id);
        if (entry == nullptr) {
            ++probe.missing_registry_cells;
            continue;
        }
        if (!entry->is_air()) {
            ++probe.non_air_cells;
        }
    }
    return probe;
}

SectionPaletteAdmissionLane::UnavailableKind SectionPaletteAdmissionLane::classify_unavailable(
    const ContentProbe& probe, renderer::scene::SectionSurfaceResolution resolution) const {
    if (probe.invalid_palette_cells > 0 || probe.missing_registry_cells > 0) {
        return UnavailableKind::Unavailable;
    }
    if (probe.non_air_cells <= 0 && resolution == renderer::scene::SectionSurfaceResolution::Empty) {
        return UnavailableKind::Empty;
    }
    return (resolution == renderer::scene::SectionSurfaceResolution::Occluded
        || resolution == renderer::scene::SectionSurfaceResolution::Invisible
        || resolution == renderer::scene::SectionSurfaceResolution::BakedEmpty)
        ? UnavailableKind::NoSurface : UnavailableKind::Unavailable;
}

const char* SectionPaletteAdmissionLane::unavailable_kind_name(
    const UnavailableKind kind) const {
    switch (kind) {
    case UnavailableKind::Empty:
        return "empty-all-air";
    case UnavailableKind::NoSurface:
        return "non-air-no-exposed-surface";
    case UnavailableKind::Unavailable:
        return "unavailable";
    }
    return "unavailable";
}

std::atomic<std::uint64_t>& SectionPaletteAdmissionLane::unavailable_counter(
    const UnavailableKind kind) {
    switch (kind) {
    case UnavailableKind::Empty:
        return empty_probe_count_;
    case UnavailableKind::NoSurface:
        return no_surface_probe_count_;
    case UnavailableKind::Unavailable:
        return unavailable_probe_count_;
    }
    return unavailable_probe_count_;
}

SectionPaletteAdmissionLane::AssetProbe SectionPaletteAdmissionLane::probe_assets(
    const renderer::seam::DecodedSection& section,
    const renderer::seam::DecodedBlockStateRegistry& registry,
    const renderer::asset::ResourcePackStack& resource_stack) const {

    AssetProbe probe{};
    probe.palette_count = static_cast<int>(section.block_palette.size());

    for (const std::uint16_t palette_index : section.block_indices) {
        if (palette_index >= section.block_palette.size()) {
            continue;
        }
        const std::uint32_t block_state_id = section.block_palette[palette_index];
        const renderer::seam::BlockStateEntry* entry = registry.lookup(block_state_id);
        if (entry != nullptr && !entry->is_air()) {
            ++probe.non_air_cells;
        }
    }

    for (const std::uint32_t block_state_id : section.block_palette) {
        const renderer::seam::BlockStateEntry* entry = registry.lookup(block_state_id);
        if (entry == nullptr) {
            ++probe.registry_missing_palette;
            continue;
        }
        if (entry->is_air()) {
            ++probe.air_palette;
            continue;
        }
        ++probe.non_air_palette;
        if (probe.first_non_air_block.empty()) {
            probe.first_non_air_block = entry->block_name + "[" + entry->variant_key + "]";
        }

        const std::optional<std::string> blockstates =
            resource_stack.load_blockstates_json(entry->block_name);
        if (!blockstates.has_value()) {
            ++probe.blockstates_missing;
            if (probe.first_missing_blockstates.empty()) {
                probe.first_missing_blockstates = entry->block_name;
            }
            continue;
        }
        ++probe.blockstates_present;
        try {
            const std::vector<renderer::asset::ModelApplication> applications =
                renderer::asset::select_model_applications(
                    *blockstates,
                    renderer::asset::parse_variant_key(entry->variant_key));
            if (applications.empty()) {
                ++probe.applications_missing;
                if (probe.first_missing_application.empty()) {
                    probe.first_missing_application = entry->block_name + "[" + entry->variant_key + "]";
                }
            } else {
                ++probe.applications_present;
            }
        } catch (...) {
            ++probe.applications_missing;
            if (probe.first_missing_application.empty()) {
                probe.first_missing_application = entry->block_name + "[" + entry->variant_key + "]";
            }
        }
    }
    return probe;
}

}  // namespace renderer::scene_async
