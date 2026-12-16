#include "status_json.h"

#include <cstdio>
#include <iterator>
#include <sstream>

namespace renderer::diag {
namespace {

// RR §2 writes driver versions with a two-digit minor ("580.00").
std::string driver_version_text(std::uint32_t major, std::uint32_t minor) {
    if (major == 0 && minor == 0) {
        return {};
    }
    char text[24]{};
    std::snprintf(text, sizeof(text), "%u.%02u", major, minor);
    return text;
}

std::string ngx_result_text(std::uint32_t result) {
    if (result == 0) {
        return {};
    }
    char text[12]{};
    std::snprintf(text, sizeof(text), "0x%08X", result);
    return text;
}

}  // namespace

std::string escape_json(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (char c : value) {
        switch (c) {
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out.push_back(c);
            break;
        }
    }
    return out;
}

std::string counters_snapshot_json(const CountersSnapshot& counters) {
    std::ostringstream out;
    out << std::boolalpha << "{"
        << "\"initialized\":" << counters.initialized
        << ",\"presentAvailable\":" << counters.present_available
        << ",\"worldInGame\":" << counters.world_in_game
        << ",\"frameIndex\":" << counters.frame_index
        << ",\"worldGeneration\":" << counters.world_generation
        << ",\"resourceGeneration\":" << counters.resource_generation
        << ",\"framesBegun\":" << counters.frames_begun
        << ",\"framesSubmitted\":" << counters.frames_submitted
        << ",\"framesSkipped\":" << counters.frames_skipped
        << ",\"hostCompositeFailures\":" << counters.host_composite_failures
        << ",\"sectionsReceived\":" << counters.sections_received
        << ",\"sectionsMeshed\":" << counters.sections_meshed
        << ",\"meshingFailures\":" << counters.meshing_failures
        << ",\"meshQueued\":" << counters.mesh_queued
        << ",\"meshInFlight\":" << counters.mesh_in_flight
        << ",\"meshReady\":" << counters.mesh_ready
        << ",\"residencyPending\":" << counters.residency_pending
        << ",\"residencyInFlight\":" << counters.residency_in_flight
        << ",\"residencyReady\":" << counters.residency_ready
        << ",\"residencyDropped\":" << counters.residency_dropped
        << ",\"residencyCompleted\":" << counters.residency_completed
        << ",\"residencyBudgetRejections\":" << counters.residency_budget_rejections
        << ",\"residencyStaleDiscards\":" << counters.residency_stale_discards
        << ",\"opacityMicromapFallbacks\":" << counters.opacity_micromap_fallbacks
        << ",\"residentSections\":" << counters.resident_sections
        << ",\"noSurfaceSections\":" << counters.no_surface_sections
        << ",\"publicationFailures\":" << counters.publication_failures
        << ",\"memoryBudgetValid\":" << counters.memory_budget_valid
        << ",\"deviceLocalBudgetBytes\":" << counters.device_local_budget_bytes
        << ",\"deviceLocalUsageBytes\":" << counters.device_local_usage_bytes
        << ",\"sectionBudgetBytes\":" << counters.section_budget_bytes
        << ",\"sectionAllocatedBytes\":" << counters.section_allocated_bytes
        << ",\"frameFactsAvailable\":" << counters.frame_facts_available
        << ",\"cameraFrameId\":" << counters.camera_frame_id
        << ",\"minecraftFrameId\":" << counters.minecraft_frame_id
        << ",\"dimensionHash\":" << counters.dimension_hash
        << ",\"providedFactsMask\":" << counters.provided_facts_mask
        << ",\"missingRequiredFactsMask\":" << counters.missing_required_facts_mask
        << ",\"contentMode\":" << counters.content_mode
        << ",\"weatherMode\":" << counters.weather_mode
        << ",\"skybox\":" << counters.skybox
        << ",\"fogType\":" << counters.fog_type
        << ",\"dlssRr\":{"
        << "\"state\":\"" << escape_json(counters.dlss_rr.state) << "\""
        << ",\"quality\":\"" << escape_json(counters.dlss_rr.quality) << "\""
        << ",\"minDriverVersion\":\""
        << driver_version_text(counters.dlss_rr.min_driver_major, counters.dlss_rr.min_driver_minor)
        << "\""
        << ",\"lastNgxError\":\"" << ngx_result_text(counters.dlss_rr.last_ngx_error) << "\""
        << ",\"renderWidth\":" << counters.dlss_rr.render_width
        << ",\"renderHeight\":" << counters.dlss_rr.render_height
        << ",\"outputWidth\":" << counters.dlss_rr.output_width
        << ",\"outputHeight\":" << counters.dlss_rr.output_height
        << ",\"featuresCreated\":" << counters.dlss_rr.features_created
        << ",\"featuresReleased\":" << counters.dlss_rr.features_released
        << ",\"evaluations\":" << counters.dlss_rr.evaluations
        << ",\"evaluateFailures\":" << counters.dlss_rr.evaluate_failures
        << ",\"invalidQualityRequests\":" << counters.dlss_rr.invalid_quality_requests
        << ",\"retireDeferrals\":" << counters.dlss_rr.retire_deferrals
        << ",\"ngxBusySkips\":" << counters.dlss_rr.ngx_busy_skips
        << "}";
    const EntityCounters& entities = counters.entities;
    out << ",\"entities\":{\"packetsAccepted\":" << entities.packets_accepted
        << ",\"packetsRejected\":" << entities.packets_rejected
        << ",\"framesTraced\":" << entities.frames_traced
        << ",\"framesWithoutPacket\":" << entities.frames_without_packet
        << ",\"framesOmitted\":" << entities.frames_omitted
        << ",\"entities\":" << entities.entities
        << ",\"quads\":" << entities.quads
        << ",\"quadsWithoutTexture\":" << entities.quads_without_texture
        << ",\"waterMasks\":" << entities.water_masks
        << ",\"texturesResident\":" << entities.textures_resident
        << ",\"texturesFailed\":" << entities.textures_failed
        << ",\"textureConflicts\":" << entities.texture_conflicts
        << ",\"omitted\":[";
    for (std::size_t reason = 0; reason < std::size(entities.omitted); ++reason) {
        out << (reason == 0 ? "" : ",") << entities.omitted[reason];
    }
    out << "]}";
    const ParticleCounters& particles = counters.particles;
    out << ",\"particles\":{\"packetsAccepted\":" << particles.packets_accepted
        << ",\"packetsRejected\":" << particles.packets_rejected
        << ",\"framesTraced\":" << particles.frames_traced
        << ",\"framesWithoutPacket\":" << particles.frames_without_packet
        << ",\"framesOmitted\":" << particles.frames_omitted
        << ",\"particles\":" << particles.particles
        << ",\"quads\":" << particles.quads
        << ",\"sheets\":" << particles.sheets
        << ",\"quadsWithoutTexture\":" << particles.quads_without_texture
        << ",\"quadsPastCapacity\":" << particles.quads_past_capacity
        << ",\"texturesResident\":" << particles.textures_resident
        << ",\"texturesFailed\":" << particles.textures_failed
        << ",\"textureConflicts\":" << particles.texture_conflicts
        << ",\"omitted\":[";
    for (std::size_t reason = 0; reason < std::size(particles.omitted); ++reason) {
        out << (reason == 0 ? "" : ",") << particles.omitted[reason];
    }
    out << "]}";
    const WeatherCounters& weather = counters.weather;
    out << ",\"weather\":{\"packetsAccepted\":" << weather.packets_accepted
        << ",\"packetsRejected\":" << weather.packets_rejected
        << ",\"framesWithMap\":" << weather.frames_with_map
        << ",\"framesWithoutPacket\":" << weather.frames_without_packet
        << ",\"bolts\":" << weather.bolts
        << ",\"precipitationColumnsUnknown\":" << weather.precipitation_columns_unknown
        << ",\"precipitationTilesLost\":" << weather.precipitation_tiles_lost
        << ",\"precipitationReplays\":" << weather.precipitation_replays << "}"
        << ",\"sky\":{\"dataset\":\""
        << escape_json(counters.sky.dataset == nullptr ? "" : counters.sky.dataset) << "\""
        << ",\"datasetInSystemMemory\":" << counters.sky.dataset_in_system_memory
        << ",\"datasetBytes\":" << counters.sky.dataset_bytes
        << ",\"framesWithoutDataset\":" << counters.sky.frames_without_dataset
        << ",\"framesWithoutDayTime\":" << counters.sky.frames_without_day_time
        << ",\"brightStars\":" << counters.sky.bright_stars
        << "}"
        << ",\"rtxpt\":{\"tracing\":" << counters.rtxpt.tracing
        << ",\"frames\":" << counters.rtxpt.frames
        << ",\"framesSkipped\":" << counters.rtxpt.frames_skipped
        << ",\"restarts\":" << counters.rtxpt.restarts
        << ",\"nonFiniteSamples\":" << counters.rtxpt.non_finite_samples
        << ",\"lightOverflows\":" << counters.rtxpt.light_overflows
        << ",\"samples\":" << counters.rtxpt.samples
        << ",\"lights\":" << counters.rtxpt.lights
        << ",\"lightsWanted\":" << counters.rtxpt.lights_wanted
        << ",\"emitterRows\":" << counters.rtxpt.emitter_rows
        << ",\"rowsOverLights\":" << counters.rtxpt.rows_over_lights
        << ",\"rowsOverTasks\":" << counters.rtxpt.rows_over_tasks
        << ",\"rowsOverIndex\":" << counters.rtxpt.rows_over_index
        << ",\"nearestLeftOutMetres\":" << counters.rtxpt.nearest_left_out
        << ",\"rowsMerged\":" << counters.rtxpt.rows_merged
        << ",\"lightsUnmerged\":" << counters.rtxpt.lights_unmerged
        << ",\"anyHitFrames\":" << counters.rtxpt.any_hit_frames
        << ",\"anyHits\":{";
    constexpr const char* kAnyHitPasses[] = {"build", "fill", "sharc", "reference", "water"};
    for (std::size_t pass = 0; pass < 5; ++pass) {
        const std::uint64_t (&kinds)[4] = counters.rtxpt.any_hits[pass];
        out << (pass == 0 ? "" : ",") << '"' << kAnyHitPasses[pass] << "\":{\"translucent\":" << kinds[0]
            << ",\"emitterCards\":" << kinds[1] << ",\"cutouts\":" << kinds[2] << ",\"layers\":" << kinds[3] << '}';
    }
    out << "}}"
        << ",\"textures\":{\"textures\":" << counters.textures.textures
        << ",\"missing\":" << counters.textures.missing
        << ",\"overCapacity\":" << counters.textures.over_capacity
        << ",\"unreadableImages\":" << counters.textures.unreadable_images
        << ",\"rejectedMaps\":" << counters.textures.rejected_maps
        << ",\"pages\":" << counters.textures.pages
        << ",\"pageBytes\":" << counters.textures.page_bytes
        << ",\"uploads\":" << counters.textures.uploads
        << ",\"uploadBytes\":" << counters.textures.upload_bytes
        << ",\"animationsOmitted\":" << counters.textures.animations_omitted
        << ",\"imagesOmitted\":" << counters.textures.images_omitted
        << ",\"failedUploads\":" << counters.textures.failed_uploads
        << ",\"withoutRecords\":" << counters.textures.without_records
        << ",\"ctmFiles\":" << counters.textures.ctm_files
        << ",\"ctmRules\":" << counters.textures.ctm_rules
        << ",\"ctmUnsupportedRules\":" << counters.textures.ctm_unsupported_rules
        << ",\"ctmIgnoredFiles\":" << counters.textures.ctm_ignored_files
        << ",\"ctmUnreadableFiles\":" << counters.textures.ctm_unreadable_files
        << ",\"ctmMissingTiles\":" << counters.textures.ctm_missing_tiles
        << ",\"ctmFailedStates\":" << counters.textures.ctm_failed_states
        << ",\"ctmUnavailable\":" << (counters.textures.ctm_unavailable ? "true" : "false")
        << ",\"materialFeatures\":" << counters.textures.material_features
        << ",\"materialFeaturesWanted\":" << counters.textures.material_features_wanted
        << ",\"ctmTiledQuads\":" << counters.textures.ctm_tiled_quads
        << ",\"ctmUnsupportedQuads\":" << counters.textures.ctm_unsupported_quads
        << ",\"ctmLinkedCutQuads\":" << counters.textures.ctm_linked_cut_quads
        << "}"
        << "}";
    return out.str();
}

}  // namespace renderer::diag
