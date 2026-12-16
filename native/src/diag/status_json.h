#ifndef NATIVE_RENDERER_DIAG_STATUS_JSON_H
#define NATIVE_RENDERER_DIAG_STATUS_JSON_H

#include <cstdint>
#include <string>
#include <string_view>

namespace renderer::diag {

// DLSS Ray Reconstruction (ngx/dlss_rr.h). `state` and `quality` name static
// literals.
struct DlssRrCounters {
    std::string_view state;
    std::string_view quality;
    // The driver NGX asks for when it needs an update; 0.0 when it does not.
    std::uint32_t min_driver_major = 0;
    std::uint32_t min_driver_minor = 0;
    // The most recent failing NVSDK_NGX_Result; 0 when no NGX call failed.
    std::uint32_t last_ngx_error = 0;
    // The live feature's render and output extents; 0 without a feature.
    std::uint32_t render_width = 0;
    std::uint32_t render_height = 0;
    std::uint32_t output_width = 0;
    std::uint32_t output_height = 0;
    std::uint64_t features_created = 0;
    std::uint64_t features_released = 0;
    std::uint64_t evaluations = 0;
    // Evaluate calls that recorded nothing usable: the frame showed the raw
    // colour instead.
    std::uint64_t evaluate_failures = 0;
    // Settings from Java outside 0..5, ignored.
    std::uint64_t invalid_quality_requests = 0;
    // Times retired features could not move on (a full retired list, no
    // memory for the batch, or no room in the frame-retire queue) and stayed
    // with the module for a later frame.
    std::uint64_t retire_deferrals = 0;
    // Frame-path NGX work skipped while the frame-retire thread's
    // ReleaseFeature held NGX's mutex: an evaluate (the frame showed the raw
    // colour) or a render-size query (the frame rendered at O).
    std::uint64_t ngx_busy_skips = 0;
};

// The camera frame's entities (frame/world_rt_entities.h).
struct EntityCounters {
    std::uint64_t packets_accepted = 0;
    std::uint64_t packets_rejected = 0;
    // Frames that traced entities, and frames without a packet stamped with
    // their camera, world and resource generation, which traced none.
    std::uint64_t frames_traced = 0;
    std::uint64_t frames_without_packet = 0;
    // Frames whose entities GPU memory or Vulkan refused: they traced none.
    std::uint64_t frames_omitted = 0;
    // The last prepared frame: its entities, the quads it traced and the
    // quads it left out because their texture was not on the GPU yet.
    std::uint32_t entities = 0;
    std::uint32_t quads = 0;
    std::uint32_t quads_without_texture = 0;
    // Its water mask boxes, which keep the water's surface out of boats.
    std::uint32_t water_masks = 0;
    // Textures of the resource generation on the GPU, and those that could
    // not be read, decoded or placed in the texture pool.
    std::uint32_t textures_resident = 0;
    std::uint32_t textures_failed = 0;
    // Registrations that named a taken index with another id; dropped.
    std::uint32_t texture_conflicts = 0;
    // R2EntityFrame.omitted of the last prepared frame: what the sender left
    // out, by R2_ENTITY_OMIT_* reason.
    std::uint32_t omitted[16]{};
};

// The camera frame's particles (frame/world_rt_particles.h).
struct ParticleCounters {
    std::uint64_t packets_accepted = 0;
    std::uint64_t packets_rejected = 0;
    std::uint64_t frames_traced = 0;
    std::uint64_t frames_without_packet = 0;
    // Frames whose particles GPU memory or Vulkan refused: they traced none.
    std::uint64_t frames_omitted = 0;
    // The last prepared frame: its particles, the solid quads and the sheets
    // it traced, and the quads it left out because their texture was not on
    // the GPU yet or their kind's capacity was full.
    std::uint32_t particles = 0;
    std::uint32_t quads = 0;
    std::uint32_t sheets = 0;
    std::uint32_t quads_without_texture = 0;
    std::uint32_t quads_past_capacity = 0;
    std::uint32_t textures_resident = 0;
    std::uint32_t textures_failed = 0;
    std::uint32_t texture_conflicts = 0;
    // R2ParticleFrame.omitted of the last prepared frame, by
    // R2_PARTICLE_OMIT_* reason.
    std::uint32_t omitted[8]{};
};

// The camera frame's weather (frame/world_rt_weather.h).
struct WeatherCounters {
    std::uint64_t packets_accepted = 0;
    std::uint64_t packets_rejected = 0;
    // Frames whose precipitation map held their camera's dimension.
    std::uint64_t frames_with_map = 0;
    // Frames the game rained or snowed on without this camera's weather
    // packet: they drew no bolts.
    std::uint64_t frames_without_packet = 0;
    // The last prepared frame's bolts.
    std::uint32_t bolts = 0;
    // Block columns of the camera's dimension the terrain holds without the
    // facts their precipitation needs: none falls on them.
    std::uint64_t precipitation_columns_unknown = 0;
    // Since start: precipitation tiles lost on their way to the map, and the
    // times the map was made again from the terrain's.
    std::uint64_t precipitation_tiles_lost = 0;
    std::uint64_t precipitation_replays = 0;
};

// Scalar diagnostics only. Runtime and queue owners remain authoritative.
struct CountersSnapshot {
    bool initialized = false;
    bool present_available = false;
    bool world_in_game = false;
    std::uint64_t frame_index = 0;
    std::uint64_t world_generation = 0;
    std::uint64_t resource_generation = 0;
    std::uint64_t frames_begun = 0;
    std::uint64_t frames_submitted = 0;
    std::uint64_t frames_skipped = 0;
    std::uint64_t host_composite_failures = 0;
    std::uint64_t sections_received = 0;
    std::uint64_t sections_meshed = 0;
    std::uint64_t meshing_failures = 0;
    std::uint64_t mesh_queued = 0;
    std::uint64_t mesh_in_flight = 0;
    std::uint64_t mesh_ready = 0;
    std::uint64_t residency_pending = 0;
    std::uint64_t residency_in_flight = 0;
    std::uint64_t residency_ready = 0;
    std::uint64_t residency_dropped = 0;
    std::uint64_t residency_completed = 0;
    std::uint64_t residency_budget_rejections = 0;
    std::uint64_t residency_stale_discards = 0;
    // Sections whose cut-outs went to the shaders without the micromap the
    // device had no memory for (scene/section_opacity_micromap.h).
    std::uint64_t opacity_micromap_fallbacks = 0;
    std::uint64_t resident_sections = 0;
    std::uint64_t no_surface_sections = 0;
    std::uint64_t publication_failures = 0;
    bool memory_budget_valid = false;
    std::uint64_t device_local_budget_bytes = 0;
    std::uint64_t device_local_usage_bytes = 0;
    std::uint64_t section_budget_bytes = 0;
    std::uint64_t section_allocated_bytes = 0;
    bool frame_facts_available = false;
    std::uint64_t camera_frame_id = 0;
    std::uint64_t minecraft_frame_id = 0;
    std::uint64_t dimension_hash = 0;
    std::uint32_t provided_facts_mask = 0;
    std::uint32_t missing_required_facts_mask = 0;
    std::uint32_t content_mode = 0;
    std::uint32_t weather_mode = 0;
    std::uint32_t skybox = 0;
    std::uint32_t fog_type = 0;
    DlssRrCounters dlss_rr;
    EntityCounters entities;
    ParticleCounters particles;
    WeatherCounters weather;
    // The Prague sky (sky/prague_sky_gpu.h): what became of its dataset, and
    // the recorded frames whose sky left something out.
    struct SkyCounters {
        const char* dataset = "idle";
        bool dataset_in_system_memory = false;
        std::uint64_t dataset_bytes = 0;
        std::uint64_t frames_without_dataset = 0;
        std::uint64_t frames_without_day_time = 0;
        // The bright stars in GPU memory, 0 while their table is left out.
        std::uint32_t bright_stars = 0;
    } sky;
    // RTXPT's path tracer in the frame (rtxpt/rtxpt_frame.h): whether it
    // traces the frames, and since start the frames it took, those it
    // skipped (an input or a resource missing), the means it started over,
    // the samples it left out as not finite and the bakes that left lights
    // out; then the samples in the mean the last frame showed.
    struct RtxptCounters {
        bool tracing = false;
        std::uint64_t frames = 0;
        std::uint64_t frames_skipped = 0;
        std::uint64_t restarts = 0;
        std::uint64_t non_finite_samples = 0;
        std::uint64_t light_overflows = 0;
        std::uint32_t samples = 0;
        // NEE-AT's last bake (rtxpt/lights_baker.h, LightsBaker::Stats): the
        // lights its list held and what every row's would have made it; the
        // rows with emitters, those left out because the list, the emitter
        // tasks or the baker's rows ran out, and the nearest of those (m, -1
        // for none); the rows whose merged lights stood in, and what the list
        // would have wanted without them.
        std::uint32_t lights = 0;
        std::uint64_t lights_wanted = 0;
        std::uint32_t emitter_rows = 0;
        std::uint32_t rows_over_lights = 0;
        std::uint32_t rows_over_tasks = 0;
        std::uint32_t rows_over_index = 0;
        float nearest_left_out = -1.0f;
        std::uint32_t rows_merged = 0;
        std::uint64_t lights_unmerged = 0;
        // The any-hit census (RADSER2_COUNT_ANY_HITS=1): the frames it read,
        // and their any-hit tests by pass (the build, the fill, SHaRC's
        // training, reference mode, the water's compute passes) and kind
        // (translucent section quads, emitter cards, cut-outs, entities' and
        // particles' layers); 0 without it.
        std::uint64_t any_hit_frames = 0;
        std::uint64_t any_hits[5][4]{};
    } rtxpt;
    // The resource generation's texture store (texture/texture_store.h): the
    // textures it loaded and what of them it left out.
    struct TextureCounters {
        std::uint64_t textures = 0;
        std::uint64_t missing = 0;
        std::uint64_t over_capacity = 0;
        std::uint64_t unreadable_images = 0;
        std::uint64_t rejected_maps = 0;
        std::uint64_t pages = 0;
        std::uint64_t page_bytes = 0;
        std::uint64_t uploads = 0;
        std::uint64_t upload_bytes = 0;
        std::uint64_t animations_omitted = 0;
        std::uint64_t images_omitted = 0;
        std::uint64_t failed_uploads = 0;
        std::uint64_t without_records = 0;
        // Its packs' connected-texture rules (asset/ctm_rules.h).
        std::uint64_t ctm_files = 0;
        std::uint64_t ctm_rules = 0;
        std::uint64_t ctm_unsupported_rules = 0;
        std::uint64_t ctm_ignored_files = 0;
        std::uint64_t ctm_unreadable_files = 0;
        std::uint64_t ctm_missing_tiles = 0;
        std::uint64_t ctm_failed_states = 0;
        bool ctm_unavailable = false;
        // The LabPBR maps the ray tracing pipeline was built for
        // (frame/world_rt_pipeline_cache.h, kWorldRtMaterialNormalMaps).
        std::uint32_t material_features = 0;
        // The ones the packs in use carry. A bit here and not in
        // material_features means a rebuild failed: that shading is
        // missing until the packs change (logged).
        std::uint32_t material_features_wanted = 0;
        std::uint64_t ctm_tiled_quads = 0;
        std::uint64_t ctm_unsupported_quads = 0;
        std::uint64_t ctm_linked_cut_quads = 0;
    } textures;
};

std::string escape_json(std::string_view value);

std::string counters_snapshot_json(const CountersSnapshot& counters);

}  // namespace renderer::diag

#endif  // NATIVE_RENDERER_DIAG_STATUS_JSON_H
