#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "asset/resource_pack_stack.h"
#include "r2/r2_packet.h"
#include "scene/baked_section_geometry.h"
#include "section_compile_journal.h"
#include "section_palette_compile_probe.h"
#include "section_authority_transactions.h"
#include "section_palette_ready_queue.h"
#include "scene/section_proxy_publication.h"
#include "scene/section_proxy_staging.h"
#include "scene/terrain_store.h"

namespace renderer::mesh {
struct BlockRenderResolverCache;
}

namespace renderer::seam {
struct DecodedSection;
struct DecodedBlockStateRegistry;
}

namespace renderer::scene {
class SectionProxyStore;
struct NativeAssetMeshTableCache;
}

namespace renderer::frame {
class SectionVisibleLatency;
}

namespace renderer::texture {
class TextureStore;
}

namespace renderer::scene_async {

// A section's identity in the residency pipeline (dimension text, "x,y,z").
struct TerrainSectionIdentity {
    std::string dimension;
    std::string section_key;
    std::string identity_key;
};

using SectionPaletteAdmissionLogFn = void (*)(void* user, const std::string& line);
// Withdraws the residency of sections that left the terrain store.
using TerrainRetireFn =
    void (*)(void* user, const std::vector<TerrainSectionIdentity>& sections);
// BLOCK_STATE_REGISTRY and SOURCE_MANIFEST, which the runtime owns. Runs on
// the ingest thread in packet order; must not throw.
using TerrainColdPacketFn =
    void (*)(void* user, const R2PacketHeader& header, std::span<const std::uint8_t> payload);
// The precipitation tiles the store made (TerrainIngestResult), in order,
// with the epoch of the last replay the ingest thread served
// (request_precipitation_replay). Runs on the ingest thread; must not throw.
using TerrainPrecipitationFn = void (*)(
    void* user, const std::vector<renderer::scene::TerrainPrecipitationTile>& tiles, std::uint32_t epoch);
// A failure in the ingest thread that may have kept precipitation tiles from
// it (frame/world_rt_precipitation.h). Must not throw.
using TerrainPrecipitationLostFn = void (*)(void* user);
// The camera the render thread last published, or none yet. Mesh workers
// read it before every claim; must be cheap and must not throw.
using TerrainCameraFn = std::optional<SectionCompileCamera> (*)(void* user);

struct SectionPaletteAdmissionLaneConfig {
    SectionPaletteAdmissionLogFn log_line = nullptr;
    void* log_user = nullptr;
    TerrainCameraFn camera = nullptr;
    TerrainRetireFn retire_sections = nullptr;
    TerrainColdPacketFn cold_packet = nullptr;
    renderer::frame::SectionVisibleLatency* visible_latency = nullptr;
    TerrainPrecipitationFn precipitation = nullptr;
    TerrainPrecipitationLostFn precipitation_lost = nullptr;
};

// One validated terrain packet (header and payload) as submitTerrainPacket
// copied it.
struct TerrainPacket {
    std::vector<std::uint8_t> bytes;
    std::uint64_t world_generation = 0;
    std::chrono::steady_clock::time_point received_at{};
    std::uint32_t section_count = 0;  // CHUNK_COLUMN records
    // Instead of bytes, from the region reader: a column it read, or its view.
    std::unique_ptr<renderer::scene::TerrainColumn> read_column;
    struct View {
        std::uint64_t dimension_id_hash = 0;
        int center_x = 0;
        int center_z = 0;
        int radius = 0;
    };
    std::optional<View> view;
};

// Operational meshing counts; no per-section diagnostic scans.
struct SectionPalettePipelineCounts {
    // Sections in terrain packets no worker has applied, sections waiting
    // for their neighbour columns, and sections waiting for a mesh worker
    // (journal debt and retry wait).
    std::uint64_t queued_count = 0;
    // Sections a worker is meshing right now.
    std::uint64_t worker_count = 0;
    // Meshed with geometry, waiting for the publication worker.
    std::uint64_t ready_surface_count = 0;
    // Without geometry: all air, or meshed with no exposed surface.
    std::uint64_t no_surface_count = 0;
    // Since start: meshing completions, with or without geometry.
    std::uint64_t meshed_total_count = 0;
    // Since start: sections omitted because their packet, decode, mesh or
    // resolve failed.
    std::uint64_t failed_total_count = 0;
    // Occurrences in completed mesh revisions, including rebuilds.
    std::uint64_t omitted_block_count = 0;
    // Drawn emitting block states without emission maps (GOAL.md G2), which
    // glow all over, among those meshed at the current resource generation.
    std::uint64_t unmapped_emitter_state_count = 0;
};

std::string section_palette_identity_key(
    std::string_view dimension,
    std::string_view section_key);

class SectionPaletteAdmissionLane {
public:
    SectionPaletteAdmissionLane();
    SectionPaletteAdmissionLane(const SectionPaletteAdmissionLane&) = delete;
    SectionPaletteAdmissionLane& operator=(const SectionPaletteAdmissionLane&) = delete;
    ~SectionPaletteAdmissionLane();

    void configure(SectionPaletteAdmissionLaneConfig config);
    void configure_terrain_store(renderer::scene::TerrainStore* store) noexcept {
        terrain_store_ = store;
    }

    void start();
    void stop();
    void clear_transient_work();
    void clear_world_authority();
    void clear_all();

    void set_block_state_registry(
        std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry> registry,
        std::uint64_t resource_generation);
    // The resource generation's packs and the texture store over them.
    void set_resource_stack(
        std::shared_ptr<const renderer::asset::ResourcePackStack> resource_stack,
        std::shared_ptr<renderer::texture::TextureStore> textures,
        std::uint64_t resource_generation);
    void begin_resource_transition(std::uint64_t resource_generation);
    // The current resource generation's texture store; null before one.
    std::shared_ptr<renderer::texture::TextureStore> textures() const;

    // Queues one validated terrain packet; the ingest thread applies the
    // packets in arrival order. Never throws: a packet it cannot hold is
    // counted failed.
    void submit_terrain_packet(TerrainPacket packet) noexcept;
    // Has the ingest thread send the terrain store's every precipitation
    // tile of the dimension again, before the packets it applies next, and
    // tag those tiles and every one after with `epoch`
    // (frame/world_rt_precipitation.h). Never throws.
    void request_precipitation_replay(std::uint64_t dimension_id_hash, std::uint32_t epoch) noexcept;
    // An ingest failure may have kept precipitation tiles back.
    void note_precipitation_lost() noexcept;
    // A byte buffer an applied packet left behind, for the next packet to
    // copy into without a heap allocation. Empty when there is none.
    std::vector<std::uint8_t> take_packet_bytes() noexcept;
    // The block states as the running game has them, for names to be turned into
    // ids; null before the first registry packet.
    std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry> block_state_registry() const;
    void note_failed_sections(std::uint64_t count) noexcept;
    // Meshes this section again; `left_scene` when it is not resident,
    // `until_retry_progress` to wait for notify_retry_progress(),
    // `expected_sequence` to leave a newer one alone
    // (SectionCompileJournal::rearm).
    void rearm_identity(
        std::string_view identity_key,
        bool left_scene = false,
        bool until_retry_progress = false,
        std::optional<std::uint64_t> expected_sequence = std::nullopt);
    // Retries the sections waiting for progress: new resources, or room in
    // the GPU budget that refused them.
    void notify_retry_progress();
    // Wakes the mesh workers to look for debt again: the claim horizon grew
    // or the camera moved under it.
    void notify_work();
    bool sequence_current(std::string_view identity_key, std::uint64_t sequence_id) const;
    bool resource_generation_current(std::uint64_t resource_generation) const;
    std::vector<std::uint8_t> resolved_without_surface_mask(
        std::span<const std::string> identities,
        std::uint64_t world_generation,
        std::uint64_t resource_generation) const {
        return compile_journal_.resolved_without_surface_mask(
            identities, world_generation, resource_generation);
    }
    bool compiled_ready_current(const SectionPaletteReadyAdmission& admission) const;
    bool compiled_ready_current(const renderer::scene::NativeSectionProxySlot& slot) const;
    renderer::scene::SectionProxyRetireResult retire_no_surface_current(
        renderer::scene::SectionProxyStore& store, const SectionPaletteReadyAdmission& admission);
    renderer::scene::SectionProxyStagingResult stage_current(
        renderer::scene::SectionProxyStore& store,
        std::vector<renderer::scene::SectionProxyStagingRequest> requests);
    renderer::scene::SectionProxyPublicationResult publish_current(
        renderer::scene::SectionProxyStore& store,
        std::vector<renderer::scene::NativeSectionProxySlot>& ready,
        std::size_t capacity, renderer::scene::SectionProxySlotDestroyer destroy);
    renderer::scene::SectionProxyPublicationResult relieve_residency_pressure(
        renderer::scene::SectionProxyStore& store);
    void release_ready_reservation(SectionPaletteReadyAdmission& admission);

    SectionPaletteReadyQueueSnapshot ready_snapshot() const;
    std::deque<SectionPaletteReadyAdmission> drain_ready(std::size_t max_count);
    void requeue_ready_front(std::deque<SectionPaletteReadyAdmission> admissions);
    void requeue_ready_back(std::deque<SectionPaletteReadyAdmission> admissions);

    std::uint64_t published_count() const;
    std::uint64_t note_published();
    std::uint64_t note_publish_stale_skip();
    std::uint64_t note_publish_authority_skip();
    std::uint64_t note_publish_empty_skip();
    std::uint64_t note_publish_diagnostic_skip();

    SectionPalettePipelineCounts pipeline_counts() const;

private:
    void reset_transient_work_status();
    using UnavailableKind = SectionPaletteUnavailableKind;
    using ContentProbe = SectionPaletteContentProbe;
    using AssetProbe = SectionPaletteAssetProbe;

    void log_line(const std::string& line) const;

    std::size_t worker_count() const;
    bool assets_ready_locked() const;
    bool assets_ready_for_generation_locked(std::uint64_t resource_generation) const;
    bool resource_generation_stale_locked(std::uint64_t resource_generation) const;
    void request_asset_prewarm();
    void request_asset_prewarm_locked();
    void asset_prewarm_main();
    void worker_main(std::size_t worker_index);
    // A worker claims a section only with a ready-queue slot for its mesh:
    // queued, publishing and promised admissions stay within the queue's
    // count capacity.
    bool reserve_ready_slot();
    void release_ready_slot();
    // The ingest thread: applies packets as they arrive, expires neighbour
    // waits and logs TERRAIN_STREAM once per second.
    void ingest_main();
    // Drains the whole inbox: each packet applies to the terrain store in
    // arrival order, then everything they changed commits once.
    void ingest_pass();
    // Store packets add their result to `pending`; any other packet commits
    // `pending` first.
    void apply_terrain_packet(
        const TerrainPacket& packet,
        renderer::scene::TerrainIngestResult& pending);
    void commit_pending(renderer::scene::TerrainIngestResult& pending) noexcept;
    void recycle_packet_bytes(std::deque<TerrainPacket>& packets) noexcept;
    void commit_ingest(const renderer::scene::TerrainIngestResult& result);
    void note_mesh_micros(std::uint64_t micros) noexcept;
    void log_stream_line();
    bool try_compile();
    bool process_compile_claim(const SectionCompileClaim& claim);
    void omit_section(const SectionCompileClaim& claim, const std::string& reason);

    ContentProbe probe_content(
        const renderer::seam::DecodedSection& section,
        const renderer::seam::DecodedBlockStateRegistry& registry) const;
    UnavailableKind classify_unavailable(const ContentProbe& probe,
        renderer::scene::SectionSurfaceResolution resolution) const;
    const char* unavailable_kind_name(UnavailableKind kind) const;
    std::atomic<std::uint64_t>& unavailable_counter(UnavailableKind kind);
    AssetProbe probe_assets(
        const renderer::seam::DecodedSection& section,
        const renderer::seam::DecodedBlockStateRegistry& registry,
        const renderer::asset::ResourcePackStack& resource_stack) const;

    SectionCompileJournal compile_journal_;
    SectionPaletteReadyQueue ready_queue_;
    renderer::scene::TerrainStore* terrain_store_ = nullptr;
    SectionAuthorityTransactions authority_transactions_;
    // Terrain packets in arrival order. Only the ingest thread applies them,
    // one pass at a time under ingest_mutex_, so a column's packets apply in
    // order.
    mutable std::mutex inbox_mutex_;
    std::condition_variable inbox_cv_;
    std::deque<TerrainPacket> inbox_;
    std::uint64_t inbox_section_count_ = 0;
    // The deepest the inbox got since the last TERRAIN_STREAM line.
    std::uint64_t inbox_peak_section_count_ = 0;
    bool ingest_stop_requested_ = false;
    // The dimension whose precipitation tiles are to be sent again, 0 none,
    // and the epoch the replay is for, stored before the dimension; and,
    // the ingest thread's, the epoch of the last replay it served.
    std::atomic<std::uint64_t> precipitation_replay_{0};
    std::atomic<std::uint32_t> precipitation_replay_epoch_{0};
    std::uint32_t precipitation_epoch_ = 0;
    std::thread ingest_thread_;
    // Byte buffers of applied packets (take_packet_bytes).
    std::mutex spare_bytes_mutex_;
    std::vector<std::vector<std::uint8_t>> spare_bytes_;
    // An ingest pass and clear_world_authority exclude each other.
    std::mutex ingest_mutex_;
    // Ingest thread only.
    std::uint64_t terrain_resource_generation_ = 0;
    std::uint64_t ingested_section_count_ = 0;
    std::uint64_t ingest_max_micros_ = 0;
    std::uint64_t logged_meshed_count_ = 0;
    std::uint64_t logged_discarded_count_ = 0;
    // Mesh times since the last TERRAIN_STREAM line.
    std::mutex stream_mutex_;
    std::vector<std::uint32_t> mesh_micros_samples_;
    mutable std::mutex worker_lifecycle_mutex_;
    std::vector<std::thread> workers_;
    bool worker_running_ = false;
    SectionPaletteAdmissionLaneConfig config_{};
    mutable std::mutex work_mutex_;
    std::condition_variable work_cv_;
    std::uint64_t work_epoch_ = 0;
    bool work_stop_requested_ = false;
    // Ready-queue slots held by workers that are meshing.
    std::mutex ready_slot_mutex_;
    std::uint64_t promised_ready_slot_count_ = 0;

    mutable std::mutex assets_mutex_;
    std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry> registry_snapshot_;
    std::shared_ptr<const renderer::asset::ResourcePackStack> resource_stack_snapshot_;
    std::shared_ptr<renderer::mesh::BlockRenderResolverCache> block_render_cache_snapshot_;
    std::shared_ptr<renderer::scene::NativeAssetMeshTableCache>
        native_asset_mesh_cache_snapshot_;
    std::shared_ptr<renderer::texture::TextureStore> textures_snapshot_;
    std::uint64_t current_resource_generation_ = 0;
    std::uint64_t registry_resource_generation_ = 0;
    std::uint64_t resource_stack_generation_ = 0;
    bool asset_wait_stop_requested_ = false;

    mutable std::mutex asset_prewarm_mutex_;
    std::condition_variable asset_prewarm_cv_;
    std::thread asset_prewarm_worker_;
    bool asset_prewarm_stop_requested_ = false;
    bool asset_prewarm_requested_ = false;
    bool asset_prewarm_running_ = false;
    std::uint64_t asset_prewarm_generation_ = 0;
    std::uint64_t asset_prewarm_completed_generation_ = 0;

    std::atomic<std::uint64_t> published_count_{0};
    std::atomic<std::uint64_t> empty_probe_count_{0};
    std::atomic<std::uint64_t> no_surface_probe_count_{0};
    std::atomic<std::uint64_t> unavailable_probe_count_{0};
    std::atomic<std::uint64_t> active_worker_count_{0};
    std::atomic<std::uint64_t> meshed_section_count_{0};
    // Finished meshes the ready queue refused: a newer mesh of the section
    // was queued already, or the lane was stopping.
    std::atomic<std::uint64_t> discarded_mesh_count_{0};
    std::atomic<std::uint64_t> failed_section_count_{0};
    std::atomic<std::uint64_t> publish_stale_skip_count_{0};
    std::atomic<std::uint64_t> publish_authority_skip_count_{0};
    std::atomic<std::uint64_t> publish_empty_skip_count_{0};
    std::atomic<std::uint64_t> publish_diagnostic_skip_count_{0};
    std::atomic<std::uint64_t> omitted_blocks_{0};
    std::atomic<std::uint64_t> omitted_log_count_{0};
};

}  // namespace renderer::scene_async
