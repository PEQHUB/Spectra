#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "scene_async/section_palette_admission_lane.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <optional>
#include <utility>

#include "frame/section_visible_latency.h"
#include "scene/terrain_store.h"
#include "seam/packet_bytes.h"
#include "seam/packet_text.h"

namespace renderer::scene_async {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kStreamLogInterval = std::chrono::seconds(1);
// A neighbour wait that is already due is expired by the next pass; never
// spin on it.
constexpr auto kMinimumIngestWait = std::chrono::milliseconds(1);
// Bounds how long one commit holds the authority mutex the publication
// worker also takes.
constexpr std::size_t kDemandsPerTransaction = 256;
// Spare packet buffers kept for submitTerrainPacket: enough for a burst of
// columns, none larger than a tall column.
constexpr std::size_t kSparePacketBuffers = 64;
constexpr std::size_t kSparePacketBufferBytes = std::size_t{256} << 10;
constexpr std::size_t kMaxMeshSamplesPerLine = std::size_t{1} << 16;

std::uint64_t micros_between(const Clock::time_point from, const Clock::time_point to) {
    return to > from
        ? static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(to - from).count())
        : 0;
}

struct ActiveWorkerScope {
    explicit ActiveWorkerScope(std::atomic<std::uint64_t>& active_worker_count)
        : active_worker_count_(active_worker_count) {
        active_worker_count_.fetch_add(1, std::memory_order_relaxed);
    }

    ActiveWorkerScope(const ActiveWorkerScope&) = delete;
    ActiveWorkerScope& operator=(const ActiveWorkerScope&) = delete;

    ~ActiveWorkerScope() {
        active_worker_count_.fetch_sub(1, std::memory_order_relaxed);
    }

private:
    std::atomic<std::uint64_t>& active_worker_count_;
};

// Section identities in the residency pipeline; one dimension text per
// dimension (packet_dimension_hash_text formats through a stream).
class SectionIdentities {
public:
    TerrainSectionIdentity operator()(
        const std::uint64_t dimension_id_hash,
        const int x,
        const int y,
        const int z) {
        if (dimension_.empty() || dimension_id_hash != dimension_id_hash_) {
            dimension_id_hash_ = dimension_id_hash;
            dimension_ = renderer::seam::packet_dimension_hash_text(dimension_id_hash);
        }
        TerrainSectionIdentity identity{};
        identity.dimension = dimension_;
        identity.section_key =
            std::to_string(x) + "," + std::to_string(y) + "," + std::to_string(z);
        identity.identity_key =
            section_palette_identity_key(identity.dimension, identity.section_key);
        return identity;
    }

private:
    std::uint64_t dimension_id_hash_ = 0;
    std::string dimension_;
};

}  // namespace

// Workers run below normal priority, so meshing yields to the render thread.
// Each claims the section nearest the camera (try_compile), and only while
// the ready queue has a slot for the mesh, so a finished mesh is never
// thrown away. A full queue wakes them when publication frees a slot
// (release_ready_reservation). Terrain packets never wait for them
// (ingest_main). A failure omits and counts one section; no worker ever
// exits on content.
void SectionPaletteAdmissionLane::worker_main(std::size_t worker_index) {
    (void)worker_index;
#if defined(_WIN32)
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    struct ReadySlot {
        SectionPaletteAdmissionLane& lane;
        ~ReadySlot() { lane.release_ready_slot(); }
    };
    for (;;) {
        std::uint64_t observed_work_epoch = 0;
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            if (work_stop_requested_) {
                return;
            }
            observed_work_epoch = work_epoch_;
        }
        bool progressed = false;
        try {
            if (reserve_ready_slot()) {
                const ReadySlot slot{*this};
                progressed = try_compile();
            }
        } catch (...) {
            note_failed_sections(1);
        }
        if (progressed) {
            continue;
        }
        std::unique_lock<std::mutex> lock(work_mutex_);
        work_cv_.wait(lock, [this, observed_work_epoch] {
            return work_stop_requested_ || work_epoch_ != observed_work_epoch;
        });
        if (work_stop_requested_) {
            return;
        }
    }
}

// Only workers add admissions to the ready queue, each on a slot it holds,
// so the count check in the push always passes.
bool SectionPaletteAdmissionLane::reserve_ready_slot() {
    std::lock_guard<std::mutex> lock(ready_slot_mutex_);
    const SectionPaletteReadyQueueSnapshot ready = ready_queue_.counts_snapshot();
    if (ready.ready_count + ready.detached_reserved_count + promised_ready_slot_count_
        >= ready.ready_count_capacity) {
        return false;
    }
    ++promised_ready_slot_count_;
    return true;
}

void SectionPaletteAdmissionLane::release_ready_slot() {
    std::lock_guard<std::mutex> lock(ready_slot_mutex_);
    --promised_ready_slot_count_;
}

// The ingest thread applies terrain packets the moment they arrive, so a
// column reaches the terrain store within milliseconds of
// submitTerrainPacket whatever the mesh workers are doing. Without packets
// it wakes for the next neighbour-wait deadline and the next log line.
void SectionPaletteAdmissionLane::ingest_main() {
    auto last_log = Clock::now();
    for (;;) {
        Clock::time_point wake = last_log + kStreamLogInterval;
        try {
            if (terrain_store_ != nullptr) {
                if (const auto deadline = terrain_store_->next_neighbour_deadline()) {
                    wake = std::min(wake, std::max(*deadline, Clock::now() + kMinimumIngestWait));
                }
            }
        } catch (...) {
        }
        {
            std::unique_lock<std::mutex> lock(inbox_mutex_);
            inbox_cv_.wait_until(lock, wake, [this] {
                return ingest_stop_requested_ || !inbox_.empty()
                    || precipitation_replay_.load(std::memory_order_acquire) != 0;
            });
            if (ingest_stop_requested_) {
                return;
            }
        }
        try {
            ingest_pass();
            const auto now = Clock::now();
            if (now - last_log >= kStreamLogInterval) {
                last_log = now;
                log_stream_line();
            }
        } catch (...) {
            note_failed_sections(1);
        }
    }
}

void SectionPaletteAdmissionLane::ingest_pass() {
    std::lock_guard<std::mutex> ingest(ingest_mutex_);
    std::deque<TerrainPacket> packets;
    {
        std::lock_guard<std::mutex> lock(inbox_mutex_);
        packets.swap(inbox_);
        inbox_section_count_ = 0;
    }
    if (terrain_store_ == nullptr) {
        for (const TerrainPacket& packet : packets) {
            note_failed_sections(std::max<std::uint64_t>(1, packet.section_count));
        }
        return;
    }
    renderer::scene::TerrainIngestResult pending{};
    if (const std::uint64_t dimension = precipitation_replay_.exchange(0, std::memory_order_acq_rel);
        dimension != 0) {
        // What this pass sends is of the replay's epoch, the replay first.
        precipitation_epoch_ = precipitation_replay_epoch_.load(std::memory_order_acquire);
        try {
            pending.append(terrain_store_->precipitation_replay(dimension));
        } catch (...) {
            note_precipitation_lost();
        }
    }
    for (const TerrainPacket& packet : packets) {
        try {
            apply_terrain_packet(packet, pending);
        } catch (const std::exception& error) {
            const std::uint64_t sections = std::max<std::uint64_t>(1, packet.section_count);
            note_failed_sections(sections);
            note_precipitation_lost();
            log_line(std::string("NATIVE_RENDERER_TERRAIN_INGEST_OMITTED sections=")
                + std::to_string(sections) + " error=" + error.what());
        } catch (...) {
            note_failed_sections(std::max<std::uint64_t>(1, packet.section_count));
            note_precipitation_lost();
        }
    }
    try {
        pending.append(terrain_store_->expire_neighbour_waits(Clock::now()));
    } catch (...) {
        note_failed_sections(1);
    }
    commit_pending(pending);
    recycle_packet_bytes(packets);
}

void SectionPaletteAdmissionLane::note_precipitation_lost() noexcept {
    if (config_.precipitation_lost != nullptr) {
        config_.precipitation_lost(config_.log_user);
    }
}

void SectionPaletteAdmissionLane::request_precipitation_replay(
    const std::uint64_t dimension_id_hash, const std::uint32_t epoch) noexcept {
    precipitation_replay_epoch_.store(epoch, std::memory_order_release);
    precipitation_replay_.store(dimension_id_hash, std::memory_order_release);
    try {
        // Taken and let go so that a waiter between its check and its wait
        // still hears the notice.
        const std::lock_guard<std::mutex> lock(inbox_mutex_);
    } catch (...) {
    }
    inbox_cv_.notify_one();
}

void SectionPaletteAdmissionLane::recycle_packet_bytes(std::deque<TerrainPacket>& packets) noexcept {
    try {
        std::lock_guard<std::mutex> lock(spare_bytes_mutex_);
        for (TerrainPacket& packet : packets) {
            if (spare_bytes_.size() >= kSparePacketBuffers) {
                return;
            }
            if (packet.bytes.capacity() != 0 && packet.bytes.capacity() <= kSparePacketBufferBytes) {
                spare_bytes_.push_back(std::move(packet.bytes));
            }
        }
    } catch (...) {
        // A buffer that cannot be kept is freed with its packet.
    }
}

void SectionPaletteAdmissionLane::apply_terrain_packet(
    const TerrainPacket& packet,
    renderer::scene::TerrainIngestResult& pending) {
    if (packet.read_column != nullptr) {
        pending.append(terrain_store_->apply_read_column(
            std::move(*packet.read_column), packet.world_generation, packet.received_at, Clock::now()));
        ingested_section_count_ += packet.section_count;
        return;
    }
    if (packet.view.has_value()) {
        pending.append(terrain_store_->set_view(
            packet.view->dimension_id_hash,
            packet.view->center_x,
            packet.view->center_z,
            packet.view->radius,
            packet.world_generation));
        return;
    }
    if (packet.bytes.size() < sizeof(R2PacketHeader)) {
        ++pending.failed_sections;
        return;
    }
    const auto header = renderer::seam::packet_copy_from<R2PacketHeader>(packet.bytes.data());
    const std::span<const std::uint8_t> payload =
        std::span<const std::uint8_t>(packet.bytes).subspan(header.headerBytes);
    terrain_resource_generation_ =
        std::max(terrain_resource_generation_, header.resourceGeneration);
    switch (header.packetType) {
    case R2_PKT_CHUNK_COLUMN:
        pending.append(terrain_store_->apply_column(
            payload, packet.world_generation, packet.received_at, Clock::now()));
        ingested_section_count_ += packet.section_count;
        break;
    case R2_PKT_CHUNK_COLUMN_REMOVE:
        pending.append(terrain_store_->remove_column(payload, packet.world_generation));
        break;
    case R2_PKT_BIOME_COLORS:
        pending.append(terrain_store_->set_biome_colors(payload));
        break;
    default:
        // The block-state registry and the resource packs change what the
        // terrain before them meshes against: commit it first.
        commit_pending(pending);
        if (config_.cold_packet != nullptr) {
            config_.cold_packet(config_.log_user, header, payload);
        }
        return;
    }
    // Submit to in-store, for TERRAIN_STREAM.
    if (packet.received_at != Clock::time_point{}) {
        ingest_max_micros_ =
            std::max(ingest_max_micros_, micros_between(packet.received_at, Clock::now()));
    }
}

void SectionPaletteAdmissionLane::commit_pending(
    renderer::scene::TerrainIngestResult& pending) noexcept {
    const renderer::scene::TerrainIngestResult result = std::exchange(pending, {});
    try {
        commit_ingest(result);
    } catch (const std::exception& error) {
        const std::uint64_t sections = std::max<std::uint64_t>(1, result.demands.size());
        note_failed_sections(sections);
        note_precipitation_lost();
        try {
            log_line(std::string("NATIVE_RENDERER_TERRAIN_INGEST_OMITTED sections=")
                + std::to_string(sections) + " error=" + error.what());
        } catch (...) {
        }
    } catch (...) {
        note_failed_sections(std::max<std::uint64_t>(1, result.demands.size()));
        note_precipitation_lost();
    }
}

// Store results enter the meshing pipeline, removals first: their debt and
// ready meshes are withdrawn, then their residency is retired. Demands then
// become compile debt keyed by the section identity (mesh epoch as sequence
// and section generation). A section removed and loaded again since the
// last commit is therefore retired before its new demand exists.
void SectionPaletteAdmissionLane::commit_ingest(const renderer::scene::TerrainIngestResult& result) {
    if (result.failed_sections > 0) {
        note_failed_sections(result.failed_sections);
    }
    if (!result.precipitation.empty() && config_.precipitation != nullptr) {
        config_.precipitation(config_.log_user, result.precipitation, precipitation_epoch_);
    }
    if (result.demands.empty() && result.removed.empty()) {
        return;
    }
    SectionIdentities identities;
    std::vector<TerrainSectionIdentity> retired;
    retired.reserve(result.removed.size());
    for (const renderer::scene::TerrainRemovedSection& removed : result.removed) {
        retired.push_back(identities(removed.dimension_id_hash, removed.x, removed.y, removed.z));
    }
    if (!retired.empty()) {
        {
            auto transaction = authority_transactions_.acquire();
            for (const TerrainSectionIdentity& identity : retired) {
                compile_journal_.tombstone(identity.identity_key, 0);
                ready_queue_.remove_stale(identity.identity_key, 0);
            }
        }
        if (config_.retire_sections != nullptr) {
            config_.retire_sections(config_.log_user, retired);
        }
        if (config_.visible_latency != nullptr) {
            for (const TerrainSectionIdentity& identity : retired) {
                config_.visible_latency->removed(identity.identity_key);
            }
        }
    }
    std::vector<std::pair<std::string, const renderer::scene::TerrainMeshDemand*>> waits;
    std::uint64_t rejected = 0;
    for (std::size_t first = 0; first < result.demands.size(); first += kDemandsPerTransaction) {
        const std::size_t last = std::min(result.demands.size(), first + kDemandsPerTransaction);
        auto transaction = authority_transactions_.acquire();
        const std::uint64_t resource_generation = std::max<std::uint64_t>(
            {terrain_resource_generation_, authority_transactions_.resource_generation_locked(), 1});
        for (std::size_t index = first; index < last; ++index) {
            const renderer::scene::TerrainMeshDemand& demand = result.demands[index];
            TerrainSectionIdentity identity =
                identities(demand.dimension_id_hash, demand.x, demand.y, demand.z);
            SectionCompileDesired desired{};
            desired.dimension = std::move(identity.dimension);
            desired.section_key = std::move(identity.section_key);
            desired.identity_key = identity.identity_key;
            desired.dimension_hash = demand.dimension_id_hash;
            desired.world_generation = result.world_generation;
            desired.resource_generation = resource_generation;
            desired.section_generation = demand.epoch;
            desired.sequence_id = demand.epoch;
            desired.content_hash = demand.content_hash;
            desired.section_x = demand.x;
            desired.section_y = demand.y;
            desired.section_z = demand.z;
            desired.terrain_key = demand.key;
            desired.base_terrain_work_rank.ring_rank = demand.view_ring;
            desired.base_terrain_work_rank.distance_squared = demand.view_distance_squared;
            if (demand.underground) {
                desired.base_terrain_work_rank.flags |= renderer::seam::kTerrainWorkFlagUnderground;
            }
            if (!compile_journal_.desire(std::move(desired)).accepted) {
                ++rejected;
                continue;
            }
            if (demand.starts_visibility_wait) {
                waits.emplace_back(std::move(identity.identity_key), &demand);
            }
        }
    }
    if (rejected > 0) {
        note_failed_sections(rejected);
    }
    if (config_.visible_latency != nullptr) {
        for (const auto& [identity_key, demand] : waits) {
            config_.visible_latency->received(identity_key, demand->epoch, demand->received_at,
                demand->dimension_id_hash, demand->x, demand->y, demand->z);
        }
    }
    // New debt, or ready-queue slots the removals freed.
    notify_work();
}

void SectionPaletteAdmissionLane::note_mesh_micros(const std::uint64_t micros) noexcept {
    try {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        if (mesh_micros_samples_.size() < kMaxMeshSamplesPerLine) {
            mesh_micros_samples_.push_back(static_cast<std::uint32_t>(
                std::min<std::uint64_t>(micros, std::numeric_limits<std::uint32_t>::max())));
        }
    } catch (...) {
    }
}

// One line per second while terrain streams: sections applied to the
// terrain store and meshed since the last line, mesh microseconds per
// section (mean, p95), the deepest the inbox got and the longest
// submit-to-store time since the last line, ready-queue slots in use, meshes
// the full ready queue refused, and mesh workers.
void SectionPaletteAdmissionLane::log_stream_line() {
    std::vector<std::uint32_t> samples;
    {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        samples.swap(mesh_micros_samples_);
    }
    std::uint64_t inbox_peak = 0;
    {
        std::lock_guard<std::mutex> lock(inbox_mutex_);
        inbox_peak = std::max(inbox_peak_section_count_, inbox_section_count_);
        inbox_peak_section_count_ = inbox_section_count_;
    }
    const std::uint64_t meshed_total = meshed_section_count_.load(std::memory_order_relaxed);
    const std::uint64_t discarded_total = discarded_mesh_count_.load(std::memory_order_relaxed);
    const std::uint64_t meshed = meshed_total - logged_meshed_count_;
    const std::uint64_t discarded = discarded_total - logged_discarded_count_;
    logged_meshed_count_ = meshed_total;
    logged_discarded_count_ = discarded_total;
    const std::uint64_t ingested = std::exchange(ingested_section_count_, 0);
    const std::uint64_t ingest_max_micros = std::exchange(ingest_max_micros_, 0);
    const SectionPaletteReadyQueueSnapshot ready = ready_queue_.counts_snapshot();
    const std::uint64_t ready_slots = ready.ready_count + ready.detached_reserved_count;
    if (ingested == 0 && meshed == 0 && discarded == 0 && inbox_peak == 0 && ready_slots == 0) {
        return;  // nothing streamed
    }
    std::uint64_t mean = 0;
    std::uint64_t p95 = 0;
    if (!samples.empty()) {
        std::uint64_t sum = 0;
        for (const std::uint32_t sample : samples) {
            sum += sample;
        }
        mean = sum / samples.size();
        const std::size_t rank = std::min(samples.size() - 1, samples.size() * 95 / 100);
        std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(rank), samples.end());
        p95 = samples[rank];
    }
    std::size_t workers = 0;
    {
        std::lock_guard<std::mutex> lock(worker_lifecycle_mutex_);
        workers = workers_.size();
    }
    log_line("TERRAIN_STREAM ingested=" + std::to_string(ingested)
        + " meshed=" + std::to_string(meshed)
        + " meshUsMean=" + std::to_string(mean)
        + " meshUsP95=" + std::to_string(p95)
        + " inboxPeak=" + std::to_string(inbox_peak)
        + " ingestUsMax=" + std::to_string(ingest_max_micros)
        + " ready=" + std::to_string(ready_slots)
        + " discarded=" + std::to_string(discarded)
        + " workers=" + std::to_string(workers));
}

bool SectionPaletteAdmissionLane::try_compile() {
    std::uint64_t ready_resource_generation = 0;
    {
        std::lock_guard<std::mutex> lock(assets_mutex_);
        if (!asset_wait_stop_requested_
            && registry_resource_generation_ != 0
            && registry_resource_generation_ == resource_stack_generation_
            && assets_ready_for_generation_locked(registry_resource_generation_)) {
            ready_resource_generation = registry_resource_generation_;
        }
    }
    // The camera as of this claim: a camera move re-ranks nothing.
    const std::optional<SectionCompileCamera> camera = config_.camera != nullptr
        ? config_.camera(config_.log_user)
        : std::nullopt;
    const std::optional<SectionCompileClaim> claim =
        compile_journal_.try_claim(ready_resource_generation, camera);
    if (!claim.has_value()) {
        return false;
    }
    try {
        ActiveWorkerScope active_worker(active_worker_count_);
        if (!process_compile_claim(*claim)) {
            const auto finished = compile_journal_.finish(
                *claim, SectionCompileFinishDisposition::retry);
            if (finished == SectionCompileFinishResult::requeued) {
                notify_work();
            }
        }
    } catch (const std::exception& error) {
        omit_section(*claim, error.what());
    } catch (...) {
        omit_section(*claim, "unknown exception");
    }
    return true;
}

// Decode, mesh or resolve failure: this section revision is omitted (its
// debt is blocked until its content changes) and counted.
void SectionPaletteAdmissionLane::omit_section(
    const SectionCompileClaim& claim,
    const std::string& reason) {
    SectionCompileFinishResult finished = SectionCompileFinishResult::stale;
    try {
        auto transaction = authority_transactions_.acquire();
        finished = compile_journal_.finish(claim, SectionCompileFinishDisposition::blocked);
    } catch (...) {
    }
    if (finished != SectionCompileFinishResult::blocked) {
        return;
    }
    // Send a revision-checked retirement through the normal queue. A
    // concurrent edit must never let an old failure evict a newer mesh.
    note_failed_sections(1);
    if (terrain_store_) terrain_store_->resolve_without_surface(claim.terrain_key, claim.sequence_id,
        claim.world_generation, claim.resource_generation);
    SectionPaletteReadyAdmission omitted{};
    omitted.admission.surface_resolution = renderer::scene::SectionSurfaceResolution::Omitted;
    omitted.dimension = claim.dimension;
    omitted.section_key = claim.section_key;
    omitted.identity_key = claim.identity_key;
    omitted.sequence_id = claim.sequence_id;
    omitted.world_generation = claim.world_generation;
    omitted.journal_revision = claim.journal_revision;
    omitted.resource_generation = claim.resource_generation;
    omitted.section_generation = claim.section_generation;
    omitted.terrain_work_rank = claim.terrain_work_rank;
    if (!ready_queue_.push(std::move(omitted), true).accepted) {
        discarded_mesh_count_.fetch_add(1, std::memory_order_relaxed);
    }
    if (config_.visible_latency != nullptr) {
        config_.visible_latency->removed(claim.identity_key);
    }
    const std::uint64_t count = omitted_log_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 4 || (count & (count - 1)) == 0) {
        try {
            log_line("NATIVE_RENDERER_SECTION_OMITTED count=" + std::to_string(count)
                + " section=" + claim.identity_key + " reason=" + reason);
        } catch (...) {
        }
    }
}

}  // namespace renderer::scene_async
