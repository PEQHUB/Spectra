#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_WORKER_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_WORKER_H

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../scene/section_store.h"

namespace renderer::scene_async {

struct SceneResidencyCamera {
    bool available = false;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct SceneResidencyCandidate {
    renderer::scene::NativeSectionProxySlot slot;
};

struct SceneResidencyWorkCost {
    std::uint64_t slot_count = 0;
    std::uint64_t primitive_count = 0;
    std::uint64_t vertex_upload_bytes = 0;
};

SceneResidencyWorkCost estimate_scene_residency_work_cost(
    const renderer::scene::NativeSectionProxySlot& slot);

struct SceneResidencyReady {
    renderer::scene::NativeSectionProxySlot slot;
    std::uint64_t build_micros = 0;
    std::uint64_t sequence = 0;
    std::string identity_key;
};

// A slot the worker let go of: built with no room in the full ready queue,
// or refused by the GPU memory budget. Its compile journal still holds the
// revision as done, so the publication pump re-arms the section: it is
// meshed and built again instead of staying missing. `over_budget`: the
// budget refused it, so it waits for room in the budget.
struct SceneResidencyDroppedReady {
    std::string palette_identity_key;
    std::uint64_t palette_sequence_id = 0;
    bool over_budget = false;
};

struct SceneResidencyDrain {
    std::vector<SceneResidencyReady> ready;
    std::vector<SceneResidencyDroppedReady> dropped;
    std::string error;
};

enum class SceneResidencySubmittedBatchState {
    Pending,
    Ready,
    Failed,
};

// Operational queue counts; no ready-item or payload scans.
struct SceneResidencyCounts {
    std::uint64_t pending_count = 0;
    // Submitted batches, including built ones not yet retired.
    std::uint64_t in_flight_count = 0;
    // Built, waiting for the publication worker.
    std::uint64_t ready_count = 0;
    // Since start: built and handed to publication.
    std::uint64_t completed_count = 0;
    std::uint64_t dropped_count = 0;
    std::uint64_t enqueued_count = 0;
    std::uint64_t coalesced_count = 0;
    std::uint64_t budget_rejected_count = 0;
    std::uint64_t stale_discard_count = 0;
    std::uint64_t batch_count = 0;
    std::uint64_t batch_total_slots = 0;
    std::uint64_t last_batch_size = 0;
    std::uint64_t max_observed_batch_size = 0;
    std::uint64_t last_batch_micros = 0;
    std::uint64_t max_batch_micros = 0;
    // Since start: microseconds batches took to prepare and submit, and the
    // worker waited with nothing pending, with the ready queue full, and
    // with work pending but the batches in flight using every slot or all
    // their cost.
    std::uint64_t batch_total_micros = 0;
    std::uint64_t idle_wait_micros = 0;
    std::uint64_t ready_wait_micros = 0;
    std::uint64_t slot_wait_micros = 0;
    std::uint64_t pending_primitive_count = 0;
    std::uint64_t pending_vertex_upload_bytes = 0;
    bool budget_limited = false;
    std::uint64_t budget_limited_count = 0;
    std::uint64_t forced_oversized_batch_count = 0;
    bool has_error = false;
};

using SceneResidencySubmitBatchFn =
    std::uint64_t (*)(
        void* user,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots);
using SceneResidencyPollSubmittedBatchFn =
    SceneResidencySubmittedBatchState (*)(
        void* user,
        std::uint64_t batch_id,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
        std::vector<std::uint64_t>& build_micros,
        std::string& error);
using SceneResidencyRetireSubmittedBatchFn =
    void (*)(void* user, std::uint64_t batch_id);
// Blocks until the submitted batch finishes on the GPU or timeout_ns passes.
using SceneResidencyWaitSubmittedBatchFn =
    void (*)(void* user, std::uint64_t batch_id, std::uint64_t timeout_ns);
using SceneResidencyDestroyFn =
    void (*)(void* user, renderer::scene::NativeSectionProxySlot& slot);
using SceneResidencyTerminalBlockedFn = bool (*)(void* user);
#if defined(NATIVE_RENDERER_TESTING)
using SceneResidencyBatchExtractedTestFn = void (*)(void* user);
#endif

struct SceneResidencyContext {
    void* user = nullptr;
    SceneResidencySubmitBatchFn submit_batch = nullptr;
    SceneResidencyPollSubmittedBatchFn poll_submitted_batch = nullptr;
    SceneResidencyRetireSubmittedBatchFn retire_submitted_batch = nullptr;
    SceneResidencyWaitSubmittedBatchFn wait_submitted_batch = nullptr;
    SceneResidencyDestroyFn destroy = nullptr;
    std::size_t max_batch_size = 1;
    std::size_t max_in_flight_batches = 1;
    std::size_t max_in_flight_slots = 1;
    std::uint64_t max_batch_primitive_count = 0;
    std::uint64_t max_batch_vertex_upload_bytes = 0;
    std::uint64_t max_in_flight_primitive_count = 0;
    std::uint64_t max_in_flight_vertex_upload_bytes = 0;
    SceneResidencyTerminalBlockedFn terminal_blocked = nullptr;
#if defined(NATIVE_RENDERER_TESTING)
    SceneResidencyBatchExtractedTestFn batch_extracted_for_test = nullptr;
#endif
    // Ready proxy payloads own CPU geometry until the publication pump claims
    // them. Keep that transient ownership bounded independently of the GPU
    // in-flight budget so a large vanilla render distance cannot become an
    // unbounded native allocation queue.
    std::size_t max_ready_slots = 1536;
    // Builds spread evenly over the frames, as a frame's share of them shows in
    // its time: a batch every batch_interval_micros, the backlog's
    // 1/batch_backlog_share, from smallest_batch_size up to max_batch_size. So
    // chunks that arrive in ticks do not spike a frame, and a burst still clears
    // in about batch_backlog_share intervals. 0 share: every batch
    // max_batch_size, as soon as it can start.
    std::size_t batch_backlog_share = 0;
    std::size_t smallest_batch_size = 1;
    std::uint64_t batch_interval_micros = 0;
};

class SceneResidencyWorker {
public:
    SceneResidencyWorker() = default;
    SceneResidencyWorker(const SceneResidencyWorker&) = delete;
    SceneResidencyWorker& operator=(const SceneResidencyWorker&) = delete;
    ~SceneResidencyWorker();

    void start(SceneResidencyContext context);
    void stop();
    void clear();
    void reset_counters();
    void enqueue(SceneResidencyCandidate candidate);
    void enqueue_many(std::vector<SceneResidencyCandidate> candidates);
    bool remove(std::string_view section_key);
    bool remove_identity(std::string_view identity_key);
    std::uint64_t remove_identities(const std::vector<std::string>& identity_keys);
    void update_camera(SceneResidencyCamera camera);
    // No frame shows the builds' cost (the world loader holds its screen): every
    // batch max_batch_size, as soon as it can start.
    void set_flat_out(bool flat_out);
    std::uint64_t poll_in_flight();
    std::uint64_t retire_ready_in_flight();
    SceneResidencyDrain drain_ready(std::size_t max_count = 0);
    // At most count current slots; 0 drains none but still hands over the
    // error and the dropped slots.
    SceneResidencyDrain drain_ready_window(std::size_t count);
    bool claim_ready(std::string_view identity_key, std::uint64_t sequence);
    // A publication pass claims or hands back every slot it drains before it
    // returns, so a slot still checked out when the next pass starts was lost
    // to a failed pass: its place in the ready queue comes back.
    void begin_ready_publication_pass();
    void requeue_ready_front(std::vector<SceneResidencyReady> ready);
    void requeue_ready_back(std::vector<SceneResidencyReady> ready);
    SceneResidencyCounts counts() const;

private:
    struct WorkItem {
        std::uint64_t sequence = 0;
        std::uint64_t build_micros = 0;
        std::string identity_key;
        SceneResidencyWorkCost cost{};
        renderer::scene::NativeSectionProxySlot slot;
    };

    struct InFlightBatch {
        std::uint64_t submitted_batch_id = 0;
        SceneResidencySubmittedBatchState state = SceneResidencySubmittedBatchState::Pending;
        std::string error;
        SceneResidencyWorkCost cost{};
        std::vector<WorkItem> items;
    };

    using ReadyQueue = std::deque<WorkItem>;

    static constexpr std::size_t kNoPending = static_cast<std::size_t>(-1);

    // The priority and cost of one pending item. pending_ranks_[i] describes
    // pending_[i], so choosing a batch scans these instead of the slots.
    struct PendingRank {
        std::uint64_t sequence = 0;
        SceneResidencyWorkCost cost{};
        renderer::seam::TerrainWorkRank terrain_work_rank{};
        int section_x = 0;
        int section_y = 0;
        int section_z = 0;
    };

    std::size_t max_in_flight_batches_locked() const;
    bool batch_interval_passed_locked() const;
    std::size_t max_in_flight_slots_locked() const;
    std::uint64_t oldest_submitted_batch_id_locked() const;
    SceneResidencyWorkCost cost_for_items(const std::vector<WorkItem>& items) const;
    bool pending_oversized_locked(const SceneResidencyWorkCost& cost) const;
    void push_pending_locked(WorkItem work);
    WorkItem take_pending_at_locked(std::size_t position);
    bool pending_before_locked(std::size_t lhs, std::size_t rhs) const;
    std::vector<std::size_t> pending_priority_order_locked(std::size_t count) const;
    std::size_t pending_head_locked();
    std::size_t in_flight_slot_count_locked() const;
    std::size_t ready_room_locked() const;
    // The wait counter for why the worker waits now: nothing pending, the
    // ready queue full, or neither.
    std::uint64_t& wait_counter_locked();
    SceneResidencyWorkCost in_flight_cost_locked() const;
    void note_budget_limited_locked(std::string_view reason);
    bool can_submit_async_batch_locked();
    std::vector<WorkItem> take_pending_batch_locked();
    bool push_ready_locked(WorkItem work, std::vector<WorkItem>& discarded);
    void drop_ready_locked(WorkItem work, std::vector<WorkItem>& discarded);
    void requeue_ready(std::vector<SceneResidencyReady> ready, bool front);
    SceneResidencyDrain drain_ready_locked(std::size_t max_count, bool unlimited);
    void record_batch_metrics_locked(
        std::size_t batch_size,
        std::uint64_t batch_micros);
    void publish_ready_batch_locked(InFlightBatch& batch, std::vector<WorkItem>& stale_slots);
    void worker_main();
    void wait_for_submitted_batch(std::uint64_t batch_id);
    void submit_async_batch(
        std::vector<WorkItem> batch,
        std::uint64_t batch_clear_epoch);
    void defer_async_batch(
        std::vector<WorkItem> batch,
        std::uint64_t batch_clear_epoch);
    void reject_over_budget(std::vector<WorkItem>& batch);
    void destroy_slot(renderer::scene::NativeSectionProxySlot& slot) const;
    bool terminal_blocked() const;

    mutable std::mutex mutex_;
    std::mutex callback_mutex_;
    std::condition_variable cv_;
    std::thread worker_;
    SceneResidencyContext context_{};
    // Unordered: the batch is chosen by priority when it is taken, and an
    // item leaves by swapping the last one into its place.
    std::vector<WorkItem> pending_;
    std::vector<PendingRank> pending_ranks_;
    std::unordered_map<std::string, std::size_t> pending_position_by_key_;
    SceneResidencyWorkCost pending_cost_{};
    std::uint64_t pending_oversized_count_ = 0;
    // Best terrain rank first; when full, a better item evicts the worst.
    ReadyQueue ready_;
    std::unordered_map<std::string, std::vector<std::size_t>> ready_index_by_key_;
    std::vector<InFlightBatch> submitted_;
    std::unordered_map<std::string, std::uint64_t> latest_sequence_by_key_;
    SceneResidencyCamera camera_{};
    bool stop_requested_ = false;
    bool started_ = false;
    std::uint64_t clear_epoch_ = 0;
    std::uint64_t next_sequence_ = 0;
    std::uint64_t enqueued_count_ = 0;
    std::uint64_t coalesced_count_ = 0;
    std::uint64_t completed_count_ = 0;
    std::uint64_t budget_rejected_count_ = 0;
    std::uint64_t stale_discard_count_ = 0;
    std::vector<SceneResidencyDroppedReady> dropped_ready_;
    // After a batch was rejected for lack of GPU memory, batches stay at
    // kPressureBatchSize until kPressureRecoveryBatches have been submitted:
    // the pool's staging and scratch grow with the batch, so smaller batches
    // may still fit where a large one did not.
    std::size_t pressure_batches_left_ = 0;
    bool flat_out_ = false;
    // When the next batch may start, with batch_interval_micros.
    std::chrono::steady_clock::time_point next_batch_at_{};
    // Drained ready slots the pump has not yet claimed or handed back.
    std::size_t checked_out_ready_count_ = 0;
    std::uint64_t polling_slot_count_ = 0;
    SceneResidencyWorkCost polling_cost_{};
    std::uint64_t batch_count_ = 0;
    std::uint64_t batch_total_slots_ = 0;
    std::uint64_t last_batch_size_ = 0;
    std::uint64_t max_observed_batch_size_ = 0;
    std::uint64_t last_batch_micros_ = 0;
    std::uint64_t max_batch_micros_ = 0;
    std::uint64_t batch_total_micros_ = 0;
    std::uint64_t idle_wait_micros_ = 0;
    std::uint64_t ready_wait_micros_ = 0;
    std::uint64_t slot_wait_micros_ = 0;
    std::uint64_t budget_limited_count_ = 0;
    std::uint64_t forced_oversized_batch_count_ = 0;
    bool budget_limited_active_ = false;
    std::string budget_limit_reason_;
    std::string error_;
};

}  // namespace renderer::scene_async

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_WORKER_H
