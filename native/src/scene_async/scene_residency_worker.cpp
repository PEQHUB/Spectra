#include "scene_residency_worker.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include "scene_residency_queue_index.h"
#include "../device/gpu_allocator.h"
#include "../diag/thread_cpu.h"

namespace renderer::scene_async {

namespace {

constexpr std::size_t kDefaultMaxBatchSize = 1;
// Bounds a wait on the GPU, so stop, new work and freed ready room are still
// seen while batches are in flight.
constexpr auto kSubmittedBatchWait = std::chrono::milliseconds(1);
constexpr std::size_t kPressureBatchSize = 8;
constexpr std::size_t kPressureRecoveryBatches = 64;

std::string work_identity_key(const renderer::scene::NativeSectionProxySlot& slot) {
    if (slot.dimension.empty()) {
        return slot.section_key;
    }
    return slot.dimension + "|" + slot.section_key;
}

double pending_distance_squared(
    const int section_x,
    const int section_y,
    const int section_z,
    const SceneResidencyCamera& camera) {
    const double dx = static_cast<double>(section_x * 16 + 8) - camera.x;
    const double dy = static_cast<double>(section_y * 16 + 8) - camera.y;
    const double dz = static_cast<double>(section_z * 16 + 8) - camera.z;
    return dx * dx + dy * dy + dz * dz;
}

int compare_slot_terrain_rank(
    const renderer::scene::NativeSectionProxySlot& left,
    const renderer::scene::NativeSectionProxySlot& right) {
    return renderer::seam::compare_terrain_work_rank(
        left.terrain_work_rank,
        right.terrain_work_rank);
}

// Room for one more element, grown geometrically: reserve() alone allocates
// exactly what it is asked for, which would reallocate on every push.
template <typename Values>
void reserve_one_more(Values& values) {
    if (values.size() == values.capacity()) {
        values.reserve(std::max<std::size_t>(16, values.capacity() * 2));
    }
}

void add_cost(SceneResidencyWorkCost& total, const SceneResidencyWorkCost& cost) {
    total.slot_count += cost.slot_count;
    total.primitive_count += cost.primitive_count;
    total.vertex_upload_bytes += cost.vertex_upload_bytes;
}

void subtract_cost(SceneResidencyWorkCost& total, const SceneResidencyWorkCost& cost) {
    total.slot_count =
        total.slot_count >= cost.slot_count ? total.slot_count - cost.slot_count : 0;
    total.primitive_count = total.primitive_count >= cost.primitive_count
        ? total.primitive_count - cost.primitive_count
        : 0;
    total.vertex_upload_bytes = total.vertex_upload_bytes >= cost.vertex_upload_bytes
        ? total.vertex_upload_bytes - cost.vertex_upload_bytes
        : 0;
}

bool cost_fits(
    const SceneResidencyWorkCost& current,
    const SceneResidencyWorkCost& next,
    std::uint64_t primitive_budget,
    std::uint64_t vertex_upload_byte_budget) {
    const bool primitive_fits = primitive_budget == 0
        || (current.primitive_count <= primitive_budget
            && next.primitive_count <= primitive_budget - current.primitive_count);
    const bool upload_fits = vertex_upload_byte_budget == 0
        || (current.vertex_upload_bytes <= vertex_upload_byte_budget
            && next.vertex_upload_bytes
                <= vertex_upload_byte_budget - current.vertex_upload_bytes);
    return primitive_fits && upload_fits;
}

bool has_cost_budget(
    std::uint64_t primitive_budget,
    std::uint64_t vertex_upload_byte_budget) {
    return primitive_budget != 0 || vertex_upload_byte_budget != 0;
}

void validate_context(const SceneResidencyContext& context) {
    const bool has_async_builder =
        context.submit_batch != nullptr
        && context.poll_submitted_batch != nullptr
        && context.retire_submitted_batch != nullptr
        && context.wait_submitted_batch != nullptr;
    if (!has_async_builder || context.destroy == nullptr) {
        throw std::invalid_argument("SceneResidencyWorker requires submit, poll, retire, wait and destroy callbacks");
    }
}

}  // namespace

SceneResidencyWorkCost estimate_scene_residency_work_cost(
    const renderer::scene::NativeSectionProxySlot& slot) {
    const std::uint64_t quad_count =
        slot.quad_count <= 0 ? 0 : static_cast<std::uint64_t>(slot.quad_count);
    SceneResidencyWorkCost cost{};
    cost.slot_count = 1;
    cost.primitive_count = quad_count * 2;
    cost.vertex_upload_bytes = quad_count * 18 * sizeof(float);
    return cost;
}

SceneResidencyWorker::~SceneResidencyWorker() {
    stop();
}

void SceneResidencyWorker::start(SceneResidencyContext context) {
    validate_context(context);
    std::scoped_lock lock(mutex_);
    if (started_) {
        return;
    }
    context_ = context;
    if (context_.max_batch_size == 0) {
        context_.max_batch_size = kDefaultMaxBatchSize;
    }
    if (context_.max_ready_slots == 0) {
        context_.max_ready_slots = 1;
    }
    // The batch budget is known only now: recount the work it cannot hold.
    pending_oversized_count_ = 0;
    for (const PendingRank& rank : pending_ranks_) {
        if (pending_oversized_locked(rank.cost)) {
            ++pending_oversized_count_;
        }
    }
    stop_requested_ = false;
    worker_ = std::thread(&SceneResidencyWorker::worker_main, this);
    diag::name_thread(worker_, L"r2-residency");
    started_ = true;
}

void SceneResidencyWorker::stop() {
    {
        std::scoped_lock lock(mutex_);
        if (!started_) {
            return;
        }
        stop_requested_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    {
        std::scoped_lock lock(mutex_);
        started_ = false;
        stop_requested_ = false;
    }
}

void SceneResidencyWorker::destroy_slot(renderer::scene::NativeSectionProxySlot& slot) const {
    if (terminal_blocked()) {
        return;
    }
    if (context_.destroy != nullptr) {
        context_.destroy(context_.user, slot);
    }
}

bool SceneResidencyWorker::terminal_blocked() const {
    return context_.terminal_blocked != nullptr
        && context_.terminal_blocked(context_.user);
}

void SceneResidencyWorker::clear() {
    std::scoped_lock callback_lock(callback_mutex_);
    std::vector<WorkItem> pending;
    ReadyQueue ready;
    {
        std::scoped_lock lock(mutex_);
        ++clear_epoch_;
        pending.swap(pending_);
        pending_ranks_.clear();
        pending_position_by_key_.clear();
        pending_cost_ = {};
        pending_oversized_count_ = 0;
        ready.swap(ready_);
        ready_index_by_key_.clear();
        latest_sequence_by_key_.clear();
        dropped_ready_.clear();
        checked_out_ready_count_ = 0;
        budget_limited_active_ = false;
        error_.clear();
    }
    for (WorkItem& work : pending) {
        destroy_slot(work.slot);
    }
    for (WorkItem& work : ready) {
        destroy_slot(work.slot);
    }
    std::vector<InFlightBatch> submitted;
    {
        std::scoped_lock lock(mutex_);
        submitted.swap(submitted_);
        polling_slot_count_ = 0;
        polling_cost_ = {};
    }
    for (InFlightBatch& batch : submitted) {
        if (!terminal_blocked() && context_.retire_submitted_batch != nullptr) {
            context_.retire_submitted_batch(context_.user, batch.submitted_batch_id);
        }
        for (WorkItem& work : batch.items) {
            destroy_slot(work.slot);
        }
    }
    cv_.notify_one();
}

void SceneResidencyWorker::reset_counters() {
    std::scoped_lock lock(mutex_);
    camera_ = {};
    next_sequence_ = 0;
    enqueued_count_ = 0;
    coalesced_count_ = 0;
    completed_count_ = 0;
    stale_discard_count_ = 0;
    polling_slot_count_ = 0;
    polling_cost_ = {};
    batch_count_ = 0;
    batch_total_slots_ = 0;
    last_batch_size_ = 0;
    max_observed_batch_size_ = 0;
    last_batch_micros_ = 0;
    max_batch_micros_ = 0;
    batch_total_micros_ = 0;
    idle_wait_micros_ = 0;
    ready_wait_micros_ = 0;
    slot_wait_micros_ = 0;
    budget_limited_count_ = 0;
    forced_oversized_batch_count_ = 0;
    budget_limited_active_ = false;
    budget_limit_reason_.clear();
    error_.clear();
}

void SceneResidencyWorker::enqueue(SceneResidencyCandidate candidate) {
    std::vector<SceneResidencyCandidate> candidates;
    candidates.push_back(std::move(candidate));
    enqueue_many(std::move(candidates));
}

void SceneResidencyWorker::enqueue_many(std::vector<SceneResidencyCandidate> candidates) {
    if (candidates.empty()) {
        return;
    }
    std::vector<WorkItem> coalesced;
    {
        std::scoped_lock lock(mutex_);
        for (SceneResidencyCandidate& candidate : candidates) {
            WorkItem work{};
            work.sequence = ++next_sequence_;
            work.slot = std::move(candidate.slot);
            work.identity_key = work_identity_key(work.slot);
            work.cost = estimate_scene_residency_work_cost(work.slot);
            bool coalesced_identity = false;
            const auto pending_found = pending_position_by_key_.find(work.identity_key);
            if (pending_found != pending_position_by_key_.end()) {
                coalesced_identity = true;
                coalesced.push_back(take_pending_at_locked(pending_found->second));
            }
            std::vector<WorkItem> coalesced_ready =
                remove_scene_residency_queue_identity(
                    ready_,
                    ready_index_by_key_,
                    work.identity_key);
            if (!coalesced_ready.empty()) {
                coalesced_identity = true;
                for (WorkItem& ready_work : coalesced_ready) {
                    coalesced.push_back(std::move(ready_work));
                }
            }
            if (coalesced_identity) {
                ++coalesced_count_;
            }
            latest_sequence_by_key_[work.identity_key] = work.sequence;
            push_pending_locked(std::move(work));
            ++enqueued_count_;
        }
    }
    for (WorkItem& work : coalesced) {
        destroy_slot(work.slot);
    }
    cv_.notify_one();
}

bool SceneResidencyWorker::remove(std::string_view section_key) {
    return remove_identity(section_key);
}

bool SceneResidencyWorker::remove_identity(std::string_view identity_key) {
    return remove_identities(std::vector<std::string>{std::string(identity_key)}) > 0;
}

std::uint64_t SceneResidencyWorker::remove_identities(
    const std::vector<std::string>& identity_keys) {
    std::vector<WorkItem> removed;
    if (identity_keys.empty()) {
        return 0;
    }
    std::unordered_set<std::string> keys;
    keys.reserve(identity_keys.size());
    for (const std::string& key : identity_keys) {
        keys.insert(key);
    }
    std::unordered_set<std::string> touched_keys;
    touched_keys.reserve(keys.size());
    bool room_opened = false;
    {
        std::scoped_lock lock(mutex_);
        const bool was_full = ready_room_locked() == 0;
        for (const std::string& key : identity_keys) {
            const auto found = pending_position_by_key_.find(key);
            if (found != pending_position_by_key_.end()) {
                touched_keys.insert(key);
                removed.push_back(take_pending_at_locked(found->second));
            }
        }
        std::vector<WorkItem> removed_ready =
            remove_scene_residency_queue_identities(
                ready_,
                ready_index_by_key_,
                keys);
        for (WorkItem& work : removed_ready) {
            touched_keys.insert(work.identity_key);
            removed.push_back(std::move(work));
        }
        for (const InFlightBatch& batch : submitted_) {
            for (const WorkItem& work : batch.items) {
                if (keys.contains(work.identity_key)) {
                    touched_keys.insert(work.identity_key);
                }
            }
        }
        for (const std::string& key : keys) {
            const auto latest = latest_sequence_by_key_.find(key);
            if (latest != latest_sequence_by_key_.end()) {
                touched_keys.insert(key);
                latest_sequence_by_key_.erase(latest);
            }
        }
        if (!touched_keys.empty()) {
            coalesced_count_ += static_cast<std::uint64_t>(touched_keys.size());
        }
        room_opened = was_full && ready_room_locked() != 0;
    }
    for (WorkItem& work : removed) {
        destroy_slot(work.slot);
    }
    if (room_opened) {
        cv_.notify_one();
    }
    return static_cast<std::uint64_t>(touched_keys.size());
}

void SceneResidencyWorker::set_flat_out(const bool flat_out) {
    {
        std::scoped_lock lock(mutex_);
        flat_out_ = flat_out;
    }
    cv_.notify_all();
}

void SceneResidencyWorker::update_camera(SceneResidencyCamera camera) {
    std::scoped_lock lock(mutex_);
    camera_ = camera;
}

std::uint64_t SceneResidencyWorker::poll_in_flight() {
    if (terminal_blocked()) {
        return 0;
    }
    std::scoped_lock callback_lock(callback_mutex_);
    std::uint64_t transitioned_count = 0;
    std::vector<InFlightBatch> polling_batches;
    {
        std::scoped_lock lock(mutex_);
        for (auto it = submitted_.begin(); it != submitted_.end();) {
            if (it->state != SceneResidencySubmittedBatchState::Pending) {
                ++it;
                continue;
            }
            polling_slot_count_ += static_cast<std::uint64_t>(it->items.size());
            add_cost(polling_cost_, it->cost);
            polling_batches.push_back(std::move(*it));
            it = submitted_.erase(it);
        }
    }
    for (InFlightBatch& batch : polling_batches) {
        std::vector<renderer::scene::NativeSectionProxySlot*> slot_ptrs;
        std::vector<std::uint64_t> build_micros;
        std::string error;
        slot_ptrs.reserve(batch.items.size());
        for (WorkItem& work : batch.items) {
            slot_ptrs.push_back(&work.slot);
        }
        SceneResidencySubmittedBatchState next_state =
            SceneResidencySubmittedBatchState::Pending;
        try {
            next_state =
                context_.poll_submitted_batch(
                    context_.user,
                    batch.submitted_batch_id,
                    slot_ptrs,
                    build_micros,
                    error);
            if (next_state == SceneResidencySubmittedBatchState::Ready) {
                if (build_micros.size() != batch.items.size()) {
                    throw std::runtime_error(
                        "scene residency async poll returned the wrong result count");
                }
                for (std::size_t i = 0; i < batch.items.size(); ++i) {
                    batch.items[i].build_micros = build_micros[i];
                }
            }
        } catch (const std::exception& e) {
            batch.error = e.what();
            if (!terminal_blocked()) {
                next_state = SceneResidencySubmittedBatchState::Failed;
            }
        } catch (...) {
            batch.error = "scene residency async poll failed";
            if (!terminal_blocked()) {
                next_state = SceneResidencySubmittedBatchState::Failed;
            }
        }
        if (next_state != SceneResidencySubmittedBatchState::Pending) {
            batch.state = next_state;
            if (batch.error.empty()) {
                batch.error = std::move(error);
            }
            ++transitioned_count;
        }
    }
    {
        std::scoped_lock lock(mutex_);
        for (InFlightBatch& batch : polling_batches) {
            polling_slot_count_ -= static_cast<std::uint64_t>(batch.items.size());
            subtract_cost(polling_cost_, batch.cost);
            submitted_.push_back(std::move(batch));
        }
        if (terminal_blocked() && error_.empty()) {
            error_ = "scene-async-section-build-failed:terminal-device-block";
        }
    }
    return transitioned_count;
}

std::uint64_t SceneResidencyWorker::retire_ready_in_flight() {
    if (terminal_blocked()) {
        return 0;
    }
    std::scoped_lock callback_lock(callback_mutex_);
    std::vector<InFlightBatch> retiring;
    {
        std::scoped_lock lock(mutex_);
        for (auto it = submitted_.begin(); it != submitted_.end();) {
            if (it->state == SceneResidencySubmittedBatchState::Ready
                || it->state == SceneResidencySubmittedBatchState::Failed) {
                retiring.push_back(std::move(*it));
                it = submitted_.erase(it);
            } else {
                ++it;
            }
        }
    }

    std::vector<WorkItem> stale_slots;
    std::uint64_t retired_count = 0;
    for (InFlightBatch& batch : retiring) {
        try {
            if (context_.retire_submitted_batch != nullptr) {
                context_.retire_submitted_batch(context_.user, batch.submitted_batch_id);
            }
        } catch (const std::exception& e) {
            batch.state = SceneResidencySubmittedBatchState::Failed;
            batch.error = e.what();
        } catch (...) {
            batch.state = SceneResidencySubmittedBatchState::Failed;
            batch.error = "scene residency async retire failed";
        }

        if (batch.state == SceneResidencySubmittedBatchState::Ready) {
            std::scoped_lock lock(mutex_);
            publish_ready_batch_locked(batch, stale_slots);
        } else {
            {
                std::scoped_lock lock(mutex_);
                error_ = std::string("scene-async-section-build-failed:")
                    + (batch.error.empty() ? "async submitted batch failed" : batch.error);
            }
            for (WorkItem& work : batch.items) {
                stale_slots.push_back(std::move(work));
            }
        }
        ++retired_count;
    }
    for (WorkItem& work : stale_slots) {
        destroy_slot(work.slot);
    }
    if (retired_count > 0) {
        cv_.notify_one();
    }
    return retired_count;
}

SceneResidencyDrain SceneResidencyWorker::drain_ready(std::size_t max_count) {
    return drain_ready_locked(max_count, max_count == 0);
}

SceneResidencyDrain SceneResidencyWorker::drain_ready_window(const std::size_t count) {
    return drain_ready_locked(count, false);
}

SceneResidencyDrain SceneResidencyWorker::drain_ready_locked(
    const std::size_t max_count,
    const bool unlimited) {
    std::vector<WorkItem> ready;
    std::vector<WorkItem> stale;
    std::vector<SceneResidencyDroppedReady> dropped;
    std::string error;
    bool room_opened = false;
    {
        std::scoped_lock lock(mutex_);
        const bool was_full = ready_room_locked() == 0;
        error = std::move(error_);
        error_.clear();
        dropped.swap(dropped_ready_);
        std::size_t consumed_count = 0;
        while (consumed_count < ready_.size()
            && (unlimited || ready.size() < max_count)) {
            WorkItem work = std::move(ready_[consumed_count]);
            ++consumed_count;
            const auto latest = latest_sequence_by_key_.find(work.identity_key);
            if (latest != latest_sequence_by_key_.end() && latest->second == work.sequence) {
                ready.push_back(std::move(work));
                ++checked_out_ready_count_;
            } else {
                ++stale_discard_count_;
                stale.push_back(std::move(work));
            }
        }
        if (consumed_count > 0) {
            ready_.erase(
                ready_.begin(),
                ready_.begin() + static_cast<std::ptrdiff_t>(consumed_count));
            rebuild_scene_residency_queue_index(ready_, ready_index_by_key_);
        }
        room_opened = was_full && ready_room_locked() != 0;
    }
    for (WorkItem& work : stale) {
        destroy_slot(work.slot);
    }
    if (room_opened) {
        cv_.notify_one();
    }

    SceneResidencyDrain drain{};
    drain.error = std::move(error);
    drain.dropped = std::move(dropped);
    drain.ready.reserve(ready.size());
    for (WorkItem& work : ready) {
        drain.ready.push_back(
            SceneResidencyReady{
                std::move(work.slot),
                work.build_micros,
                work.sequence,
                std::move(work.identity_key)});
    }
    return drain;
}

void SceneResidencyWorker::begin_ready_publication_pass() {
    bool room_opened = false;
    {
        std::scoped_lock lock(mutex_);
        const bool was_full = ready_room_locked() == 0;
        checked_out_ready_count_ = 0;
        room_opened = was_full && ready_room_locked() != 0;
    }
    if (room_opened) {
        cv_.notify_one();
    }
}

bool SceneResidencyWorker::claim_ready(
    std::string_view identity_key,
    std::uint64_t sequence) {
    bool claimed = false;
    bool room_opened = false;
    {
        std::scoped_lock lock(mutex_);
        const bool was_full = ready_room_locked() == 0;
        if (checked_out_ready_count_ > 0) {
            --checked_out_ready_count_;
        }
        room_opened = was_full && ready_room_locked() != 0;
        const auto latest = latest_sequence_by_key_.find(std::string(identity_key));
        if (latest != latest_sequence_by_key_.end() && latest->second == sequence) {
            latest_sequence_by_key_.erase(latest);
            claimed = true;
        } else {
            ++stale_discard_count_;
        }
    }
    if (room_opened) {
        cv_.notify_one();
    }
    return claimed;
}

void SceneResidencyWorker::requeue_ready_front(std::vector<SceneResidencyReady> ready) {
    requeue_ready(std::move(ready), true);
}

void SceneResidencyWorker::requeue_ready_back(std::vector<SceneResidencyReady> ready) {
    requeue_ready(std::move(ready), false);
}

void SceneResidencyWorker::requeue_ready(
    std::vector<SceneResidencyReady> ready,
    const bool front) {
    if (ready.empty()) {
        return;
    }

    std::vector<WorkItem> stale;
    {
        std::scoped_lock lock(mutex_);
        checked_out_ready_count_ -= std::min(checked_out_ready_count_, ready.size());
        bool inserted_ready = false;
        auto requeue_one = [&](SceneResidencyReady& item) {
            WorkItem work{};
            work.sequence = item.sequence;
            work.build_micros = item.build_micros;
            work.identity_key = std::move(item.identity_key);
            work.slot = std::move(item.slot);
            work.cost = estimate_scene_residency_work_cost(work.slot);
            const auto latest = latest_sequence_by_key_.find(work.identity_key);
            if (latest == latest_sequence_by_key_.end()
                || latest->second != work.sequence) {
                ++stale_discard_count_;
                stale.push_back(std::move(work));
                return;
            }
            latest_sequence_by_key_[work.identity_key] = work.sequence;
            const std::string identity_key = work.identity_key;
            // Requeueing is still subject to the same hard transient budget.
            // Priority ordering is more important than preserving a stale
            // deque position when the queue is under pressure.
            const bool inserted = push_ready_locked(std::move(work), stale);
            if (inserted) {
                if (front) {
                    const auto inserted_it = std::find_if(
                        ready_.begin(),
                        ready_.end(),
                        [&identity_key](const WorkItem& candidate) {
                            return candidate.identity_key == identity_key;
                        });
                    if (inserted_it != ready_.end()) {
                        WorkItem reordered = std::move(*inserted_it);
                        ready_.erase(inserted_it);
                        ready_.push_front(std::move(reordered));
                    }
                }
                inserted_ready = true;
            }
        };
        if (front) {
            for (auto it = ready.rbegin(); it != ready.rend(); ++it) {
                requeue_one(*it);
            }
        } else {
            for (SceneResidencyReady& item : ready) {
                requeue_one(item);
            }
        }
        if (inserted_ready) {
            rebuild_scene_residency_queue_index(ready_, ready_index_by_key_);
        }
    }
    for (WorkItem& work : stale) {
        destroy_slot(work.slot);
    }
    cv_.notify_one();
}

SceneResidencyCounts SceneResidencyWorker::counts() const {
    std::scoped_lock lock(mutex_);
    SceneResidencyCounts counts{};
    counts.pending_count = pending_.size();
    counts.in_flight_count = in_flight_slot_count_locked();
    counts.ready_count = ready_.size();
    counts.completed_count = completed_count_;
    counts.dropped_count = dropped_ready_.size();
    counts.enqueued_count = enqueued_count_;
    counts.coalesced_count = coalesced_count_;
    counts.budget_rejected_count = budget_rejected_count_;
    counts.stale_discard_count = stale_discard_count_;
    counts.batch_count = batch_count_;
    counts.batch_total_slots = batch_total_slots_;
    counts.last_batch_size = last_batch_size_;
    counts.max_observed_batch_size = max_observed_batch_size_;
    counts.last_batch_micros = last_batch_micros_;
    counts.max_batch_micros = max_batch_micros_;
    counts.batch_total_micros = batch_total_micros_;
    counts.idle_wait_micros = idle_wait_micros_;
    counts.ready_wait_micros = ready_wait_micros_;
    counts.slot_wait_micros = slot_wait_micros_;
    counts.pending_primitive_count = pending_cost_.primitive_count;
    counts.pending_vertex_upload_bytes = pending_cost_.vertex_upload_bytes;
    counts.budget_limited = budget_limited_active_;
    counts.budget_limited_count = budget_limited_count_;
    counts.forced_oversized_batch_count = forced_oversized_batch_count_;
    counts.has_error = !error_.empty();
    return counts;
}

std::size_t SceneResidencyWorker::max_in_flight_batches_locked() const {
    return context_.max_in_flight_batches == 0 ? 1 : context_.max_in_flight_batches;
}

std::size_t SceneResidencyWorker::max_in_flight_slots_locked() const {
    const std::size_t configured =
        context_.max_in_flight_slots == 0 ? context_.max_batch_size : context_.max_in_flight_slots;
    return configured == 0 ? kDefaultMaxBatchSize : configured;
}

// The oldest batch still running on the GPU, or 0 when none is.
std::uint64_t SceneResidencyWorker::oldest_submitted_batch_id_locked() const {
    std::uint64_t oldest = 0;
    for (const InFlightBatch& batch : submitted_) {
        if (batch.state == SceneResidencySubmittedBatchState::Pending
            && (oldest == 0 || batch.submitted_batch_id < oldest)) {
            oldest = batch.submitted_batch_id;
        }
    }
    return oldest;
}

SceneResidencyWorkCost SceneResidencyWorker::cost_for_items(
    const std::vector<WorkItem>& items) const {
    SceneResidencyWorkCost total{};
    for (const WorkItem& item : items) {
        add_cost(total, item.cost);
    }
    return total;
}

bool SceneResidencyWorker::pending_oversized_locked(
    const SceneResidencyWorkCost& cost) const {
    return has_cost_budget(
               context_.max_batch_primitive_count,
               context_.max_batch_vertex_upload_bytes)
        && !cost_fits(
            SceneResidencyWorkCost{},
            cost,
            context_.max_batch_primitive_count,
            context_.max_batch_vertex_upload_bytes);
}

// Everything that can allocate runs before anything changes, so a throw
// leaves the queue and its counters as they were.
void SceneResidencyWorker::push_pending_locked(WorkItem work) {
    static_assert(std::is_nothrow_move_constructible_v<WorkItem>);
    reserve_one_more(pending_);
    reserve_one_more(pending_ranks_);
    pending_position_by_key_[work.identity_key] = pending_.size();
    PendingRank rank{};
    rank.sequence = work.sequence;
    rank.cost = work.cost;
    rank.terrain_work_rank = work.slot.terrain_work_rank;
    rank.section_x = work.slot.section_x;
    rank.section_y = work.slot.section_y;
    rank.section_z = work.slot.section_z;
    pending_ranks_.push_back(rank);
    pending_.push_back(std::move(work));
    add_cost(pending_cost_, rank.cost);
    if (pending_oversized_locked(rank.cost)) {
        ++pending_oversized_count_;
    }
}

// The last item moves into the hole, so taking any item costs O(1).
SceneResidencyWorker::WorkItem SceneResidencyWorker::take_pending_at_locked(
    const std::size_t position) {
    const PendingRank rank = pending_ranks_[position];
    subtract_cost(pending_cost_, rank.cost);
    if (pending_oversized_locked(rank.cost) && pending_oversized_count_ > 0) {
        --pending_oversized_count_;
    }
    WorkItem work = std::move(pending_[position]);
    pending_position_by_key_.erase(work.identity_key);
    const std::size_t last = pending_.size() - 1;
    if (position != last) {
        pending_[position] = std::move(pending_[last]);
        pending_ranks_[position] = pending_ranks_[last];
        pending_position_by_key_[pending_[position].identity_key] = position;
    }
    pending_.pop_back();
    pending_ranks_.pop_back();
    return work;
}

// The terrain rank first, then the camera distance and age.
bool SceneResidencyWorker::pending_before_locked(
    const std::size_t lhs,
    const std::size_t rhs) const {
    const PendingRank& left = pending_ranks_[lhs];
    const PendingRank& right = pending_ranks_[rhs];
    const int terrain_rank_compare = renderer::seam::compare_terrain_work_rank(
        left.terrain_work_rank,
        right.terrain_work_rank);
    if (terrain_rank_compare != 0) {
        return terrain_rank_compare < 0;
    }
    if (camera_.available) {
        const double left_distance = pending_distance_squared(
            left.section_x, left.section_y, left.section_z, camera_);
        const double right_distance = pending_distance_squared(
            right.section_x, right.section_y, right.section_z, camera_);
        if (left_distance != right_distance) {
            return left_distance < right_distance;
        }
    }
    return left.sequence < right.sequence;
}

// The first `count` pending positions in priority order.
std::vector<std::size_t> SceneResidencyWorker::pending_priority_order_locked(
    const std::size_t count) const {
    std::vector<std::size_t> order(pending_.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto ordered_end =
        order.begin() + static_cast<std::ptrdiff_t>(std::min(count, order.size()));
    std::partial_sort(
        order.begin(),
        ordered_end,
        order.end(),
        [this](const std::size_t lhs, const std::size_t rhs) {
            return pending_before_locked(lhs, rhs);
        });
    order.erase(ordered_end, order.end());
    return order;
}

std::size_t SceneResidencyWorker::in_flight_slot_count_locked() const {
    std::size_t slot_count = static_cast<std::size_t>(polling_slot_count_);
    for (const InFlightBatch& batch : submitted_) {
        slot_count += batch.items.size();
    }
    return slot_count;
}

// Each build in flight, each ready slot and each slot the pump holds keeps a
// place in the ready queue, so a finished build always finds room.
std::size_t SceneResidencyWorker::ready_room_locked() const {
    const std::size_t held = in_flight_slot_count_locked()
        + ready_.size() + checked_out_ready_count_;
    return held >= context_.max_ready_slots ? 0 : context_.max_ready_slots - held;
}

SceneResidencyWorkCost SceneResidencyWorker::in_flight_cost_locked() const {
    SceneResidencyWorkCost cost = polling_cost_;
    for (const InFlightBatch& batch : submitted_) {
        add_cost(cost, batch.cost);
    }
    return cost;
}

void SceneResidencyWorker::note_budget_limited_locked(std::string_view reason) {
    const std::string reason_text(reason);
    if (!budget_limited_active_ || budget_limit_reason_ != reason_text) {
        ++budget_limited_count_;
    }
    budget_limited_active_ = true;
    budget_limit_reason_ = reason_text;
}

// The position the next async batch starts with: the highest-priority item
// that fits an empty batch and the in-flight budget. With every in-flight
// slot taken, it answers without looking at the items.
std::size_t SceneResidencyWorker::pending_head_locked() {
    std::size_t head = kNoPending;
    const bool in_flight_slot_budget_full =
        submitted_.size() >= max_in_flight_batches_locked()
        || in_flight_slot_count_locked() >= max_in_flight_slots_locked();
    const auto note_blocked = [this, in_flight_slot_budget_full] {
        note_budget_limited_locked(
            pending_oversized_count_ != 0
                ? "scene-residency-oversized-batch-cost-budget"
                : (in_flight_slot_budget_full
                    ? "scene-residency-in-flight-slot-budget"
                    : "scene-residency-in-flight-cost-budget"));
    };
    if (in_flight_slot_budget_full) {
        note_blocked();
        return head;
    }
    const bool has_in_flight_budget = has_cost_budget(
        context_.max_in_flight_primitive_count,
        context_.max_in_flight_vertex_upload_bytes);
    const SceneResidencyWorkCost in_flight_cost =
        has_in_flight_budget ? in_flight_cost_locked() : SceneResidencyWorkCost{};
    const bool in_flight_cost_active = has_in_flight_budget
        && in_flight_cost.slot_count != 0;
    for (std::size_t position = 0; position < pending_ranks_.size(); ++position) {
        const PendingRank& rank = pending_ranks_[position];
        if (pending_oversized_locked(rank.cost)) {
            continue;
        }
        if (in_flight_cost_active
            && !cost_fits(
                in_flight_cost,
                rank.cost,
                context_.max_in_flight_primitive_count,
                context_.max_in_flight_vertex_upload_bytes)) {
            continue;
        }
        if (head == kNoPending || pending_before_locked(position, head)) {
            head = position;
        }
    }
    if (head == kNoPending) {
        note_blocked();
    }
    return head;
}

bool SceneResidencyWorker::batch_interval_passed_locked() const {
    return context_.batch_interval_micros == 0 || flat_out_
        || std::chrono::steady_clock::now() >= next_batch_at_;
}

bool SceneResidencyWorker::can_submit_async_batch_locked() {
    if (pending_.empty()) {
        return true;
    }
    if (ready_room_locked() == 0) {
        note_budget_limited_locked("scene-residency-ready-room");
        return false;
    }
    return pending_head_locked() != kNoPending;
}

std::vector<SceneResidencyWorker::WorkItem> SceneResidencyWorker::take_pending_batch_locked() {
    std::vector<WorkItem> batch;
    if (pending_.empty()) {
        return batch;
    }
    std::size_t max_batch_size =
        context_.max_batch_size == 0 ? kDefaultMaxBatchSize : context_.max_batch_size;
    if (context_.batch_backlog_share != 0 && !flat_out_) {
        max_batch_size = std::clamp(
            pending_.size() / context_.batch_backlog_share,
            std::min(context_.smallest_batch_size, max_batch_size),
            max_batch_size);
    }
    if (pressure_batches_left_ != 0) {
        max_batch_size = std::min(max_batch_size, kPressureBatchSize);
    }
    const bool has_in_flight_budget = has_cost_budget(
        context_.max_in_flight_primitive_count,
        context_.max_in_flight_vertex_upload_bytes);
    const std::size_t head = pending_head_locked();
    if (head == kNoPending) {
        return batch;
    }
    SceneResidencyWorkCost in_flight_cost = in_flight_cost_locked();
    max_batch_size = std::min(
        max_batch_size,
        max_in_flight_slots_locked() - in_flight_slot_count_locked());
    const std::size_t ready_room = ready_room_locked();
    if (ready_room == 0) {
        note_budget_limited_locked("scene-residency-ready-room");
        return batch;
    }
    max_batch_size = std::min(max_batch_size, ready_room);
    // The batch walks this order. A head past the best item means the best
    // one cannot start now, so it ends the batch right after the head.
    std::vector<std::size_t> order = pending_priority_order_locked(max_batch_size);
    if (head != kNoPending && order.front() != head) {
        order = {head, order.front()};
    }
    std::size_t batch_size = 0;
    SceneResidencyWorkCost batch_cost{};
    const bool has_batch_budget = has_cost_budget(
        context_.max_batch_primitive_count,
        context_.max_batch_vertex_upload_bytes);
    while (batch_size < max_batch_size && batch_size < order.size()) {
        const PendingRank& next = pending_ranks_[order[batch_size]];
        const bool first = batch_size == 0;
        const bool fits_batch = !has_batch_budget
            || cost_fits(
                batch_cost,
                next.cost,
                context_.max_batch_primitive_count,
                context_.max_batch_vertex_upload_bytes);
        const bool fits_in_flight = !has_in_flight_budget
            || cost_fits(
                in_flight_cost,
                next.cost,
                context_.max_in_flight_primitive_count,
                context_.max_in_flight_vertex_upload_bytes);
        if (!first && (!fits_batch || !fits_in_flight)) {
            note_budget_limited_locked(
                !fits_in_flight
                    ? "scene-residency-in-flight-cost-budget"
                    : (pending_oversized_locked(next.cost)
                        ? "scene-residency-oversized-batch-cost-budget"
                        : "scene-residency-batch-cost-budget"));
            break;
        }
        if (first && !fits_in_flight && in_flight_cost.slot_count != 0) {
            note_budget_limited_locked("scene-residency-in-flight-cost-budget");
            return batch;
        }
        if (first && !fits_batch) {
            note_budget_limited_locked("scene-residency-oversized-batch-cost-budget");
            return batch;
        }
        add_cost(batch_cost, next.cost);
        add_cost(in_flight_cost, next.cost);
        ++batch_size;
    }
    if (batch_size == 0) {
        return batch;
    }
    if (batch_size == pending_.size()) {
        budget_limited_active_ = false;
    }
    // Highest position first: moving the last item into a hole never moves
    // one this batch still has to take.
    std::vector<std::pair<std::size_t, std::size_t>> takes;
    takes.reserve(batch_size);
    for (std::size_t index = 0; index < batch_size; ++index) {
        takes.emplace_back(order[index], index);
    }
    std::sort(takes.begin(), takes.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first > rhs.first;
    });
    batch.resize(batch_size);
    for (const auto& [position, index] : takes) {
        batch[index] = take_pending_at_locked(position);
    }
    return batch;
}

void SceneResidencyWorker::record_batch_metrics_locked(
    std::size_t batch_size,
    std::uint64_t batch_micros) {
    ++batch_count_;
    batch_total_slots_ += static_cast<std::uint64_t>(batch_size);
    last_batch_size_ = static_cast<std::uint64_t>(batch_size);
    max_observed_batch_size_ = std::max(max_observed_batch_size_, last_batch_size_);
    last_batch_micros_ = batch_micros;
    max_batch_micros_ = std::max(max_batch_micros_, batch_micros);
    batch_total_micros_ += batch_micros;
}

std::uint64_t& SceneResidencyWorker::wait_counter_locked() {
    if (pending_.empty()) {
        return idle_wait_micros_;
    }
    return ready_room_locked() == 0 ? ready_wait_micros_ : slot_wait_micros_;
}

namespace {

std::uint64_t micros_since(const std::chrono::steady_clock::time_point started) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started)
            .count());
}

}  // namespace

bool SceneResidencyWorker::push_ready_locked(
    WorkItem work,
    std::vector<WorkItem>& discarded) {
    if (ready_.size() >= context_.max_ready_slots) {
        if (ready_.empty()) {
            drop_ready_locked(std::move(work), discarded);
            return false;
        }
        auto worst = std::prev(ready_.end());
        if (compare_slot_terrain_rank(work.slot, worst->slot) >= 0) {
            drop_ready_locked(std::move(work), discarded);
            return false;
        }
        drop_ready_locked(std::move(*worst), discarded);
        ready_.erase(worst);
    }

    const auto insert_at = std::find_if(
        ready_.begin(),
        ready_.end(),
        [&work](const WorkItem& ready) {
            return compare_slot_terrain_rank(work.slot, ready.slot) < 0;
        });
    ready_.insert(insert_at, std::move(work));
    return true;
}

// A current slot's sequence leaves the latest map with it, and the next drain
// hands its section to the pump to be meshed again. A stale slot is only
// discarded: its newer revision is already on its way and keeps its entry.
void SceneResidencyWorker::drop_ready_locked(
    WorkItem work,
    std::vector<WorkItem>& discarded) {
    const auto latest = latest_sequence_by_key_.find(work.identity_key);
    if (latest != latest_sequence_by_key_.end() && latest->second == work.sequence) {
        latest_sequence_by_key_.erase(latest);
        dropped_ready_.push_back(SceneResidencyDroppedReady{
            work.slot.palette_identity_key,
            work.slot.palette_sequence_id});
    }
    discarded.push_back(std::move(work));
}

void SceneResidencyWorker::publish_ready_batch_locked(
    InFlightBatch& batch,
    std::vector<WorkItem>& stale_slots) {
    bool published_ready = false;
    for (WorkItem& work : batch.items) {
        const auto latest = latest_sequence_by_key_.find(work.identity_key);
        const bool stale =
            latest == latest_sequence_by_key_.end()
            || latest->second != work.sequence;
        if (stale) {
            ++stale_discard_count_;
            stale_slots.push_back(std::move(work));
        } else {
            if (push_ready_locked(std::move(work), stale_slots)) {
                ++completed_count_;
                published_ready = true;
            }
        }
    }
    if (published_ready) {
        rebuild_scene_residency_queue_index(ready_, ready_index_by_key_);
    }
}

void SceneResidencyWorker::submit_async_batch(
    std::vector<WorkItem> batch,
    const std::uint64_t batch_clear_epoch) {
    const auto batch_started = std::chrono::steady_clock::now();
    const SceneResidencyWorkCost batch_cost = cost_for_items(batch);
    std::scoped_lock callback_lock(callback_mutex_);
    try {
        bool cancelled = false;
        {
            std::scoped_lock lock(mutex_);
            cancelled = batch_clear_epoch != clear_epoch_;
        }
        if (cancelled) {
            for (WorkItem& work : batch) {
                destroy_slot(work.slot);
            }
            return;
        }
        std::vector<renderer::scene::NativeSectionProxySlot*> slot_ptrs;
        slot_ptrs.reserve(batch.size());
        for (WorkItem& work : batch) {
            slot_ptrs.push_back(&work.slot);
        }
        {
            const std::uint64_t submitted_batch_id =
                context_.submit_batch(context_.user, slot_ptrs);
            if (submitted_batch_id == 0) {
                defer_async_batch(std::move(batch), batch_clear_epoch);
                return;
            }
            const std::uint64_t batch_micros = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - batch_started)
                    .count());
            std::scoped_lock lock(mutex_);
            record_batch_metrics_locked(batch.size(), batch_micros);
            if (pressure_batches_left_ != 0) {
                --pressure_batches_left_;
            }
            InFlightBatch submitted{};
            submitted.submitted_batch_id = submitted_batch_id;
            submitted.state = SceneResidencySubmittedBatchState::Pending;
            submitted.cost = batch_cost;
            submitted.items = std::move(batch);
            submitted_.push_back(std::move(submitted));
        }
    } catch (const renderer::device::GpuMemoryBudgetExhaustedError&) {
        {
            std::scoped_lock lock(mutex_);
            pressure_batches_left_ = kPressureRecoveryBatches;
        }
        reject_over_budget(batch);
    } catch (const std::exception& e) {
        for (WorkItem& work : batch) {
            destroy_slot(work.slot);
        }
        std::scoped_lock lock(mutex_);
        const std::uint64_t batch_micros = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - batch_started)
                .count());
        record_batch_metrics_locked(batch.size(), batch_micros);
        error_ = std::string("scene-async-section-build-failed:") + e.what();
    }
}

// Every GPU pool slot is still held by work the timeline has not passed.
// The batch goes back to pending, unless a clear or a newer revision
// replaced it, and the worker waits a bounded time before trying again.
void SceneResidencyWorker::defer_async_batch(
    std::vector<WorkItem> batch,
    const std::uint64_t batch_clear_epoch) {
    std::vector<WorkItem> replaced;
    {
        std::unique_lock lock(mutex_);
        for (WorkItem& work : batch) {
            if (batch_clear_epoch == clear_epoch_
                && !pending_position_by_key_.contains(work.identity_key)) {
                push_pending_locked(std::move(work));
            } else {
                replaced.push_back(std::move(work));
            }
        }
        cv_.wait_for(lock, kSubmittedBatchWait, [this] { return stop_requested_; });
    }
    for (WorkItem& work : replaced) {
        destroy_slot(work.slot);
    }
}

// Out of GPU budget: these sections stay non-resident (omitted and
// counted) and go back to the pump as dropped over budget; the renderer
// keeps tracing what is resident. This runs in a catch handler with
// nothing above it, so only the reservation may allocate: sections it
// has no room for stay omitted.
void SceneResidencyWorker::reject_over_budget(std::vector<WorkItem>& batch) {
    {
        std::scoped_lock lock(mutex_);
        budget_rejected_count_ += batch.size();
        try {
            dropped_ready_.reserve(dropped_ready_.size() + batch.size());
        } catch (const std::exception&) {
        }
        for (WorkItem& work : batch) {
            const auto latest = latest_sequence_by_key_.find(work.identity_key);
            if (latest != latest_sequence_by_key_.end()
                && latest->second == work.sequence
                && dropped_ready_.size() < dropped_ready_.capacity()) {
                latest_sequence_by_key_.erase(latest);
                dropped_ready_.push_back(SceneResidencyDroppedReady{
                    std::move(work.slot.palette_identity_key),
                    work.slot.palette_sequence_id,
                    true});
            }
        }
    }
    for (WorkItem& work : batch) {
        destroy_slot(work.slot);
    }
}

// Waits, unlocked, for a submitted batch to finish on the GPU. A failed wait
// holds on the condition variable for the same bound so the loop cannot
// spin; the poll that follows reports the batch, and device loss ends the
// loop through terminal_blocked().
void SceneResidencyWorker::wait_for_submitted_batch(const std::uint64_t batch_id) {
    try {
        context_.wait_submitted_batch(
            context_.user,
            batch_id,
            static_cast<std::uint64_t>(
                std::chrono::nanoseconds(kSubmittedBatchWait).count()));
        return;
    } catch (...) {
    }
    std::unique_lock lock(mutex_);
    cv_.wait_for(lock, kSubmittedBatchWait, [this] { return stop_requested_; });
}

void SceneResidencyWorker::worker_main() {
    while (true) {
        if (terminal_blocked()) {
            return;
        }
        std::vector<WorkItem> batch;
        std::uint64_t batch_clear_epoch = 0;
        std::uint64_t wait_batch_id = 0;
        std::uint64_t* waited = nullptr;
        poll_in_flight();
        retire_ready_in_flight();
        {
            std::unique_lock lock(mutex_);
            const auto has_work = [this] {
                return stop_requested_
                    || (!pending_.empty() && batch_interval_passed_locked() && can_submit_async_batch_locked());
            };
            wait_batch_id = oldest_submitted_batch_id_locked();
            if (wait_batch_id == 0) {
                // Nothing on the GPU. New work, stop and every call that
                // frees room in a full ready queue notify.
                std::uint64_t& counter = wait_counter_locked();
                const auto waiting = std::chrono::steady_clock::now();
                if (!pending_.empty() && !batch_interval_passed_locked()) {
                    cv_.wait_until(lock, next_batch_at_, has_work);
                } else {
                    cv_.wait(lock, has_work);
                }
                counter += micros_since(waiting);
            }
            if (stop_requested_) {
                return;
            }
            if (terminal_blocked()) {
                return;
            }
            if (!pending_.empty() && batch_interval_passed_locked() && can_submit_async_batch_locked()) {
                batch = take_pending_batch_locked();
                batch_clear_epoch = clear_epoch_;
                if (!batch.empty() && context_.batch_interval_micros != 0) {
                    next_batch_at_ = std::chrono::steady_clock::now()
                        + std::chrono::microseconds(context_.batch_interval_micros);
                }
            }
            if (batch.empty()) {
                waited = &wait_counter_locked();
            }
        }

        if (batch.empty()) {
            if (wait_batch_id != 0) {
                const auto waiting = std::chrono::steady_clock::now();
                wait_for_submitted_batch(wait_batch_id);
                std::scoped_lock lock(mutex_);
                *waited += micros_since(waiting);
            }
            continue;
        }
#if defined(NATIVE_RENDERER_TESTING)
        if (context_.batch_extracted_for_test != nullptr) {
            context_.batch_extracted_for_test(context_.user);
        }
#endif
        if (terminal_blocked()) {
            std::scoped_lock lock(mutex_);
            if (batch_clear_epoch == clear_epoch_) {
                for (WorkItem& work : batch) {
                    // A newer revision enqueued meanwhile replaces this one.
                    if (!pending_position_by_key_.contains(work.identity_key)) {
                        push_pending_locked(std::move(work));
                    }
                }
            }
            return;
        }
        submit_async_batch(std::move(batch), batch_clear_epoch);
    }
}

}  // namespace renderer::scene_async
