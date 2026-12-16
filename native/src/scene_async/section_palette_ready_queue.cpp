#include "scene_async/section_palette_ready_queue.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace renderer::scene_async {

static_assert(std::is_nothrow_move_assignable_v<SectionPaletteReadyAdmission>);

namespace {

bool ready_before(
    const SectionPaletteReadyAdmission& left,
    const SectionPaletteReadyAdmission& right) {
    const int rank_compare =
        renderer::seam::compare_terrain_work_rank(
            left.terrain_work_rank,
            right.terrain_work_rank);
    if (rank_compare != 0) {
        return rank_compare < 0;
    }
    return left.sequence_id < right.sequence_id;
}

std::uint64_t ready_primitive_count(const SectionPaletteReadyAdmission& admission) {
    return static_cast<std::uint64_t>(std::max(0, admission.admission.geometry.quad_count)) * 2u;
}

// Textures are in the generation's texture store, not the section.
std::uint64_t ready_payload_byte_count(const SectionPaletteReadyAdmission& admission) {
    return static_cast<std::uint64_t>(
        admission.admission.geometry.vertices.size() * sizeof(float)
        + admission.admission.geometry.materials.size() * sizeof(std::int32_t)
        + admission.admission.geometry.uvs.size() * sizeof(float)
        + admission.admission.geometry.texture_slots.size() * sizeof(std::uint32_t));
}

}  // namespace

std::uint64_t SectionPaletteReadyQueue::admission_primitive_count(
    const SectionPaletteReadyAdmission& admission) noexcept {
    return ready_primitive_count(admission);
}

std::uint64_t SectionPaletteReadyQueue::admission_payload_byte_count(
    const SectionPaletteReadyAdmission& admission) noexcept {
    return ready_payload_byte_count(admission);
}

bool SectionPaletteReadyQueue::admission_newer(
    const SectionPaletteReadyAdmission& left,
    const SectionPaletteReadyAdmission& right) noexcept {
    if (left.world_generation == 0 && left.journal_revision == 0
        && right.world_generation == 0 && right.journal_revision == 0) {
        return left.sequence_id > right.sequence_id;
    }
    if (left.world_generation != right.world_generation)
        return left.world_generation > right.world_generation;
    if (left.journal_revision != right.journal_revision)
        return left.journal_revision > right.journal_revision;
    return left.sequence_id > right.sequence_id;
}

SectionPaletteReadyQueue::SectionPaletteReadyQueue(
    const std::size_t count_capacity,
    const std::uint64_t primitive_capacity,
    const std::uint64_t payload_byte_capacity)
    : reservation_state_(std::make_shared<SectionPaletteReadyReservationState>()),
      count_capacity_(std::max<std::size_t>(1, count_capacity)),
      primitive_capacity_(primitive_capacity),
      payload_byte_capacity_(payload_byte_capacity) {}

void SectionPaletteReadyQueue::reset_stop_requested() {
    {
        std::lock_guard<std::mutex> lock(reservation_state_->mutex);
        stop_requested_ = false;
    }
    reservation_state_->capacity_cv.notify_all();
}

void SectionPaletteReadyQueue::request_stop() {
    {
        std::lock_guard<std::mutex> lock(reservation_state_->mutex);
        stop_requested_ = true;
    }
    reservation_state_->capacity_cv.notify_all();
}

void SectionPaletteReadyQueue::add_ready_accounting_locked(
    const SectionPaletteReadyAdmission& admission) {
    ready_primitive_count_ += ready_primitive_count(admission);
    ready_payload_byte_count_ += ready_payload_byte_count(admission);
    if (admission.admission.available) {
        ++ready_surface_count_;
    }
}

void SectionPaletteReadyQueue::subtract_ready_accounting_locked(
    const SectionPaletteReadyAdmission& admission) {
    const std::uint64_t primitive_count = ready_primitive_count(admission);
    const std::uint64_t payload_byte_count = ready_payload_byte_count(admission);
    ready_primitive_count_ = ready_primitive_count_ >= primitive_count
        ? ready_primitive_count_ - primitive_count
        : 0;
    ready_payload_byte_count_ = ready_payload_byte_count_ >= payload_byte_count
        ? ready_payload_byte_count_ - payload_byte_count
        : 0;
    if (admission.admission.available && ready_surface_count_ > 0) {
        --ready_surface_count_;
    }
}

bool SectionPaletteReadyQueue::capacity_allows_locked(
    const SectionPaletteReadyAdmission& admission,
    const ReadyIndex::const_iterator& existing) const {
    const bool replacing = existing != ready_by_identity_.end();
    const std::uint64_t old_primitive_count = replacing
        ? admission_primitive_count(*existing->second)
        : 0;
    const std::uint64_t old_payload_byte_count = replacing
        ? admission_payload_byte_count(*existing->second)
        : 0;
    const std::uint64_t queued_count = ready_.size();
    if (queued_count < (replacing ? 1u : 0u)
        || reservation_state_->reserved_count
            > std::numeric_limits<std::uint64_t>::max() - queued_count) return false;
    const std::uint64_t current_count = queued_count + reservation_state_->reserved_count;
    if (!replacing && current_count == std::numeric_limits<std::uint64_t>::max()) return false;
    const std::uint64_t next_count = current_count - (replacing ? 1u : 0u) + 1u;
    const auto checked_add = [](std::uint64_t left, std::uint64_t right,
                                std::uint64_t& result) noexcept {
        if (right > std::numeric_limits<std::uint64_t>::max() - left) return false;
        result = left + right;
        return true;
    };
    const std::uint64_t queued_primitives = ready_primitive_count_ >= old_primitive_count
        ? ready_primitive_count_ - old_primitive_count : 0;
    const std::uint64_t queued_bytes = ready_payload_byte_count_ >= old_payload_byte_count
        ? ready_payload_byte_count_ - old_payload_byte_count : 0;
    std::uint64_t primitive_base = 0, payload_base = 0;
    std::uint64_t next_primitive_count = 0, next_payload_byte_count = 0;
    if (!checked_add(queued_primitives, reservation_state_->reserved_primitive_count, primitive_base)
        || !checked_add(queued_bytes, reservation_state_->reserved_payload_byte_count, payload_base)
        || !checked_add(primitive_base, admission_primitive_count(admission), next_primitive_count)
        || !checked_add(payload_base, admission_payload_byte_count(admission), next_payload_byte_count))
        return false;
    return next_count <= count_capacity_
        && (primitive_capacity_ == 0
            || next_primitive_count <= primitive_capacity_
            || next_count == 1)
        && (payload_byte_capacity_ == 0
            || next_payload_byte_count <= payload_byte_capacity_
            // A single section must be allowed to make progress even when its
            // payload exceeds the aggregate queue budget. It is still bounded
            // to one admission, and publication remains the next gate.
            || next_count == 1);
}



SectionPaletteReadyQueueSnapshot SectionPaletteReadyQueue::snapshot_locked() const {
    SectionPaletteReadyQueueSnapshot snapshot{};
    snapshot.ready_count = static_cast<std::uint64_t>(ready_.size());
    snapshot.ready_total_count = ready_total_count_;
    snapshot.ready_primitive_count = ready_primitive_count_;
    snapshot.ready_payload_byte_count = ready_payload_byte_count_;
    snapshot.detached_reserved_count = reservation_state_->reserved_count;
    snapshot.detached_reserved_primitive_count = reservation_state_->reserved_primitive_count;
    snapshot.detached_reserved_payload_byte_count = reservation_state_->reserved_payload_byte_count;
    snapshot.ready_count_capacity = count_capacity_;
    snapshot.ready_primitive_capacity = primitive_capacity_;
    snapshot.ready_payload_byte_capacity = payload_byte_capacity_;
    snapshot.capacity_wait_count = capacity_wait_count_;
    return snapshot;
}

SectionPaletteReadyQueue::ReadyList::iterator
SectionPaletteReadyQueue::insert_ready_locked(SectionPaletteReadyAdmission admission) {
    const auto insert_at = std::find_if(
        ready_.begin(),
        ready_.end(),
        [&admission](const SectionPaletteReadyAdmission& ready) {
            return ready_before(admission, ready);
        });
    return ready_.insert(insert_at, std::move(admission));
}

SectionPaletteReadyQueue::ReadyList::iterator
SectionPaletteReadyQueue::insert_deferred_ready_locked(SectionPaletteReadyAdmission admission) {
    const auto insert_at = std::find_if(
        ready_.begin(),
        ready_.end(),
        [&admission](const SectionPaletteReadyAdmission& ready) {
            return renderer::seam::compare_terrain_work_rank(
                admission.terrain_work_rank,
                ready.terrain_work_rank) < 0;
        });
    return ready_.insert(insert_at, std::move(admission));
}

void SectionPaletteReadyQueue::erase_ready_ref(
    const ReadyIndex::iterator ref) {
    if (ref == ready_by_identity_.end()) {
        return;
    }
    subtract_ready_accounting_locked(*ref->second);
    ready_.erase(ref->second);
    ready_by_identity_.erase(ref);
    reservation_state_->capacity_cv.notify_all();
}


SectionPaletteReadyQueuePushResult SectionPaletteReadyQueue::push(
    SectionPaletteReadyAdmission admission, const bool wait_for_capacity) {
    // Live leases must return through requeue. Reject before taking our lock.
    if (admission.reservation.active()) return {};
    std::unique_lock<std::mutex> lock(reservation_state_->mutex);
    if (admission.section_key.empty() || admission.identity_key.empty()) {
        const auto snapshot = snapshot_locked();
        return {false, snapshot.ready_count, snapshot.ready_total_count};
    }
    const std::string identity_key = admission.identity_key;
    for (;;) {
        // Recheck after every wait: stop and clear can occur together.
        if (stop_requested_) {
            const auto snapshot = snapshot_locked();
            return {false, snapshot.ready_count, snapshot.ready_total_count};
        }
        const auto existing = ready_by_identity_.find(identity_key);
        if (existing != ready_by_identity_.end()
            && admission_newer(*existing->second, admission)) {
            const auto snapshot = snapshot_locked();
            return {false, snapshot.ready_count, snapshot.ready_total_count};
        }
        if (capacity_allows_locked(admission, existing)) break;
        if (!wait_for_capacity) {
            const auto snapshot = snapshot_locked();
            return {false, snapshot.ready_count, snapshot.ready_total_count};
        }
        ++capacity_wait_count_;
        reservation_state_->capacity_cv.wait(lock);
    }
    erase_ready_ref(ready_by_identity_.find(identity_key));
    ++ready_total_count_;
    auto inserted = insert_ready_locked(std::move(admission));
    add_ready_accounting_locked(*inserted);
    ready_by_identity_[identity_key] = inserted;
    const auto snapshot = snapshot_locked();
    return {true, snapshot.ready_count, snapshot.ready_total_count};
}

std::deque<SectionPaletteReadyAdmission> SectionPaletteReadyQueue::drain(
    const std::size_t max_count) {
    std::deque<SectionPaletteReadyAdmission> drained;
    if (max_count == 0) return drained;
    std::lock_guard<std::mutex> lock(reservation_state_->mutex);
    while (drained.size() < max_count && !ready_.empty()) {
        auto& queued = ready_.front();
        SectionPaletteReadyReservation reservation(reservation_state_,
            reservation_state_->epoch, admission_primitive_count(queued),
            admission_payload_byte_count(queued));
        if (!reservation.activation_fits_locked())
            throw std::overflow_error("palette-ready-reservation-accounting-overflow");
        // Prepare storage before the nothrow payload move; failures retain truth.
        drained.emplace_back();
        drained.back() = std::move(queued);
        drained.back().reservation = std::move(reservation);
        drained.back().reservation.activate_locked();
        subtract_ready_accounting_locked(drained.back());
        ready_by_identity_.erase(drained.back().identity_key);
        ready_.pop_front();
    }
    return drained;
}

bool SectionPaletteReadyQueue::release_reservation(
    SectionPaletteReadyReservation& reservation) {
    if (!reservation.active_ || reservation.state_.get() != reservation_state_.get()) return false;
    bool released;
    {
        std::lock_guard<std::mutex> lock(reservation_state_->mutex);
        released = reservation.release_locked(reservation_state_);
    }
    if (released) reservation_state_->capacity_cv.notify_all();
    return released;
}

void SectionPaletteReadyQueue::clear() {
    {
        std::lock_guard<std::mutex> lock(reservation_state_->mutex);
        if (reservation_state_->epoch == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("palette-ready-reservation-epoch-exhausted");
        ++reservation_state_->epoch;
        reservation_state_->reserved_count = 0;
        reservation_state_->reserved_primitive_count = 0;
        reservation_state_->reserved_payload_byte_count = 0;
        ready_.clear();
        ready_by_identity_.clear();
        ready_total_count_ = 0;
        ready_primitive_count_ = 0;
        ready_payload_byte_count_ = 0;
        ready_surface_count_ = 0;
        capacity_wait_count_ = 0;
    }
    reservation_state_->capacity_cv.notify_all();
}

SectionPaletteReadyQueueSnapshot SectionPaletteReadyQueue::counts_snapshot() const {
    std::lock_guard<std::mutex> lock(reservation_state_->mutex);
    return snapshot_locked();
}

std::uint64_t SectionPaletteReadyQueue::surface_ready_count() const {
    std::lock_guard<std::mutex> lock(reservation_state_->mutex);
    return ready_surface_count_;
}

}  // namespace renderer::scene_async
