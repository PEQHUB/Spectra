#include "scene_async/section_palette_ready_queue.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace renderer::scene_async {
namespace {
struct ReadyTotals {
    std::uint64_t count = 0;
    std::uint64_t primitives = 0;
    std::uint64_t payload_bytes = 0;
};
std::uint64_t saturating_add(std::uint64_t left, std::uint64_t right) noexcept {
    return right > std::numeric_limits<std::uint64_t>::max() - left
        ? std::numeric_limits<std::uint64_t>::max() : left + right;
}
bool totals_decreased(const ReadyTotals& before, const ReadyTotals& after) noexcept {
    return after.count < before.count || after.primitives < before.primitives
        || after.payload_bytes < before.payload_bytes;
}
}  // namespace

bool SectionPaletteReadyQueue::requeue_front(std::deque<SectionPaletteReadyAdmission> admissions) {
    return requeue_impl(std::move(admissions), true);
}
bool SectionPaletteReadyQueue::requeue_back(std::deque<SectionPaletteReadyAdmission> admissions) {
    return requeue_impl(std::move(admissions), false);
}
bool SectionPaletteReadyQueue::requeue_impl(
    std::deque<SectionPaletteReadyAdmission> admissions,
    const bool front) {
    if (admissions.empty()) return false;
    bool capacity_freed = false;
    while (!admissions.empty()) {
        SectionPaletteReadyAdmission admission;
        if (front) {
            admission = std::move(admissions.back());
            admissions.pop_back();
        } else {
            admission = std::move(admissions.front());
            admissions.pop_front();
        }
        // Reject foreign ownership before locking this state. Unwinding releases
        // the origin without nesting two queue-state mutexes.
        if (admission.reservation.active_
            && admission.reservation.state_.get() != reservation_state_.get())
            throw std::invalid_argument("palette-ready-requeue-foreign-reservation");
        bool discard = false;
        bool item_capacity_freed = false;
        {
            std::unique_lock<std::mutex> lock(reservation_state_->mutex);
            const auto totals_locked = [this]() noexcept {
                return ReadyTotals{
                    saturating_add(ready_.size(), reservation_state_->reserved_count),
                    saturating_add(ready_primitive_count_, reservation_state_->reserved_primitive_count),
                    saturating_add(ready_payload_byte_count_, reservation_state_->reserved_payload_byte_count)};
            };
            const ReadyTotals before = totals_locked();
            if (admission.reservation.active_
                && admission.reservation.epoch_ != reservation_state_->epoch) {
                (void)admission.reservation.release_locked(reservation_state_);
                discard = true;
            } else if (admission.section_key.empty() || admission.identity_key.empty()) {
                if (admission.reservation.active_)
                    item_capacity_freed = admission.reservation.release_locked(reservation_state_);
                discard = true;
            } else if (stop_requested_) {
                if (admission.reservation.active_) {
                    item_capacity_freed = admission.reservation.release_locked(reservation_state_);
                    discard = true;
                } else {
                    throw std::runtime_error("palette-ready-requeue-after-stop");
                }
            }
            if (!discard) {
                const auto existing = ready_by_identity_.find(admission.identity_key);
                if (existing != ready_by_identity_.end()
                    && admission_newer(*existing->second, admission)) {
                    if (admission.reservation.active_)
                        item_capacity_freed = admission.reservation.release_locked(reservation_state_);
                    discard = true;
                }
            }
            if (!discard) {
                // Reserved return transfers the charge under this lock. An
                // unreserved admission must fit immediately or fail explicitly.
                if (admission.reservation.active_)
                    (void)admission.reservation.release_locked(reservation_state_);
                const auto existing = ready_by_identity_.find(admission.identity_key);
                if (!capacity_allows_locked(admission, existing))
                    throw std::length_error("palette-ready-requeue-capacity-exhausted");
                if (existing != ready_by_identity_.end()) erase_ready_ref(existing);
                ReadyList::iterator inserted;
                if (front) {
                    ready_.push_front(std::move(admission));
                    inserted = ready_.begin();
                } else {
                    inserted = insert_deferred_ready_locked(std::move(admission));
                }
                add_ready_accounting_locked(*inserted);
                ready_by_identity_[inserted->identity_key] = inserted;
            }
            const ReadyTotals after = totals_locked();
            if (item_capacity_freed || totals_decreased(before, after)) {
                capacity_freed = true;
                reservation_state_->capacity_cv.notify_all();
            }
        }
        // Admission destruction is outside the state lock, including throws.
    }
    return capacity_freed;
}
}  // namespace renderer::scene_async
