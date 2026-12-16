#include "scene_async/section_palette_ready_reservation.h"

#include <limits>
#include <utility>

namespace renderer::scene_async {

SectionPaletteReadyReservation::SectionPaletteReadyReservation(
    std::shared_ptr<SectionPaletteReadyReservationState> state,
    const std::uint64_t epoch,
    const std::uint64_t primitive_count,
    const std::uint64_t payload_byte_count) noexcept
    : state_(std::move(state)), epoch_(epoch),
      primitive_count_(primitive_count), payload_byte_count_(payload_byte_count) {}

SectionPaletteReadyReservation::SectionPaletteReadyReservation(
    SectionPaletteReadyReservation&& other) noexcept {
    move_from(std::move(other));
}

SectionPaletteReadyReservation& SectionPaletteReadyReservation::operator=(
    SectionPaletteReadyReservation&& other) noexcept {
    if (this != &other) {
        release_from_destructor();
        move_from(std::move(other));
    }
    return *this;
}

SectionPaletteReadyReservation::~SectionPaletteReadyReservation() noexcept {
    release_from_destructor();
}

void SectionPaletteReadyReservation::move_from(
    SectionPaletteReadyReservation&& other) noexcept {
    state_ = std::move(other.state_);
    epoch_ = other.epoch_;
    primitive_count_ = other.primitive_count_;
    payload_byte_count_ = other.payload_byte_count_;
    active_ = other.active_;
    other.epoch_ = 0;
    other.active_ = false;
}

bool SectionPaletteReadyReservation::active_for_locked(
    const std::shared_ptr<SectionPaletteReadyReservationState>& owner) const noexcept {
    return active_ && state_ != nullptr && state_.get() == owner.get()
        && epoch_ == owner->epoch;
}

bool SectionPaletteReadyReservation::activation_fits_locked() const noexcept {
    if (active_ || state_ == nullptr || state_->epoch != epoch_
        || state_->reserved_count == std::numeric_limits<std::uint64_t>::max()
        || primitive_count_ > std::numeric_limits<std::uint64_t>::max()
            - state_->reserved_primitive_count
        || payload_byte_count_ > std::numeric_limits<std::uint64_t>::max()
            - state_->reserved_payload_byte_count) {
        return false;
    }
    return true;
}

void SectionPaletteReadyReservation::activate_locked() noexcept {
    // Queue preflights the additions before moving a payload under this lock.
    ++state_->reserved_count;
    state_->reserved_primitive_count += primitive_count_;
    state_->reserved_payload_byte_count += payload_byte_count_;
    active_ = true;
}

bool SectionPaletteReadyReservation::release_locked(
    const std::shared_ptr<SectionPaletteReadyReservationState>& owner) noexcept {
    if (!active_ || state_ == nullptr || state_.get() != owner.get()) return false;
    if (epoch_ != owner->epoch
        || owner->reserved_count == 0
        || owner->reserved_primitive_count < primitive_count_
        || owner->reserved_payload_byte_count < payload_byte_count_) {
        // A cleared epoch is invalid. Broken accounting remains capacity-limited.
        active_ = false;
        state_.reset();
        epoch_ = 0;
        return false;
    }
    --owner->reserved_count;
    owner->reserved_primitive_count -= primitive_count_;
    owner->reserved_payload_byte_count -= payload_byte_count_;
    active_ = false;
    state_.reset();
    epoch_ = 0;
    return true;
}

void SectionPaletteReadyReservation::release_from_destructor() noexcept {
    if (!active_ || state_ == nullptr) return;
    const auto state = state_;
    bool released = false;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        released = release_locked(state);
    }
    if (released) state->capacity_cv.notify_all();
}

}  // namespace renderer::scene_async
