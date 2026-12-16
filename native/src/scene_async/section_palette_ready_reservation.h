#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>

namespace renderer::scene_async {

struct SectionPaletteReadyReservationState {
    mutable std::mutex mutex;
    std::condition_variable capacity_cv;
    std::uint64_t epoch = 1;
    std::uint64_t reserved_count = 0;
    std::uint64_t reserved_primitive_count = 0;
    std::uint64_t reserved_payload_byte_count = 0;
};

class SectionPaletteReadyQueue;

// One move-only charge for a detached payload; only the state is shared.
class SectionPaletteReadyReservation {
public:
    SectionPaletteReadyReservation() noexcept = default;
    SectionPaletteReadyReservation(const SectionPaletteReadyReservation&) = delete;
    SectionPaletteReadyReservation& operator=(const SectionPaletteReadyReservation&) = delete;
    SectionPaletteReadyReservation(SectionPaletteReadyReservation&& other) noexcept;
    SectionPaletteReadyReservation& operator=(SectionPaletteReadyReservation&& other) noexcept;
    ~SectionPaletteReadyReservation() noexcept;
    bool active() const noexcept { return active_; }

private:
    friend class SectionPaletteReadyQueue;
    SectionPaletteReadyReservation(
        std::shared_ptr<SectionPaletteReadyReservationState> state,
        std::uint64_t epoch,
        std::uint64_t primitive_count,
        std::uint64_t payload_byte_count) noexcept;
    bool active_for_locked(
        const std::shared_ptr<SectionPaletteReadyReservationState>& owner) const noexcept;
    bool release_locked(
        const std::shared_ptr<SectionPaletteReadyReservationState>& owner) noexcept;
    bool activation_fits_locked() const noexcept;
    void activate_locked() noexcept;
    void release_from_destructor() noexcept;
    void move_from(SectionPaletteReadyReservation&& other) noexcept;

    std::shared_ptr<SectionPaletteReadyReservationState> state_;
    std::uint64_t epoch_ = 0;
    std::uint64_t primitive_count_ = 0;
    std::uint64_t payload_byte_count_ = 0;
    bool active_ = false;
};

}  // namespace renderer::scene_async
