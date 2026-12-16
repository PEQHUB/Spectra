#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include "scene/native_section_admission.h"
#include "scene_async/section_palette_ready_reservation.h"
#include "seam/terrain_work_rank.h"

namespace renderer::scene_async {

struct SectionPaletteReadyAdmission {
    renderer::scene::NativeSectionAdmission admission;
    std::string dimension;
    std::string section_key;
    std::string identity_key;
    std::uint64_t sequence_id = 0;
    std::uint64_t world_generation = 0;
    std::uint64_t journal_revision = 0;
    std::uint64_t resource_generation = 0;
    std::uint64_t section_generation = 0;
    renderer::seam::TerrainWorkRank terrain_work_rank{};
    std::uint64_t elapsed_micros = 0;
    std::uint64_t mesh_micros = 0;
    std::uint64_t geometry_micros = 0;
    SectionPaletteReadyReservation reservation;
};

struct SectionPaletteReadyQueueSnapshot {
    std::uint64_t ready_count = 0;
    std::uint64_t ready_total_count = 0;
    std::uint64_t ready_primitive_count = 0;
    std::uint64_t ready_payload_byte_count = 0;
    std::uint64_t detached_reserved_count = 0;
    std::uint64_t detached_reserved_primitive_count = 0;
    std::uint64_t detached_reserved_payload_byte_count = 0;
    std::uint64_t ready_count_capacity = 0;
    std::uint64_t ready_primitive_capacity = 0;
    std::uint64_t ready_payload_byte_capacity = 0;
    std::uint64_t capacity_wait_count = 0;
};

struct SectionPaletteReadyQueuePushResult {
    bool accepted = false;
    std::uint64_t ready_count = 0;
    std::uint64_t ready_total_count = 0;
};

class SectionPaletteReadyQueue {
public:
    static constexpr std::size_t kDefaultCountCapacity = 256;
    static constexpr std::uint64_t kDefaultPrimitiveCapacity = 2ull * 1024ull * 1024ull;
    static constexpr std::uint64_t kDefaultPayloadByteCapacity = 256ull * 1024ull * 1024ull;

    explicit SectionPaletteReadyQueue(
        std::size_t count_capacity = kDefaultCountCapacity,
        std::uint64_t primitive_capacity = kDefaultPrimitiveCapacity,
        std::uint64_t payload_byte_capacity = kDefaultPayloadByteCapacity);
    SectionPaletteReadyQueue(const SectionPaletteReadyQueue&) = delete;
    SectionPaletteReadyQueue& operator=(const SectionPaletteReadyQueue&) = delete;

    void reset_stop_requested();
    void request_stop();

    SectionPaletteReadyQueuePushResult push(SectionPaletteReadyAdmission admission, bool wait_for_capacity = true);
    std::deque<SectionPaletteReadyAdmission> drain(std::size_t max_count);
    bool release_reservation(SectionPaletteReadyReservation& reservation);
    bool requeue_front(std::deque<SectionPaletteReadyAdmission> admissions);
    bool requeue_back(std::deque<SectionPaletteReadyAdmission> admissions);
    bool remove_older(std::string_view identity_key, std::uint64_t sequence_id);
    bool remove_stale(std::string_view identity_key, std::uint64_t sequence_id);
    void clear();
    SectionPaletteReadyQueueSnapshot counts_snapshot() const;
    // Queued admissions that carry geometry.
    std::uint64_t surface_ready_count() const;

private:
    using ReadyList = std::list<SectionPaletteReadyAdmission>;
    using ReadyIndex = std::unordered_map<std::string, ReadyList::iterator>;

    SectionPaletteReadyQueueSnapshot snapshot_locked() const;
    ReadyList::iterator insert_ready_locked(SectionPaletteReadyAdmission admission);
    ReadyList::iterator insert_deferred_ready_locked(SectionPaletteReadyAdmission admission);
    void erase_ready_ref(ReadyIndex::iterator ref);
    void add_ready_accounting_locked(const SectionPaletteReadyAdmission& admission);
    void subtract_ready_accounting_locked(const SectionPaletteReadyAdmission& admission);
    bool capacity_allows_locked(
        const SectionPaletteReadyAdmission& admission,
        const ReadyIndex::const_iterator& existing) const;

    bool requeue_impl(std::deque<SectionPaletteReadyAdmission> admissions,
        bool front);
    static bool admission_newer(const SectionPaletteReadyAdmission& left,
        const SectionPaletteReadyAdmission& right) noexcept;
    static std::uint64_t admission_primitive_count(const SectionPaletteReadyAdmission& admission) noexcept;
    static std::uint64_t admission_payload_byte_count(const SectionPaletteReadyAdmission& admission) noexcept;

    // State outlives payload members and detached admissions.
    std::shared_ptr<SectionPaletteReadyReservationState> reservation_state_;
    // Best terrain rank first.
    ReadyList ready_;
    ReadyIndex ready_by_identity_;
    std::uint64_t ready_total_count_ = 0;
    std::uint64_t ready_primitive_count_ = 0;
    std::uint64_t ready_payload_byte_count_ = 0;
    std::uint64_t ready_surface_count_ = 0;
    std::uint64_t capacity_wait_count_ = 0;
    const std::size_t count_capacity_;
    const std::uint64_t primitive_capacity_;
    const std::uint64_t payload_byte_capacity_;
    bool stop_requested_ = false;
};

}  // namespace renderer::scene_async
