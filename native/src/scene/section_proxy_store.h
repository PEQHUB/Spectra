#ifndef NATIVE_RENDERER_SCENE_SECTION_PROXY_STORE_H
#define NATIVE_RENDERER_SCENE_SECTION_PROXY_STORE_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "section_proxy_index.h"
#include "section_proxy_lifecycle.h"
#include "section_proxy_publication.h"
#include "section_residency_coverage.h"
#include "section_proxy_staging.h"
#include "section_store.h"

namespace renderer::scene {

// Active slots changed since the last committed publication: the listed
// indices, or every slot after a structural change.
struct SectionProxyRecordChanges {
    bool all = true;
    std::vector<std::size_t> indices;
};

class SectionProxyStore {
public:
    // The allocator whose section pool holds every active slot's GPU data;
    // its bytes and limit drive byte-pressure eviction.
    void configure_allocator(renderer::device::GpuAllocator* allocator) noexcept {
        allocator_ = allocator;
    }
    // Refreshes correctness pinning from the current camera cell. The camera
    // region is store-owned so incoming ready slots cannot preserve stale Java
    // scheduling flags after the player moves.
    bool configure_required_local_region(
        bool available,
        std::string dimension,
        int camera_section_x,
        int camera_section_y,
        int camera_section_z,
        int radius_chunks);

    const std::vector<NativeSectionProxySlot>& active_slots() const { return active_slots_; }
    std::vector<NativeSectionProxySlot>& active_slots() { return active_slots_; }

    const std::vector<NativeSectionProxySlot>& retired_slots() const { return retired_slots_; }
    std::vector<NativeSectionProxySlot>& retired_slots() { return retired_slots_; }

    const SectionProxyRecordChanges& record_changes() const noexcept { return record_changes_; }
    // A committed publication took the changes.
    void clear_record_changes();
    std::uint64_t generation() const { return generation_; }
    std::uint64_t access_generation() const { return access_generation_; }

    SectionProxyStoreIndex& index();
    void invalidate_index();

    void destroy_active(SectionProxySlotDestroyer destroy_slot);
    void destroy_retired(SectionProxySlotDestroyer destroy_slot);

    SectionProxyRetireResult retire_by_identity(
        std::string_view dimension,
        std::string_view section_key);
    int retire_all_on_world_change();

    SectionProxyStagingResult stage(std::vector<SectionProxyStagingRequest> requests);
    bool can_publish_ready(
        const NativeSectionProxySlot& slot,
        std::size_t capacity);
    SectionProxyPublicationResult publish_ready(
        std::vector<NativeSectionProxySlot> ready_slots,
        std::size_t capacity,
        SectionProxySlotDestroyer destroy_slot);
    SectionProxyPublicationResult publish_ready_borrowed(
        std::vector<NativeSectionProxySlot>& ready_slots, std::size_t capacity,
        SectionProxySlotDestroyer destroy_slot,
        std::vector<NativeSectionProxySlot>* deferred_destroy);
    // Evicts what residency pressure plans, as each publication does: with
    // every build refused by the budget, nothing publishes to run it.
    SectionProxyPublicationResult relieve_residency_pressure();

    // The ring around the camera that section claims stay within: an
    // eviction pulls it in to the ring inside the nearest column it evicted,
    // so evicted sections wait instead of coming straight back. Unlimited
    // until the first eviction and after a world or dimension change. Claims
    // read it without the scene mutex, so a cap holds before any victim is
    // re-armed.
    int residency_horizon_ring() const noexcept {
        return residency_horizon_ring_.load(std::memory_order_acquire);
    }
    // Widens the horizon by one ring while the active slots plus that ring
    // stay within the low watermarks; true when it changed.
    bool grow_residency_horizon();

private:
    void apply_required_local_rank(NativeSectionProxySlot& slot) const noexcept;
    SectionResidencyPinnedRegion pinned_region() const noexcept;
    SectionResidencyUsage residency_usage();

    void evict_under_pressure(SectionProxyPublicationResult& result);
    void note_publication_changes(const SectionProxyPublicationResult& result);
    void note_record_changed(std::size_t index);
    void note_all_records_changed();

    std::vector<NativeSectionProxySlot> active_slots_;
    std::vector<NativeSectionProxySlot> retired_slots_;
    SectionProxyRecordChanges record_changes_;
    std::vector<std::uint8_t> record_change_marks_;
    SectionProxyStoreIndex index_;
    bool index_valid_ = false;
    std::uint64_t next_handle_ = 1;
    std::uint64_t generation_ = 0;
    std::uint64_t access_generation_ = 0;
    renderer::device::GpuAllocator* allocator_ = nullptr;
    SectionResidencyCoveragePolicy coverage_policy_{};
    bool coverage_pressure_active_ = false;
    std::size_t slot_capacity_ = 0;
    std::atomic<int> residency_horizon_ring_{kSectionResidencyUnlimitedHorizon};
    bool required_local_region_available_ = false;
    std::string required_local_region_dimension_;
    int required_local_region_section_x_ = 0;
    int required_local_region_section_y_ = 0;
    int required_local_region_section_z_ = 0;
    int required_local_region_radius_chunks_ = 0;
    std::uint64_t required_local_region_epoch_ = 0;
};

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_PROXY_STORE_H
