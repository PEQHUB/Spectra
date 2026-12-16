#include "section_proxy_store.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../seam/terrain_work_rank.h"

namespace renderer::scene {
namespace {

// Beyond any render distance: a horizon grown this far limits nothing.
constexpr int k_residency_horizon_max_ring = 64;

}  // namespace

void SectionProxyStore::apply_required_local_rank(
    NativeSectionProxySlot& slot) const noexcept {
    renderer::seam::TerrainWorkRank& rank = slot.terrain_work_rank;
    rank = renderer::seam::terrain_work_rank_for_region(
        rank,
        required_local_region_available_
            && slot.dimension == required_local_region_dimension_,
        slot.section_x,
        slot.section_y,
        slot.section_z,
        required_local_region_section_x_,
        required_local_region_section_y_,
        required_local_region_section_z_,
        required_local_region_radius_chunks_,
        required_local_region_epoch_);
}

SectionResidencyPinnedRegion SectionProxyStore::pinned_region() const noexcept {
    return SectionResidencyPinnedRegion{
        required_local_region_available_,
        required_local_region_dimension_,
        required_local_region_section_x_,
        required_local_region_section_z_,
        required_local_region_radius_chunks_};
}

SectionResidencyUsage SectionProxyStore::residency_usage() {
    SectionResidencyUsage usage{};
    if (allocator_ != nullptr) {
        usage.budget_bytes =
            allocator_->pool_byte_limit(renderer::device::GpuMemoryPool::section);
        usage.accounted_bytes =
            allocator_->pool_bytes(renderer::device::GpuMemoryPool::section);
    }
    const SectionProxyStoreIndex& store_index = index();
    usage.active_bytes = store_index.active_bytes;
    usage.active_sections = store_index.active_count;
    usage.slot_capacity = slot_capacity_;
    return usage;
}

bool SectionProxyStore::grow_residency_horizon() {
    const int horizon = residency_horizon_ring();
    if (horizon == kSectionResidencyUnlimitedHorizon) {
        return false;
    }
    SectionResidencyColumnTotals camera_columns{};
    const SectionResidencyPinnedRegion camera = pinned_region();
    for (const SectionProxyDimensionColumns& dimension : index().dimensions) {
        if (camera.available && dimension.dimension == camera.dimension) {
            for (const auto& entry : dimension.columns) {
                ++camera_columns.columns;
                camera_columns.sections += entry.second.slot_indices.size();
                camera_columns.bytes += entry.second.bytes;
            }
            break;
        }
    }
    if (!section_residency_ring_fits(
            residency_usage(), coverage_policy_, camera_columns, horizon + 1)) {
        return false;
    }
    residency_horizon_ring_.store(
        horizon >= k_residency_horizon_max_ring ? kSectionResidencyUnlimitedHorizon : horizon + 1,
        std::memory_order_release);
    return true;
}

bool SectionProxyStore::configure_required_local_region(
    const bool available,
    std::string dimension,
    const int camera_section_x,
    const int camera_section_y,
    const int camera_section_z,
    const int radius_chunks) {
    const bool normalized_available = available
        && !dimension.empty()
        && radius_chunks >= 0;
    if (required_local_region_available_ == normalized_available
        && required_local_region_dimension_ == dimension
        && required_local_region_section_x_ == camera_section_x
        && required_local_region_section_y_ == camera_section_y
        && required_local_region_section_z_ == camera_section_z
        && required_local_region_radius_chunks_ == std::max(0, radius_chunks)) {
        return false;
    }

    if (required_local_region_available_ != normalized_available
        || required_local_region_dimension_ != dimension) {
        // The horizon measured rings around a camera that no longer exists.
        residency_horizon_ring_.store(kSectionResidencyUnlimitedHorizon, std::memory_order_release);
    }
    required_local_region_available_ = normalized_available;
    required_local_region_dimension_ = std::move(dimension);
    required_local_region_section_x_ = camera_section_x;
    required_local_region_section_y_ = camera_section_y;
    required_local_region_section_z_ = camera_section_z;
    required_local_region_radius_chunks_ = std::max(0, radius_chunks);
    if (required_local_region_epoch_ != std::numeric_limits<std::uint64_t>::max()) {
        ++required_local_region_epoch_;
    }
    for (NativeSectionProxySlot& slot : active_slots_) {
        apply_required_local_rank(slot);
    }
    return true;
}

void SectionProxyStore::note_record_changed(const std::size_t index) {
    if (record_changes_.all) {
        return;
    }
    if (index >= record_change_marks_.size()) {
        record_change_marks_.resize(index + 1u, 0);
    }
    if (record_change_marks_[index] == 0) {
        record_change_marks_[index] = 1;
        record_changes_.indices.push_back(index);
    }
}

void SectionProxyStore::note_all_records_changed() {
    for (const std::size_t index : record_changes_.indices) {
        record_change_marks_[index] = 0;
    }
    record_changes_.indices.clear();
    record_changes_.all = true;
}

void SectionProxyStore::clear_record_changes() {
    for (const std::size_t index : record_changes_.indices) {
        record_change_marks_[index] = 0;
    }
    record_changes_.indices.clear();
    record_changes_.all = false;
}

SectionProxyStoreIndex& SectionProxyStore::index() {
    if (!index_valid_) {
        index_ = build_section_proxy_store_index(active_slots_);
        index_valid_ = true;
    }
    return index_;
}

void SectionProxyStore::invalidate_index() {
    index_ = {};
    index_valid_ = false;
}

void SectionProxyStore::destroy_active(SectionProxySlotDestroyer destroy_slot) {
    for (NativeSectionProxySlot& slot : active_slots_) {
        if (destroy_slot != nullptr) {
            destroy_slot(slot);
        } else {
            slot = {};
        }
    }
    active_slots_.clear();
    invalidate_index();
    note_all_records_changed();
    residency_horizon_ring_.store(kSectionResidencyUnlimitedHorizon, std::memory_order_release);
}

void SectionProxyStore::destroy_retired(SectionProxySlotDestroyer destroy_slot) {
    for (NativeSectionProxySlot& slot : retired_slots_) {
        if (destroy_slot != nullptr) {
            destroy_slot(slot);
        } else {
            slot = {};
        }
    }
    retired_slots_.clear();
}

SectionProxyRetireResult SectionProxyStore::retire_by_identity(
    std::string_view dimension,
    std::string_view section_key) {
    SectionProxyRetireResult result = retire_native_section_proxy_by_identity(
        active_slots_,
        retired_slots_,
        dimension,
        section_key,
        generation_,
        &index());
    if (result.retired) {
        note_record_changed(result.retired_index);
    }
    return result;
}

int SectionProxyStore::retire_all_on_world_change() {
    // The first world may consist entirely of air. Its empty publication
    // needs a real scene generation for the frame's descriptor identity.
    for (const NativeSectionProxySlot& slot : active_slots_) {
        if (resident_section_blas_has_physical_handles(slot.blas)
            && !resident_section_blas_generation_matches_physical_slot(
                slot.blas)) {
            throw std::runtime_error(
                "section-proxy-world-retire-blas-publication-mismatch");
        }
    }
    retired_slots_.reserve(retired_slots_.size() + active_slots_.size());
    int retired = 0;
    for (NativeSectionProxySlot& slot : active_slots_) {
        slot.active = false;
        retired_slots_.push_back(std::move(slot));
        ++retired;
    }
    active_slots_.clear();
    invalidate_index();
    note_all_records_changed();
    residency_horizon_ring_.store(kSectionResidencyUnlimitedHorizon, std::memory_order_release);
    ++generation_;
    return retired;
}

#include "section_proxy_staging_transaction.inl"

bool SectionProxyStore::can_publish_ready(
    const NativeSectionProxySlot& slot,
    const std::size_t capacity) {
    return native_section_proxy_ready_publication_would_commit(
        active_slots_,
        slot,
        capacity,
        &index());
}

SectionProxyPublicationResult SectionProxyStore::publish_ready(
    std::vector<NativeSectionProxySlot> ready_slots,
    std::size_t capacity,
    SectionProxySlotDestroyer destroy_slot) {
    return publish_ready_borrowed(ready_slots, capacity, destroy_slot, nullptr);
}

SectionProxyPublicationResult SectionProxyStore::publish_ready_borrowed(
    std::vector<NativeSectionProxySlot>& ready_slots, std::size_t capacity,
    SectionProxySlotDestroyer destroy_slot,
    std::vector<NativeSectionProxySlot>* deferred_destroy) {
    slot_capacity_ = capacity;
    for (NativeSectionProxySlot& slot : ready_slots) {
        apply_required_local_rank(slot);
    }
    SectionProxyPublicationResult result = publish_ready_native_section_proxy_slots_borrowed(
        active_slots_,
        retired_slots_,
        ready_slots,
        capacity,
        generation_,
        access_generation_,
        destroy_slot,
        &index(),
        deferred_destroy);
    evict_under_pressure(result);
    note_publication_changes(result);
    return result;
}

SectionProxyPublicationResult SectionProxyStore::relieve_residency_pressure() {
    SectionProxyPublicationResult result{};
    evict_under_pressure(result);
    note_publication_changes(result);
    return result;
}

void SectionProxyStore::note_publication_changes(const SectionProxyPublicationResult& result) {
    for (const std::size_t index : result.changed_indices) {
        note_record_changed(index);
    }
    for (const SectionProxyPublicationRetireEvent& event : result.retire_events) {
        if (event.retired.retired) {
            note_record_changed(event.retired.retired_index);
        }
    }
}

void SectionProxyStore::evict_under_pressure(SectionProxyPublicationResult& result) {
    if (allocator_ == nullptr) {
        return;
    }
    // The pool's bytes and the active sections against their watermarks: no
    // per-section work unless one of them is over.
    SectionResidencyCoverageStatus pressure = section_residency_pressure(
        residency_usage(),
        coverage_policy_,
        coverage_pressure_active_);
    coverage_pressure_active_ = pressure.pressure_active;
    if (pressure.planned_reclaim_bytes == 0
        && pressure.planned_reclaim_section_count == 0) {
        return;
    }
    const SectionResidencyEvictionPlan plan = plan_section_residency_evictions(
        index(),
        pinned_region(),
        std::move(pressure));
    for (const std::size_t victim_index : plan.victim_indices) {
        SectionProxyRetireResult retired = retire_native_section_proxy_slot_at(
            active_slots_,
            retired_slots_,
            victim_index,
            generation_,
            &index());
        if (!retired.retired) {
            continue;
        }
        result.retire_events.push_back(
            SectionProxyPublicationRetireEvent{
                std::move(retired),
                "evict-residency-budget"});
        ++result.evicted;
    }
    result.evicted_bytes = plan.status.planned_victim_bytes;
    result.evicted_nearest_ring = plan.nearest_victim_ring;
    if (plan.nearest_victim_ring >= 0) {
        residency_horizon_ring_.store(
            std::min(
                residency_horizon_ring(),
                std::max(required_local_region_radius_chunks_, plan.nearest_victim_ring - 1)),
            std::memory_order_release);
    }
}

}  // namespace renderer::scene
