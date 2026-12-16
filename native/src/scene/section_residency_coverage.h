#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "../device/memory_budget.h"
#include "section_proxy_index.h"
#include "section_store.h"

namespace renderer::scene {

// A residency horizon that limits nothing.
inline constexpr int kSectionResidencyUnlimitedHorizon = std::numeric_limits<int>::max();

struct SectionResidencyCoveragePolicy {
    std::uint32_t high_watermark_percent = 90;
    std::uint32_t low_watermark_percent = 80;
};

struct SectionResidencyCoverageStatus {
    bool valid = false;
    bool pressure_active = false;
    bool capacity_limited = false;
    std::uint64_t budget_bytes = 0;
    std::uint64_t high_watermark_bytes = 0;
    std::uint64_t low_watermark_bytes = 0;
    std::uint64_t accounted_bytes = 0;
    std::uint64_t active_section_bytes = 0;
    std::uint64_t pinned_section_bytes = 0;
    std::uint64_t evictable_section_bytes = 0;
    std::uint64_t planned_reclaim_bytes = 0;
    std::uint64_t planned_victim_bytes = 0;
    std::uint64_t active_section_count = 0;
    std::uint64_t pinned_section_count = 0;
    std::uint64_t evictable_section_count = 0;
    std::uint64_t planned_reclaim_section_count = 0;
    std::uint64_t planned_victim_count = 0;
    std::string blocker;
};

struct SectionResidencyEvictionPlan {
    SectionResidencyCoverageStatus status;
    std::vector<std::size_t> victim_indices;
    // The ring of the nearest evicted column in the camera's dimension; -1
    // when nothing there was evicted.
    int nearest_victim_ring = -1;
};

// What the section pool and the slot table hold against their limits.
struct SectionResidencyUsage {
    // The section pool's limit and what it holds: slots retired but not yet
    // destroyed and builds not yet published included.
    std::uint64_t budget_bytes = 0;
    std::uint64_t accounted_bytes = 0;
    // What the active slots hold, the part eviction can take back.
    std::uint64_t active_bytes = 0;
    std::uint64_t active_sections = 0;
    std::uint64_t slot_capacity = 0;
};

// What the resident columns of the camera's dimension hold.
struct SectionResidencyColumnTotals {
    std::uint64_t columns = 0;
    std::uint64_t sections = 0;
    std::uint64_t bytes = 0;
};

// The camera column and the ring around it whose sections are never evicted.
struct SectionResidencyPinnedRegion {
    bool available = false;
    std::string_view dimension;
    int section_x = 0;
    int section_z = 0;
    int radius_chunks = 0;
};

// The byte budget of resident sections: what the section pool holds plus
// half of the device-local headroom the driver reports beyond a 512 MiB
// reserve. Without a live driver budget, a quarter of the heap beyond the
// reserve, which repeated refreshes cannot ratchet upward. Zero when the
// budget is unknown.
std::uint64_t section_residency_byte_limit(
    const renderer::device::DeviceLocalMemoryBudget& budget,
    std::uint64_t section_bytes) noexcept;

// Pressure starts when the pool's bytes or the active sections reach the
// high watermark of their limit and holds until they fall to the low one;
// each limit counts only when it is known. What it reclaims is counted on
// the active slots alone, down to the low watermark, so bytes already
// retired and not yet freed are never reclaimed twice.
SectionResidencyCoverageStatus section_residency_pressure(
    const SectionResidencyUsage& usage,
    const SectionResidencyCoveragePolicy& policy,
    bool pressure_was_active);

// Whether the horizon may widen to `next_ring`: the active slots plus that
// ring's 8 * next_ring columns, each estimated at the mean resident column of
// the camera's dimension, stay within the low watermark of every known limit.
// Never when neither limit is known.
bool section_residency_ring_fits(
    const SectionResidencyUsage& usage,
    const SectionResidencyCoveragePolicy& policy,
    const SectionResidencyColumnTotals& camera_columns,
    int next_ring) noexcept;

// Completes `pressure` with the section totals of the store index and, while
// it asks for bytes or sections back, evicts whole columns farthest from the
// camera first: other dimensions, then the outermost rings. Columns within
// the pinned region are never evicted.
SectionResidencyEvictionPlan plan_section_residency_evictions(
    const SectionProxyStoreIndex& index,
    const SectionResidencyPinnedRegion& camera,
    SectionResidencyCoverageStatus pressure);

}  // namespace renderer::scene
