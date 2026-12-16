#include "section_residency_coverage.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>

namespace renderer::scene {
namespace {

constexpr std::uint64_t k_section_residency_reserve_bytes = 512ull * 1024ull * 1024ull;
constexpr std::uint32_t k_section_residency_headroom_percent = 50;
constexpr std::uint32_t k_section_residency_fallback_percent = 25;

std::uint64_t saturating_add(
    const std::uint64_t left,
    const std::uint64_t right) noexcept {
    return right > std::numeric_limits<std::uint64_t>::max() - left
        ? std::numeric_limits<std::uint64_t>::max()
        : left + right;
}

std::uint64_t percent_of(
    const std::uint64_t bytes,
    const std::uint32_t percent) noexcept {
    const std::uint64_t whole = bytes / 100u;
    const std::uint64_t remainder = bytes % 100u;
    return whole * percent + (remainder * percent) / 100u;
}

std::uint64_t column_ring(
    const SectionProxyColumn& column,
    const SectionResidencyPinnedRegion& camera) noexcept {
    const std::int64_t delta_x = std::llabs(
        static_cast<std::int64_t>(column.section_x) - camera.section_x);
    const std::int64_t delta_z = std::llabs(
        static_cast<std::int64_t>(column.section_z) - camera.section_z);
    return static_cast<std::uint64_t>(std::max(delta_x, delta_z));
}

std::uint64_t column_distance_squared(
    const SectionProxyColumn& column,
    const SectionResidencyPinnedRegion& camera) noexcept {
    const std::int64_t delta_x =
        static_cast<std::int64_t>(column.section_x) - camera.section_x;
    const std::int64_t delta_z =
        static_cast<std::int64_t>(column.section_z) - camera.section_z;
    return static_cast<std::uint64_t>(delta_x * delta_x + delta_z * delta_z);
}

// A column eviction may take and its distance from the camera; columns in
// other dimensions are infinitely far.
struct EvictionCandidate {
    std::uint64_t ring = 0;
    std::uint64_t distance_squared = 0;
    const SectionProxyColumn* column = nullptr;
};

bool farther(const EvictionCandidate& left, const EvictionCandidate& right) noexcept {
    if (left.ring != right.ring) {
        return left.ring > right.ring;
    }
    if (left.distance_squared != right.distance_squared) {
        return left.distance_squared > right.distance_squared;
    }
    if (left.column->section_x != right.column->section_x) {
        return left.column->section_x < right.column->section_x;
    }
    return left.column->section_z < right.column->section_z;
}

}  // namespace

std::uint64_t section_residency_byte_limit(
    const renderer::device::DeviceLocalMemoryBudget& budget,
    const std::uint64_t section_bytes) noexcept {
    if (!budget.valid || budget.device_local_budget_bytes == 0) {
        return 0;
    }
    const std::uint64_t headroom = budget.extension_available
        ? (budget.device_local_usage_bytes >= budget.device_local_budget_bytes
            ? 0
            : budget.device_local_budget_bytes - budget.device_local_usage_bytes)
        : budget.device_local_budget_bytes;
    const std::uint64_t headroom_after_reserve =
        headroom > k_section_residency_reserve_bytes
            ? headroom - k_section_residency_reserve_bytes
            : 0;
    // The driver's usage already includes what the pool holds: grow by a
    // share of what is left. A heap-size fallback has no usage, so its share
    // is an absolute ceiling.
    return budget.extension_available
        ? saturating_add(
            section_bytes,
            percent_of(headroom_after_reserve, k_section_residency_headroom_percent))
        : std::max(
            section_bytes,
            percent_of(headroom_after_reserve, k_section_residency_fallback_percent));
}

SectionResidencyCoverageStatus section_residency_pressure(
    const SectionResidencyUsage& usage,
    const SectionResidencyCoveragePolicy& policy,
    const bool pressure_was_active) {
    SectionResidencyCoverageStatus status{};
    status.budget_bytes = usage.budget_bytes;
    status.accounted_bytes = usage.accounted_bytes;
    if ((status.budget_bytes == 0 && usage.slot_capacity == 0)
        || policy.high_watermark_percent == 0
        || policy.high_watermark_percent > 100
        || policy.low_watermark_percent >= policy.high_watermark_percent) {
        status.blocker = "section-residency-byte-policy-invalid";
        status.capacity_limited = true;
        return status;
    }
    status.valid = true;
    status.high_watermark_bytes = percent_of(
        status.budget_bytes,
        policy.high_watermark_percent);
    status.low_watermark_bytes = percent_of(
        status.budget_bytes,
        policy.low_watermark_percent);
    const bool byte_pressure = status.budget_bytes != 0
        && (pressure_was_active
            ? status.accounted_bytes > status.low_watermark_bytes
            : status.accounted_bytes >= status.high_watermark_bytes);
    const std::uint64_t high_sections = percent_of(
        usage.slot_capacity,
        policy.high_watermark_percent);
    const std::uint64_t low_sections = percent_of(
        usage.slot_capacity,
        policy.low_watermark_percent);
    const bool section_pressure = usage.slot_capacity != 0
        && (pressure_was_active
            ? usage.active_sections > low_sections
            : usage.active_sections >= high_sections);
    status.pressure_active = byte_pressure || section_pressure;
    if (byte_pressure && usage.active_bytes > status.low_watermark_bytes) {
        status.planned_reclaim_bytes = usage.active_bytes - status.low_watermark_bytes;
    }
    if (section_pressure && usage.active_sections > low_sections) {
        status.planned_reclaim_section_count = usage.active_sections - low_sections;
    }
    return status;
}

bool section_residency_ring_fits(
    const SectionResidencyUsage& usage,
    const SectionResidencyCoveragePolicy& policy,
    const SectionResidencyColumnTotals& camera_columns,
    const int next_ring) noexcept {
    if ((usage.budget_bytes == 0 && usage.slot_capacity == 0) || next_ring <= 0) {
        return false;
    }
    const std::uint64_t ring_columns = 8ull * static_cast<std::uint64_t>(next_ring);
    // The active total plus the ring at the mean column's share of `total`.
    const auto projected = [&](const std::uint64_t active, const std::uint64_t total) {
        if (camera_columns.columns == 0) {
            return active;
        }
        const std::uint64_t ring_total =
            total > std::numeric_limits<std::uint64_t>::max() / ring_columns
                ? std::numeric_limits<std::uint64_t>::max()
                : total * ring_columns / camera_columns.columns;
        return saturating_add(active, ring_total);
    };
    return (usage.budget_bytes == 0
            || projected(usage.active_bytes, camera_columns.bytes)
                <= percent_of(usage.budget_bytes, policy.low_watermark_percent))
        && (usage.slot_capacity == 0
            || projected(usage.active_sections, camera_columns.sections)
                <= percent_of(usage.slot_capacity, policy.low_watermark_percent));
}

SectionResidencyEvictionPlan plan_section_residency_evictions(
    const SectionProxyStoreIndex& index,
    const SectionResidencyPinnedRegion& camera,
    SectionResidencyCoverageStatus pressure) {
    SectionResidencyEvictionPlan result{};
    result.status = std::move(pressure);
    SectionResidencyCoverageStatus& status = result.status;
    if (!status.valid) {
        return result;
    }

    status.active_section_count = index.active_count;
    status.active_section_bytes = index.active_bytes;
    const SectionProxyDimensionColumns* camera_dimension = nullptr;
    if (camera.available && camera.radius_chunks >= 0) {
        for (const SectionProxyDimensionColumns& dimension : index.dimensions) {
            if (dimension.dimension == camera.dimension) {
                camera_dimension = &dimension;
                break;
            }
        }
    }
    const std::uint64_t pinned_rings = static_cast<std::uint64_t>(
        std::max(0, camera.radius_chunks));
    if (camera_dimension != nullptr) {
        for (const auto& entry : camera_dimension->columns) {
            if (column_ring(entry.second, camera) <= pinned_rings) {
                status.pinned_section_count += entry.second.slot_indices.size();
                status.pinned_section_bytes = saturating_add(
                    status.pinned_section_bytes,
                    entry.second.bytes);
            }
        }
    }
    status.evictable_section_count =
        status.active_section_count > status.pinned_section_count
            ? status.active_section_count - status.pinned_section_count
            : 0;
    status.evictable_section_bytes =
        status.active_section_bytes > status.pinned_section_bytes
            ? status.active_section_bytes - status.pinned_section_bytes
            : 0;
    if (status.planned_reclaim_bytes == 0 && status.planned_reclaim_section_count == 0) {
        return result;
    }

    std::vector<EvictionCandidate> candidates;
    for (const SectionProxyDimensionColumns& dimension : index.dimensions) {
        const bool camera_here = &dimension == camera_dimension;
        for (const auto& entry : dimension.columns) {
            EvictionCandidate candidate{};
            candidate.column = &entry.second;
            if (camera_here) {
                candidate.ring = column_ring(entry.second, camera);
                if (candidate.ring <= pinned_rings) {
                    continue;
                }
                candidate.distance_squared = column_distance_squared(entry.second, camera);
            } else {
                candidate.ring = std::numeric_limits<std::uint64_t>::max();
                candidate.distance_squared = std::numeric_limits<std::uint64_t>::max();
            }
            candidates.push_back(candidate);
        }
    }
    std::sort(candidates.begin(), candidates.end(), farther);
    for (const EvictionCandidate& candidate : candidates) {
        if (status.planned_victim_bytes >= status.planned_reclaim_bytes
            && status.planned_victim_count >= status.planned_reclaim_section_count) {
            break;
        }
        result.victim_indices.insert(
            result.victim_indices.end(),
            candidate.column->slot_indices.begin(),
            candidate.column->slot_indices.end());
        status.planned_victim_count = result.victim_indices.size();
        status.planned_victim_bytes = saturating_add(
            status.planned_victim_bytes,
            candidate.column->bytes);
        if (candidate.ring != std::numeric_limits<std::uint64_t>::max()) {
            result.nearest_victim_ring = static_cast<int>(std::min<std::uint64_t>(
                candidate.ring,
                static_cast<std::uint64_t>(std::numeric_limits<int>::max())));
        }
    }
    if (status.planned_victim_bytes < status.planned_reclaim_bytes
        || status.planned_victim_count < status.planned_reclaim_section_count) {
        status.capacity_limited = true;
        status.blocker = status.low_watermark_bytes != 0
                && status.pinned_section_bytes >= status.low_watermark_bytes
            ? "section-residency-required-local-bytes-exceed-low-watermark"
            : "section-residency-byte-pressure-insufficient-evictable-content";
    } else {
        status.blocker = "section-residency-byte-pressure-retirement-pending";
    }
    return result;
}

}  // namespace renderer::scene
