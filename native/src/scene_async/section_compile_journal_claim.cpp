#include "scene_async/section_compile_journal.h"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace renderer::scene_async {
namespace {
std::uint64_t next_nonzero(std::uint64_t& value) {
    if (value == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("section-compile-journal-token-exhausted");
    }
    return ++value;
}

std::int64_t horizontal_distance_squared(
    const int x, const int z, const SectionCompileCamera& camera) {
    const std::int64_t dx = static_cast<std::int64_t>(x) - camera.section_x;
    const std::int64_t dz = static_cast<std::int64_t>(z) - camera.section_z;
    return dx * dx + dz * dz;
}

bool within_horizon(const int x, const int z, const SectionCompileCamera& camera) {
    const std::int64_t dx = std::llabs(static_cast<std::int64_t>(x) - camera.section_x);
    const std::int64_t dz = std::llabs(static_cast<std::int64_t>(z) - camera.section_z);
    return std::max(dx, dz) <= camera.max_ring_chunks;
}

bool within_near_ring(const int x, const int z, const SectionCompileCamera& camera) {
    const std::int64_t dx = std::llabs(static_cast<std::int64_t>(x) - camera.section_x);
    const std::int64_t dz = std::llabs(static_cast<std::int64_t>(z) - camera.section_z);
    return std::max(dx, dz) <= renderer::seam::kTerrainWorkNearRing;
}
}  // namespace

// Two passes over the columns with debt: the nearest column distance, then
// the section nearest the camera's height in the columns at that distance
// (older debt first among equals). What is underground waits for every surface
// in view, away from the camera: a jump or a fast flight shows whole terrain at
// once and fills in the rock under it after. Beyond the horizon only resident
// sections' replacements count. The cost is per claim and bounded by the
// columns in view; a camera move costs nothing.
SectionCompileJournal::Entry* SectionCompileJournal::nearest_debt_locked(
    const std::uint64_t resource_generation,
    const SectionCompileCamera& camera) const {
    std::int64_t nearest = std::numeric_limits<std::int64_t>::max();
    std::int64_t nearest_surface = nearest;
    for (const DebtColumn& column : debt_columns_) {
        if (column.key.resource_generation == resource_generation
            && column.key.dimension_hash == camera.dimension_hash
            && (column.resident_entries > 0
                || within_horizon(column.key.x, column.key.z, camera))) {
            const std::int64_t distance =
                horizontal_distance_squared(column.key.x, column.key.z, camera);
            nearest = std::min(nearest, distance);
            if (column.surface_entries > 0 || within_near_ring(column.key.x, column.key.z, camera)) {
                nearest_surface = std::min(nearest_surface, distance);
            }
        }
    }
    const bool surface_only = nearest_surface != std::numeric_limits<std::int64_t>::max();
    if (surface_only) {
        nearest = nearest_surface;
    }
    Entry* best = nullptr;
    std::int64_t best_height = 0;
    if (nearest == std::numeric_limits<std::int64_t>::max()) {
        return best;
    }
    for (const DebtColumn& column : debt_columns_) {
        if (column.key.resource_generation != resource_generation
            || column.key.dimension_hash != camera.dimension_hash
            || horizontal_distance_squared(column.key.x, column.key.z, camera) != nearest) {
            continue;
        }
        const bool within = within_horizon(column.key.x, column.key.z, camera);
        if (!within && column.resident_entries == 0) {
            continue;
        }
        const bool skip_underground = surface_only && !within_near_ring(column.key.x, column.key.z, camera);
        for (Entry* const entry : column.entries) {
            if ((!within && !entry->resident)
                || (skip_underground && entry->desired.base_terrain_work_rank.underground())) {
                continue;
            }
            const std::int64_t height = std::llabs(
                static_cast<std::int64_t>(entry->desired.section_y) - camera.section_y);
            if (best == nullptr || height < best_height
                || (height == best_height && entry->debt_ticket < best->debt_ticket)) {
                best = entry;
                best_height = height;
            }
        }
    }
    return best;
}

std::optional<SectionCompileClaim> SectionCompileJournal::try_claim(
    const std::uint64_t ready_resource_generation,
    const std::optional<SectionCompileCamera>& camera) {
    if (ready_resource_generation == 0) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    Entry* selected = camera.has_value()
        ? nearest_debt_locked(ready_resource_generation, *camera)
        : nullptr;
    const bool horizon_limited = camera.has_value()
        && camera->max_ring_chunks != std::numeric_limits<int>::max();
    if (selected == nullptr && horizon_limited) {
        return std::nullopt;
    }
    if (selected == nullptr) {
        const auto oldest = debt_by_age_.lower_bound(AgeKey{ready_resource_generation, 0, {}});
        if (oldest == debt_by_age_.end()
            || oldest->resource_generation != ready_resource_generation) {
            return std::nullopt;
        }
        selected = &entries_.at(oldest->identity);
    }
    remove_debt_indexes_locked(*selected);
    --debt_count_;
    selected->state = State::in_flight;
    ++in_flight_count_;
    selected->claim_id = next_nonzero(next_claim_id_);
    selected->claimed_retry_epoch = retry_epoch_;
    ++claim_total_count_;
    SectionCompileClaim claim{};
    static_cast<SectionCompileDesired&>(claim) = selected->desired;
    claim.journal_revision = selected->revision;
    claim.claim_id = selected->claim_id;
    claim.retry_epoch = selected->claimed_retry_epoch;
    claim.terrain_work_rank = camera.has_value()
            && selected->desired.dimension_hash == camera->dimension_hash
        ? renderer::seam::terrain_work_rank_for_region(
            selected->desired.base_terrain_work_rank,
            true,
            selected->desired.section_x,
            selected->desired.section_y,
            selected->desired.section_z,
            camera->section_x,
            camera->section_y,
            camera->section_z,
            camera->required_local_radius_chunks,
            camera->sequence)
        : selected->desired.base_terrain_work_rank;
    return claim;
}

bool SectionCompileJournal::claim_current_locked(const SectionCompileClaim& claim) const {
    const auto found = entries_.find(claim.identity_key);
    return found != entries_.end() && found->second.state == State::in_flight
        && found->second.revision == claim.journal_revision
        && found->second.claim_id == claim.claim_id
        && found->second.claimed_retry_epoch == claim.retry_epoch
        && found->second.desired.world_generation == claim.world_generation
        && found->second.desired.resource_generation == claim.resource_generation
        && found->second.desired.section_generation == claim.section_generation
        && found->second.desired.sequence_id == claim.sequence_id;
}

bool SectionCompileJournal::claim_current(const SectionCompileClaim& claim) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return claim_current_locked(claim);
}

SectionCompileFinishResult SectionCompileJournal::retry_claim_locked(
    Entry& entry, const SectionCompileClaim& claim) {
    --in_flight_count_;
    entry.claim_id = 0;
    entry.claimed_retry_epoch = 0;
    if (retry_epoch_ != claim.retry_epoch) {
        entry.state = State::debt;
        entry.debt_ticket = next_nonzero(next_debt_ticket_);
        ++debt_count_;
        add_debt_indexes_locked(entry);
        return SectionCompileFinishResult::requeued;
    }
    entry.state = State::retry_wait;
    ++retry_wait_count_;
    retry_wait_identities_.insert(entry.desired.identity_key);
    return SectionCompileFinishResult::retry_wait;
}

SectionCompileFinishResult SectionCompileJournal::finish(
    const SectionCompileClaim& claim,
    const SectionCompileFinishDisposition disposition) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!claim_current_locked(claim)) {
        ++stale_finish_count_;
        return SectionCompileFinishResult::stale;
    }
    Entry& entry = entries_.at(claim.identity_key);
    if (disposition == SectionCompileFinishDisposition::retry) {
        return retry_claim_locked(entry, claim);
    }
    --in_flight_count_;
    entry.claim_id = 0;
    entry.claimed_retry_epoch = 0;
    switch (disposition) {
    case SectionCompileFinishDisposition::satisfied:
        entry.state = State::satisfied;
        ++satisfied_count_;
        ++satisfied_total_count_;
        return SectionCompileFinishResult::satisfied;
    case SectionCompileFinishDisposition::resolved_no_surface:
        entry.state = State::resolved_no_surface;
        ++resolved_no_surface_count_;
        return SectionCompileFinishResult::resolved_no_surface;
    case SectionCompileFinishDisposition::blocked:
        entry.state = State::blocked;
        ++blocked_count_;
        return SectionCompileFinishResult::blocked;
    case SectionCompileFinishDisposition::retry:
        break;
    }
    return SectionCompileFinishResult::stale;
}

}  // namespace renderer::scene_async
