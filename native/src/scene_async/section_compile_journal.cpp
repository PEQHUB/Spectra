#include "scene_async/section_compile_journal.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace renderer::scene_async {
namespace {

std::uint64_t next_nonzero(std::uint64_t& value) {
    if (value == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("section-compile-journal-token-exhausted");
    }
    return ++value;
}

}  // namespace

SectionCompileJournal::SectionCompileJournal(
    const std::size_t entry_capacity,
    const std::uint64_t metadata_byte_capacity)
    : entry_capacity_(entry_capacity),
      metadata_byte_capacity_(metadata_byte_capacity) {}

bool SectionCompileJournal::exact_compile_tuple(
    const SectionCompileDesired& left,
    const SectionCompileDesired& right) {
    return left.world_generation == right.world_generation
        && left.resource_generation == right.resource_generation
        && left.section_generation == right.section_generation
        && left.content_hash == right.content_hash;
}

std::size_t SectionCompileJournal::DebtColumnKeyHash::operator()(
    const DebtColumnKey& key) const noexcept {
    std::uint64_t hash = key.resource_generation * 0x9e3779b97f4a7c15ull;
    hash ^= key.dimension_hash + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    const std::uint64_t column = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.x)) << 32)
        | static_cast<std::uint32_t>(key.z);
    hash ^= column + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    return static_cast<std::size_t>(hash);
}

std::uint64_t SectionCompileJournal::metadata_bytes(
    const SectionCompileDesired& desired) noexcept {
    const std::uint64_t dynamic = static_cast<std::uint64_t>(desired.dimension.size())
        + static_cast<std::uint64_t>(desired.section_key.size())
        + static_cast<std::uint64_t>(desired.identity_key.size());
    return dynamic > std::numeric_limits<std::uint64_t>::max()
            - sizeof(SectionCompileDesired)
        ? std::numeric_limits<std::uint64_t>::max()
        : dynamic + sizeof(SectionCompileDesired);
}

// Callers remove an entry's debt indexes before they change its desired
// tuple, and add them back after.
void SectionCompileJournal::remove_debt_indexes_locked(Entry& entry) {
    if (entry.state != State::debt) {
        return;
    }
    debt_by_age_.erase(AgeKey{
        entry.desired.resource_generation,
        entry.debt_ticket,
        entry.desired.identity_key});
    const auto found = debt_column_index_.find(DebtColumnKey{
        entry.desired.resource_generation,
        entry.desired.dimension_hash,
        entry.desired.section_x,
        entry.desired.section_z});
    if (found == debt_column_index_.end()) {
        return;
    }
    const std::size_t column_index = found->second;
    std::vector<Entry*>& entries = debt_columns_[column_index].entries;
    if (entry.debt_slot >= entries.size() || entries[entry.debt_slot] != &entry) {
        return;
    }
    Entry* const moved = entries.back();
    entries[entry.debt_slot] = moved;
    moved->debt_slot = entry.debt_slot;
    entries.pop_back();
    if (entry.resident) {
        --debt_columns_[column_index].resident_entries;
    }
    if (!entry.desired.base_terrain_work_rank.underground()) {
        --debt_columns_[column_index].surface_entries;
    }
    if (!entries.empty()) {
        return;
    }
    debt_column_index_.erase(found);
    if (column_index + 1 != debt_columns_.size()) {
        debt_columns_[column_index] = std::move(debt_columns_.back());
        debt_column_index_[debt_columns_[column_index].key] = column_index;
    }
    debt_columns_.pop_back();
}

void SectionCompileJournal::add_debt_indexes_locked(Entry& entry) {
    if (entry.state != State::debt) {
        return;
    }
    debt_by_age_.insert(AgeKey{
        entry.desired.resource_generation,
        entry.debt_ticket,
        entry.desired.identity_key});
    const DebtColumnKey key{
        entry.desired.resource_generation,
        entry.desired.dimension_hash,
        entry.desired.section_x,
        entry.desired.section_z};
    auto found = debt_column_index_.find(key);
    if (found == debt_column_index_.end()) {
        debt_columns_.push_back(DebtColumn{key, {}});
        found = debt_column_index_.emplace(key, debt_columns_.size() - 1).first;
    }
    DebtColumn& column = debt_columns_[found->second];
    entry.debt_slot = column.entries.size();
    column.entries.push_back(&entry);
    if (entry.resident) {
        ++column.resident_entries;
    }
    if (!entry.desired.base_terrain_work_rank.underground()) {
        ++column.surface_entries;
    }
}

SectionCompileUpdateResult SectionCompileJournal::desire(
    SectionCompileDesired desired) {
    SectionCompileUpdateResult result{};
    if (desired.identity_key.empty() || desired.dimension.empty()
        || desired.section_key.empty() || desired.world_generation == 0
        || desired.resource_generation == 0 || desired.section_generation == 0
        || desired.sequence_id == 0) {
        return result;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto tombstone = tombstone_sequence_by_key_.find(desired.identity_key);
    if (tombstone != tombstone_sequence_by_key_.end()
        && desired.sequence_id <= tombstone->second) {
        result.stale = true;
        return result;
    }

    const auto found = entries_.find(desired.identity_key);
    const std::uint64_t desired_bytes = metadata_bytes(desired);
    if (found == entries_.end()) {
        if (entries_.size() >= entry_capacity_
            || desired_bytes > metadata_byte_capacity_
            || metadata_bytes_ > metadata_byte_capacity_ - desired_bytes) {
            ++capacity_reject_count_;
            result.capacity_full = true;
            return result;
        }
        Entry entry{};
        entry.desired = std::move(desired);
        entry.revision = next_nonzero(next_revision_);
        entry.debt_ticket = next_nonzero(next_debt_ticket_);
        const auto inserted = entries_.emplace(entry.desired.identity_key, std::move(entry));
        metadata_bytes_ += desired_bytes;
        ++debt_count_;
        add_debt_indexes_locked(inserted.first->second);
        result.accepted = true;
        result.changed = true;
        return result;
    }

    Entry& entry = found->second;
    const SectionCompileDesired& current = entry.desired;
    const bool older_world = desired.world_generation < current.world_generation;
    const bool same_world = desired.world_generation == current.world_generation;
    const bool older_section = same_world
        && desired.section_generation < current.section_generation;
    const bool older_sequence = same_world
        && desired.section_generation == current.section_generation
        && desired.sequence_id < current.sequence_id;
    if (older_world || older_section || older_sequence) {
        result.stale = true;
        return result;
    }

    const std::uint64_t current_bytes = metadata_bytes(current);
    const std::uint64_t retained_without_current = current_bytes > metadata_bytes_
        ? 0
        : metadata_bytes_ - current_bytes;
    if (desired_bytes > metadata_byte_capacity_
        || retained_without_current > metadata_byte_capacity_ - desired_bytes) {
        ++capacity_reject_count_;
        result.capacity_full = true;
        return result;
    }

    result.accepted = true;
    const bool exact_tuple = exact_compile_tuple(current, desired);
    const bool sequence_changed = current.sequence_id != desired.sequence_id;
    const bool rank_changed = renderer::seam::compare_terrain_work_rank(
        current.base_terrain_work_rank, desired.base_terrain_work_rank) != 0;
    if (exact_tuple && !sequence_changed) {
        remove_debt_indexes_locked(entry);
        entry.desired = std::move(desired);
        metadata_bytes_ = retained_without_current + desired_bytes;
        add_debt_indexes_locked(entry);
        result.changed = rank_changed;
        result.already_satisfied = entry.state == State::satisfied
            || entry.state == State::resolved_no_surface;
        return result;
    }

    remove_debt_indexes_locked(entry);
    switch (entry.state) {
    case State::debt: --debt_count_; break;
    case State::in_flight: --in_flight_count_; break;
    case State::retry_wait:
        --retry_wait_count_;
        retry_wait_identities_.erase(entry.desired.identity_key);
        break;
    case State::satisfied: --satisfied_count_; break;
    case State::resolved_no_surface: --resolved_no_surface_count_; break;
    case State::blocked: --blocked_count_; break;
    }
    entry.desired = std::move(desired);
    entry.state = State::debt;
    entry.revision = next_nonzero(next_revision_);
    entry.claim_id = 0;
    metadata_bytes_ = retained_without_current + desired_bytes;
    ++debt_count_;
    add_debt_indexes_locked(entry);
    result.changed = true;
    return result;
}

bool SectionCompileJournal::tombstone(
    const std::string_view identity_key,
    const std::uint64_t sequence_id) {
    if (identity_key.empty()) {
        return false;
    }
    const std::string key(identity_key);
    std::lock_guard<std::mutex> lock(mutex_);
    if (sequence_id > 0) {
        std::uint64_t& tombstone = tombstone_sequence_by_key_[key];
        tombstone = std::max(tombstone, sequence_id);
    }
    const auto found = entries_.find(key);
    if (found == entries_.end()
        || (sequence_id != 0 && found->second.desired.sequence_id > sequence_id)) {
        return false;
    }
    Entry& entry = found->second;
    remove_debt_indexes_locked(entry);
    if (entry.state == State::debt) --debt_count_;
    else if (entry.state == State::in_flight) --in_flight_count_;
    else if (entry.state == State::retry_wait) {
        --retry_wait_count_;
        retry_wait_identities_.erase(key);
    } else if (entry.state == State::satisfied) --satisfied_count_;
    else if (entry.state == State::resolved_no_surface) --resolved_no_surface_count_;
    else --blocked_count_;
    const std::uint64_t bytes = metadata_bytes(entry.desired);
    metadata_bytes_ = bytes > metadata_bytes_ ? 0 : metadata_bytes_ - bytes;
    entries_.erase(found);
    return true;
}

bool SectionCompileJournal::rearm(
    const std::string_view identity_key,
    const bool left_scene,
    const bool until_retry_progress,
    const std::optional<std::uint64_t> expected_sequence) {
    if (identity_key.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find(std::string(identity_key));
    if (found == entries_.end()) return false;
    Entry& entry = found->second;
    if (expected_sequence && entry.desired.sequence_id != *expected_sequence) return false;
    if (entry.state == State::debt) {
        // A replacement already waits: the horizon holds it once its
        // section left the scene.
        if (left_scene && entry.resident) {
            remove_debt_indexes_locked(entry);
            entry.resident = false;
            add_debt_indexes_locked(entry);
        }
        return false;
    }
    if (left_scene) entry.resident = false;
    if (entry.state == State::in_flight) --in_flight_count_;
    else if (entry.state == State::retry_wait) {
        --retry_wait_count_; retry_wait_identities_.erase(entry.desired.identity_key);
    } else if (entry.state == State::satisfied) --satisfied_count_;
    else if (entry.state == State::resolved_no_surface) --resolved_no_surface_count_;
    else --blocked_count_;
    entry.revision = next_nonzero(next_revision_);
    entry.claim_id = 0;
    if (until_retry_progress) {
        entry.state = State::retry_wait;
        ++retry_wait_count_;
        retry_wait_identities_.insert(entry.desired.identity_key);
        return false;
    }
    entry.state = State::debt;
    entry.debt_ticket = next_nonzero(next_debt_ticket_);
    ++debt_count_;
    add_debt_indexes_locked(entry);
    return true;
}

std::size_t SectionCompileJournal::rearm_resource_generation(
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation) {
    if (world_generation == 0 || resource_generation == 0) return 0;
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t changed = 0;
    for (auto& [identity, entry] : entries_) {
        (void)identity;
        if (entry.desired.world_generation != world_generation) continue;
        remove_debt_indexes_locked(entry);
        if (entry.state == State::debt) --debt_count_;
        else if (entry.state == State::in_flight) --in_flight_count_;
        else if (entry.state == State::retry_wait) {
            --retry_wait_count_; retry_wait_identities_.erase(entry.desired.identity_key);
        } else if (entry.state == State::satisfied) --satisfied_count_;
        else if (entry.state == State::resolved_no_surface) --resolved_no_surface_count_;
        else --blocked_count_;
        // A resource reload retires every resident section.
        entry.resident = false;
        entry.desired.resource_generation = resource_generation;
        entry.state = State::debt;
        entry.revision = next_nonzero(next_revision_);
        entry.claim_id = 0;
        entry.debt_ticket = next_nonzero(next_debt_ticket_);
        ++debt_count_;
        add_debt_indexes_locked(entry);
        ++changed;
    }
    return changed;
}

void SectionCompileJournal::advance_retry_epoch() {
    std::lock_guard<std::mutex> lock(mutex_);
    next_nonzero(retry_epoch_);
    std::vector<std::string> identities(
        retry_wait_identities_.begin(), retry_wait_identities_.end());
    retry_wait_identities_.clear();
    for (const std::string& identity : identities) {
        auto found = entries_.find(identity);
        if (found == entries_.end() || found->second.state != State::retry_wait) continue;
        Entry& entry = found->second;
        --retry_wait_count_;
        entry.state = State::debt;
        entry.debt_ticket = next_nonzero(next_debt_ticket_);
        ++debt_count_;
        add_debt_indexes_locked(entry);
    }
}

bool SectionCompileJournal::can_accept_identity(
    const std::string_view identity,
    const std::string_view dimension,
    const std::string_view section_key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.contains(std::string(identity))) return true;
    const std::uint64_t bytes = sizeof(SectionCompileDesired)
        + identity.size() + dimension.size() + section_key.size();
    return entries_.size() < entry_capacity_
        && bytes <= metadata_byte_capacity_
        && metadata_bytes_ <= metadata_byte_capacity_ - bytes;
}

bool SectionCompileJournal::sequence_current(
    const std::string_view identity_key,
    const std::uint64_t sequence_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find(std::string(identity_key));
    return found != entries_.end() && found->second.desired.sequence_id == sequence_id;
}

std::uint64_t SectionCompileJournal::latest_sequence_for_identity(
    const std::string_view identity_key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find(std::string(identity_key));
    return found == entries_.end() ? 0 : found->second.desired.sequence_id;
}

#include "section_compile_journal_reset.inl"

}  // namespace renderer::scene_async
