#include "scene_async/section_compile_journal.h"
#include <algorithm>

namespace renderer::scene_async {

void SectionCompileJournal::fill_summary_locked(
    SectionCompileJournalSnapshot& result) const {
    result.desired_count = entries_.size();
    result.debt_count = debt_count_;
    result.in_flight_count = in_flight_count_;
    result.retry_wait_count = retry_wait_count_;
    result.satisfied_count = satisfied_count_;
    result.resolved_no_surface_count = resolved_no_surface_count_;
    result.blocked_count = blocked_count_;
    result.claim_total_count = claim_total_count_;
    result.satisfied_total_count = satisfied_total_count_;
    result.stale_finish_count = stale_finish_count_;
    result.metadata_bytes = metadata_bytes_;
    result.entry_capacity = entry_capacity_;
    result.metadata_byte_capacity = metadata_byte_capacity_;
    result.capacity_reject_count = capacity_reject_count_;
}

SectionCompileJournalSnapshot SectionCompileJournal::summary_snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    SectionCompileJournalSnapshot result{};
    fill_summary_locked(result);
    return result;
}

SectionCompileJournalSnapshot SectionCompileJournal::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    SectionCompileJournalSnapshot result{};
    fill_summary_locked(result);
    result.entries.reserve(entries_.size());
    for (const auto& [identity, entry] : entries_) {
        (void)identity;
        result.entries.push_back(entry.desired);
    }
    std::sort(result.entries.begin(), result.entries.end(),
        [](const auto& left, const auto& right) {
            return left.identity_key < right.identity_key;
        });
    return result;
}

std::vector<std::uint8_t> SectionCompileJournal::resolved_without_surface_mask(
    const std::span<const std::string> identities,
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation) const {
    std::vector<std::uint8_t> mask(identities.size(), 0);
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t i = 0; i < identities.size(); ++i) {
        const auto found = entries_.find(identities[i]);
        mask[i] = found != entries_.end()
                && (found->second.state == State::resolved_no_surface || found->second.state == State::blocked)
                && found->second.desired.world_generation == world_generation
                && found->second.desired.resource_generation == resource_generation
            ? 1 : 0;
    }
    return mask;
}

}  // namespace renderer::scene_async
