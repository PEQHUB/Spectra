#include "section_compile_journal.h"

namespace renderer::scene_async {

bool SectionCompileJournal::compiled_ready_current_locked(
    const SectionCompilePublicationToken& token) const {
    if (token.identity_key.empty() || token.world_generation == 0
        || token.journal_revision == 0) return false;
    const auto found = entries_.find(std::string(token.identity_key));
    return found != entries_.end() && (token.resolved_no_surface
            ? (found->second.state == State::resolved_no_surface || found->second.state == State::blocked)
            : found->second.state == State::satisfied)
        && found->second.revision == token.journal_revision
        && found->second.desired.world_generation == token.world_generation
        && found->second.desired.resource_generation == token.resource_generation
        && found->second.desired.section_generation == token.section_generation
        && found->second.desired.sequence_id == token.sequence_id;
}

bool SectionCompileJournal::compiled_ready_current(
    std::string_view identity, std::uint64_t world, std::uint64_t resource,
    std::uint64_t section, std::uint64_t sequence, std::uint64_t revision,
    bool resolved_no_surface) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return compiled_ready_current_locked({identity, world, resource, section, sequence,
        revision, resolved_no_surface});
}

void SectionCompileJournal::with_compiled_ready_publication_mask(
    std::span<const SectionCompilePublicationToken> tokens,
    const std::function<void(std::span<const std::uint8_t>,
        const std::function<void(const std::string&, bool)>&)>& commit) {
    std::vector<std::uint8_t> mask(tokens.size());
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t i = 0; i < tokens.size(); ++i)
        mask[i] = compiled_ready_current_locked(tokens[i]) ? 1 : 0;
    commit(mask, [this](const std::string& identity_key, bool resident) {
        const auto found = entries_.find(identity_key);
        if (found == entries_.end() || found->second.resident == resident) return;
        Entry& entry = found->second;
        if (entry.state == State::debt) {
            const auto column = debt_column_index_.find(DebtColumnKey{
                entry.desired.resource_generation, entry.desired.dimension_hash,
                entry.desired.section_x, entry.desired.section_z});
            if (column != debt_column_index_.end()) {
                auto& count = debt_columns_[column->second].resident_entries;
                if (resident) ++count;
                else --count;
            }
        }
        entry.resident = resident;
    });
}

}  // namespace renderer::scene_async
