#include "section_authority_transactions.h"

#include <algorithm>
#include <vector>

namespace renderer::scene_async {

bool SectionAuthorityTransactions::advance_resource_generation(
    SectionCompileJournal& journal, std::uint64_t generation) {
    auto transaction = acquire();
    if (generation == 0 || generation <= resource_generation_) return false;
    // Snapshot is cold reload metadata, never a frame/status path.
    const auto snapshot = journal.snapshot();
    std::vector<std::uint64_t> worlds;
    for (const auto& desired : snapshot.entries) {
        if (std::find(worlds.begin(), worlds.end(), desired.world_generation) == worlds.end())
            worlds.push_back(desired.world_generation);
    }
    for (auto world : worlds) journal.rearm_resource_generation(world, generation);
    resource_generation_ = generation;
    return true;
}

void SectionAuthorityTransactions::reset() {
    auto transaction = acquire();
    resource_generation_ = 0;
}

void SectionAuthorityTransactions::clear_world(SectionCompileJournal& journal,
    const std::function<void()>& invalidate_work) {
    auto transaction = acquire();
    // Fence old completions first: no claim from the old world can commit
    // once the journal is clear and its ready work is invalidated.
    journal.clear();
    invalidate_work();
}

}  // namespace renderer::scene_async
