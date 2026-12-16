#pragma once

#include <cstdint>
#include <functional>
#include <mutex>

#include "section_compile_journal.h"

namespace renderer::scene_async {

// Serializes compile-debt registration, reload, tombstone and live scene
// mutation. CPU meshing and GPU work/destruction never hold this mutex.
class SectionAuthorityTransactions {
public:
    std::unique_lock<std::mutex> acquire() const { return std::unique_lock(mutex_); }
    std::mutex& publication_mutex() const { return mutex_; }
    std::uint64_t resource_generation_locked() const { return resource_generation_; }

    bool advance_resource_generation(SectionCompileJournal& journal, std::uint64_t generation);
    void clear_world(SectionCompileJournal& journal, const std::function<void()>& invalidate_work);
    void reset();

private:
    mutable std::mutex mutex_;
    std::uint64_t resource_generation_ = 0;
};

}  // namespace renderer::scene_async
