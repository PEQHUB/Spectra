#include "section_palette_admission_lane.h"

#include "scene/terrain_store.h"

namespace renderer::scene_async {
void SectionPaletteAdmissionLane::clear_transient_work() {
    {
        auto transaction = authority_transactions_.acquire();
        compile_journal_.rearm_all([this] {
            ready_queue_.clear();
            reset_transient_work_status();
        });
    }
}

void SectionPaletteAdmissionLane::reset_transient_work_status() {
    published_count_.store(0, std::memory_order_relaxed);
    empty_probe_count_.store(0, std::memory_order_relaxed);
    no_surface_probe_count_.store(0, std::memory_order_relaxed);
    unavailable_probe_count_.store(0, std::memory_order_relaxed);
    notify_work();
}

// A world or dimension change drops the old world's terrain: queued packets,
// the block store and all compile debt, while no packet is being applied.
void SectionPaletteAdmissionLane::clear_world_authority() {
    {
        std::lock_guard<std::mutex> ingest(ingest_mutex_);
        {
            std::lock_guard<std::mutex> lock(inbox_mutex_);
            inbox_.clear();
            inbox_section_count_ = 0;
        }
        if (terrain_store_ != nullptr) {
            terrain_store_->clear();
        }
        authority_transactions_.clear_world(compile_journal_, [this] {
            ready_queue_.clear();
            reset_transient_work_status();
        });
    }
    notify_work();
}

}  // namespace renderer::scene_async
