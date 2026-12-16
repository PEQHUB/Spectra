#include "scene_async/section_palette_ready_queue.h"

namespace renderer::scene_async {

bool SectionPaletteReadyQueue::remove_older(
    std::string_view identity_key,
    std::uint64_t sequence_id) {
    if (identity_key.empty()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(reservation_state_->mutex);
    const auto existing = ready_by_identity_.find(std::string(identity_key));
    if (existing != ready_by_identity_.end()
        && existing->second->sequence_id < sequence_id) {
        erase_ready_ref(existing);
        return true;
    }
    return false;
}

bool SectionPaletteReadyQueue::remove_stale(
    std::string_view identity_key,
    std::uint64_t sequence_id) {
    if (identity_key.empty()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(reservation_state_->mutex);
    const auto existing = ready_by_identity_.find(std::string(identity_key));
    if (existing != ready_by_identity_.end()
        && (sequence_id == 0 || existing->second->sequence_id <= sequence_id)) {
        erase_ready_ref(existing);
        return true;
    }
    return false;
}

}  // namespace renderer::scene_async
