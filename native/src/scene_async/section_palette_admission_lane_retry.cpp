#include "scene_async/section_palette_admission_lane.h"
#include <utility>

namespace renderer::scene_async {

void SectionPaletteAdmissionLane::notify_work() {
    {
        std::lock_guard<std::mutex> lock(work_mutex_);
        ++work_epoch_;
    }
    work_cv_.notify_all();
}

void SectionPaletteAdmissionLane::notify_retry_progress() {
    compile_journal_.advance_retry_epoch();
    notify_work();
}

std::deque<SectionPaletteReadyAdmission> SectionPaletteAdmissionLane::drain_ready(
    const std::size_t max_count) {
    return ready_queue_.drain(max_count);
}

// A released or returned admission frees a ready-queue slot: wake the
// workers waiting for one.
void SectionPaletteAdmissionLane::release_ready_reservation(SectionPaletteReadyAdmission& admission) {
    if (ready_queue_.release_reservation(admission.reservation)) notify_work();
}

bool SectionPaletteAdmissionLane::compiled_ready_current(const SectionPaletteReadyAdmission& admission) const {
    return admission.world_generation != 0 && admission.journal_revision != 0
        && compile_journal_.compiled_ready_current(admission.identity_key,
            admission.world_generation, admission.resource_generation,
            admission.section_generation, admission.sequence_id, admission.journal_revision,
            !admission.admission.available
                && admission.admission.surface_resolution != renderer::scene::SectionSurfaceResolution::Unresolved);
}

void SectionPaletteAdmissionLane::requeue_ready_front(std::deque<SectionPaletteReadyAdmission> admissions) {
    if (ready_queue_.requeue_front(std::move(admissions))) notify_work();
}

void SectionPaletteAdmissionLane::requeue_ready_back(std::deque<SectionPaletteReadyAdmission> admissions) {
    if (ready_queue_.requeue_back(std::move(admissions))) notify_work();
}

}  // namespace renderer::scene_async
