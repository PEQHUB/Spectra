#include "section_palette_admission_lane.h"
#include "section_revision_publication.h"

namespace renderer::scene_async {

renderer::scene::SectionProxyRetireResult SectionPaletteAdmissionLane::retire_no_surface_current(
    renderer::scene::SectionProxyStore& store, const SectionPaletteReadyAdmission& admission) {
    const auto resolution = admission.admission.surface_resolution;
    if (admission.admission.available || (resolution != renderer::scene::SectionSurfaceResolution::Empty
        && resolution != renderer::scene::SectionSurfaceResolution::Occluded
        && resolution != renderer::scene::SectionSurfaceResolution::Invisible
        && resolution != renderer::scene::SectionSurfaceResolution::Omitted
        && resolution != renderer::scene::SectionSurfaceResolution::BakedEmpty)) return {};
    return retire_resolved_section_proxy(compile_journal_, store,
        {admission.identity_key, admission.world_generation, admission.resource_generation,
            admission.section_generation, admission.sequence_id, admission.journal_revision, true},
        admission.dimension, admission.section_key, &authority_transactions_.publication_mutex());
}

renderer::scene::SectionProxyStagingResult SectionPaletteAdmissionLane::stage_current(
    renderer::scene::SectionProxyStore& store,
    std::vector<renderer::scene::SectionProxyStagingRequest> requests) {
    return stage_compiled_section_proxies(compile_journal_, store, std::move(requests),
        &authority_transactions_.publication_mutex());
}

renderer::scene::SectionProxyPublicationResult SectionPaletteAdmissionLane::publish_current(
    renderer::scene::SectionProxyStore& store,
    std::vector<renderer::scene::NativeSectionProxySlot>& ready,
    std::size_t capacity, renderer::scene::SectionProxySlotDestroyer destroy) {
    return publish_compiled_section_proxies(compile_journal_, store, ready, capacity, destroy,
        &authority_transactions_.publication_mutex());
}

renderer::scene::SectionProxyPublicationResult SectionPaletteAdmissionLane::relieve_residency_pressure(
    renderer::scene::SectionProxyStore& store) {
    const std::scoped_lock transaction(authority_transactions_.publication_mutex());
    return store.relieve_residency_pressure();
}

bool SectionPaletteAdmissionLane::compiled_ready_current(
    const renderer::scene::NativeSectionProxySlot& slot) const {
    return compile_journal_.compiled_ready_current(slot.palette_identity_key,
        slot.palette_world_generation, slot.palette_resource_generation,
        slot.section_generation, slot.palette_sequence_id, slot.palette_journal_revision);
}

}  // namespace renderer::scene_async
