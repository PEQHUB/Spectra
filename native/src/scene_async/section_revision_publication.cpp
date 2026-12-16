#include "section_revision_publication.h"

#include <exception>
#include <type_traits>
#include <utility>

namespace renderer::scene_async {
using renderer::scene::NativeSectionProxySlot;
using renderer::scene::SectionProxyStagingRequest;

namespace {
SectionCompilePublicationToken token(const SectionProxyStagingRequest& request) {
    return {request.palette_identity_key, request.world_generation,
        request.palette_resource_generation, request.section_generation,
        request.palette_sequence_id, request.journal_revision};
}

SectionCompilePublicationToken token(const NativeSectionProxySlot& slot) {
    return {slot.palette_identity_key, slot.palette_world_generation,
        slot.palette_resource_generation, slot.section_generation,
        slot.palette_sequence_id, slot.palette_journal_revision};
}

bool owns_resources(const NativeSectionProxySlot& slot) {
    return renderer::scene::resident_section_blas_has_physical_handles(slot.blas)
        || slot.blas.built || slot.hit_data.built
        || slot.hit_data.material_buffer || slot.hit_data.material_memory
        || slot.hit_data.uv_buffer || slot.hit_data.uv_memory;
}
}  // namespace

renderer::scene::SectionProxyStagingResult stage_compiled_section_proxies(
    SectionCompileJournal& journal, renderer::scene::SectionProxyStore& store,
    std::vector<SectionProxyStagingRequest> requests, std::mutex* authority_mutex) {
    std::vector<SectionCompilePublicationToken> tokens;
    std::vector<SectionProxyStagingRequest> accepted;
    tokens.reserve(requests.size());
    accepted.reserve(requests.size());
    for (const auto& request : requests) tokens.push_back(token(request));
    renderer::scene::SectionProxyStagingResult result{};
    std::size_t stale = 0;
    std::unique_lock<std::mutex> transaction;
    if (authority_mutex) transaction = std::unique_lock(*authority_mutex);
    journal.with_compiled_ready_publication_mask(tokens, [&](auto mask, const auto& mark_resident) {
        for (std::size_t i = 0; i < requests.size(); ++i) {
            if (mask[i]) accepted.push_back(std::move(requests[i]));
            else ++stale;
        }
        if (!accepted.empty()) result = store.stage(std::move(accepted));
        for (const auto index : result.reused_indices) {
            const auto& slot = store.active_slots()[index];
            if (slot.active) mark_resident(slot.palette_identity_key, true);
        }
    });
    result.skipped += stale;
    return result;
}

renderer::scene::SectionProxyPublicationResult publish_compiled_section_proxies(
    SectionCompileJournal& journal, renderer::scene::SectionProxyStore& store,
    std::vector<NativeSectionProxySlot>& ready, std::size_t capacity,
    renderer::scene::SectionProxySlotDestroyer destroy, std::mutex* authority_mutex) {
    static_assert(std::is_nothrow_move_constructible_v<NativeSectionProxySlot>);
    std::vector<SectionCompilePublicationToken> tokens;
    std::vector<NativeSectionProxySlot> accepted;
    std::vector<NativeSectionProxySlot> deferred;
    std::vector<renderer::scene::SectionProxyPublicationDiscardEvent> stale;
    tokens.reserve(ready.size());
    accepted.reserve(ready.size());
    deferred.reserve(ready.size());
    stale.reserve(ready.size());
    // Retain ownership even if a destruction callback itself fails.
    store.retired_slots().reserve(store.retired_slots().size() + ready.size());
    for (const auto& slot : ready) tokens.push_back(token(slot));
    renderer::scene::SectionProxyPublicationResult result{};
    std::exception_ptr failure;
    std::unique_lock<std::mutex> transaction;
    if (authority_mutex) transaction = std::unique_lock(*authority_mutex);
    try {
        journal.with_compiled_ready_publication_mask(tokens, [&](auto mask, const auto& mark_resident) {
            for (std::size_t i = 0; i < ready.size(); ++i) {
                if (!mask[i]) {
                    const auto& slot = ready[i];
                    stale.push_back({slot.palette_identity_key, slot.dimension,
                        slot.section_key, slot.palette_sequence_id,
                        "discard-pending-ready-stale-compile-revision"});
                    continue;
                }
                accepted.push_back(std::move(ready[i]));
                ready[i] = {};
            }
            if (!accepted.empty()) result = store.publish_ready_borrowed(
                accepted, capacity, nullptr, &deferred);
            for (const auto index : result.changed_indices) {
                const auto& slot = store.active_slots()[index];
                if (slot.active) mark_resident(slot.palette_identity_key, true);
            }
        });
    } catch (...) {
        failure = std::current_exception();
    }
    if (transaction.owns_lock()) transaction.unlock();
    // Unconsumed, stale and duplicate inputs stay owned until after unlock.
    // Borrowed publication clears every input it transfers into live state.
    for (auto* slots : {&ready, &accepted, &deferred}) {
        for (auto& slot : *slots) {
            if (!owns_resources(slot)) continue;
            try {
                if (destroy) destroy(slot);
                slot = {};
            } catch (...) {
                if (!failure) failure = std::current_exception();
                slot.active = false;
                store.retired_slots().push_back(std::move(slot));
                slot = {};
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    ready.clear();
    result.discarded += stale.size();
    for (auto& event : stale) result.discard_events.push_back(std::move(event));
    return result;
}

renderer::scene::SectionProxyRetireResult retire_resolved_section_proxy(
    SectionCompileJournal& journal, renderer::scene::SectionProxyStore& store,
    SectionCompilePublicationToken resolution, std::string_view dimension,
    std::string_view section_key, std::mutex* authority_mutex) {
    resolution.resolved_no_surface = true;
    renderer::scene::SectionProxyRetireResult result{};
    std::unique_lock<std::mutex> transaction;
    if (authority_mutex) transaction = std::unique_lock(*authority_mutex);
    journal.with_compiled_ready_publication_mask({&resolution, 1}, [&](auto mask, const auto& mark_resident) {
        if (mask[0]) result = store.retire_by_identity(dimension, section_key);
        if (result.retired) mark_resident(store.retired_slots().back().palette_identity_key, false);
    });
    return result;
}

}  // namespace renderer::scene_async
