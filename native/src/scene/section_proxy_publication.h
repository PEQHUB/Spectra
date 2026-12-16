#ifndef NATIVE_RENDERER_SCENE_SECTION_PROXY_PUBLICATION_H
#define NATIVE_RENDERER_SCENE_SECTION_PROXY_PUBLICATION_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "section_proxy_lifecycle.h"
#include "section_store.h"

namespace renderer::scene {

struct SectionProxyStoreIndex;

using SectionProxySlotDestroyer = void (*)(NativeSectionProxySlot& slot);

struct SectionProxyPublicationRetireEvent {
    SectionProxyRetireResult retired;
    std::string reason;
};

struct SectionProxyPublicationDiscardEvent {
    std::string identity_key;
    std::string dimension;
    std::string section_key;
    std::uint64_t sequence_id = 0;
    std::string reason;
};

struct SectionProxyPublicationResult {
    // Ready slots committed to product scene state: reused, inserted, or replaced.
    // Incoming slots discarded at the slot capacity are not product progress.
    std::size_t published = 0;
    std::size_t reused = 0;
    std::size_t inserted = 0;
    std::size_t replaced = 0;
    std::size_t evicted = 0;
    std::size_t discarded = 0;
    // Residency budget eviction after the publication: the bytes the evicted
    // sections held and the ring of the nearest evicted column (-1 when none
    // in the camera's dimension).
    std::uint64_t evicted_bytes = 0;
    int evicted_nearest_ring = -1;
    // Active slots this publication wrote; retire events name the rest.
    std::vector<std::size_t> changed_indices;
    std::vector<SectionProxyPublicationRetireEvent> retire_events;
    std::vector<SectionProxyPublicationDiscardEvent> discard_events;
};

// Whether a ready slot would publish: it replaces a resident identity or the
// active slots are below `capacity`. Nothing is evicted to make room;
// residency eviction keeps the active slots under their watermarks.
bool native_section_proxy_ready_publication_would_commit(
    const std::vector<NativeSectionProxySlot>& active_slots,
    const NativeSectionProxySlot& incoming_slot,
    std::size_t capacity,
    SectionProxyStoreIndex* store_index = nullptr);

SectionProxyPublicationResult publish_ready_native_section_proxy_slots(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::vector<NativeSectionProxySlot> ready_slots,
    std::size_t capacity,
    std::uint64_t& generation,
    std::uint64_t& access_generation,
    SectionProxySlotDestroyer destroy_slot,
    SectionProxyStoreIndex* store_index = nullptr);

// Caller keeps ownership of unconsumed inputs if publication throws.
SectionProxyPublicationResult publish_ready_native_section_proxy_slots_borrowed(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::vector<NativeSectionProxySlot>& ready_slots,
    std::size_t capacity,
    std::uint64_t& generation,
    std::uint64_t& access_generation,
    SectionProxySlotDestroyer destroy_slot,
    SectionProxyStoreIndex* store_index,
    std::vector<NativeSectionProxySlot>* deferred_destroy);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_PROXY_PUBLICATION_H
