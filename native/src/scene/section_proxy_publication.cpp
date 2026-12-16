#include "section_proxy_publication.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "section_proxy_index.h"
#include "section_trace_readiness.h"

namespace renderer::scene {

namespace {

bool proxy_slot_ready_for_publication(const NativeSectionProxySlot& slot) {
    return section_proxy_trace_resources_ready(slot)
        && resident_section_blas_generation_matches_physical_slot(slot.blas)
        && slot.blas.generation_publication.binding->resource_generation
            == slot.palette_resource_generation;
}

void destroy_discarded_slot(
    NativeSectionProxySlot& slot,
    SectionProxySlotDestroyer destroy_slot,
    std::vector<NativeSectionProxySlot>* deferred_destroy) {
    if (deferred_destroy != nullptr) {
        deferred_destroy->push_back(std::move(slot));
        slot = {};
        return;
    }
    if (destroy_slot != nullptr) {
        destroy_slot(slot);
    } else {
        slot = {};
    }
}

}  // namespace

bool native_section_proxy_ready_publication_would_commit(
    const std::vector<NativeSectionProxySlot>& active_slots,
    const NativeSectionProxySlot& incoming_slot,
    const std::size_t capacity,
    SectionProxyStoreIndex* store_index) {
    if (!proxy_slot_ready_for_publication(incoming_slot)) {
        return false;
    }

    SectionProxyStoreIndex local_index{};
    SectionProxyStoreIndex& index =
        store_index == nullptr ? local_index : *store_index;
    if (store_index == nullptr) {
        index = build_section_proxy_store_index(active_slots);
    }
    const std::size_t existing_index =
        find_section_proxy_index_by_identity(
            active_slots,
            index,
            incoming_slot.dimension,
            incoming_slot.section_key);
    return existing_index != kInvalidSectionProxyIndex
        || index.active_count < capacity;
}

SectionProxyPublicationResult publish_ready_native_section_proxy_slots(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::vector<NativeSectionProxySlot> ready_slots,
    std::size_t capacity,
    std::uint64_t& generation,
    std::uint64_t& access_generation,
    SectionProxySlotDestroyer destroy_slot,
    SectionProxyStoreIndex* store_index) {
    return publish_ready_native_section_proxy_slots_borrowed(
        active_slots, retired_slots, ready_slots, capacity, generation,
        access_generation, destroy_slot, store_index, nullptr);
}

SectionProxyPublicationResult publish_ready_native_section_proxy_slots_borrowed(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::vector<NativeSectionProxySlot>& ready_slots,
    std::size_t capacity,
    std::uint64_t& generation,
    std::uint64_t& access_generation,
    SectionProxySlotDestroyer destroy_slot,
    SectionProxyStoreIndex* store_index,
    std::vector<NativeSectionProxySlot>* deferred_destroy) {
    SectionProxyPublicationResult result{};
    SectionProxyStoreIndex local_index{};
    SectionProxyStoreIndex& index =
        store_index == nullptr ? local_index : *store_index;
    if (store_index == nullptr) {
        index = build_section_proxy_store_index(active_slots);
    }
    retired_slots.reserve(retired_slots.size() + ready_slots.size());
    result.retire_events.reserve(ready_slots.size());
    result.discard_events.reserve(ready_slots.size());

    for (NativeSectionProxySlot& slot : ready_slots) {
        if (!proxy_slot_ready_for_publication(slot)) {
            throw std::runtime_error("pending native section proxy was published before resources were ready");
        }

        const std::size_t existing_index =
            find_section_proxy_index_by_identity(
                active_slots,
                index,
                slot.dimension,
                slot.section_key);
        if (existing_index != kInvalidSectionProxyIndex) {
            NativeSectionProxySlot& existing = active_slots[existing_index];
            if (existing.proxy_hash == slot.proxy_hash
                && existing.blas.built
                && existing.hit_data.built
                && existing.palette_resource_generation
                    == slot.palette_resource_generation
                && resident_section_blas_generation_matches_physical_slot(
                    existing.blas)) {
                if (existing.source_hash != slot.source_hash
                    || existing.palette_identity_key != slot.palette_identity_key
                    || existing.palette_sequence_id != slot.palette_sequence_id
                    || existing.palette_world_generation != slot.palette_world_generation
                    || existing.palette_journal_revision != slot.palette_journal_revision
                    || existing.section_generation != slot.section_generation) ++generation;
                existing.section_generation = slot.section_generation;
                existing.palette_world_generation = slot.palette_world_generation;
                existing.palette_journal_revision = slot.palette_journal_revision;
                existing.source_hash = slot.source_hash;
                existing.palette_identity_key = std::move(slot.palette_identity_key);
                existing.palette_sequence_id = slot.palette_sequence_id;
                existing.palette_resource_generation = slot.palette_resource_generation;
                destroy_discarded_slot(slot, destroy_slot, deferred_destroy);
                result.changed_indices.push_back(existing_index);
                ++result.published;
                ++result.reused;
                ++result.discarded;
                continue;
            }

            slot.generation = ++generation;
            slot.last_use_generation = ++access_generation;
            SectionProxyRetireResult replaced{};
            replaced.retired = true;
            replaced.dimension = existing.dimension;
            replaced.section_key = existing.section_key;
            replaced.retired_index = existing_index;
            SectionProxyPublicationRetireEvent retire_event{
                replaced,
                "replace-after-pending-ready"};
            if (resident_section_blas_has_physical_handles(existing.blas)
                && !resident_section_blas_generation_matches_physical_slot(
                    existing.blas)) {
                throw std::runtime_error(
                    "section-proxy-publish-replace-blas-publication-mismatch");
            }
            reindex_active_section_proxy_slot(index, existing, slot, existing_index);
            existing.active = false;
            retired_slots.push_back(std::move(existing));
            active_slots[existing_index] = std::move(slot);
            slot = {};
            result.changed_indices.push_back(existing_index);
            result.retire_events.push_back(std::move(retire_event));
            ++result.published;
            ++result.replaced;
            continue;
        }

        if (index.active_count >= capacity) {
            // Callers publish only what would commit; a slot the table has
            // no room for goes back to the journal instead of displacing one.
            result.discard_events.push_back(
                SectionProxyPublicationDiscardEvent{
                    slot.palette_identity_key,
                    slot.dimension,
                    slot.section_key,
                    slot.palette_sequence_id,
                    "discard-pending-ready-capacity"});
            destroy_discarded_slot(slot, destroy_slot, deferred_destroy);
            ++result.discarded;
            continue;
        }

        slot.generation = ++generation;
        slot.last_use_generation = ++access_generation;
        std::size_t inserted_index = take_inactive_section_proxy_index(index, active_slots);
        if (inserted_index != kInvalidSectionProxyIndex) {
            active_slots[inserted_index] = std::move(slot);
        } else {
            active_slots.push_back(std::move(slot));
            inserted_index = active_slots.size() - 1u;
        }
        slot = {};
        remember_active_section_proxy_slot(index, active_slots[inserted_index], inserted_index);
        result.changed_indices.push_back(inserted_index);
        ++result.published;
        ++result.inserted;
    }

    return result;
}

}  // namespace renderer::scene
