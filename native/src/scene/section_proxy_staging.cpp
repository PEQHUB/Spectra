#include "section_proxy_staging.h"

#include <utility>

#include "geometry_payload_hash.h"
#include "section_proxy_admission.h"
#include "section_proxy_index.h"

namespace renderer::scene {
namespace {

std::string staging_identity_key(const SectionAdmissionStatus& status) {
    return section_proxy_identity_key(status.dimension, status.section_key);
}

std::string geometry_blas_hash_or_compute(
    const WorldRtSectionPayload& geometry) {
    return geometry.blas_hash.empty()
        ? geometry_blas_hash(geometry.vertices, geometry.quad_count)
        : geometry.blas_hash;
}

bool active_slot_matches_ready_payload(
    NativeSectionProxySlot& existing,
    const SectionAdmissionStatus& status,
    const WorldRtSectionPayload& geometry) {
    return existing.proxy_hash == geometry.payload_hash
        && (existing.blas_hash.empty()
            ? geometry_blas_hash(existing.vertices, existing.quad_count)
            : existing.blas_hash) == geometry_blas_hash_or_compute(geometry)
        && existing.blas.built
        && existing.hit_data.built
        && existing.active
        && section_identity_matches(
            existing.dimension,
            existing.section_key,
            status.dimension,
            status.section_key);
}

}  // namespace

SectionProxyStagingResult stage_native_section_proxy_slots(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<SectionProxyStagingRequest> requests,
    std::uint64_t& next_handle,
    std::uint64_t& generation,
    std::uint64_t& access_generation,
    SectionProxyStoreIndex* store_index) {
    SectionProxyStagingResult result{};
    result.cancel_identity_keys.reserve(requests.size());
    result.pending_slots.reserve(requests.size());
    std::vector<std::pair<std::size_t, SectionProxyStagingRequest*>> reused;
    reused.reserve(requests.size());

    SectionProxyStoreIndex local_index{};
    SectionProxyStoreIndex& index =
        store_index == nullptr ? local_index : *store_index;
    if (store_index == nullptr) {
        index = build_section_proxy_store_index(active_slots);
    }
    for (SectionProxyStagingRequest& request : requests) {
        if (!request.status.available) {
            ++result.skipped;
            continue;
        }

        ++result.accepted;
        const std::size_t existing_index =
            find_section_proxy_index_by_identity(
                active_slots,
                index,
                request.status.dimension,
                request.status.section_key);
        if (existing_index != kInvalidSectionProxyIndex) {
            NativeSectionProxySlot& existing = active_slots[existing_index];
            if (active_slot_matches_ready_payload(
                    existing,
                    request.status,
                    request.geometry)
                && existing.palette_resource_generation == request.palette_resource_generation
                && resident_section_blas_generation_matches_physical_slot(existing.blas)
                && existing.blas.generation_publication.binding->resource_generation
                    == request.palette_resource_generation) {
                result.active_metadata_changed |=
                    existing.source_hash != request.status.native_hash
                    || existing.palette_identity_key != request.palette_identity_key
                    || existing.palette_sequence_id != request.palette_sequence_id
                    || existing.palette_world_generation != request.world_generation
                    || existing.palette_journal_revision != request.journal_revision
                    || existing.section_generation != request.section_generation;
                reused.emplace_back(existing_index, &request);
                result.cancel_identity_keys.push_back(staging_identity_key(request.status));
                ++result.reused;
                continue;
            }
        }

        const std::uint64_t handle = existing_index != kInvalidSectionProxyIndex
            ? active_slots[existing_index].handle
            : next_handle++;
        NativeSectionProxySlot pending =
            make_native_section_proxy_slot(
                request.status,
                std::move(request.geometry),
                handle,
                generation,
                access_generation);
        pending.palette_identity_key = std::move(request.palette_identity_key);
        pending.palette_sequence_id = request.palette_sequence_id;
        pending.palette_resource_generation = request.palette_resource_generation;
        pending.section_generation = request.section_generation;
        pending.palette_world_generation = request.world_generation;
        pending.palette_journal_revision = request.journal_revision;
        pending.terrain_work_rank = request.terrain_work_rank;
        pending.blas = {};
        pending.hit_data = {};
        result.cancel_identity_keys.push_back(staging_identity_key(request.status));
        result.pending_slots.push_back(std::move(pending));
        ++result.queued;
    }

    // All geometry validation, allocation and cancellation-key construction
    // must succeed before the first active metadata mutation.
    for (auto [slot_index, request_ptr] : reused) {
        auto& existing = active_slots[slot_index];
        auto& request = *request_ptr;
        existing.source_hash = std::move(request.status.native_hash);
        existing.palette_identity_key = std::move(request.palette_identity_key);
        existing.palette_sequence_id = request.palette_sequence_id;
        existing.palette_resource_generation = request.palette_resource_generation;
        existing.section_generation = request.section_generation;
        existing.palette_world_generation = request.world_generation;
        existing.palette_journal_revision = request.journal_revision;
        existing.terrain_work_rank = request.terrain_work_rank;
        result.reused_indices.push_back(slot_index);
    }
    return result;
}

}  // namespace renderer::scene
