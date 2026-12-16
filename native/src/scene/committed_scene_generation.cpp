#include "committed_scene_generation.h"

#include <algorithm>
#include <utility>

#include "section_trace_readiness.h"

namespace renderer::scene {
namespace {

using Record = CommittedSceneSlotTable::Record;

std::shared_ptr<const CommittedSceneGeneration> empty_generation() {
    return std::make_shared<const CommittedSceneGeneration>();
}

bool publication_is_stale(
    const CommittedSceneGeneration& current,
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation,
    const std::uint64_t scene_generation) {
    return world_generation < current.world_generation
        || (world_generation == current.world_generation
            && resource_generation < current.resource_generation)
        || (world_generation == current.world_generation
            && resource_generation == current.resource_generation
            && scene_generation < current.scene_generation);
}

bool publication_is_unchanged(
    const CommittedSceneGeneration& current,
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation,
    const std::uint64_t scene_generation) {
    return world_generation == current.world_generation
        && resource_generation == current.resource_generation
        && scene_generation == current.scene_generation;
}

bool slot_record_can_be_reused(
    const NativeSectionProxySlot& committed,
    const NativeSectionProxySlot& store) {
    // Compare every field that can change the immutable scene fact represented
    // by this record. Mutable scheduling/lifetime bookkeeping is deliberately
    // excluded: last_use_generation, retire-frame state, terrain_work_rank
    // and released CPU build payloads do not redefine product pixels.
    // proxy_hash covers geometry, material, sprite, PBR, and the derived emitter
    // manifest; the exact child publications below cover Vulkan allocation
    // identity and packed hit-data ownership.
    return committed.active == store.active
        && committed.non_empty == store.non_empty
        && committed.handle == store.handle
        && committed.generation == store.generation
        && committed.section_x == store.section_x
        && committed.section_y == store.section_y
        && committed.section_z == store.section_z
        && committed.quad_count == store.quad_count
        && committed.bounds_valid == store.bounds_valid
        && committed.min_x == store.min_x
        && committed.min_y == store.min_y
        && committed.min_z == store.min_z
        && committed.max_x == store.max_x
        && committed.max_y == store.max_y
        && committed.max_z == store.max_z
        && committed.dimension == store.dimension
        && committed.section_key == store.section_key
        && committed.source_hash == store.source_hash
        && committed.palette_identity_key == store.palette_identity_key
        && committed.palette_sequence_id == store.palette_sequence_id
        && committed.palette_world_generation == store.palette_world_generation
        && committed.palette_journal_revision == store.palette_journal_revision
        && committed.palette_resource_generation
            == store.palette_resource_generation
        && committed.section_generation == store.section_generation
        && committed.proxy_hash == store.proxy_hash
        && committed.blas_hash == store.blas_hash
        && committed.blas.generation_publication.binding
            == store.blas.generation_publication.binding
        && committed.hit_data.generation == store.hit_data.generation
        && committed.textures == store.textures;
}

// Every inactive store slot is the same empty record.
const Record& empty_slot_record() {
    static const Record record = std::make_shared<const NativeSectionProxySlot>();
    return record;
}

bool record_can_be_reused(
    const NativeSectionProxySlot& committed,
    const NativeSectionProxySlot& store) {
    return committed.active || store.active
        ? slot_record_can_be_reused(committed, store)
        : true;
}

Record slot_record(const NativeSectionProxySlot& slot) {
    return slot.active
        ? std::make_shared<const NativeSectionProxySlot>(slot)
        : empty_slot_record();
}

// One slot's share of the generation's ready and stale-resource counts.
void count_slot(
    CommittedSceneGeneration& generation,
    const NativeSectionProxySlot& slot,
    const bool add) {
    if (!slot.active || !slot.non_empty) {
        return;
    }
    const bool stale = slot.palette_resource_generation != generation.resource_generation;
    if (!stale && !section_proxy_trace_resources_ready(slot)) {
        return;
    }
    std::size_t& counted = stale
        ? generation.stale_resource_slot_count
        : generation.ready_slot_count;
    if (add) {
        ++counted;
    } else {
        --counted;
    }
}

using Chunk = std::array<Record, CommittedSceneSlotTable::kChunkRecords>;

std::shared_ptr<Chunk> empty_chunk() {
    auto chunk = std::make_shared<Chunk>();
    chunk->fill(empty_slot_record());
    return chunk;
}

}  // namespace

CommittedSceneGenerationOwner::CommittedSceneGenerationOwner()
    : current_(empty_generation()) {}

std::shared_ptr<const CommittedSceneGeneration>
CommittedSceneGenerationOwner::acquire() const {
    return current_.load(std::memory_order_acquire);
}

CommittedScenePublishResult CommittedSceneGenerationOwner::publish(
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation,
    const std::uint64_t scene_generation,
    const std::uint64_t access_generation,
    const std::vector<NativeSectionProxySlot>& active_slots,
    const std::vector<std::size_t>* changed_indices) {
    constexpr std::size_t kChunk = CommittedSceneSlotTable::kChunkRecords;
    std::shared_ptr<const CommittedSceneGeneration> observed = acquire();
    for (;;) {
        if (publication_is_stale(
                *observed, world_generation, resource_generation, scene_generation)) {
            return CommittedScenePublishResult::RejectedStale;
        }
        if (publication_is_unchanged(
                *observed, world_generation, resource_generation, scene_generation)) {
            return CommittedScenePublishResult::Unchanged;
        }

        auto next = std::make_shared<CommittedSceneGeneration>();
        next->world_generation = world_generation;
        next->resource_generation = resource_generation;
        next->scene_generation = scene_generation;
        next->access_generation = access_generation;
        const CommittedSceneSlotTable& previous = observed->active_slots;
        CommittedSceneSlotTable& table = next->active_slots;
        const bool same_root_domain =
            observed->world_generation == world_generation
            && observed->resource_generation == resource_generation;
        const std::size_t chunk_count = (active_slots.size() + kChunk - 1) / kChunk;

        if (same_root_domain && changed_indices != nullptr
            && active_slots.size() >= previous.size()) {
            // Only the named slots and any new ones can differ: every other
            // chunk stays shared, and each touched chunk is copied once.
            next->ready_slot_count = observed->ready_slot_count;
            next->stale_resource_slot_count = observed->stale_resource_slot_count;
            table.chunks_ = previous.chunks_;
            std::vector<Chunk*> writable(chunk_count, nullptr);
            for (std::size_t chunk = table.chunks_.size(); chunk < chunk_count; ++chunk) {
                std::shared_ptr<Chunk> fresh = empty_chunk();
                writable[chunk] = fresh.get();
                table.chunks_.push_back(std::move(fresh));
            }
            table.size_ = active_slots.size();
            std::vector<std::size_t> indices(*changed_indices);
            for (std::size_t index = previous.size(); index < active_slots.size(); ++index) {
                indices.push_back(index);
            }
            std::sort(indices.begin(), indices.end());
            indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
            for (const std::size_t index : indices) {
                if (index >= active_slots.size()) {
                    continue;
                }
                const Record& old_record =
                    index < previous.size() ? previous.record(index) : empty_slot_record();
                if (record_can_be_reused(*old_record, active_slots[index])) {
                    continue;
                }
                Chunk*& chunk = writable[index / kChunk];
                if (chunk == nullptr) {
                    auto copy = std::make_shared<Chunk>(*table.chunks_[index / kChunk]);
                    chunk = copy.get();
                    table.chunks_[index / kChunk] = std::move(copy);
                }
                count_slot(*next, *old_record, false);
                Record record = slot_record(active_slots[index]);
                count_slot(*next, *record, true);
                (*chunk)[index % kChunk] = std::move(record);
                next->copied_slot_indices.push_back(index);
            }
        } else {
            // Every slot is compared; a record equal to the previous
            // generation's at the same index stays shared.
            table.chunks_.reserve(chunk_count);
            for (std::size_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                std::shared_ptr<Chunk> chunk = empty_chunk();
                const std::size_t first = chunk_index * kChunk;
                const std::size_t last = std::min(active_slots.size(), first + kChunk);
                for (std::size_t index = first; index < last; ++index) {
                    const NativeSectionProxySlot& slot = active_slots[index];
                    Record record;
                    if (same_root_domain
                        && index < previous.size()
                        && record_can_be_reused(previous[index], slot)) {
                        record = previous.record(index);
                    } else {
                        record = slot_record(slot);
                        next->copied_slot_indices.push_back(index);
                    }
                    count_slot(*next, *record, true);
                    (*chunk)[index - first] = std::move(record);
                }
                table.chunks_.push_back(std::move(chunk));
            }
            table.size_ = active_slots.size();
        }
        next->resource_generation_consistent = next->stale_resource_slot_count == 0;
        std::shared_ptr<const CommittedSceneGeneration> immutable_next = std::move(next);

        if (current_.compare_exchange_weak(
                observed,
                immutable_next,
                std::memory_order_release,
                std::memory_order_acquire)) {
            return CommittedScenePublishResult::Published;
        }
    }
}

void CommittedSceneGenerationOwner::reset() {
    current_.store(empty_generation(), std::memory_order_release);
}

}  // namespace renderer::scene
