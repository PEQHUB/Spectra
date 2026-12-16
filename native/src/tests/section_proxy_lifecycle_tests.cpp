#include <algorithm>
#include <cctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../scene/scene.h"
#include "../scene/section_proxy_admission.h"
#include "../scene/section_proxy_index.h"
#include "../scene/section_proxy_lifecycle.h"
#include "../scene/section_proxy_publication.h"
#include "../scene/section_proxy_resources.h"
#include "../scene/section_proxy_staging.h"
#include "../scene/section_proxy_store.h"
#include "section_scene_test_support.h"

namespace {

using namespace renderer::tests;

int g_published_proxy_destroy_calls = 0;

void destroy_published_proxy_slot(renderer::scene::NativeSectionProxySlot& slot) {
    ++g_published_proxy_destroy_calls;
    slot = {};
}

renderer::scene::NativeSectionProxySlot ready_proxy_slot(
    std::string section_key,
    std::string source_hash,
    std::string payload_hash) {
    renderer::scene::NativeSectionProxySlot slot =
        proxy_slot(std::move(section_key), std::move(source_hash), std::move(payload_hash));
    mark_proxy_resources_built(slot);
    return slot;
}

void set_ready_proxy_dimension(
    renderer::scene::NativeSectionProxySlot& slot,
    std::string dimension) {
    slot.dimension = std::move(dimension);
    slot.blas.dimension = slot.dimension;
    renderer::scene::publish_resident_section_blas_generation(
        slot.blas,
        slot.palette_resource_generation);
}

renderer::seam::TerrainWorkRank terrain_rank(
    std::uint32_t ring_rank,
    bool required_local_ring,
    float distance_squared,
    std::uint64_t priority_origin_epoch = 1) {
    renderer::seam::TerrainWorkRank rank{};
    rank.priority_origin_epoch = priority_origin_epoch;
    rank.ring_rank = ring_rank;
    rank.flags = required_local_ring ? renderer::seam::kTerrainWorkFlagRequiredLocalRing : 0;
    rank.distance_squared = distance_squared;
    return rank;
}

void test_make_native_section_proxy_slot_accepts_moved_geometry() {
    std::uint64_t generation = 10;
    std::uint64_t access_generation = 20;
    const renderer::scene::SectionAdmissionStatus status =
        proxy_status("1,2,-3", "source-move");
    WorldRtSectionPayload geometry =
        proxy_geometry("1,2,-3", "payload-move");
    geometry.texture_slots = {3u};
    const std::vector<float> expected_vertices = geometry.vertices;
    const std::vector<float> expected_uvs = geometry.uvs;
    const std::vector<std::int32_t> expected_materials = geometry.materials;
    const std::vector<std::uint32_t> expected_texture_slots = geometry.texture_slots;
    const std::string expected_blas_hash = geometry.blas_hash;

    renderer::scene::NativeSectionProxySlot slot =
        renderer::scene::make_native_section_proxy_slot(
            status,
            std::move(geometry),
            101,
            generation,
            access_generation);

    require(slot.active, "moved proxy slot is active");
    require(slot.section_key == "1,2,-3", "moved proxy slot section key");
    require(slot.proxy_hash == "payload-move", "moved proxy slot payload hash");
    require(slot.blas_hash == expected_blas_hash, "moved proxy slot blas hash");
    require(slot.vertices == expected_vertices, "moved proxy slot vertices");
    require(slot.uvs == expected_uvs, "moved proxy slot uvs");
    require(slot.materials == expected_materials, "moved proxy slot materials");
    require(slot.texture_slots == expected_texture_slots, "moved proxy slot texture slots");
    require_equal_u64(generation, 11, "moved proxy slot generation");
    require_equal_u64(access_generation, 21, "moved proxy slot access generation");
}

void test_proxy_store_index_tracks_active_and_trace_ready_counts() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    active_slots.push_back(ready_proxy_slot("0,0,0", "source-ready", "payload-ready"));
    active_slots.push_back(proxy_slot("1,0,0", "source-active", "payload-active"));
    active_slots.push_back(renderer::scene::NativeSectionProxySlot{});

    renderer::scene::SectionProxyStoreIndex index =
        renderer::scene::build_section_proxy_store_index(active_slots);

    require_equal(static_cast<int>(index.active_count), 2, "proxy index counts active slots");
    require_equal(static_cast<int>(index.ready_count), 1, "proxy index counts only trace-ready slots");

    mark_proxy_resources_built(active_slots[1]);
    renderer::scene::reindex_active_section_proxy_slot(
        index,
        proxy_slot("1,0,0", "source-active", "payload-active"),
        active_slots[1],
        1);
    require_equal(static_cast<int>(index.active_count), 2, "proxy index reindex preserves active count");
    require_equal(static_cast<int>(index.ready_count), 2, "proxy index reindex promotes ready count");
}

void test_proxy_index_reindex_identity_change_handles_empty_dimension_wildcard() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    active_slots.push_back(proxy_slot("0,0,0", "source-old", "payload-old"));
    active_slots[0].dimension = "hash:overworld";

    renderer::scene::SectionProxyStoreIndex index =
        renderer::scene::build_section_proxy_store_index(active_slots);
    const renderer::scene::NativeSectionProxySlot old_slot = active_slots[0];
    renderer::scene::NativeSectionProxySlot wildcard_slot = old_slot;
    wildcard_slot.dimension.clear();

    renderer::scene::reindex_active_section_proxy_slot(
        index,
        old_slot,
        wildcard_slot,
        0);
    active_slots[0] = wildcard_slot;

    require(
        renderer::scene::find_section_proxy_index_by_identity(
            active_slots,
            index,
            "hash:overworld",
            "0,0,0") == renderer::scene::kInvalidSectionProxyIndex,
        "identity-changing reindex removes the old exact dimension");
    require_equal(
        static_cast<int>(
            renderer::scene::find_section_proxy_index_by_identity(
                active_slots,
                index,
                "",
                "0,0,0")),
        0,
        "identity-changing reindex preserves empty-dimension wildcard lookup");
    require_equal(
        static_cast<int>(index.section_key_indices.at("0,0,0").size()),
        1,
        "wildcard reindex preserves one section-key index");
    require_equal(
        static_cast<int>(index.section_key_indices.at("0,0,0")[0]),
        0,
        "wildcard reindex preserves the same slot index");

    const renderer::scene::NativeSectionProxySlot qualified_slot = [&]() {
        renderer::scene::NativeSectionProxySlot replacement = wildcard_slot;
        replacement.dimension = "hash:nether";
        return replacement;
    }();
    renderer::scene::reindex_active_section_proxy_slot(
        index,
        wildcard_slot,
        qualified_slot,
        0);
    active_slots[0] = qualified_slot;

    require_equal(
        static_cast<int>(
            renderer::scene::find_section_proxy_index_by_identity(
                active_slots,
                index,
                "hash:nether",
                "0,0,0")),
        0,
        "wildcard-to-exact reindex publishes the new exact dimension");
    require(
        renderer::scene::find_section_proxy_index_by_identity(
            active_slots,
            index,
            "hash:overworld",
            "0,0,0") == renderer::scene::kInvalidSectionProxyIndex,
        "wildcard-to-exact reindex does not resurrect the old dimension");
}

void test_proxy_index_reindex_active_inactive_transitions() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    active_slots.push_back(ready_proxy_slot("1,0,0", "source-ready", "payload-ready"));
    active_slots[0].dimension = "hash:overworld";
    active_slots[0].blas.dimension = active_slots[0].dimension;

    renderer::scene::SectionProxyStoreIndex index =
        renderer::scene::build_section_proxy_store_index(active_slots);
    require_equal(static_cast<int>(index.active_count), 1, "active-to-inactive initial active count");
    require_equal(static_cast<int>(index.ready_count), 1, "active-to-inactive initial ready count");

    const renderer::scene::NativeSectionProxySlot old_slot = active_slots[0];
    renderer::scene::NativeSectionProxySlot inactive_slot = old_slot;
    inactive_slot.active = false;
    renderer::scene::reindex_active_section_proxy_slot(
        index,
        old_slot,
        inactive_slot,
        0);
    active_slots[0] = inactive_slot;

    require_equal(static_cast<int>(index.active_count), 0, "active-to-inactive decrements active count");
    require_equal(static_cast<int>(index.ready_count), 0, "active-to-inactive decrements ready count");
    require(
        renderer::scene::find_section_proxy_index_by_identity(
            active_slots,
            index,
            "hash:overworld",
            "1,0,0") == renderer::scene::kInvalidSectionProxyIndex,
        "active-to-inactive removes exact identity");
    require(
        index.section_key_indices.find("1,0,0") == index.section_key_indices.end(),
        "active-to-inactive removes section-key mapping");

    renderer::scene::NativeSectionProxySlot active_slot = inactive_slot;
    active_slot.active = true;
    renderer::scene::reindex_active_section_proxy_slot(
        index,
        inactive_slot,
        active_slot,
        0);
    active_slots[0] = active_slot;

    require_equal(static_cast<int>(index.active_count), 1, "inactive-to-active restores active count");
    require_equal(static_cast<int>(index.ready_count), 1, "inactive-to-active restores ready count");
    require_equal(
        static_cast<int>(
            renderer::scene::find_section_proxy_index_by_identity(
                active_slots,
                index,
                "hash:overworld",
                "1,0,0")),
        0,
        "inactive-to-active restores exact identity");
}

void test_proxy_index_reindex_preserves_section_key_deque_without_duplicate_slot() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    active_slots.push_back(proxy_slot("2,0,0", "source-overworld", "payload-overworld"));
    active_slots[0].dimension = "hash:overworld";
    active_slots.push_back(proxy_slot("2,0,0", "source-nether", "payload-nether"));
    active_slots[1].dimension = "hash:nether";

    renderer::scene::SectionProxyStoreIndex index =
        renderer::scene::build_section_proxy_store_index(active_slots);
    const renderer::scene::NativeSectionProxySlot old_slot = active_slots[0];
    renderer::scene::NativeSectionProxySlot replacement = old_slot;
    replacement.dimension = "hash:end";

    renderer::scene::reindex_active_section_proxy_slot(
        index,
        old_slot,
        replacement,
        0);
    active_slots[0] = replacement;

    const std::deque<std::size_t>& section_indices =
        index.section_key_indices.at("2,0,0");
    require_equal(static_cast<int>(section_indices.size()), 2, "section-key deque preserves both slots");
    require_equal(static_cast<int>(section_indices[0]), 1, "section-key deque preserves existing sibling first");
    require_equal(static_cast<int>(section_indices[1]), 0, "section-key deque appends reindexed slot once");
    require(
        renderer::scene::find_section_proxy_index_by_identity(
            active_slots,
            index,
            "hash:overworld",
            "2,0,0") == renderer::scene::kInvalidSectionProxyIndex,
        "section-key deque reindex removes the old exact identity");
    require_equal(
        static_cast<int>(
            renderer::scene::find_section_proxy_index_by_identity(
                active_slots,
                index,
                "hash:end",
                "2,0,0")),
        0,
        "section-key deque reindex publishes the new exact identity");
}

renderer::scene::NativeSectionProxySlot column_proxy_slot(
    std::string section_key,
    const int section_x,
    const int section_z,
    const std::uint64_t bytes) {
    renderer::scene::NativeSectionProxySlot slot =
        proxy_slot(std::move(section_key), "source", "payload");
    slot.section_x = section_x;
    slot.section_z = section_z;
    slot.blas.vertex_allocation_size = bytes;
    return slot;
}

bool same_columns(
    const renderer::scene::SectionProxyStoreIndex& kept,
    const renderer::scene::SectionProxyStoreIndex& rebuilt) {
    const auto column_count = [](const renderer::scene::SectionProxyStoreIndex& index) {
        std::size_t count = 0;
        for (const renderer::scene::SectionProxyDimensionColumns& dimension : index.dimensions) {
            count += dimension.columns.size();
        }
        return count;
    };
    if (kept.active_bytes != rebuilt.active_bytes
        || column_count(kept) != column_count(rebuilt)) {
        return false;
    }
    for (const renderer::scene::SectionProxyDimensionColumns& dimension : rebuilt.dimensions) {
        const auto match = std::find_if(
            kept.dimensions.begin(),
            kept.dimensions.end(),
            [&](const renderer::scene::SectionProxyDimensionColumns& entry) {
                return entry.dimension == dimension.dimension;
            });
        for (const auto& entry : dimension.columns) {
            if (match == kept.dimensions.end()) {
                return false;
            }
            const auto column = match->columns.find(entry.first);
            if (column == match->columns.end()
                || column->second.bytes != entry.second.bytes
                || column->second.section_x != entry.second.section_x
                || column->second.section_z != entry.second.section_z) {
                return false;
            }
            std::vector<std::size_t> kept_slots = column->second.slot_indices;
            std::vector<std::size_t> rebuilt_slots = entry.second.slot_indices;
            std::sort(kept_slots.begin(), kept_slots.end());
            std::sort(rebuilt_slots.begin(), rebuilt_slots.end());
            if (kept_slots != rebuilt_slots) {
                return false;
            }
        }
    }
    return true;
}

// Eviction reads bytes and victims from the column index, so the index kept
// through inserts, replacements and retirements must match a rebuild.
void test_proxy_index_columns_match_a_rebuild() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    active_slots.push_back(column_proxy_slot("0,0,0", 0, 0, 100));
    active_slots.push_back(column_proxy_slot("0,1,0", 0, 0, 200));
    active_slots.push_back(column_proxy_slot("1,0,0", 1, 0, 300));
    renderer::scene::SectionProxyStoreIndex index =
        renderer::scene::build_section_proxy_store_index(active_slots);

    active_slots.push_back(column_proxy_slot("5,0,5", 5, 5, 400));
    renderer::scene::remember_active_section_proxy_slot(index, active_slots[3], 3);

    renderer::scene::NativeSectionProxySlot larger = active_slots[1];
    larger.blas.vertex_allocation_size = 250;
    renderer::scene::reindex_active_section_proxy_slot(index, active_slots[1], larger, 1);
    active_slots[1] = larger;

    renderer::scene::forget_active_section_proxy_slot(index, active_slots[2], 2);
    active_slots[2] = {};

    const renderer::scene::NativeSectionProxySlot moved = column_proxy_slot("7,0,-2", 7, -2, 50);
    renderer::scene::reindex_active_section_proxy_slot(index, active_slots[0], moved, 0);
    active_slots[0] = moved;

    require_equal_u64(index.active_bytes, 700, "column index keeps the active bytes");
    require(
        same_columns(index, renderer::scene::build_section_proxy_store_index(active_slots)),
        "column index kept through changes matches a rebuild");
}

void test_section_proxy_store_stage_does_not_advance_visible_generations() {
    renderer::scene::SectionProxyStore store;

    renderer::scene::SectionProxyStagingRequest request{};
    request.status = proxy_status("0,0,0", "source-a");
    request.geometry = proxy_geometry("0,0,0", "payload-a");
    request.palette_identity_key = "hash:aabbccddeeff0011|0,0,0";
    request.palette_sequence_id = 17;

    const renderer::scene::SectionProxyStagingResult result =
        store.stage(std::vector<renderer::scene::SectionProxyStagingRequest>{std::move(request)});

    require_equal(static_cast<int>(result.queued), 1, "store stage queues one pending proxy");
    require_equal(static_cast<int>(store.active_slots().size()), 0, "store stage does not publish active slots");
    require_equal_u64(store.generation(), 0, "store stage does not advance scene generation");
    require_equal_u64(store.access_generation(), 0, "store stage does not advance access generation");
    require(result.pending_slots.size() == 1, "store stage returns one pending slot");
    require(result.pending_slots[0].palette_sequence_id == 17, "store stage preserves palette epoch");
}

void test_section_proxy_store_publish_ready_updates_generations_and_index() {
    renderer::scene::SectionProxyStore store;
    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.push_back(ready_proxy_slot("0,0,0", "source-a", "payload-a"));
    ready_slots[0].handle = 42;

    const renderer::scene::SectionProxyPublicationResult result =
        store.publish_ready(std::move(ready_slots), 4, destroy_published_proxy_slot);

    require_equal(static_cast<int>(result.inserted), 1, "store publish inserts ready proxy");
    require_equal(static_cast<int>(store.index().active_count), 1, "store publish updates active index count");
    require_equal(static_cast<int>(store.index().ready_count), 1, "store publish updates ready index count");
    require_equal_u64(store.generation(), 1, "store publish advances scene generation");
    require_equal_u64(store.access_generation(), 1, "store publish advances access generation");
}

void test_section_proxy_store_refreshes_required_local_pins_from_camera_region() {
    renderer::scene::SectionProxyStore store;
    require(
        store.configure_required_local_region(
            true,
            "hash:aabbccddeeff0011",
            0,
            2,
            0,
            2),
        "initial required-local region must change store state");

    renderer::scene::NativeSectionProxySlot near =
        ready_proxy_slot("1,2,1", "near-source", "near-payload");
    near.section_x = 1;
    near.section_y = 2;
    near.section_z = 1;
    near.handle = 41;
    near.terrain_work_rank = terrain_rank(99, false, 99.0f, 1);
    renderer::scene::NativeSectionProxySlot far =
        ready_proxy_slot("8,2,8", "far-source", "far-payload");
    far.section_x = 8;
    far.section_y = 2;
    far.section_z = 8;
    far.handle = 42;
    far.terrain_work_rank = terrain_rank(0, true, 0.0f, 1);
    store.publish_ready(
        {std::move(near), std::move(far)},
        4,
        destroy_published_proxy_slot);

    const renderer::scene::NativeSectionProxySlot* current_near =
        renderer::scene::find_native_section_proxy_slot(
            store.active_slots(),
            "1,2,1");
    const renderer::scene::NativeSectionProxySlot* current_far =
        renderer::scene::find_native_section_proxy_slot(
            store.active_slots(),
            "8,2,8");
    require(current_near != nullptr && current_near->terrain_work_rank.required_local_ring(),
        "incoming near slot must be normalized to the current required-local region");
    require(current_far != nullptr && !current_far->terrain_work_rank.required_local_ring(),
        "incoming far slot must not preserve a stale required-local flag");

    require(
        store.configure_required_local_region(
            true,
            "hash:aabbccddeeff0011",
            8,
            2,
            8,
            2),
        "camera-cell movement must refresh required-local state");
    current_near = renderer::scene::find_native_section_proxy_slot(
        store.active_slots(),
        "1,2,1");
    current_far = renderer::scene::find_native_section_proxy_slot(
        store.active_slots(),
        "8,2,8");
    require(current_near != nullptr && !current_near->terrain_work_rank.required_local_ring(),
        "old camera-local slot must become evictable after movement");
    require(current_far != nullptr && current_far->terrain_work_rank.required_local_ring(),
        "new camera-local slot must become pinned after movement");
    require(
        !store.configure_required_local_region(
            true,
            "hash:aabbccddeeff0011",
            8,
            2,
            8,
            2),
        "unchanged camera cell must avoid a full resident-store refresh");
}

void test_section_proxy_store_retire_by_identity_moves_one_active_proxy() {
    renderer::scene::SectionProxyStore store;
    store.active_slots().push_back(ready_proxy_slot("0,0,0", "source-overworld", "payload-overworld"));
    set_ready_proxy_dimension(store.active_slots().back(), "hash:overworld");
    store.active_slots().push_back(ready_proxy_slot("0,0,0", "source-nether", "payload-nether"));
    set_ready_proxy_dimension(store.active_slots().back(), "hash:nether");

    const renderer::scene::SectionProxyRetireResult result =
        store.retire_by_identity("hash:nether", "0,0,0");

    require(result.retired, "store retire by identity retires matching slot");
    require(result.dimension == "hash:nether", "store retire by identity preserves retired dimension");
    require_equal(static_cast<int>(store.index().active_count), 1, "store retire updates active index count");
    require_equal(static_cast<int>(store.retired_slots().size()), 1, "store retire moves slot to retired list");
    require_equal_u64(store.generation(), 1, "store retire advances generation once");
}

void test_section_proxy_store_world_change_retire_advances_generation_once() {
    renderer::scene::SectionProxyStore store;
    store.active_slots().push_back(ready_proxy_slot("0,0,0", "source-a", "payload-a"));
    store.active_slots().push_back(ready_proxy_slot("1,0,0", "source-b", "payload-b"));

    const int retired = store.retire_all_on_world_change();

    require_equal(retired, 2, "store world-change retire count");
    require(store.active_slots().empty(), "store world-change clears active slots");
    require_equal(static_cast<int>(store.retired_slots().size()), 2, "store world-change moves active slots to retired");
    require_equal(static_cast<int>(store.index().active_count), 0, "store world-change invalidates rebuilt index");
    require_equal_u64(store.generation(), 1, "store world-change advances generation once");
}

void test_ready_proxy_batch_publication_reuses_replaces_and_inserts() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    std::vector<renderer::scene::NativeSectionProxySlot> retired_slots;
    active_slots.push_back(ready_proxy_slot("0,0,0", "source-a", "payload-a"));
    active_slots.push_back(ready_proxy_slot("1,0,0", "source-b", "payload-b"));
    active_slots.push_back(renderer::scene::NativeSectionProxySlot{});
    active_slots[0].handle = 100;
    active_slots[1].handle = 101;
    active_slots[0].last_use_generation = 10;
    active_slots[1].last_use_generation = 20;

    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.push_back(ready_proxy_slot("0,0,0", "source-a-refresh", "payload-a"));
    ready_slots.push_back(ready_proxy_slot("1,0,0", "source-b-refresh", "payload-b-refresh"));
    ready_slots.push_back(ready_proxy_slot("2,0,0", "source-c", "payload-c"));
    ready_slots[0].handle = 100;
    ready_slots[1].handle = 101;
    ready_slots[2].handle = 102;

    std::uint64_t generation = 100;
    std::uint64_t access_generation = 200;
    g_published_proxy_destroy_calls = 0;
    const renderer::scene::SectionProxyPublicationResult result =
        renderer::scene::publish_ready_native_section_proxy_slots(
            active_slots,
            retired_slots,
            std::move(ready_slots),
            4,
            generation,
            access_generation,
            destroy_published_proxy_slot);

    require_equal(static_cast<int>(result.published), 3, "batch publication published count");
    require_equal(static_cast<int>(result.reused), 1, "batch publication reused count");
    require_equal(static_cast<int>(result.discarded), 1, "batch publication discarded count");
    require_equal(static_cast<int>(result.replaced), 1, "batch publication replaced count");
    require_equal(static_cast<int>(result.inserted), 1, "batch publication inserted count");
    require_equal(static_cast<int>(result.evicted), 0, "batch publication evicted count");
    require_equal(g_published_proxy_destroy_calls, 1, "batch publication destroys reused incoming slot");
    require_equal(
        renderer::scene::native_section_proxy_active_count(active_slots),
        3,
        "batch publication active count");
    require_equal(static_cast<int>(retired_slots.size()), 1, "batch publication retired replacement");
    require(active_slots[0].source_hash == "source-a-refresh", "batch publication refreshes reused source");
    require(active_slots[0].proxy_hash == "payload-a", "batch publication keeps reused payload");
    require(active_slots[1].proxy_hash == "payload-b-refresh", "batch publication replaces changed payload");
    require(active_slots[2].section_key == "2,0,0", "batch publication reuses inactive tombstone for insert");
    require(result.retire_events.size() == 1, "batch publication one retire event");
    require(result.retire_events[0].retired.section_key == "1,0,0",
            "batch publication replacement retire event carries section key");
    require(
        result.retire_events[0].reason == "replace-after-pending-ready",
        "batch publication replacement reason");
    require_equal_u64(generation, 103, "batch publication includes reused immutable metadata refresh");
    require_equal_u64(access_generation, 202, "batch publication access generation only covers visible mutations");
}

void test_ready_proxy_batch_publication_duplicate_does_not_change_scene_generation() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    std::vector<renderer::scene::NativeSectionProxySlot> retired_slots;
    active_slots.push_back(ready_proxy_slot("0,0,0", "source-a", "payload-a"));
    active_slots[0].handle = 100;
    active_slots[0].generation = 10;
    active_slots[0].last_use_generation = 20;

    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.push_back(ready_proxy_slot("0,0,0", "source-a-refresh", "payload-a"));
    ready_slots[0].handle = 100;
    ready_slots[0].generation = 11;
    ready_slots[0].last_use_generation = 21;

    std::uint64_t generation = 100;
    std::uint64_t access_generation = 200;
    g_published_proxy_destroy_calls = 0;
    const renderer::scene::SectionProxyPublicationResult result =
        renderer::scene::publish_ready_native_section_proxy_slots(
            active_slots,
            retired_slots,
            std::move(ready_slots),
            4,
            generation,
            access_generation,
            destroy_published_proxy_slot);

    require_equal(static_cast<int>(result.published), 1, "duplicate publication observes one ready slot");
    require_equal(static_cast<int>(result.reused), 1, "duplicate publication reuses active payload");
    require_equal(static_cast<int>(result.inserted), 0, "duplicate publication does not insert");
    require_equal(static_cast<int>(result.replaced), 0, "duplicate publication does not replace");
    require_equal(static_cast<int>(result.evicted), 0, "duplicate publication does not evict");
    require_equal(g_published_proxy_destroy_calls, 1, "duplicate publication destroys incoming duplicate");
    require(active_slots[0].source_hash == "source-a-refresh", "duplicate publication refreshes source hash");
    require(active_slots[0].proxy_hash == "payload-a", "duplicate publication keeps active payload");
    require_equal_u64(generation, 101, "duplicate publication refreshes immutable source metadata");
    require_equal_u64(access_generation, 200, "duplicate publication leaves access generation unchanged");
    require_equal_u64(active_slots[0].generation, 10, "duplicate publication preserves active slot generation");
    require_equal_u64(active_slots[0].last_use_generation, 20, "duplicate publication preserves active render LRU");
}

void test_ready_proxy_batch_publication_separates_dimensions() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    std::vector<renderer::scene::NativeSectionProxySlot> retired_slots;
    renderer::scene::NativeSectionProxySlot overworld =
        ready_proxy_slot("0,0,0", "source-overworld", "payload-overworld");
    set_ready_proxy_dimension(overworld, "hash:overworld");
    overworld.handle = 201;
    renderer::scene::NativeSectionProxySlot nether =
        ready_proxy_slot("0,0,0", "source-nether", "payload-nether");
    set_ready_proxy_dimension(nether, "hash:nether");
    nether.handle = 202;
    active_slots.push_back(std::move(overworld));
    active_slots.push_back(std::move(nether));

    renderer::scene::NativeSectionProxySlot nether_refresh =
        ready_proxy_slot("0,0,0", "source-nether-refresh", "payload-nether-refresh");
    set_ready_proxy_dimension(nether_refresh, "hash:nether");
    nether_refresh.handle = 202;
    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.push_back(std::move(nether_refresh));

    std::uint64_t generation = 300;
    std::uint64_t access_generation = 400;
    const renderer::scene::SectionProxyPublicationResult result =
        renderer::scene::publish_ready_native_section_proxy_slots(
            active_slots,
            retired_slots,
            std::move(ready_slots),
            4,
            generation,
            access_generation,
            destroy_published_proxy_slot);

    require_equal(static_cast<int>(result.replaced), 1, "dimension batch replaced nether");
    require(active_slots[0].dimension == "hash:overworld", "dimension batch preserves overworld slot");
    require(active_slots[0].proxy_hash == "payload-overworld", "dimension batch does not replace overworld");
    require(active_slots[1].dimension == "hash:nether", "dimension batch keeps nether slot");
    require(active_slots[1].proxy_hash == "payload-nether-refresh", "dimension batch replaces nether payload");
    require_equal(static_cast<int>(retired_slots.size()), 1, "dimension batch retired size");
    require(retired_slots[0].dimension == "hash:nether", "dimension batch retires nether old slot");
}

void test_supplied_proxy_store_index_survives_publication_then_staging() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    std::vector<renderer::scene::NativeSectionProxySlot> retired_slots;
    renderer::scene::SectionProxyStoreIndex index =
        renderer::scene::build_section_proxy_store_index(active_slots);
    require_equal(static_cast<int>(index.active_count), 0, "empty supplied index active count");
    require_equal(static_cast<int>(index.ready_count), 0, "empty supplied index ready count");

    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.push_back(ready_proxy_slot("4,0,0", "source-a", "payload-a"));

    std::uint64_t generation = 700;
    std::uint64_t access_generation = 800;
    const renderer::scene::SectionProxyPublicationResult published =
        renderer::scene::publish_ready_native_section_proxy_slots(
            active_slots,
            retired_slots,
            std::move(ready_slots),
            8,
            generation,
            access_generation,
            destroy_published_proxy_slot,
            &index);

    require_equal(static_cast<int>(published.inserted), 1, "indexed publication inserted one slot");
    require_equal(static_cast<int>(active_slots.size()), 1, "indexed publication active size");
    require_equal(static_cast<int>(index.active_count), 1, "indexed publication updates active count");
    require_equal(static_cast<int>(index.ready_count), 1, "indexed publication updates ready count");

    std::vector<renderer::scene::SectionProxyStagingRequest> requests;
    requests.push_back(
        renderer::scene::SectionProxyStagingRequest{
            proxy_status("4,0,0", "source-a-refresh"),
            proxy_geometry("4,0,0", "payload-a")});
    std::uint64_t next_handle = 900;
    const renderer::scene::SectionProxyStagingResult staged =
        renderer::scene::stage_native_section_proxy_slots(
            active_slots,
            std::move(requests),
            next_handle,
            generation,
            access_generation,
            &index);

    require_equal(static_cast<int>(staged.reused), 1, "staging should reuse through updated supplied index");
    require_equal(static_cast<int>(staged.queued), 0, "staging should not create duplicate pending work");
    require(staged.pending_slots.empty(), "staging should not return duplicate pending slots");
    require(active_slots[0].source_hash == "source-a-refresh", "staging should refresh active source");
    require_equal_u64(next_handle, 900, "indexed staging should not consume a new handle");
    require_equal(static_cast<int>(index.active_count), 1, "indexed staging reuse preserves active count");
    require_equal(static_cast<int>(index.ready_count), 1, "indexed staging reuse preserves ready count");
}

void test_indexed_proxy_retire_updates_supplied_store_index() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    std::vector<renderer::scene::NativeSectionProxySlot> retired_slots;
    renderer::scene::NativeSectionProxySlot overworld =
        ready_proxy_slot("7,0,0", "source-overworld", "payload-overworld");
    set_ready_proxy_dimension(overworld, "hash:overworld");
    renderer::scene::NativeSectionProxySlot nether =
        ready_proxy_slot("7,0,0", "source-nether", "payload-nether");
    set_ready_proxy_dimension(nether, "hash:nether");
    active_slots.push_back(std::move(overworld));
    active_slots.push_back(std::move(nether));

    renderer::scene::SectionProxyStoreIndex index =
        renderer::scene::build_section_proxy_store_index(active_slots);
    require_equal(static_cast<int>(index.active_count), 2, "indexed retire initial active count");
    require_equal(static_cast<int>(index.ready_count), 2, "indexed retire initial ready count");
    std::uint64_t generation = 900;
    const renderer::scene::SectionProxyRetireResult retired =
        renderer::scene::retire_native_section_proxy_by_identity(
            active_slots,
            retired_slots,
            "hash:nether",
            "7,0,0",
            generation,
            &index);

    require(retired.retired, "indexed retire by identity should retire the target dimension");
    require(retired.dimension == "hash:nether", "indexed retire result carries exact dimension");
    require(retired.section_key == "7,0,0", "indexed retire result carries section key");
    require_equal(static_cast<int>(retired.retired_index), 1, "indexed retire should pick nether slot");
    require_equal(static_cast<int>(retired_slots.size()), 1, "indexed retire records retired slot");
    require_equal(static_cast<int>(index.active_count), 1, "indexed retire updates active count");
    require_equal(static_cast<int>(index.ready_count), 1, "indexed retire updates ready count");
    require(
        renderer::scene::find_section_proxy_index_by_identity(
            active_slots,
            index,
            "hash:nether",
            "7,0,0") == renderer::scene::kInvalidSectionProxyIndex,
        "indexed retire removes retired exact identity");
    require_equal(
        static_cast<int>(
            renderer::scene::find_section_proxy_index_by_identity(
                active_slots,
                index,
                "hash:overworld",
                "7,0,0")),
        0,
        "indexed retire preserves sibling dimension in section-key bucket");

    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.push_back(ready_proxy_slot("8,0,0", "source-new", "payload-new"));
    set_ready_proxy_dimension(ready_slots[0], "hash:overworld");
    std::uint64_t access_generation = 901;
    const renderer::scene::SectionProxyPublicationResult published =
        renderer::scene::publish_ready_native_section_proxy_slots(
            active_slots,
            retired_slots,
            std::move(ready_slots),
            8,
            generation,
            access_generation,
            destroy_published_proxy_slot,
            &index);

    require_equal(static_cast<int>(published.inserted), 1, "indexed retire tombstone should be reused");
    require_equal(static_cast<int>(active_slots.size()), 2, "indexed retire reuse avoids active vector growth");
    require(active_slots[1].active, "indexed retire reuse reactivates tombstone");
    require(active_slots[1].section_key == "8,0,0", "indexed retire reuse stores new section at tombstone");
    require_equal(static_cast<int>(index.active_count), 2, "indexed retire reuse restores active count");
    require_equal(static_cast<int>(index.ready_count), 2, "indexed retire reuse restores ready count");
    require_equal(
        static_cast<int>(
            renderer::scene::find_section_proxy_index_by_identity(
                active_slots,
                index,
                "hash:overworld",
                "8,0,0")),
        1,
        "indexed retire reuse indexes the replacement section");
}

void test_proxy_batch_staging_reuses_and_queues_pending_slots() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    active_slots.push_back(ready_proxy_slot("0,0,0", "source-a", "payload-a"));
    active_slots.push_back(ready_proxy_slot("1,0,0", "source-b", "payload-b"));
    active_slots[0].handle = 701;
    active_slots[1].handle = 702;
    active_slots[0].last_use_generation = 77;

    std::vector<renderer::scene::SectionProxyStagingRequest> requests;
    requests.push_back(
        renderer::scene::SectionProxyStagingRequest{
            proxy_status("0,0,0", "source-a-refresh"),
            proxy_geometry("0,0,0", "payload-a")});
    requests.push_back(
        renderer::scene::SectionProxyStagingRequest{
            proxy_status("1,0,0", "source-b-refresh"),
            proxy_geometry("1,0,0", "payload-b-refresh")});
    requests.push_back(
        renderer::scene::SectionProxyStagingRequest{
            proxy_status("2,0,0", "source-c"),
            proxy_geometry("2,0,0", "payload-c")});

    std::uint64_t next_handle = 900;
    std::uint64_t generation = 100;
    std::uint64_t access_generation = 200;
    const renderer::scene::SectionProxyStagingResult staged =
        renderer::scene::stage_native_section_proxy_slots(
            active_slots,
            std::move(requests),
            next_handle,
            generation,
            access_generation);

    require_equal(static_cast<int>(staged.accepted), 3, "batch staging accepted count");
    require_equal(static_cast<int>(staged.reused), 1, "batch staging reused count");
    require_equal(static_cast<int>(staged.queued), 2, "batch staging queued count");
    require_equal(static_cast<int>(staged.skipped), 0, "batch staging skipped count");
    require_equal(static_cast<int>(staged.pending_slots.size()), 2, "batch staging pending slots");
    require_equal(static_cast<int>(staged.cancel_identity_keys.size()), 3, "batch staging cancel identities");
    require(active_slots[0].source_hash == "source-a-refresh", "batch staging refreshes reused source");
    require(active_slots[0].proxy_hash == "payload-a", "batch staging preserves reused payload");
    require_equal_u64(active_slots[0].last_use_generation, 77, "batch staging reuse does not perturb render LRU");
    require(active_slots[1].source_hash == "source-b", "batch staging leaves old active replacement visible");
    require(staged.pending_slots[0].section_key == "1,0,0", "batch staging queues replacement key");
    require(staged.pending_slots[0].handle == 702, "batch staging preserves replacement handle");
    require(!staged.pending_slots[0].blas.built, "batch staging replacement waits for GPU BLAS");
    require(!staged.pending_slots[0].hit_data.built, "batch staging replacement waits for GPU hit data");
    require(staged.pending_slots[1].section_key == "2,0,0", "batch staging queues new key");
    require(staged.pending_slots[1].handle == 900, "batch staging assigns new handle");
    require_equal_u64(next_handle, 901, "batch staging next handle");
    require_equal_u64(generation, 102, "batch staging generation");
    require_equal_u64(access_generation, 202, "batch staging access generation only covers pending slots");
}

void test_proxy_batch_staging_preserves_palette_epoch_metadata() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    active_slots.push_back(ready_proxy_slot("0,0,0", "source-a", "payload-a"));
    active_slots[0].palette_identity_key = "hash:aabbccddeeff0011|0,0,0";
    active_slots[0].palette_sequence_id = 10;
    active_slots[0].palette_resource_generation = 7;
    renderer::tests::mark_proxy_resources_built(active_slots[0]);
    const renderer::seam::TerrainWorkRank reused_rank = terrain_rank(0, true, 1.0f, 11);
    const renderer::seam::TerrainWorkRank pending_rank = terrain_rank(2, false, 144.0f, 11);

    std::vector<renderer::scene::SectionProxyStagingRequest> requests;
    requests.push_back(
        renderer::scene::SectionProxyStagingRequest{
            proxy_status("0,0,0", "source-a-refresh"),
            proxy_geometry("0,0,0", "payload-a"),
            "hash:aabbccddeeff0011|0,0,0",
            42,
            7,
            9,
            reused_rank});
    requests.push_back(
        renderer::scene::SectionProxyStagingRequest{
            proxy_status("1,0,0", "source-b"),
            proxy_geometry("1,0,0", "payload-b"),
            "hash:aabbccddeeff0011|1,0,0",
            43,
            8,
            10,
            pending_rank});

    std::uint64_t next_handle = 900;
    std::uint64_t generation = 100;
    std::uint64_t access_generation = 200;
    const renderer::scene::SectionProxyStagingResult staged =
        renderer::scene::stage_native_section_proxy_slots(
            active_slots,
            std::move(requests),
            next_handle,
            generation,
            access_generation);

    require_equal(static_cast<int>(staged.reused), 1, "palette epoch staging reused count");
    require_equal(static_cast<int>(staged.queued), 1, "palette epoch staging queued count");
    require(
        active_slots[0].palette_identity_key == "hash:aabbccddeeff0011|0,0,0",
        "palette epoch staging refreshes reused active identity");
    require_equal_u64(
        active_slots[0].palette_sequence_id,
        42,
        "palette epoch staging refreshes reused active sequence");
    require_equal_u64(
        active_slots[0].palette_resource_generation,
        7,
        "palette epoch staging refreshes reused active resource generation");
    require_equal_u64(
        active_slots[0].section_generation,
        9,
        "palette epoch staging refreshes reused active section generation");
    require_equal_u64(
        active_slots[0].terrain_work_rank.priority_origin_epoch,
        11,
        "palette epoch staging refreshes reused active terrain priority epoch");
    require(
        active_slots[0].terrain_work_rank.required_local_ring(),
        "palette epoch staging refreshes reused active terrain required-ring flag");
    require_equal(
        static_cast<int>(active_slots[0].terrain_work_rank.ring_rank),
        0,
        "palette epoch staging refreshes reused active terrain ring rank");
    require(
        staged.pending_slots[0].palette_identity_key == "hash:aabbccddeeff0011|1,0,0",
        "palette epoch staging stamps pending identity");
    require_equal_u64(
        staged.pending_slots[0].palette_sequence_id,
        43,
        "palette epoch staging stamps pending sequence");
    require_equal_u64(
        staged.pending_slots[0].palette_resource_generation,
        8,
        "palette epoch staging stamps pending resource generation");
    require_equal_u64(
        staged.pending_slots[0].section_generation,
        10,
        "palette epoch staging stamps pending section generation");
    require_equal_u64(
        staged.pending_slots[0].terrain_work_rank.priority_origin_epoch,
        11,
        "palette epoch staging stamps pending terrain priority epoch");
    require(
        !staged.pending_slots[0].terrain_work_rank.required_local_ring(),
        "palette epoch staging stamps pending terrain required-ring flag");
    require_equal(
        static_cast<int>(staged.pending_slots[0].terrain_work_rank.ring_rank),
        2,
        "palette epoch staging stamps pending terrain ring rank");
}

void test_proxy_batch_staging_separates_dimensions() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    renderer::scene::NativeSectionProxySlot overworld =
        ready_proxy_slot("0,0,0", "source-overworld", "payload-overworld");
    set_ready_proxy_dimension(overworld, "hash:overworld");
    overworld.handle = 801;
    renderer::scene::NativeSectionProxySlot nether =
        ready_proxy_slot("0,0,0", "source-nether", "payload-nether");
    set_ready_proxy_dimension(nether, "hash:nether");
    nether.handle = 802;
    active_slots.push_back(std::move(overworld));
    active_slots.push_back(std::move(nether));

    renderer::scene::SectionAdmissionStatus nether_status =
        proxy_status("0,0,0", "source-nether-refresh");
    nether_status.dimension = "hash:nether";
    std::vector<renderer::scene::SectionProxyStagingRequest> requests;
    requests.push_back(
        renderer::scene::SectionProxyStagingRequest{
            nether_status,
            proxy_geometry("0,0,0", "payload-nether-refresh")});

    std::uint64_t next_handle = 950;
    std::uint64_t generation = 300;
    std::uint64_t access_generation = 400;
    const renderer::scene::SectionProxyStagingResult staged =
        renderer::scene::stage_native_section_proxy_slots(
            active_slots,
            std::move(requests),
            next_handle,
            generation,
            access_generation);

    require_equal(static_cast<int>(staged.queued), 1, "dimension batch staging queued one");
    require_equal(static_cast<int>(staged.reused), 0, "dimension batch staging did not reuse changed payload");
    require(active_slots[0].dimension == "hash:overworld", "dimension batch staging preserves overworld");
    require(active_slots[0].proxy_hash == "payload-overworld", "dimension batch staging leaves overworld payload");
    require(staged.pending_slots[0].dimension == "hash:nether", "dimension batch staging queues nether");
    require(staged.pending_slots[0].handle == 802, "dimension batch staging preserves nether handle");
    require_equal_u64(next_handle, 950, "dimension batch staging next handle unchanged");
}

void test_ready_proxy_publication_reuse_preserves_palette_epoch_metadata() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    std::vector<renderer::scene::NativeSectionProxySlot> retired_slots;
    active_slots.push_back(ready_proxy_slot("5,0,0", "source-old", "payload-a"));
    active_slots[0].palette_identity_key = "hash:aabbccddeeff0011|5,0,0";
    active_slots[0].palette_sequence_id = 4;

    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.push_back(ready_proxy_slot("5,0,0", "source-new", "payload-a"));
    ready_slots[0].palette_identity_key = "hash:aabbccddeeff0011|5,0,0";
    ready_slots[0].palette_sequence_id = 9;

    std::uint64_t generation = 50;
    std::uint64_t access_generation = 60;
    g_published_proxy_destroy_calls = 0;
    const renderer::scene::SectionProxyPublicationResult published =
        renderer::scene::publish_ready_native_section_proxy_slots(
            active_slots,
            retired_slots,
            std::move(ready_slots),
            8,
            generation,
            access_generation,
            destroy_published_proxy_slot);

    require_equal(static_cast<int>(published.reused), 1, "publication palette epoch reuse count");
    require_equal(static_cast<int>(published.discarded), 1, "publication palette epoch discards duplicate ready slot");
    require_equal(g_published_proxy_destroy_calls, 1, "publication palette epoch destroys discarded duplicate");
    require(active_slots[0].source_hash == "source-new", "publication palette epoch refreshes source hash");
    require(
        active_slots[0].palette_identity_key == "hash:aabbccddeeff0011|5,0,0",
        "publication palette epoch preserves active identity");
    require_equal_u64(
        active_slots[0].palette_sequence_id,
        9,
        "publication palette epoch refreshes active sequence");
    require_equal_u64(generation, 51, "publication palette epoch reuse refreshes scene generation");
    require_equal_u64(access_generation, 60, "publication palette epoch reuse does not change access generation");
}

void test_native_section_proxy_retire_lifecycle_moves_active_slot() {
    std::vector<renderer::scene::NativeSectionProxySlot> active_slots;
    std::vector<renderer::scene::NativeSectionProxySlot> retired_slots;
    renderer::scene::NativeSectionProxySlot slot{};
    slot.active = true;
    slot.non_empty = true;
    slot.section_key = "1,2,-3";
    slot.generation = 9;
    active_slots.push_back(slot);
    std::uint64_t generation = 41;

    const renderer::scene::SectionProxyRetireResult retired =
        renderer::scene::retire_native_section_proxy_by_key(
            active_slots,
            retired_slots,
            "1,2,-3",
            generation);

    require(retired.retired, "proxy retire should report retired");
    require(retired.section_key == "1,2,-3", "proxy retire section key");
    require_equal(static_cast<int>(active_slots.size()), 1, "proxy retire keeps stable slot count");
    require_equal(
        renderer::scene::native_section_proxy_active_count(active_slots),
        0,
        "proxy retire active count");
    require(!active_slots[0].active, "proxy retire tombstones active slot in place");
    require_equal(static_cast<int>(retired_slots.size()), 1, "proxy retire retired size");
    require(!retired_slots[0].active, "proxy retire should deactivate retired slot");
    require(retired_slots[0].section_key == "1,2,-3", "proxy retire preserved key");
    require_equal_u64(generation, 42, "proxy retire generation increment");

    const renderer::scene::SectionProxyRetireResult missing =
        renderer::scene::retire_native_section_proxy_by_key(
            active_slots,
            retired_slots,
            "missing",
            generation);
    require(!missing.retired, "missing proxy retire should not retire");
    require_equal(static_cast<int>(retired_slots.size()), 1, "missing proxy retire retired size unchanged");
    require_equal(static_cast<int>(active_slots.size()), 1, "missing proxy retire keeps tombstone size unchanged");
    require_equal_u64(generation, 42, "missing proxy retire generation unchanged");
}

}  // namespace

int main() {
    try {
        test_make_native_section_proxy_slot_accepts_moved_geometry();
        test_proxy_store_index_tracks_active_and_trace_ready_counts();
        test_proxy_index_reindex_identity_change_handles_empty_dimension_wildcard();
        test_proxy_index_reindex_active_inactive_transitions();
        test_proxy_index_reindex_preserves_section_key_deque_without_duplicate_slot();
        test_proxy_index_columns_match_a_rebuild();
        test_section_proxy_store_stage_does_not_advance_visible_generations();
        test_section_proxy_store_publish_ready_updates_generations_and_index();
        test_section_proxy_store_refreshes_required_local_pins_from_camera_region();
        test_section_proxy_store_retire_by_identity_moves_one_active_proxy();
        test_section_proxy_store_world_change_retire_advances_generation_once();
        test_ready_proxy_batch_publication_reuses_replaces_and_inserts();
        test_ready_proxy_batch_publication_duplicate_does_not_change_scene_generation();
        test_ready_proxy_batch_publication_separates_dimensions();
        test_supplied_proxy_store_index_survives_publication_then_staging();
        test_indexed_proxy_retire_updates_supplied_store_index();
        test_proxy_batch_staging_reuses_and_queues_pending_slots();
        test_proxy_batch_staging_preserves_palette_epoch_metadata();
        test_proxy_batch_staging_separates_dimensions();
        test_ready_proxy_publication_reuse_preserves_palette_epoch_metadata();
        test_native_section_proxy_retire_lifecycle_moves_active_slot();
    } catch (const std::exception& error) {
        std::cerr << "section_proxy_lifecycle_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "section_proxy_lifecycle_tests passed\n";
    return 0;
}
