#include "../scene_async/section_palette_ready_queue.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_equal_u64(std::uint64_t actual, std::uint64_t expected, const char* message) {
    if (actual != expected) {
        throw std::runtime_error(
            std::string(message) + " expected=" + std::to_string(expected)
            + " actual=" + std::to_string(actual));
    }
}

renderer::seam::TerrainWorkRank terrain_rank(
    std::uint32_t ring_rank,
    bool required_local_ring,
    float distance_squared,
    std::uint64_t priority_origin_epoch = 1) {
    renderer::seam::TerrainWorkRank rank{};
    rank.priority_origin_epoch = priority_origin_epoch;
    rank.ring_rank = ring_rank;
    rank.flags = required_local_ring ? renderer::seam::kTerrainWorkFlagRequiredLocalRing : 0u;
    rank.distance_squared = distance_squared;
    return rank;
}

renderer::scene_async::SectionPaletteReadyAdmission ready(
    std::string section_key,
    std::uint64_t sequence,
    std::uint64_t resource_generation = 7) {
    renderer::scene_async::SectionPaletteReadyAdmission admission{};
    admission.dimension = "overworld";
    admission.section_key = section_key;
    admission.identity_key = "overworld|" + section_key;
    admission.sequence_id = sequence;
    admission.resource_generation = resource_generation;
    admission.admission.available = true;
    admission.admission.geometry.quad_count = 1;
    admission.admission.geometry.vertices.resize(18);
    admission.elapsed_micros = sequence * 10;
    return admission;
}

renderer::scene_async::SectionPaletteReadyAdmission ready_ranked(
    std::string section_key,
    std::uint64_t sequence,
    renderer::seam::TerrainWorkRank terrain_work_rank) {
    renderer::scene_async::SectionPaletteReadyAdmission admission =
        ready(std::move(section_key), sequence);
    admission.terrain_work_rank = terrain_work_rank;
    return admission;
}

void test_push_rejects_empty_section_or_identity_without_counting() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    renderer::scene_async::SectionPaletteReadyAdmission empty_section = ready("0,0,0", 1);
    empty_section.section_key.clear();
    renderer::scene_async::SectionPaletteReadyAdmission empty_identity = ready("1,0,0", 2);
    empty_identity.identity_key.clear();

    queue.push(std::move(empty_section));
    queue.push(std::move(empty_identity));

    const renderer::scene_async::SectionPaletteReadyQueueSnapshot snapshot = queue.counts_snapshot();
    require_equal_u64(snapshot.ready_count, 0, "empty ready admissions are rejected");
    require_equal_u64(snapshot.ready_total_count, 0, "empty ready admissions do not count");
}

void test_push_and_drain_preserve_fifo_order() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    const renderer::scene_async::SectionPaletteReadyQueuePushResult first =
        queue.push(ready("0,0,0", 1));
    queue.push(ready("1,0,0", 2));

    require_equal_u64(first.ready_count, 1, "first push ready count");
    require_equal_u64(queue.counts_snapshot().ready_count, 2, "push snapshot ready count");
    require_equal_u64(queue.counts_snapshot().ready_total_count, 2, "push total count");

    auto drained = queue.drain(2);
    require(drained.size() == 2, "drain returns requested ready admissions");
    require(drained[0].section_key == "0,0,0", "drain preserves fifo first section");
    require(drained[1].section_key == "1,0,0", "drain preserves fifo second section");
    require_equal_u64(queue.counts_snapshot().ready_count, 0, "drain removes ready admissions");
    require_equal_u64(queue.counts_snapshot().ready_total_count, 2, "drain preserves lifetime count");
}

void test_ready_drains_by_terrain_work_rank() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready_ranked("far", 1, terrain_rank(7, false, 900.0f)));
    queue.push(ready_ranked("near", 2, terrain_rank(1, true, 16.0f)));
    queue.push(ready_ranked("mid", 3, terrain_rank(3, false, 100.0f)));

    auto drained = queue.drain(3);
    require(drained.size() == 3, "priority ready fixture drains all entries");
    require(drained[0].section_key == "near", "required local ring drains before older far ready");
    require(drained[1].section_key == "mid", "lower ring rank drains before older farther ready");
    require(drained[2].section_key == "far", "old far ready remains last");
}

void test_remove_older_only_drops_same_identity_lower_sequences() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("0,0,0", 1));
    queue.push(ready("0,0,0", 2));
    queue.push(ready("1,0,0", 1));

    queue.remove_older("overworld|0,0,0", 2);

    auto drained = queue.drain(8);
    require(drained.size() == 2, "remove older leaves current and other identities");
    bool kept_current_identity = false;
    bool kept_other_identity = false;
    for (const renderer::scene_async::SectionPaletteReadyAdmission& admission : drained) {
        if (admission.identity_key == "overworld|0,0,0" && admission.sequence_id == 2) {
            kept_current_identity = true;
        }
        if (admission.identity_key == "overworld|1,0,0" && admission.sequence_id == 1) {
            kept_other_identity = true;
        }
    }
    require(kept_current_identity, "remove older keeps same identity current");
    require(kept_other_identity, "remove older keeps other identity");
}

void test_push_coalesces_same_identity_ready_admissions() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("0,0,0", 1));
    queue.push(ready("1,0,0", 1));
    const renderer::scene_async::SectionPaletteReadyQueuePushResult newer =
        queue.push(ready("0,0,0", 2));
    const renderer::scene_async::SectionPaletteReadyQueuePushResult stale =
        queue.push(ready("0,0,0", 1));
    require(!stale.accepted, "discarded stale result cannot satisfy an atomic handoff");

    require_equal_u64(newer.ready_count, 2, "same identity replacement keeps ready count stable");
    require_equal_u64(stale.ready_count, 2, "stale same identity ready is rejected");
    auto drained = queue.drain(8);
    require(drained.size() == 2, "coalesced queue drains only latest same identity plus other");
    bool kept_latest_identity = false;
    bool kept_other_identity = false;
    for (const renderer::scene_async::SectionPaletteReadyAdmission& admission : drained) {
        if (admission.identity_key == "overworld|0,0,0" && admission.sequence_id == 2) {
            kept_latest_identity = true;
        }
        if (admission.identity_key == "overworld|1,0,0" && admission.sequence_id == 1) {
            kept_other_identity = true;
        }
    }
    require(kept_latest_identity, "coalesced same identity keeps newer sequence");
    require(kept_other_identity, "coalescing keeps other identity");
}

void test_same_identity_ready_replacement_preserves_resource_generation_fence() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("0,0,0", 1, 7));
    queue.push(ready("0,0,0", 2, 8));

    auto drained = queue.drain(8);
    require(drained.size() == 1, "resource-generation replacement drains one coalesced ready admission");
    require_equal_u64(drained[0].sequence_id, 2, "resource-generation replacement keeps latest sequence");
    require_equal_u64(drained[0].resource_generation, 8, "resource-generation replacement keeps latest fence");
}

void test_remove_stale_drops_matching_identity_up_to_tombstone() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("0,0,0", 1));
    queue.push(ready("0,0,0", 2));
    queue.push(ready("0,0,0", 3));

    queue.remove_stale("overworld|0,0,0", 2);

    auto drained = queue.drain(8);
    require(drained.size() == 1, "remove stale drops matching lower/equal sequences");
    require_equal_u64(drained[0].sequence_id, 3, "remove stale keeps newer sequence");
}

void test_remove_stale_zero_drops_all_matching_identity() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("0,0,0", 1));
    queue.push(ready("1,0,0", 1));

    queue.remove_stale("overworld|0,0,0", 0);

    auto drained = queue.drain(8);
    require(drained.size() == 1, "zero tombstone drops all matching identity");
    require(drained[0].identity_key == "overworld|1,0,0", "zero tombstone leaves other identity");
}

void test_requeue_front_preserves_deferred_order_before_existing_ready() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("2,0,0", 3));

    std::deque<renderer::scene_async::SectionPaletteReadyAdmission> deferred;
    deferred.push_back(ready("0,0,0", 1));
    deferred.push_back(ready("1,0,0", 2));
    queue.requeue_front(std::move(deferred));

    auto drained = queue.drain(8);
    require(drained.size() == 3, "requeue front preserves all entries");
    require(drained[0].section_key == "0,0,0", "requeue front keeps first deferred first");
    require(drained[1].section_key == "1,0,0", "requeue front keeps second deferred second");
    require(drained[2].section_key == "2,0,0", "requeue front leaves existing ready after deferred");
}

void test_requeue_back_preserves_deferred_order_after_existing_ready() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("2,0,0", 3));

    std::deque<renderer::scene_async::SectionPaletteReadyAdmission> deferred;
    deferred.push_back(ready("0,0,0", 1));
    deferred.push_back(ready("1,0,0", 2));
    queue.requeue_back(std::move(deferred));

    auto drained = queue.drain(8);
    require(drained.size() == 3, "requeue back preserves all entries");
    require(drained[0].section_key == "2,0,0", "requeue back leaves existing ready first");
    require(drained[1].section_key == "0,0,0", "requeue back keeps first deferred after backlog");
    require(drained[2].section_key == "1,0,0", "requeue back keeps second deferred after backlog");
}

void test_requeue_back_keeps_stronger_rank_before_weaker_backlog() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready_ranked("far", 1, terrain_rank(7, false, 900.0f)));

    std::deque<renderer::scene_async::SectionPaletteReadyAdmission> deferred;
    deferred.push_back(ready_ranked("required", 2, terrain_rank(1, true, 16.0f)));
    deferred.push_back(ready_ranked("mid", 3, terrain_rank(3, false, 100.0f)));
    queue.requeue_back(std::move(deferred));

    auto drained = queue.drain(8);
    require(drained.size() == 3, "ranked back requeue preserves all entries");
    require(drained[0].section_key == "required", "required ring requeue beats weaker backlog");
    require(drained[1].section_key == "mid", "stronger non-required requeue beats weaker backlog");
    require(drained[2].section_key == "far", "weaker existing backlog stays after stronger deferral");
}

void test_publish_window_requeues_deferred_ready_before_leftover_backlog() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("a", 1));
    queue.push(ready("b", 2));
    queue.push(ready("c", 3));
    queue.push(ready("d", 4));

    std::deque<renderer::scene_async::SectionPaletteReadyAdmission> window = queue.drain(2);
    require(window.size() == 2, "tight publish window drains only the bounded slice");

    renderer::scene_async::SectionPaletteReadyAdmission published = std::move(window.front());
    window.pop_front();
    require(published.section_key == "a", "first ready item is the one published before pressure");

    queue.requeue_front(std::move(window));

    require_equal_u64(
        queue.counts_snapshot().ready_count,
        3,
        "deferred ready plus untouched backlog remains queued");

    auto drained = queue.drain(8);
    require(drained.size() == 3, "requeued deferred item drains with remaining backlog");
    require(drained[0].section_key == "b", "deferred ready is requeued ahead of leftovers");
    require(drained[1].section_key == "c", "untouched backlog follows deferred ready");
    require(drained[2].section_key == "d", "the rest of the backlog keeps its order");
}

void test_clear_resets_ready_and_lifetime_counts() {
    renderer::scene_async::SectionPaletteReadyQueue queue;
    queue.push(ready("0,0,0", 1));
    queue.clear();

    const renderer::scene_async::SectionPaletteReadyQueueSnapshot snapshot = queue.counts_snapshot();
    require_equal_u64(snapshot.ready_count, 0, "clear ready count");
    require_equal_u64(snapshot.ready_total_count, 0, "clear lifetime count");
}

void test_ready_capacity_blocks_without_dropping_completed_geometry() {
    renderer::scene_async::SectionPaletteReadyQueue queue(2, 4, 1024);
    queue.push(ready("a", 1));
    queue.push(ready("b", 2));

    std::atomic_bool pushed = false;
    std::thread producer([&queue, &pushed] {
        const auto result = queue.push(ready("c", 3));
        pushed.store(result.accepted, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    require(!pushed.load(std::memory_order_acquire), "ready producer waits at bounded capacity");
    const auto snapshot_before_drain = queue.counts_snapshot();
    require_equal_u64(snapshot_before_drain.ready_count, 2, "ready count remains bounded while producer waits");
    require_equal_u64(snapshot_before_drain.ready_primitive_count, 4, "ready primitive accounting remains bounded");
    require_equal_u64(snapshot_before_drain.ready_payload_byte_count, 144, "ready payload accounting remains bounded");
    require_equal_u64(snapshot_before_drain.ready_count_capacity, 2, "ready count capacity is exposed");
    require(snapshot_before_drain.capacity_wait_count > 0, "capacity wait is exposed");

    auto drained = queue.drain(1);
    require(drained.size() == 1, "drain transfers one capacity reservation");
    require_equal_u64(queue.counts_snapshot().detached_reserved_count, 1, "detached work remains charged");
    require(!queue.push(ready("refill", 4), false).accepted, "worker cannot steal detached capacity");
    drained.front().admission = {};
    require(queue.release_reservation(drained.front().reservation), "consumption releases reserved capacity");
    producer.join();
    require(pushed.load(std::memory_order_acquire), "blocked ready producer resumes after consumption");

    const auto snapshot_after_drain = queue.counts_snapshot();
    require_equal_u64(snapshot_after_drain.ready_count, 2, "ready count stays bounded after resume");
    require_equal_u64(snapshot_after_drain.ready_primitive_count, 4, "ready primitive accounting resumes exactly");
}

}  // namespace

int main() {
    try {
        test_push_rejects_empty_section_or_identity_without_counting();
        test_push_and_drain_preserve_fifo_order();
        test_ready_drains_by_terrain_work_rank();
        test_remove_older_only_drops_same_identity_lower_sequences();
        test_push_coalesces_same_identity_ready_admissions();
        test_same_identity_ready_replacement_preserves_resource_generation_fence();
        test_remove_stale_drops_matching_identity_up_to_tombstone();
        test_remove_stale_zero_drops_all_matching_identity();
        test_requeue_front_preserves_deferred_order_before_existing_ready();
        test_requeue_back_preserves_deferred_order_after_existing_ready();
        test_requeue_back_keeps_stronger_rank_before_weaker_backlog();
        test_publish_window_requeues_deferred_ready_before_leftover_backlog();
        test_clear_resets_ready_and_lifetime_counts();
        test_ready_capacity_blocks_without_dropping_completed_geometry();
    } catch (const std::exception& e) {
        std::cerr << "section_palette_ready_queue_tests failed: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
