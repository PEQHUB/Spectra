#include "../scene_async/scene_residency_worker.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sstream>
#include <thread>
#include <vector>

namespace {

struct BatchExtractionGate {
    std::mutex mutex;
    std::condition_variable cv;
    bool extracted = false;
    bool released = false;
};

struct FakeAsyncContext {
    std::mutex mutex;
    std::uint64_t next_batch_id = 0;
    bool ready = false;
    std::uint64_t build_micros_base = 300;
    std::atomic_bool terminal_blocked{false};
    int submit_calls = 0;
    // Submits answered 0, as with every GPU pool slot taken.
    int refused_submits = 0;
    int poll_calls = 0;
    int retire_calls = 0;
    std::vector<std::string> submitted_keys;
    std::vector<std::string> destroyed;
    BatchExtractionGate* extraction_gate = nullptr;
};

renderer::scene::NativeSectionProxySlot make_slot(
    std::string key,
    int section_x,
    int section_y,
    int section_z) {
    renderer::scene::NativeSectionProxySlot slot{};
    slot.active = true;
    slot.section_key = std::move(key);
    slot.section_x = section_x;
    slot.section_y = section_y;
    slot.section_z = section_z;
    slot.quad_count = 1;
    return slot;
}

renderer::scene::NativeSectionProxySlot make_slot_with_quads(
    std::string key,
    int section_x,
    int section_y,
    int section_z,
    int quad_count) {
    renderer::scene::NativeSectionProxySlot slot =
        make_slot(std::move(key), section_x, section_y, section_z);
    slot.quad_count = quad_count;
    return slot;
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

renderer::scene::NativeSectionProxySlot make_ranked_slot(
    std::string key,
    int section_x,
    int section_y,
    int section_z,
    renderer::seam::TerrainWorkRank rank) {
    renderer::scene::NativeSectionProxySlot slot =
        make_slot(std::move(key), section_x, section_y, section_z);
    slot.terrain_work_rank = rank;
    return slot;
}

renderer::scene::NativeSectionProxySlot make_dimension_slot(
    std::string dimension,
    std::string key,
    int section_x,
    int section_y,
    int section_z) {
    renderer::scene::NativeSectionProxySlot slot =
        make_slot(std::move(key), section_x, section_y, section_z);
    slot.dimension = std::move(dimension);
    return slot;
}

void fake_async_destroy(void* user, renderer::scene::NativeSectionProxySlot& slot) {
    auto* context = static_cast<FakeAsyncContext*>(user);
    std::scoped_lock lock(context->mutex);
    context->destroyed.push_back(slot.section_key);
    slot = {};
}

std::uint64_t fake_async_submit(
    void* user,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots) {
    auto* context = static_cast<FakeAsyncContext*>(user);
    std::scoped_lock lock(context->mutex);
    ++context->submit_calls;
    if (context->refused_submits > 0) {
        --context->refused_submits;
        return 0;
    }
    for (renderer::scene::NativeSectionProxySlot* slot : slots) {
        context->submitted_keys.push_back(slot->section_key);
    }
    return ++context->next_batch_id;
}

renderer::scene_async::SceneResidencySubmittedBatchState fake_async_poll(
    void* user,
    std::uint64_t,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
    std::vector<std::uint64_t>& build_micros,
    std::string& error) {
    auto* context = static_cast<FakeAsyncContext*>(user);
    std::scoped_lock lock(context->mutex);
    ++context->poll_calls;
    error.clear();
    if (!context->ready) {
        return renderer::scene_async::SceneResidencySubmittedBatchState::Pending;
    }
    build_micros.clear();
    build_micros.reserve(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        slots[i]->blas.built = true;
        slots[i]->hit_data.built = true;
        build_micros.push_back(context->build_micros_base + i);
    }
    return renderer::scene_async::SceneResidencySubmittedBatchState::Ready;
}

void fake_async_retire(void* user, std::uint64_t) {
    auto* context = static_cast<FakeAsyncContext*>(user);
    std::scoped_lock lock(context->mutex);
    ++context->retire_calls;
}

// The fake GPU never signals early: each wait runs to its bound.
void fake_async_wait(void*, std::uint64_t, std::uint64_t timeout_ns) {
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns));
}

bool fake_async_terminal_blocked(void* user) {
    auto* context = static_cast<FakeAsyncContext*>(user);
    return context->terminal_blocked.load(std::memory_order_acquire);
}

void block_at_batch_extraction(BatchExtractionGate* gate) {
    if (gate == nullptr) {
        return;
    }
    std::unique_lock lock(gate->mutex);
    gate->extracted = true;
    gate->cv.notify_all();
    gate->cv.wait(lock, [gate] { return gate->released; });
}

void fake_async_batch_extracted(void* user) {
    block_at_batch_extraction(static_cast<FakeAsyncContext*>(user)->extraction_gate);
}

void wait_for_batch_extraction(BatchExtractionGate& gate) {
    std::unique_lock lock(gate.mutex);
    if (!gate.cv.wait_for(
            lock,
            std::chrono::seconds(2),
            [&gate] { return gate.extracted; })) {
        gate.released = true;
        lock.unlock();
        gate.cv.notify_all();
        throw std::runtime_error("timed out waiting for extracted scene residency batch");
    }
}

void release_extracted_batch(BatchExtractionGate& gate) {
    {
        std::scoped_lock lock(gate.mutex);
        gate.released = true;
    }
    gate.cv.notify_all();
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void wait_for_completed(
    renderer::scene_async::SceneResidencyWorker& worker,
    std::uint64_t expected) {
    for (int i = 0; i < 200; ++i) {
        if (worker.counts().completed_count >= expected) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("timed out waiting for scene residency worker");
}

void wait_for_submit_calls(FakeAsyncContext& context, int expected) {
    for (int i = 0; i < 200; ++i) {
        {
            std::scoped_lock lock(context.mutex);
            if (context.submit_calls >= expected) {
                return;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("timed out waiting for async scene residency submit");
}

renderer::scene_async::SceneResidencyContext fake_async_context(
    FakeAsyncContext& context,
    std::size_t max_batch_size,
    std::size_t max_in_flight_batches = 1,
    std::size_t max_in_flight_slots = 0) {
    renderer::scene_async::SceneResidencyContext residency_context{};
    residency_context.user = &context;
    residency_context.submit_batch = fake_async_submit;
    residency_context.poll_submitted_batch = fake_async_poll;
    residency_context.retire_submitted_batch = fake_async_retire;
    residency_context.wait_submitted_batch = fake_async_wait;
    residency_context.destroy = fake_async_destroy;
    residency_context.max_batch_size = max_batch_size;
    residency_context.max_in_flight_batches = max_in_flight_batches;
    residency_context.max_in_flight_slots =
        max_in_flight_slots == 0 ? max_batch_size : max_in_flight_slots;
    residency_context.terminal_blocked = fake_async_terminal_blocked;
    return residency_context;
}

void test_terminal_block_abandons_async_owners_without_callbacks() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot("terminal-owned", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_submit_calls(context, 1);

    context.terminal_blocked.store(true, std::memory_order_release);
    worker.stop();
    int poll_calls = 0;
    {
        std::scoped_lock lock(context.mutex);
        poll_calls = context.poll_calls;
    }

    require(worker.poll_in_flight() == 0, "terminal block should bypass timeline polling");
    require(worker.retire_ready_in_flight() == 0, "terminal block should bypass batch retirement");
    worker.clear();
    {
        std::scoped_lock lock(context.mutex);
        require(context.submit_calls == 1, "terminal block should prevent replacement submits");
        require(context.poll_calls == poll_calls, "terminal block should prevent later polls");
        require(context.retire_calls == 0, "terminal block should not retire uncertain batches");
        require(context.destroyed.empty(), "terminal block should not destroy uncertain GPU slots");
    }
}

void test_clear_cancels_extracted_batches_before_submit_callback() {
    constexpr int kIterations = 24;
    for (int iteration = 0; iteration < kIterations; ++iteration) {
        {
            BatchExtractionGate gate;
            FakeAsyncContext context;
            context.extraction_gate = &gate;
            renderer::scene_async::SceneResidencyWorker worker;
            worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
                make_slot("clear-extracted-async", 0, 0, 0)});
            renderer::scene_async::SceneResidencyContext worker_context =
                fake_async_context(context, 1);
            worker_context.batch_extracted_for_test = fake_async_batch_extracted;
            worker.start(worker_context);
            wait_for_batch_extraction(gate);

            worker.clear();
            const auto cleared = worker.counts();
            require(cleared.pending_count == 0, "clear leaves no pending work");
            require(cleared.in_flight_count == 0, "clear leaves no tracked in-flight work");
            release_extracted_batch(gate);
            worker.stop();

            std::scoped_lock lock(context.mutex);
            require(
                context.submit_calls == 0,
                "async clear must cancel an extracted batch before submit callback");
            require(
                context.retire_calls == 0,
                "async clear must not retire a batch that was never submitted");
            require(
                context.destroyed.size() == 1
                    && context.destroyed[0] == "clear-extracted-async",
                "async clear should destroy the cancelled extracted slot exactly once");
        }
    }
}

void test_terminal_block_host_abandons_clear_cancelled_extracted_batch() {
    BatchExtractionGate gate;
    FakeAsyncContext context;
    context.extraction_gate = &gate;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot("clear-extracted-terminal", 0, 0, 0)});
    renderer::scene_async::SceneResidencyContext worker_context =
        fake_async_context(context, 1);
    worker_context.batch_extracted_for_test = fake_async_batch_extracted;
    worker.start(worker_context);
    wait_for_batch_extraction(gate);

    worker.clear();
    context.terminal_blocked.store(true, std::memory_order_release);
    release_extracted_batch(gate);
    worker.stop();

    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 0, "terminal clear must not requeue stale extracted work");
    require(status.in_flight_count == 0, "terminal clear must leave no tracked in-flight work");
    std::scoped_lock lock(context.mutex);
    require(context.submit_calls == 0, "terminal clear must prevent the stale submit callback");
    require(context.retire_calls == 0, "terminal clear must not retire an unsubmitted batch");
    require(
        context.destroyed.empty(),
        "terminal clear must host-abandon an extracted slot with uncertain device ownership");
}

void test_remove_cancels_pending_without_worker() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.start(fake_async_context(context, 1));
    worker.stop();
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("0,0,0", 0, 0, 0)});
    require(worker.counts().pending_count == 1, "pending candidate should be counted");
    require(worker.remove("0,0,0"), "remove should cancel pending candidate");
    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 0, "pending candidate should be removed");
    require(status.coalesced_count == 1, "remove should count as coalesce/cancel");
    require(context.destroyed.size() == 1 && context.destroyed[0] == "0,0,0", "removed pending slot destroyed");
}

void test_camera_priority_selects_nearest_pending_candidate() {
    FakeAsyncContext context;
    context.ready = true;
    context.build_micros_base = 101;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.update_camera(renderer::scene_async::SceneResidencyCamera{true, 0.0, 0.0, 0.0});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("far", 16, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("near", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 2);
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        require(context.submitted_keys.size() == 2, "expected two builds");
        require(context.submitted_keys[0] == "near", "nearest candidate should build first");
        require(context.submitted_keys[1] == "far", "far candidate should build second");
    }
    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 2, "two ready candidates expected");
    require(drain.ready[0].slot.section_key == "near", "ready order should preserve priority");
    require(drain.ready[0].build_micros == 101, "build micros should come from completion callback");
}

void test_terrain_work_rank_selects_required_ring_without_camera() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot(
                "near-non-required",
                0,
                0,
                0,
                terrain_rank(0, false, 1.0f))});
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot(
                "required-local-ring",
                12,
                0,
                0,
                terrain_rank(3, true, 6400.0f))});
    worker.start(fake_async_context(context, 2));
    wait_for_completed(worker, 2);
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        require(context.submitted_keys.size() == 2, "terrain rank priority expected two builds");
        require(
            context.submitted_keys[0] == "required-local-ring",
            "required local terrain rank should build before normal ring work without camera priority");
        require(
            context.submitted_keys[1] == "near-non-required",
            "non-required terrain work should follow required local ring work");
    }
    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 2, "terrain rank priority drains two ready candidates");
    require(
        drain.ready[0].slot.section_key == "required-local-ring",
        "ready order should preserve terrain-rank priority");
    require(
        drain.ready[0].slot.terrain_work_rank.required_local_ring(),
        "ready slot should preserve required local ring metadata");
}

void test_terrain_work_rank_rechecks_normal_backlog_after_each_batch_without_camera() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot("ring-8", 8, 0, 0, terrain_rank(8, false, 8192.0f))});
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot("ring-7", 7, 0, 0, terrain_rank(7, false, 4096.0f))});
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot("ring-0", 0, 0, 0, terrain_rank(0, false, 1.0f))});
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot("ring-1", 1, 0, 0, terrain_rank(1, false, 64.0f))});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 4);
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        require(context.submitted_keys.size() == 4, "terrain rank backlog expected four builds");
        require(context.submitted_keys[0] == "ring-0", "best terrain rank should build first");
        require(
            context.submitted_keys[1] == "ring-1",
            "rank-only normal backlog should be re-prioritized after the first bounded batch");
        require(context.submitted_keys[2] == "ring-7", "third terrain rank should follow");
        require(context.submitted_keys[3] == "ring-8", "worst terrain rank should build last");
    }
}

void test_camera_priority_resorts_pending_batch_after_camera_moves() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.update_camera(renderer::scene_async::SceneResidencyCamera{true, 0.0, 0.0, 0.0});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("origin", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("far", 16, 0, 0)});
    worker.update_camera(renderer::scene_async::SceneResidencyCamera{true, 260.0, 0.0, 0.0});
    worker.start(fake_async_context(context, 2));
    wait_for_completed(worker, 2);
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        require(context.submitted_keys.size() == 2, "camera-move priority expected two builds");
        require(context.submitted_keys[0] == "far", "camera-move priority should resort pending batch");
        require(context.submitted_keys[1] == "origin", "camera-move priority should preserve nearest-first batch order");
    }
}

void test_pending_identity_index_survives_priority_sort_and_take() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.update_camera(renderer::scene_async::SceneResidencyCamera{true, 0.0, 0.0, 0.0});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("far", 16, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("mid", 4, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("near", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));

    for (int i = 0; i < 200 && worker.counts().in_flight_count == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(worker.counts().in_flight_count == 1, "priority-index fixture should submit one slot");
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        require(
            context.submitted_keys.size() == 1 && context.submitted_keys[0] == "near",
            "priority sort should submit the nearest slot first");
    }
    require(worker.remove("far"), "indexed remove should still find far after sorted batch take");
    require(worker.counts().pending_count == 1, "indexed remove should leave only the middle slot pending");
    {
        std::scoped_lock lock(context.mutex);
        require(
            context.destroyed.size() == 1 && context.destroyed[0] == "far",
            "indexed remove after sorted take should destroy the requested slot");
    }
    require(worker.remove("mid"), "indexed remove should find the slot moved into a removed one's place");
    require(worker.counts().pending_count == 0, "removing the moved slot should empty the pending queue");
    worker.clear();
}

void test_newer_pending_sequence_coalesces_before_build() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.start(fake_async_context(context, 1));
    worker.stop();
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();

    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.completed_count == 1, "only latest same-key pending candidate should complete");
    require(status.coalesced_count == 1, "older same-key pending candidate should be coalesced");
    require(status.stale_discard_count == 0, "older same-key pending candidate should not be built then discarded");
    {
        std::scoped_lock lock(context.mutex);
        require(context.submitted_keys.size() == 1, "only one same-key pending candidate should be built");
        require(context.destroyed.size() == 1 && context.destroyed[0] == "same",
                "coalesced pending slot should be destroyed before build");
    }
    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 1, "only one ready same-key candidate expected");
    require(drain.ready[0].slot.section_key == "same", "ready candidate key");
}

void test_in_flight_newer_sequence_discards_stale_completion() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    for (int i = 0; i < 200 && worker.counts().in_flight_count == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(worker.counts().in_flight_count == 1, "older same-key candidate should be in flight");
    worker.stop();

    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 1, 0, 0)});
    {
        std::scoped_lock lock(context.mutex);
        context.ready = true;
    }
    require(worker.poll_in_flight() == 1, "older in-flight same-key candidate should become ready");
    require(worker.retire_ready_in_flight() == 1, "older in-flight same-key candidate should retire");

    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 1, "newer same-key candidate should remain pending");
    require(status.ready_count == 0, "older in-flight same-key candidate must not publish ready");
    require(status.completed_count == 0, "stale in-flight completion should not count completed");
    require(status.stale_discard_count == 1, "older in-flight same-key completion should be stale");
    {
        std::scoped_lock lock(context.mutex);
        require(context.destroyed.size() == 1 && context.destroyed[0] == "same",
                "stale in-flight slot should be destroyed during retire");
    }
    worker.clear();
}

void test_ready_then_newer_sequence_coalesces_ready_backlog() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();

    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 0, 0, 0)});

    require(worker.counts().ready_count == 0, "ready entry made stale by newer enqueue should be coalesced");
    require(worker.counts().pending_count == 1, "newer same-key candidate remains pending");
    require(worker.counts().coalesced_count == 1, "stale ready coalesce should be counted");
    require(worker.counts().stale_discard_count == 0, "coalesced ready backlog should not wait for drain");
    {
        std::scoped_lock lock(context.mutex);
        require(context.destroyed.size() == 1 && context.destroyed[0] == "same",
                "stale ready slot should be destroyed during enqueue");
    }
    worker.clear();
}

void test_same_coordinates_in_different_dimensions_do_not_stale_each_other() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_dimension_slot("hash:0000000000000001", "same", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_dimension_slot("hash:0000000000000002", "same", 0, 0, 0)});
    worker.start(fake_async_context(context, 2));
    wait_for_completed(worker, 2);
    worker.stop();

    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 2, "same coordinates in different dimensions both drain ready");
    require(drain.ready[0].slot.dimension != drain.ready[1].slot.dimension,
            "dimension identity should be preserved on ready slots");
    require(worker.counts().stale_discard_count == 0,
            "different dimensions must not stale each other");
}

void test_remove_identity_does_not_cancel_other_dimensions() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.start(fake_async_context(context, 1));
    worker.stop();
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_dimension_slot("hash:0000000000000001", "same", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_dimension_slot("hash:0000000000000002", "same", 0, 0, 0)});

    require(
        worker.remove_identity("hash:0000000000000001|same"),
        "identity remove should cancel the matching dimension only");
    require(worker.counts().pending_count == 1, "other dimension should remain pending");
    {
        std::scoped_lock lock(context.mutex);
        require(context.destroyed.size() == 1 && context.destroyed[0] == "same",
                "removed dimension slot should be destroyed");
    }

    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();
    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 1, "surviving dimension should still publish");
    require(
        drain.ready[0].slot.dimension == "hash:0000000000000002",
        "surviving ready slot should be the non-removed dimension");
}

void test_enqueue_many_adds_pending_work_in_one_call() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.start(fake_async_context(context, 1));
    worker.stop();

    std::vector<renderer::scene_async::SceneResidencyCandidate> candidates;
    candidates.push_back(
        renderer::scene_async::SceneResidencyCandidate{make_slot("batch-a", 0, 0, 0)});
    candidates.push_back(
        renderer::scene_async::SceneResidencyCandidate{make_slot("batch-b", 1, 0, 0)});
    candidates.push_back(
        renderer::scene_async::SceneResidencyCandidate{make_slot("batch-c", 2, 0, 0)});
    worker.enqueue_many(std::move(candidates));

    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 3, "enqueue_many should add all candidates");
    require(status.enqueued_count == 3, "enqueue_many should count all candidates");
    worker.clear();
}

void test_remove_identities_cancels_many_pending_in_one_pass() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.start(fake_async_context(context, 1));
    worker.stop();

    std::vector<renderer::scene_async::SceneResidencyCandidate> candidates;
    candidates.push_back(
        renderer::scene_async::SceneResidencyCandidate{make_slot("remove-a", 0, 0, 0)});
    candidates.push_back(
        renderer::scene_async::SceneResidencyCandidate{make_slot("keep-b", 1, 0, 0)});
    candidates.push_back(
        renderer::scene_async::SceneResidencyCandidate{
            make_dimension_slot("hash:nether", "remove-c", 2, 0, 0)});
    worker.enqueue_many(std::move(candidates));

    const std::uint64_t removed = worker.remove_identities(
        std::vector<std::string>{"remove-a", "hash:nether|remove-c"});
    require(removed == 2, "remove_identities should report two cancelled identities");
    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 1, "remove_identities should leave unmatched pending work");
    require(status.coalesced_count == 2, "remove_identities should count cancelled identities");
    {
        std::scoped_lock lock(context.mutex);
        require(context.destroyed.size() == 2, "remove_identities should destroy cancelled pending slots");
        require(context.destroyed[0] == "remove-a", "remove_identities first destroyed key");
        require(context.destroyed[1] == "remove-c", "remove_identities dimension destroyed key");
    }

    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();
    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 1, "remove_identities should preserve survivor");
    require(drain.ready[0].slot.section_key == "keep-b", "remove_identities survivor key");
}

void test_bare_remove_does_not_cancel_dimension_qualified_work() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.start(fake_async_context(context, 1));
    worker.stop();
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_dimension_slot("hash:0000000000000001", "same", 0, 0, 0)});

    require(!worker.remove("same"), "bare remove must not cancel dimension-qualified work");
    require(worker.counts().pending_count == 1, "dimension-qualified work should remain pending");
    worker.clear();
}

void test_batch_build_publishes_multiple_ready_candidates() {
    FakeAsyncContext context;
    context.ready = true;
    context.build_micros_base = 101;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("b", 1, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("c", 2, 0, 0)});
    worker.start(fake_async_context(context, 3));
    wait_for_completed(worker, 3);
    worker.stop();

    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 3, "batch build should publish three ready candidates");
    require(drain.ready[0].build_micros == 101, "batch first micros");
    require(drain.ready[1].build_micros == 102, "batch second micros");
    require(drain.ready[2].build_micros == 103, "batch third micros");
    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.in_flight_count == 0, "batch should not remain in flight after stop");
    require(status.batch_count == 1, "one batch should be counted");
    require(status.batch_total_slots == 3, "batch total slots should be counted");
    require(status.last_batch_size == 3, "last batch size should be counted");
    require(status.max_observed_batch_size == 3, "max observed batch size should be counted");
    require(status.max_batch_micros >= status.last_batch_micros, "max batch wall time should include last batch");
}

// A batch takes its share of the backlog, within the smallest and largest sizes.
void test_batch_size_follows_the_backlog() {
    const auto largest_batch = [](int backlog, bool flat_out = false) {
        FakeAsyncContext context;
        context.ready = true;
        renderer::scene_async::SceneResidencyWorker worker;
        for (int i = 0; i < backlog; ++i) {
            worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
                make_slot("backlog-" + std::to_string(i), i, 0, 0)});
        }
        renderer::scene_async::SceneResidencyContext residency_context = fake_async_context(context, 6, 2, 12);
        residency_context.batch_backlog_share = 2;
        residency_context.smallest_batch_size = 2;
        worker.set_flat_out(flat_out);
        worker.start(residency_context);
        wait_for_completed(worker, static_cast<std::uint64_t>(backlog));
        worker.stop();
        const std::size_t largest = worker.counts().max_observed_batch_size;
        (void)worker.drain_ready();
        worker.clear();
        return largest;
    };
    require(largest_batch(3) == 2, "a small backlog keeps the smallest size");
    require(largest_batch(8) == 4, "a larger one takes its share");
    require(largest_batch(20) == 6, "up to the largest");
    require(largest_batch(3, true) == 3, "flat out, a batch takes all it can");
}

void test_drain_ready_keeps_backlog_when_publish_budget_is_exhausted() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("b", 1, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("c", 2, 0, 0)});
    worker.start(fake_async_context(context, 3));
    wait_for_completed(worker, 3);
    worker.stop();

    renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.ready_count == 3, "ready age fixture starts with all slots ready");

    const renderer::scene_async::SceneResidencyDrain first = worker.drain_ready(1);
    require(first.ready.size() == 1, "bounded drain should publish only one ready slot");
    require(first.ready[0].slot.section_key == "a", "bounded drain should preserve ready order");
    status = worker.counts();
    require(status.ready_count == 2, "bounded drain should leave the ready backlog queued");

    const renderer::scene_async::SceneResidencyDrain rest = worker.drain_ready(4);
    require(rest.ready.size() == 2, "next bounded drain should publish remaining ready slots");
    require(rest.ready[0].slot.section_key == "b", "second drain should preserve first leftover");
    require(rest.ready[1].slot.section_key == "c", "second drain should preserve second leftover");
    require(worker.counts().ready_count == 0, "ready backlog should be empty after second drain");
}

void test_ready_identity_index_survives_bounded_drain_backlog() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("b", 1, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("c", 2, 0, 0)});
    worker.start(fake_async_context(context, 3));
    wait_for_completed(worker, 3);
    worker.stop();

    const renderer::scene_async::SceneResidencyDrain first = worker.drain_ready(1);
    require(first.ready.size() == 1 && first.ready[0].slot.section_key == "a",
            "ready-index fixture should drain only the first ready slot");

    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("b", 3, 0, 0)});
    renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.ready_count == 1, "coalescing b should leave c in the ready backlog");
    require(status.pending_count == 1, "newer b should become pending");
    require(status.coalesced_count == 1, "ready backlog coalesce should be counted once");
    {
        std::scoped_lock lock(context.mutex);
        require(
            context.destroyed.size() == 1 && context.destroyed[0] == "b",
            "bounded-drain ready index should destroy the requested backlog slot");
    }

    const renderer::scene_async::SceneResidencyDrain rest = worker.drain_ready();
    require(rest.ready.size() == 1, "only c should remain ready after b is coalesced");
    require(rest.ready[0].slot.section_key == "c", "ready backlog should preserve c");
    worker.clear();
}

void test_requeue_ready_front_preserves_leftover_order() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("b", 1, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("c", 2, 0, 0)});
    worker.start(fake_async_context(context, 3));
    wait_for_completed(worker, 3);
    worker.stop();

    renderer::scene_async::SceneResidencyDrain first = worker.drain_ready(2);
    require(first.ready.size() == 2, "first drain should remove two ready slots");
    require(first.ready[0].slot.section_key == "a", "first drain should keep first ready slot");
    require(first.ready[1].slot.section_key == "b", "first drain should keep second ready slot");

    std::vector<renderer::scene_async::SceneResidencyReady> leftovers;
    leftovers.push_back(std::move(first.ready[1]));
    worker.requeue_ready_front(std::move(leftovers));
    require(worker.counts().ready_count == 2, "requeued leftover should restore ready backlog");

    const renderer::scene_async::SceneResidencyDrain rest = worker.drain_ready();
    require(rest.ready.size() == 2, "requeued leftover and original backlog should drain");
    require(rest.ready[0].slot.section_key == "b", "requeued leftover should publish first");
    require(rest.ready[1].slot.section_key == "c", "original backlog should remain after requeue");
    require(worker.counts().ready_count == 0, "ready backlog should empty after final drain");
}

void test_requeue_ready_back_rotates_deferred_after_existing_ready() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("b", 1, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("c", 2, 0, 0)});
    worker.start(fake_async_context(context, 3));
    wait_for_completed(worker, 3);
    worker.stop();

    renderer::scene_async::SceneResidencyDrain first = worker.drain_ready(2);
    require(first.ready.size() == 2, "first drain should remove two ready slots");
    require(first.ready[0].slot.section_key == "a", "first drain should keep first ready slot");
    require(first.ready[1].slot.section_key == "b", "first drain should keep second ready slot");

    std::vector<renderer::scene_async::SceneResidencyReady> cost_deferred;
    cost_deferred.push_back(std::move(first.ready[1]));
    worker.requeue_ready_back(std::move(cost_deferred));
    require(worker.counts().ready_count == 2, "back requeue should restore ready backlog");

    const renderer::scene_async::SceneResidencyDrain rest = worker.drain_ready();
    require(rest.ready.size() == 2, "existing backlog and requeued cost deferral should drain");
    require(rest.ready[0].slot.section_key == "c", "existing backlog should publish before cost deferral");
    require(rest.ready[1].slot.section_key == "b", "cost deferral should rotate behind backlog");
    require(worker.counts().ready_count == 0, "ready backlog should empty after final drain");
}

void test_requeue_ready_back_keeps_stronger_rank_before_weaker_backlog() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot("far", 7, 0, 0, terrain_rank(7, false, 900.0f))});
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot("required", 1, 0, 0, terrain_rank(1, true, 16.0f))});
    worker.enqueue(
        renderer::scene_async::SceneResidencyCandidate{
            make_ranked_slot("mid", 3, 0, 0, terrain_rank(3, false, 100.0f))});
    worker.start(fake_async_context(context, 3));
    wait_for_completed(worker, 3);
    worker.stop();

    renderer::scene_async::SceneResidencyDrain first = worker.drain_ready(2);
    require(first.ready.size() == 2, "ranked first drain should remove two ready slots");
    require(first.ready[0].slot.section_key == "required", "required slot should publish first");
    require(first.ready[1].slot.section_key == "mid", "mid slot should publish before far slot");

    std::vector<renderer::scene_async::SceneResidencyReady> deferred;
    deferred.push_back(std::move(first.ready[0]));
    deferred.push_back(std::move(first.ready[1]));
    worker.requeue_ready_back(std::move(deferred));
    require(worker.counts().ready_count == 3, "ranked back requeue should restore ready backlog");

    const renderer::scene_async::SceneResidencyDrain rest = worker.drain_ready();
    require(rest.ready.size() == 3, "ranked backlog and deferred entries should drain");
    require(rest.ready[0].slot.section_key == "required", "required requeue beats weaker backlog");
    require(rest.ready[1].slot.section_key == "mid", "mid requeue stays before weaker backlog");
    require(rest.ready[2].slot.section_key == "far", "weaker backlog stays behind stronger deferral");
    require(worker.counts().ready_count == 0, "ready backlog should empty after ranked drain");
}

void test_requeue_ready_discards_removed_drained_work() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("front-remove", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("back-remove", 1, 0, 0)});
    worker.start(fake_async_context(context, 2));
    wait_for_completed(worker, 2);
    worker.stop();

    renderer::scene_async::SceneResidencyDrain drained = worker.drain_ready(2);
    require(drained.ready.size() == 2, "remove requeue fixture should drain two ready slots");
    require(worker.counts().ready_count == 0, "drained slots should be outside the ready queue");
    const std::string front_identity = drained.ready[0].identity_key;
    const std::uint64_t front_sequence = drained.ready[0].sequence;
    const std::string back_identity = drained.ready[1].identity_key;
    const std::uint64_t back_sequence = drained.ready[1].sequence;

    require(worker.remove_identity(front_identity), "remove should tombstone front-drained ready slot");
    std::vector<renderer::scene_async::SceneResidencyReady> front_deferred;
    front_deferred.push_back(std::move(drained.ready[0]));
    worker.requeue_ready_front(std::move(front_deferred));
    require(worker.counts().ready_count == 0, "front requeue must not resurrect removed drained ready work");

    require(worker.remove_identity(back_identity), "remove should tombstone back-drained ready slot");
    std::vector<renderer::scene_async::SceneResidencyReady> back_deferred;
    back_deferred.push_back(std::move(drained.ready[1]));
    worker.requeue_ready_back(std::move(back_deferred));
    require(worker.counts().ready_count == 0, "back requeue must not resurrect removed drained ready work");
    {
        std::scoped_lock lock(context.mutex);
        require(context.destroyed.size() == 2, "removed drained requeues should destroy both stale slots");
        require(context.destroyed[0] == "front-remove", "front stale requeue destroyed slot");
        require(context.destroyed[1] == "back-remove", "back stale requeue destroyed slot");
    }
    require(
        !worker.claim_ready(front_identity, front_sequence),
        "claim must fail after removed front-drained work is requeued");
    require(
        !worker.claim_ready(back_identity, back_sequence),
        "claim must fail after removed back-drained work is requeued");
}

void test_ready_identity_index_cancels_ready_slots() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("near-ready", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("far-ready", 32, 0, 0)});
    worker.start(fake_async_context(context, 2));
    wait_for_completed(worker, 2);
    worker.stop();
    require(worker.counts().ready_count == 2, "both slots should be ready");

    const std::uint64_t removed = worker.remove_identities({"near-ready", "far-ready"});
    require(removed == 2, "remove_identities should cancel both ready slots by identity");
    require(worker.counts().ready_count == 0, "the ready queue should be empty after removal");
    {
        std::scoped_lock lock(context.mutex);
        const bool destroyed_near =
            std::find(context.destroyed.begin(), context.destroyed.end(), "near-ready")
            != context.destroyed.end();
        const bool destroyed_far =
            std::find(context.destroyed.begin(), context.destroyed.end(), "far-ready")
            != context.destroyed.end();
        require(destroyed_near && destroyed_far, "removed ready slots should both be destroyed");
    }
}

void test_requeue_ready_front_discards_leftover_made_stale() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();

    renderer::scene_async::SceneResidencyDrain first = worker.drain_ready(1);
    require(first.ready.size() == 1, "ready slot should drain before stale requeue");
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 1, 0, 0)});

    worker.requeue_ready_front(std::move(first.ready));
    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.ready_count == 0, "stale requeued slot must not return to ready backlog");
    require(status.pending_count == 1, "newer same-key candidate should remain pending");
    require(status.stale_discard_count == 1, "stale requeue should be counted");
    {
        std::scoped_lock lock(context.mutex);
        require(
            context.destroyed.size() == 1 && context.destroyed[0] == "same",
            "stale requeued slot should be destroyed");
    }
    worker.clear();
}

void test_drained_ready_requires_publication_claim() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("claim", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();

    renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready(1);
    require(drain.ready.size() == 1, "claim-test ready slot should drain");
    require(
        worker.claim_ready(drain.ready[0].identity_key, drain.ready[0].sequence),
        "current drained ready slot should claim before publication");
    require(worker.counts().stale_discard_count == 0, "current ready claim should not count stale");
}

void test_newer_candidate_invalidates_drained_ready_before_publication() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();

    renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready(1);
    require(drain.ready.size() == 1, "stale-claim test ready slot should drain");
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("same", 1, 0, 0)});

    require(
        !worker.claim_ready(drain.ready[0].identity_key, drain.ready[0].sequence),
        "newer same-identity candidate should invalidate drained-but-unpublished ready slot");
    renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 1, "newer same-identity candidate remains pending after stale claim");
    require(status.stale_discard_count == 1, "stale drained ready claim should be counted");
    fake_async_destroy(&context, drain.ready[0].slot);
    worker.clear();
}

void test_async_submit_publishes_only_after_poll_and_retire() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-b", 1, 0, 0)});
    worker.start(fake_async_context(context, 2));

    for (int i = 0; i < 200; ++i) {
        if (worker.counts().in_flight_count == 2) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    renderer::scene_async::SceneResidencyCounts submitted_status = worker.counts();
    require(submitted_status.in_flight_count == 2, "async batch should be submitted in flight");
    require(submitted_status.ready_count == 0, "async submit should not publish ready slots");
    require(submitted_status.completed_count == 0, "async submit should not count completion");
    // Manual poll assertions below must not race the worker's background poll loop.
    worker.stop();

    require(worker.poll_in_flight() == 0, "not-ready async batch should remain in flight");
    require(worker.drain_ready().ready.empty(), "not-ready async batch should not drain");

    {
        std::scoped_lock lock(context.mutex);
        context.ready = true;
    }
    require(worker.poll_in_flight() == 1, "ready async batch should transition on poll");
    require(worker.counts().in_flight_count == 2, "ready but unretired batch still owns slots");
    require(worker.retire_ready_in_flight() == 1, "ready async batch should retire once");

    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 2, "retired async batch should publish slots");
    require(drain.ready[0].slot.section_key == "async-a", "async first slot key");
    require(drain.ready[0].build_micros == 300, "async first build micros");
    require(drain.ready[1].slot.section_key == "async-b", "async second slot key");
    require(drain.ready[1].build_micros == 301, "async second build micros");
    require(context.submit_calls == 1, "async submit called once");
    require(context.retire_calls == 1, "async retire called once");
}

void test_ready_lane_drop_reaches_drain_as_dropped() {
    FakeAsyncContext context;
    context.ready = true;
    renderer::scene_async::SceneResidencyWorker worker;
    renderer::scene::NativeSectionProxySlot near =
        make_ranked_slot("room-near", 0, 0, 0, terrain_rank(1, false, 1.0f));
    near.palette_identity_key = "dim|room-near";
    near.palette_sequence_id = 11;
    renderer::scene::NativeSectionProxySlot far =
        make_ranked_slot("room-far", 9, 0, 0, terrain_rank(9, false, 81.0f));
    far.palette_identity_key = "dim|room-far";
    far.palette_sequence_id = 12;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{std::move(far)});
    renderer::scene_async::SceneResidencyContext residency_context =
        fake_async_context(context, 1);
    residency_context.max_ready_slots = 1;
    worker.start(residency_context);
    wait_for_completed(worker, 1);
    worker.stop();
    renderer::scene_async::SceneResidencyDrain deferred = worker.drain_ready();
    // Recover the room held by a failed publication pass. A late hand-back
    // must still obey the ready bound after nearer work takes that room.
    worker.begin_ready_publication_pass();
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{std::move(near)});
    worker.start(residency_context);
    wait_for_completed(worker, 2);
    worker.stop();
    worker.requeue_ready_back(std::move(deferred.ready));

    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 1, "one ready slot fits the ready queue");
    require(drain.ready[0].slot.palette_sequence_id == 11, "the nearer slot keeps the room");
    require(drain.dropped.size() == 1, "the slot without room reaches the drain");
    require(drain.dropped[0].palette_identity_key == "dim|room-far"
            && drain.dropped[0].palette_sequence_id == 12,
        "the dropped slot names its section revision");
    require(worker.drain_ready().dropped.empty(), "a dropped slot is handed over once");
    std::scoped_lock lock(context.mutex);
    require(context.destroyed.size() == 1, "the dropped slot's resources are released");
}

void test_async_builds_start_only_into_ready_room() {
    FakeAsyncContext context;
    {
        std::scoped_lock lock(context.mutex);
        context.ready = true;
    }
    renderer::scene_async::SceneResidencyWorker worker;
    const auto enqueue_room_slot = [&worker](int index) {
        worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
            make_slot("room-" + std::to_string(index), index, 0, 0)});
    };
    enqueue_room_slot(0);
    enqueue_room_slot(1);
    renderer::scene_async::SceneResidencyContext residency_context =
        fake_async_context(context, 1, 4, 4);
    residency_context.max_ready_slots = 2;
    worker.start(residency_context);
    for (int i = 0; i < 200 && worker.counts().ready_count < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    // The worker now sleeps with nothing pending and the ready queue full.
    // Work that arrives meanwhile must start once the pump frees room.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    enqueue_room_slot(2);
    enqueue_room_slot(3);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    {
        std::scoped_lock lock(context.mutex);
        require(context.submit_calls == 2, "builds stop when the ready queue has no room left");
    }
    renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 2, "both built slots should be ready");
    {
        std::scoped_lock lock(context.mutex);
        require(context.submit_calls == 2, "slots the pump holds keep their room");
    }
    for (const renderer::scene_async::SceneResidencyReady& ready : drain.ready) {
        require(worker.claim_ready(ready.identity_key, ready.sequence), "drained slots claim once");
    }
    wait_for_submit_calls(context, 4);
    worker.stop();
    std::scoped_lock lock(context.mutex);
    require(context.destroyed.empty(), "no built slot is dropped for room");
    require(drain.dropped.empty(), "no drop is reported");
}

void test_async_worker_keeps_multiple_gpu_batches_in_flight() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-b", 1, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-c", 2, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-d", 3, 0, 0)});
    worker.start(fake_async_context(context, 2, 2, 4));

    for (int i = 0; i < 200; ++i) {
        if (worker.counts().in_flight_count == 4) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.in_flight_count == 4, "two async batches should submit without waiting for the first");
    require(status.ready_count == 0, "multi-in-flight submit must not publish before GPU readiness");
    require(status.completed_count == 0, "multi-in-flight submit must not count completion before readiness");
    {
        std::scoped_lock lock(context.mutex);
        require(context.submit_calls == 2, "two async batches should have been submitted");
        require(context.submitted_keys.size() == 4, "all four slots should be owned by submitted batches");
    }

    worker.clear();
    worker.stop();
}

void test_async_worker_polls_and_retires_ready_batches_in_background() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("async-b", 1, 0, 0)});
    worker.start(fake_async_context(context, 2, 2, 4));

    for (int i = 0; i < 200 && worker.counts().in_flight_count == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    {
        std::scoped_lock lock(context.mutex);
        context.ready = true;
    }
    wait_for_completed(worker, 2);
    worker.stop();

    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.size() == 2, "background poll should publish ready slots");
    require(context.retire_calls == 1, "background poll should retire the submitted batch");
}

void test_async_remove_tombstones_in_flight_batch_until_ready() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("remove-me", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    for (int i = 0; i < 200 && context.submit_calls == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    require(worker.remove("remove-me"), "remove should tombstone in-flight async work");
    require(worker.counts().in_flight_count == 1, "removed in-flight work stays owned until ready");
    {
        std::scoped_lock lock(context.mutex);
        context.ready = true;
    }
    for (int i = 0; i < 200; ++i) {
        {
            std::scoped_lock lock(context.mutex);
            if (context.retire_calls == 1) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    worker.stop();

    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.ready.empty(), "removed in-flight work must not publish ready");
    require(context.retire_calls == 1, "removed in-flight batch should retire once");
    require(context.destroyed.size() == 1 && context.destroyed[0] == "remove-me",
            "removed in-flight slot should be destroyed after ready");
}

void test_async_clear_retires_pending_in_flight_batch() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot("clear-me", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    for (int i = 0; i < 200 && worker.counts().in_flight_count == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    require(worker.counts().in_flight_count == 1, "async clear fixture should be in flight");
    worker.clear();
    worker.stop();

    require(worker.counts().in_flight_count == 0, "clear should drop in-flight accounting");
    require(worker.drain_ready().ready.empty(), "cleared in-flight work must not publish ready");
    require(context.retire_calls == 1, "clear should retire submitted async batch");
    require(context.destroyed.size() == 1 && context.destroyed[0] == "clear-me",
            "clear should destroy in-flight slot after retiring submitted batch");
}

void test_work_cost_estimator_counts_proxy_slot_payload() {
    const renderer::scene::NativeSectionProxySlot slot =
        make_slot_with_quads("cost", 0, 0, 0, 3);
    const renderer::scene_async::SceneResidencyWorkCost cost =
        renderer::scene_async::estimate_scene_residency_work_cost(slot);
    require(cost.slot_count == 1, "work cost estimator should count one proxy slot");
    require(cost.primitive_count == 6, "work cost estimator should count two triangles per quad");
    require(
        cost.vertex_upload_bytes == 3u * 18u * sizeof(float),
        "work cost estimator should match packed proxy vertex payload bytes");

    const renderer::scene::NativeSectionProxySlot empty =
        make_slot_with_quads("empty", 0, 0, 0, -4);
    const renderer::scene_async::SceneResidencyWorkCost empty_cost =
        renderer::scene_async::estimate_scene_residency_work_cost(empty);
    require(empty_cost.slot_count == 1, "empty work still owns one proxy slot");
    require(empty_cost.primitive_count == 0, "negative quad counts clamp to zero primitives");
    require(empty_cost.vertex_upload_bytes == 0, "negative quad counts clamp to zero upload bytes");
}

void test_cost_budget_keeps_nearest_contiguous_prefix() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.update_camera(renderer::scene_async::SceneResidencyCamera{true, 0.0, 0.0, 0.0});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot_with_quads("far", 8, 0, 0, 1)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot_with_quads("mid", 2, 0, 0, 4)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot_with_quads("near", 0, 0, 0, 4)});
    renderer::scene_async::SceneResidencyContext residency_context =
        fake_async_context(context, 3, 1, 3);
    residency_context.max_batch_primitive_count = 16;
    residency_context.max_in_flight_primitive_count = 128;
    worker.start(residency_context);

    for (int i = 0; i < 200 && worker.counts().in_flight_count != 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        require(context.submitted_keys.size() == 2, "cost budget should submit the fitting nearest prefix");
        require(context.submitted_keys[0] == "near", "cost budget should keep nearest slot first");
        require(context.submitted_keys[1] == "mid", "cost budget should keep contiguous nearest prefix");
    }
    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 1, "cost budget should leave the first non-fitting slot pending");
    require(status.pending_primitive_count == 2, "pending cost should report the leftover proxy work");
    require(status.budget_limited, "prefix trim should report budget pressure");
    require(status.budget_limited_count >= 1, "prefix trim should count budget limit pressure");
    worker.clear();
}

void test_cost_budget_skips_oversized_nearest_for_fitting_later_work() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.update_camera(renderer::scene_async::SceneResidencyCamera{true, 0.0, 0.0, 0.0});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot_with_quads("far", 8, 0, 0, 1)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot_with_quads("near-heavy", 0, 0, 0, 4)});
    renderer::scene_async::SceneResidencyContext residency_context =
        fake_async_context(context, 3, 1, 3);
    residency_context.max_batch_primitive_count = 4;
    residency_context.max_in_flight_primitive_count = 128;
    worker.start(residency_context);

    for (int i = 0; i < 200; ++i) {
        {
            std::scoped_lock lock(context.mutex);
            if (context.submitted_keys.size() == 1) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        require(context.submitted_keys.size() == 1, "fitting later work should bypass oversized front work");
        require(context.submitted_keys[0] == "far", "cost budget should keep the fitting later section moving");
    }
    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.pending_count == 1, "oversized nearest work should stay pending after fitting work submits");
    require(status.pending_primitive_count == 8, "oversized pending cost should stay visible");
    require(status.budget_limited, "oversized nearest work should report capacity pressure");
    require(status.budget_limited_count == 1, "oversized nearest work should count one budget limit event");
    require(status.forced_oversized_batch_count == 0, "oversized nearest work should not count forced progress");
    worker.clear();
}

void test_in_flight_cost_budget_blocks_second_batch_until_first_retires() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot_with_quads("first", 0, 0, 0, 5)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot_with_quads("second", 1, 0, 0, 5)});
    renderer::scene_async::SceneResidencyContext residency_context =
        fake_async_context(context, 1, 2, 2);
    residency_context.max_in_flight_primitive_count = 10;
    worker.start(residency_context);

    for (int i = 0; i < 200; ++i) {
        {
            std::scoped_lock lock(context.mutex);
            if (context.submit_calls >= 1) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    renderer::scene_async::SceneResidencyCounts blocked_status = worker.counts();
    {
        std::scoped_lock lock(context.mutex);
        require(context.submit_calls == 1, "in-flight cost budget should hold the second batch");
    }
    require(blocked_status.pending_count == 1, "second batch should remain pending under in-flight budget");
    require(blocked_status.in_flight_count == 1, "first batch should remain in flight");
    require(blocked_status.budget_limited, "in-flight cap should report budget pressure");
    require(blocked_status.budget_limited_count == 1, "in-flight cap should count one budget limit event");
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        context.ready = true;
    }
    require(worker.poll_in_flight() == 1, "first budget-limited batch should become ready");
    require(worker.retire_ready_in_flight() == 1, "first budget-limited batch should retire");
    {
        std::scoped_lock lock(context.mutex);
        context.ready = false;
    }
    worker.start(residency_context);
    for (int i = 0; i < 200; ++i) {
        {
            std::scoped_lock lock(context.mutex);
            if (context.submit_calls >= 2) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    worker.stop();
    {
        std::scoped_lock lock(context.mutex);
        require(context.submit_calls == 2, "second batch should submit once in-flight cost retires");
    }
    worker.clear();
}

// A full GPU pool hands the batch back: it stays pending, is no build
// failure, and is offered again until a slot is free.
void test_async_full_pool_keeps_batch_pending() {
    FakeAsyncContext context;
    context.ready = true;
    context.refused_submits = 2;
    renderer::scene_async::SceneResidencyWorker worker;
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{make_slot("full", 0, 0, 0)});
    worker.start(fake_async_context(context, 1));
    wait_for_completed(worker, 1);
    worker.stop();
    const renderer::scene_async::SceneResidencyDrain drain = worker.drain_ready();
    require(drain.error.empty(), "a full GPU pool is not a build failure");
    require(drain.ready.size() == 1, "the refused batch is built once a slot is free");
    require(context.submit_calls == 3, "the refused batch is offered again");
    require(context.destroyed.empty(), "a refused batch keeps its slot");
}

void test_async_poll_and_retire_take_every_completed_batch() {
    FakeAsyncContext context;
    renderer::scene_async::SceneResidencyWorker worker;
    renderer::scene_async::SceneResidencyContext residency_context =
        fake_async_context(context, 1, 3, 3);
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot("async-a", 0, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot("async-b", 1, 0, 0)});
    worker.enqueue(renderer::scene_async::SceneResidencyCandidate{
        make_slot("async-c", 2, 0, 0)});
    worker.start(residency_context);
    wait_for_submit_calls(context, 3);
    worker.stop();

    {
        std::scoped_lock lock(context.mutex);
        context.ready = true;
    }

    require(worker.poll_in_flight() == 3, "one poll should see every completed batch");
    require(worker.retire_ready_in_flight() == 3, "one retire should take every completed batch");
    const renderer::scene_async::SceneResidencyCounts status = worker.counts();
    require(status.ready_count == 3, "every retired batch should publish its slot");
    require(status.in_flight_count == 0, "nothing should remain in flight");
}

}  // namespace

int main() {
    try {
        test_remove_cancels_pending_without_worker();
        test_camera_priority_selects_nearest_pending_candidate();
        test_terrain_work_rank_selects_required_ring_without_camera();
        test_terrain_work_rank_rechecks_normal_backlog_after_each_batch_without_camera();
        test_camera_priority_resorts_pending_batch_after_camera_moves();
        test_pending_identity_index_survives_priority_sort_and_take();
        test_newer_pending_sequence_coalesces_before_build();
        test_in_flight_newer_sequence_discards_stale_completion();
        test_ready_then_newer_sequence_coalesces_ready_backlog();
        test_same_coordinates_in_different_dimensions_do_not_stale_each_other();
        test_remove_identity_does_not_cancel_other_dimensions();
        test_enqueue_many_adds_pending_work_in_one_call();
        test_remove_identities_cancels_many_pending_in_one_pass();
        test_bare_remove_does_not_cancel_dimension_qualified_work();
        test_batch_build_publishes_multiple_ready_candidates();
        test_batch_size_follows_the_backlog();
        test_drain_ready_keeps_backlog_when_publish_budget_is_exhausted();
        test_ready_identity_index_survives_bounded_drain_backlog();
        test_requeue_ready_front_preserves_leftover_order();
        test_requeue_ready_back_rotates_deferred_after_existing_ready();
        test_requeue_ready_back_keeps_stronger_rank_before_weaker_backlog();
        test_requeue_ready_discards_removed_drained_work();
        test_ready_identity_index_cancels_ready_slots();
        test_requeue_ready_front_discards_leftover_made_stale();
        test_drained_ready_requires_publication_claim();
        test_newer_candidate_invalidates_drained_ready_before_publication();
        test_async_submit_publishes_only_after_poll_and_retire();
        test_ready_lane_drop_reaches_drain_as_dropped();
        test_async_builds_start_only_into_ready_room();
        test_terminal_block_abandons_async_owners_without_callbacks();
        test_clear_cancels_extracted_batches_before_submit_callback();
        test_terminal_block_host_abandons_clear_cancelled_extracted_batch();
        test_async_worker_keeps_multiple_gpu_batches_in_flight();
        test_async_worker_polls_and_retires_ready_batches_in_background();
        test_async_remove_tombstones_in_flight_batch_until_ready();
        test_async_clear_retires_pending_in_flight_batch();
        test_work_cost_estimator_counts_proxy_slot_payload();
        test_cost_budget_keeps_nearest_contiguous_prefix();
        test_cost_budget_skips_oversized_nearest_for_fitting_later_work();
        test_in_flight_cost_budget_blocks_second_batch_until_first_retires();
        test_async_poll_and_retire_take_every_completed_batch();
        test_async_full_pool_keeps_batch_pending();
        std::cout << "scene_residency_worker_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "scene_residency_worker_tests failed: " << error.what() << "\n";
        return 1;
    }
}
