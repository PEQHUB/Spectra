#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <thread>
#include <utility>

#include "../frame/frame_retire_queue.h"
#include "fake_gpu_allocator.h"
#include "test_support.h"

namespace {

using renderer::tests::fake_handle;
using renderer::tests::require;
using renderer::tests::require_equal;
using renderer::tests::require_equal_u64;

renderer::device::BufferResource fake_buffer(std::uintptr_t base, VkDeviceSize size) {
    return renderer::device::BufferResource{
        fake_handle<VkBuffer>(base),
        fake_handle<renderer::device::GpuAllocation>(base + 1),
        size};
}

renderer::device::BufferResource fake_upload_buffer(std::uintptr_t base, VkDeviceSize size) {
    renderer::device::BufferResource buffer = fake_buffer(base, size);
    buffer.mapped = reinterpret_cast<void*>(base + 2);
    buffer.memory_properties =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    return buffer;
}

void test_empty_batches_are_not_enqueued() {
    renderer::frame::FrameRetireQueue queue{};
    renderer::frame::FrameRetireBatch batch{};
    batch.retire_signal_value = 7;

    const bool enqueued = renderer::frame::enqueue_frame_retire_batch(queue, std::move(batch));

    require(!enqueued, "empty frame retire batches are ignored");
    require(queue.pending.empty(), "empty frame retire batch does not grow pending queue");
    require_equal_u64(queue.enqueued_buffer_count, 0, "empty batch does not increment enqueue count");
}

void test_reserved_generation_batches_keep_queue_storage_stable() {
    renderer::frame::FrameRetireQueue queue{};
    renderer::frame::reserve_frame_retire_batches(queue, 3);
    renderer::frame::FrameRetireBatch* const reserved_storage =
        queue.pending.data();

    for (std::uintptr_t index = 0; index < 3; ++index) {
        renderer::frame::FrameRetireBatch batch{};
        batch.retire_signal_value = 9;
        renderer::frame::add_frame_retire_buffers(
            batch,
            {fake_buffer(0x8801 + index * 0x10, 128)});
        require(
            renderer::frame::enqueue_frame_retire_batch(queue, std::move(batch)),
            "pre-reserved generation batch enqueues");
    }

    require_equal(
        static_cast<int>(queue.pending.size()),
        3,
        "pre-reserved generation batches all enter the queue");
    require(
        queue.pending.data() == reserved_storage,
        "pre-reserved generation enqueue does not reallocate queue storage");
}

void test_completed_value_retires_only_reached_batches() {
    renderer::frame::FrameRetireQueue queue{};
    const renderer::frame::FrameRetireDestroyContext destroy{};
    renderer::frame::FrameRetireBatch first{};
    first.retire_signal_value = 2;
    renderer::frame::add_frame_retire_buffers(
        first,
        {fake_buffer(0xA001, 128), fake_buffer(0xA011, 256)});
    renderer::frame::add_frame_retire_acceleration_structure(
        first,
        renderer::frame::FrameRetireAccelerationResource{
            fake_handle<VkAccelerationStructureKHR>(0xA021),
            fake_buffer(0xA031, 1024)});
    renderer::frame::FrameRetireBatch second{};
    second.retire_signal_value = 4;
    renderer::frame::add_frame_retire_buffers(second, {fake_buffer(0xA101, 512)});

    require(renderer::frame::enqueue_frame_retire_batch(queue, std::move(first)), "first batch enqueues");
    require(renderer::frame::enqueue_frame_retire_batch(queue, std::move(second)), "second batch enqueues");

    const std::size_t retired_at_two =
        renderer::frame::retire_completed_frame_transients(queue, destroy, 2);

    require_equal(static_cast<int>(retired_at_two), 3, "completed timeline retires reached batch");
    require_equal(static_cast<int>(queue.pending.size()), 1, "future batch remains pending");
    require_equal_u64(queue.pending.front().retire_signal_value, 4, "future batch keeps retire value");
    require_equal_u64(queue.retired_buffer_count, 2, "retired count tracks destroyed buffers");
    require_equal_u64(
        queue.retired_acceleration_structure_count,
        1,
        "retired count tracks destroyed acceleration structures");

    const std::size_t retired_at_four =
        renderer::frame::retire_completed_frame_transients(queue, destroy, 4);

    require_equal(static_cast<int>(retired_at_four), 1, "later completed timeline retires future batch");
    require(queue.pending.empty(), "all reached batches retired");
    require_equal_u64(queue.retired_buffer_count, 3, "retired count accumulates");
    require_equal_u64(queue.retired_acceleration_structure_count, 1, "AS retired count remains stable");
}

void test_destroy_all_force_retires_everything() {
    renderer::frame::FrameRetireQueue queue{};
    const renderer::frame::FrameRetireDestroyContext destroy{};
    renderer::frame::FrameRetireBatch first{};
    first.retire_signal_value = 11;
    renderer::frame::add_frame_retire_buffers(first, {fake_buffer(0xB001, 64)});
    renderer::frame::FrameRetireBatch second{};
    second.retire_signal_value = 12;
    renderer::frame::add_frame_retire_buffers(second, {fake_buffer(0xB101, 64)});
    (void)renderer::frame::enqueue_frame_retire_batch(queue, std::move(first));
    (void)renderer::frame::enqueue_frame_retire_batch(queue, std::move(second));

    const std::size_t retired =
        renderer::frame::destroy_all_frame_retire_queue_transients(queue, destroy);

    require_equal(static_cast<int>(retired), 2, "force destroy retires all pending buffers");
    require(queue.pending.empty(), "force destroy clears pending queue");
    require_equal_u64(queue.retired_buffer_count, 2, "force destroy increments retired count");
}

void test_completed_upload_buffers_recycle_after_timeline() {
    (void)renderer::frame::destroy_retired_frame_upload_buffer_pool(VK_NULL_HANDLE);

    renderer::frame::FrameRetireQueue queue{};
    const renderer::frame::FrameRetireDestroyContext destroy{};
    renderer::frame::FrameRetireBatch batch{};
    batch.retire_signal_value = 3;
    renderer::frame::add_frame_retire_buffers(batch, {fake_upload_buffer(0xC001, 4096)});
    require(renderer::frame::enqueue_frame_retire_batch(queue, std::move(batch)), "upload batch enqueues");

    const std::size_t retired_too_early =
        renderer::frame::retire_completed_frame_transients(queue, destroy, 2);
    require_equal(static_cast<int>(retired_too_early), 0, "unreached upload batch stays pending");
    require_equal(
        static_cast<int>(renderer::frame::retired_frame_upload_buffer_pool_size(VK_NULL_HANDLE)),
        0,
        "unreached upload buffer is not recycled");

    const std::size_t retired =
        renderer::frame::retire_completed_frame_transients(queue, destroy, 3);
    require_equal(static_cast<int>(retired), 1, "reached upload batch retires");
    require(queue.pending.empty(), "reached upload batch leaves pending queue");
    require_equal_u64(queue.retired_buffer_count, 1, "retired upload count increments");
    require_equal_u64(queue.recycled_upload_buffer_count, 1, "retired upload buffer recycles");
    require_equal_u64(
        queue.evicted_recycled_upload_buffer_count,
        0,
        "simple retired upload recycle does not evict pooled uploads");
    require_equal_u64(queue.destroyed_buffer_count, 0, "recycled upload buffer is not destroyed");
    require_equal(
        static_cast<int>(renderer::frame::retired_frame_upload_buffer_pool_size(VK_NULL_HANDLE)),
        1,
        "retired upload buffer enters pool");

    renderer::device::BufferResource recycled =
        renderer::frame::acquire_retired_frame_upload_buffer(VK_NULL_HANDLE, 1024);
    require(
        recycled.buffer == fake_handle<VkBuffer>(0xC001),
        "upload arena can reacquire a retired pooled upload buffer");
    require_equal(
        static_cast<int>(renderer::frame::retired_frame_upload_buffer_pool_size(VK_NULL_HANDLE)),
        0,
        "acquired upload buffer leaves pool");
    recycled = {};
}

void test_recycled_upload_pool_evicts_smaller_buffers_for_larger_uploads() {
    (void)renderer::frame::destroy_retired_frame_upload_buffer_pool(VK_NULL_HANDLE);

    constexpr VkDeviceSize smaller_size = 8ull * 1024ull * 1024ull;
    constexpr VkDeviceSize larger_size = 16ull * 1024ull * 1024ull;
    for (std::uintptr_t index = 0; index < 32; ++index) {
        renderer::device::BufferResource smaller =
            fake_upload_buffer(0xD001 + index * 0x10, smaller_size);
        require(
            renderer::frame::recycle_retired_frame_upload_buffer(VK_NULL_HANDLE, smaller),
            "initial smaller upload buffer enters the recycle pool");
    }
    require_equal(
        static_cast<int>(renderer::frame::retired_frame_upload_buffer_pool_size(VK_NULL_HANDLE)),
        32,
        "test starts with a full upload recycle pool");

    renderer::device::BufferResource larger = fake_upload_buffer(0xE001, larger_size);
    std::size_t evicted_buffer_count = 0;
    require(
        renderer::frame::recycle_retired_frame_upload_buffer(
            VK_NULL_HANDLE,
            larger,
            &evicted_buffer_count),
        "larger upload buffer displaces less capable pooled buffers");
    require_equal(
        static_cast<int>(evicted_buffer_count),
        2,
        "larger upload admission reports evicted smaller buffers");
    require(
        larger.buffer == VK_NULL_HANDLE,
        "accepted larger upload buffer is moved into the pool");
    require_equal(
        static_cast<int>(renderer::frame::retired_frame_upload_buffer_pool_size(VK_NULL_HANDLE)),
        31,
        "byte-cap admission evicts only the smaller buffers needed for room");

    renderer::device::BufferResource acquired =
        renderer::frame::acquire_retired_frame_upload_buffer(VK_NULL_HANDLE, larger_size);
    require(
        acquired.buffer == fake_handle<VkBuffer>(0xE001),
        "future large frame upload can reuse the admitted larger buffer");

    (void)renderer::frame::destroy_retired_frame_upload_buffer_pool(VK_NULL_HANDLE);
    acquired = {};
}

void test_recycled_upload_pool_counts_evicted_uploads_as_destroyed_retire_work() {
    (void)renderer::frame::destroy_retired_frame_upload_buffer_pool(VK_NULL_HANDLE);

    constexpr VkDeviceSize smaller_size = 8ull * 1024ull * 1024ull;
    constexpr VkDeviceSize larger_size = 16ull * 1024ull * 1024ull;
    for (std::uintptr_t index = 0; index < 32; ++index) {
        renderer::device::BufferResource smaller =
            fake_upload_buffer(0xB1001 + index * 0x10, smaller_size);
        require(
            renderer::frame::recycle_retired_frame_upload_buffer(VK_NULL_HANDLE, smaller),
            "initial smaller upload buffer enters the recycle pool for retire accounting");
    }

    renderer::frame::FrameRetireQueue queue{};
    const renderer::frame::FrameRetireDestroyContext destroy{};
    renderer::frame::FrameRetireBatch batch{};
    batch.retire_signal_value = 4;
    renderer::frame::add_frame_retire_buffers(batch, {fake_upload_buffer(0xB2001, larger_size)});
    require(renderer::frame::enqueue_frame_retire_batch(queue, std::move(batch)), "larger upload batch enqueues");

    const std::size_t retired =
        renderer::frame::retire_completed_frame_transients(queue, destroy, 4);

    require_equal(
        static_cast<int>(retired),
        3,
        "reached larger upload batch spends caller plus evicted pooled upload work");
    require_equal_u64(queue.retired_buffer_count, 1, "retired caller upload count increments");
    require_equal_u64(queue.recycled_upload_buffer_count, 1, "larger caller upload recycles");
    require_equal_u64(
        queue.evicted_recycled_upload_buffer_count,
        2,
        "evicted pooled uploads are reported separately from caller retire count");
    require_equal_u64(
        queue.destroyed_buffer_count,
        2,
        "evicted smaller pooled uploads are counted as destroyed retire churn");

    (void)renderer::frame::destroy_retired_frame_upload_buffer_pool(VK_NULL_HANDLE);
}

void test_recycled_upload_pool_rejects_smaller_buffer_when_full_of_larger_buffers() {
    (void)renderer::frame::destroy_retired_frame_upload_buffer_pool(VK_NULL_HANDLE);

    constexpr VkDeviceSize larger_size = 4ull * 1024ull * 1024ull;
    constexpr VkDeviceSize smaller_size = 64ull * 1024ull;
    for (std::uintptr_t index = 0; index < 32; ++index) {
        renderer::device::BufferResource larger =
            fake_upload_buffer(0xF001 + index * 0x10, larger_size);
        require(
            renderer::frame::recycle_retired_frame_upload_buffer(VK_NULL_HANDLE, larger),
            "initial larger upload buffer enters the recycle pool");
    }

    renderer::device::BufferResource smaller = fake_upload_buffer(0xA0001, smaller_size);
    require(
        !renderer::frame::recycle_retired_frame_upload_buffer(VK_NULL_HANDLE, smaller),
        "smaller upload buffer does not evict more capable pooled buffers");
    require(
        smaller.buffer == fake_handle<VkBuffer>(0xA0001),
        "rejected smaller upload buffer stays with the caller for normal retire destruction");
    require_equal(
        static_cast<int>(renderer::frame::retired_frame_upload_buffer_pool_size(VK_NULL_HANDLE)),
        32,
        "pool remains at its bounded size after rejecting the smaller buffer");

    (void)renderer::frame::destroy_retired_frame_upload_buffer_pool(VK_NULL_HANDLE);
}

}  // namespace

std::atomic<std::uint64_t> g_thread_completed_value{0};
std::atomic<bool> g_thread_device_blocked{false};

std::uint64_t thread_completed_value() {
    return g_thread_completed_value.load();
}

bool thread_device_blocked() {
    return g_thread_device_blocked.load();
}

template <typename Condition>
bool wait_for_condition(Condition condition) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return condition();
}

renderer::frame::FrameRetireBatch keyed_batch(
    const std::uint64_t retire_signal_value,
    const std::uintptr_t base) {
    renderer::frame::FrameRetireBatch batch{};
    batch.retire_signal_value = retire_signal_value;
    renderer::frame::add_frame_retire_buffers(batch, {fake_buffer(base, 256)});
    return batch;
}

void start_test_retire_thread(renderer::frame::FrameRetireThread& thread) {
    renderer::frame::FrameRetireThreadConfig config{};
    config.completed_value = thread_completed_value;
    config.device_blocked = thread_device_blocked;
    thread.start(config);
}

void test_retire_thread_destroys_each_batch_only_after_the_timeline_passes_it() {
    g_thread_completed_value = 0;
    g_thread_device_blocked = false;
    renderer::frame::FrameRetireThread thread;
    start_test_retire_thread(thread);
    thread.enqueue(keyed_batch(0, 0xD001));
    thread.enqueue(keyed_batch(3, 0xD011));
    thread.enqueue(keyed_batch(5, 0xD021));

    require(
        wait_for_condition([&thread] { return thread.destroyed_batch_count() == 1; }),
        "a batch no submitted frame can reference is destroyed at once");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require_equal_u64(thread.destroyed_batch_count(), 1, "unreached batches stay queued");

    g_thread_completed_value = 3;
    require(
        wait_for_condition([&thread] { return thread.destroyed_batch_count() == 2; }),
        "the batch the timeline reached is destroyed");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require_equal_u64(thread.destroyed_batch_count(), 2, "a later batch waits for its own value");
    require_equal(static_cast<int>(thread.pending_count()), 1, "only the unreached batch is pending");

    g_thread_completed_value = 5;
    // The worker takes a batch off the queue before destroying it, and a
    // stop in between puts it back: an empty queue does not yet mean the
    // batch is destroyed.
    require(
        wait_for_condition([&thread] { return thread.destroyed_batch_count() == 3; }),
        "every reached batch is destroyed");
    thread.stop();
    require_equal_u64(thread.destroyed_batch_count(), 3, "each batch is destroyed exactly once");
}

void test_retire_thread_destroys_nothing_once_the_device_is_blocked() {
    g_thread_completed_value = 100;
    g_thread_device_blocked = true;
    renderer::frame::FrameRetireThread thread;
    start_test_retire_thread(thread);
    thread.enqueue(keyed_batch(1, 0xD101));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    thread.stop();
    g_thread_device_blocked = false;
    require_equal_u64(thread.destroyed_batch_count(), 0, "a terminal device destroys nothing");
    const renderer::frame::FrameRetireQueue queue = thread.take_queue();
    require_equal(
        static_cast<int>(queue.pending.size()),
        1,
        "the blocked batch is handed back to teardown");
}

void test_retire_thread_stop_hands_back_undestroyed_batches() {
    g_thread_completed_value = 0;
    g_thread_device_blocked = false;
    renderer::frame::FrameRetireThread thread;
    start_test_retire_thread(thread);
    thread.enqueue(keyed_batch(9, 0xD201));
    thread.enqueue(keyed_batch(10, 0xD211));
    thread.stop();
    const renderer::frame::FrameRetireQueue queue = thread.take_queue();
    require_equal(static_cast<int>(queue.pending.size()), 2, "stop keeps every unreached batch");
    require_equal_u64(queue.pending.front().retire_signal_value, 9, "handed-back batches keep their order");
    require_equal(static_cast<int>(thread.pending_count()), 0, "the stopped thread owns nothing");
}

void test_retired_buffers_return_to_their_allocator_only_after_their_frame() {
    renderer::tests::FakeGpuAllocator allocator;
    renderer::frame::FrameRetireBatch batch{};
    batch.retire_signal_value = 4;
    renderer::frame::add_frame_retire_buffers(
        batch,
        {allocator.create_buffer(
            renderer::device::GpuBufferDesc{4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT})});
    renderer::frame::FrameRetireQueue queue{};
    require(renderer::frame::enqueue_frame_retire_batch(queue, std::move(batch)), "batch enqueues");

    renderer::frame::FrameRetireDestroyContext destroy{};
    destroy.allocator = &allocator;
    (void)renderer::frame::retire_completed_frame_transients(queue, destroy, 3);
    require_equal(
        static_cast<int>(allocator.live_buffer_count()),
        1,
        "a buffer a submitted frame may still read stays allocated");
    (void)renderer::frame::retire_completed_frame_transients(queue, destroy, 4);
    require_equal(
        static_cast<int>(allocator.live_buffer_count()),
        0,
        "the buffer goes back to its allocator once its frame retired");
    require(queue.pending.empty(), "the destroyed batch leaves the queue");
}

int main() {
    try {
        test_empty_batches_are_not_enqueued();
        test_reserved_generation_batches_keep_queue_storage_stable();
        test_completed_value_retires_only_reached_batches();
        test_destroy_all_force_retires_everything();
        test_completed_upload_buffers_recycle_after_timeline();
        test_recycled_upload_pool_evicts_smaller_buffers_for_larger_uploads();
        test_recycled_upload_pool_counts_evicted_uploads_as_destroyed_retire_work();
        test_recycled_upload_pool_rejects_smaller_buffer_when_full_of_larger_buffers();
        test_retire_thread_destroys_each_batch_only_after_the_timeline_passes_it();
        test_retire_thread_destroys_nothing_once_the_device_is_blocked();
        test_retire_thread_stop_hands_back_undestroyed_batches();
        test_retired_buffers_return_to_their_allocator_only_after_their_frame();
        std::cout << "frame_retire_queue_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "frame_retire_queue_tests failed: " << error.what() << "\n";
        return 1;
    }
}
