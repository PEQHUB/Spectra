#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_allocator.h"

namespace renderer::frame {

struct FrameRetireDestroyContext {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDestroyAccelerationStructureKHR destroy_acceleration_structure = nullptr;
    device::GpuAllocator* allocator = nullptr;
    PFN_vkDestroyMicromapEXT destroy_micromap = nullptr;
};

// The structure, then the opacity micromap it was built with, which it
// references while it lives.
struct FrameRetireAccelerationResource {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    device::BufferResource storage{};
    VkMicromapEXT micromap = VK_NULL_HANDLE;
    device::BufferResource micromap_storage{};
};

// An object another API owns and releases, such as an NGX feature. The queue
// knows only the function: it runs on the frame-retire thread, or at teardown
// with the device idle, and must not throw.
struct FrameRetireExternalRelease {
    void (*release)(void* object) noexcept = nullptr;
    void* object = nullptr;
};

// GPU resources that no frame recorded from now on references. The retire
// value is the frame-retire timeline value of the last frame that could still
// reference them; zero means no submitted frame can.
struct FrameRetireBatch {
    std::uint64_t retire_signal_value = 0;
    // Mapped host-coherent buffers go back to the upload staging pool instead
    // of being destroyed. False when such a buffer is not a staging buffer.
    bool recycle_upload_buffers = true;
    std::vector<device::BufferResource> buffers;
    std::vector<FrameRetireAccelerationResource> acceleration_structures;
    std::vector<device::ImageResource> images;
    std::vector<FrameRetireExternalRelease> external_releases;
};

struct FrameRetireQueue {
    std::vector<FrameRetireBatch> pending;
    std::uint64_t enqueued_buffer_count = 0;
    std::uint64_t enqueued_acceleration_structure_count = 0;
    std::uint64_t retired_buffer_count = 0;
    std::uint64_t retired_acceleration_structure_count = 0;
    std::uint64_t recycled_upload_buffer_count = 0;
    std::uint64_t evicted_recycled_upload_buffer_count = 0;
    std::uint64_t destroyed_buffer_count = 0;
};

bool frame_retire_batch_empty(const FrameRetireBatch& batch);
// The upload staging pool keeps retired buffers per allocator.
device::BufferResource acquire_retired_frame_upload_buffer(
    device::GpuAllocator* allocator,
    VkDeviceSize required_size);
bool recycle_retired_frame_upload_buffer(
    device::GpuAllocator* allocator,
    device::BufferResource& buffer,
    std::size_t* evicted_buffer_count = nullptr);
std::size_t retired_frame_upload_buffer_pool_size(device::GpuAllocator* allocator);
std::size_t destroy_retired_frame_upload_buffer_pool(device::GpuAllocator* allocator);
void add_frame_retire_buffers(
    FrameRetireBatch& batch,
    std::vector<device::BufferResource>&& buffers);
void add_frame_retire_acceleration_structure(
    FrameRetireBatch& batch,
    FrameRetireAccelerationResource&& acceleration_structure);
void reserve_frame_retire_batches(
    FrameRetireQueue& queue,
    std::size_t additional_batch_count);
bool enqueue_frame_retire_batch(FrameRetireQueue& queue, FrameRetireBatch&& batch);
std::size_t retire_completed_frame_transients(
    FrameRetireQueue& queue,
    const FrameRetireDestroyContext& destroy,
    std::uint64_t completed_timeline_value);
std::size_t destroy_all_frame_retire_queue_transients(
    FrameRetireQueue& queue,
    const FrameRetireDestroyContext& destroy);

using FrameRetireCompletedValueFn = std::uint64_t (*)();
using FrameRetireBlockedFn = bool (*)();
using FrameRetireErrorFn = void (*)(const char* error);

struct FrameRetireThreadConfig {
    FrameRetireDestroyContext destroy{};
    // The frame-retire timeline value the GPU has completed.
    FrameRetireCompletedValueFn completed_value = nullptr;
    // True once the device is terminal; nothing is destroyed after that.
    FrameRetireBlockedFn device_blocked = nullptr;
    FrameRetireErrorFn report_error = nullptr;
    std::chrono::microseconds poll_interval{1000};
};

// The one deferred-destruction queue. A single below-normal-priority thread
// destroys each batch, oldest first, once the timeline has passed its retire
// value, and yields between batches: destruction never runs on the render
// thread and never lands on a frame as one burst.
class FrameRetireThread {
public:
    FrameRetireThread() = default;
    FrameRetireThread(const FrameRetireThread&) = delete;
    FrameRetireThread& operator=(const FrameRetireThread&) = delete;
    ~FrameRetireThread();

    void start(FrameRetireThreadConfig config);
    // Joins the thread. Batches it has not destroyed stay queued.
    void stop() noexcept;
    void enqueue(FrameRetireBatch&& batch);
    void enqueue(std::vector<FrameRetireBatch>&& batches);
    // Room for `batches` more batches, beside those the thread has taken out
    // to destroy and puts back if it stops first, so that enqueueing that
    // many cannot fail for memory while no other thread enqueues; false when
    // there is none.
    bool reserve(std::size_t batches) noexcept;
    // Hands back every batch not yet destroyed; only after stop().
    FrameRetireQueue take_queue();
    std::size_t pending_count() const;
    std::uint64_t destroyed_batch_count() const;

private:
    void run();
    void destroy_ready_batches(std::vector<FrameRetireBatch>& ready);

    mutable std::mutex mutex_;
    std::condition_variable wake_;
    FrameRetireQueue queue_{};
    // Batches run() has taken from the queue and not yet destroyed or put
    // back (reserve).
    std::size_t detached_ = 0;
    std::uint64_t destroyed_batch_count_ = 0;
    std::atomic<bool> stop_requested_{false};
    FrameRetireThreadConfig config_{};
    std::thread thread_;
};

}  // namespace renderer::frame
