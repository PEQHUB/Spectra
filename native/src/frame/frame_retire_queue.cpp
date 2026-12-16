#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "frame_retire_queue.h"
#include "device/completed_buffer_owner.h"
#include "diag/thread_cpu.h"

#include <algorithm>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace renderer::frame {
namespace {

constexpr VkMemoryPropertyFlags k_recyclable_upload_memory_properties =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr std::size_t k_max_recycled_upload_buffers_per_device = 32;
constexpr VkDeviceSize k_max_recycled_upload_bytes_per_device = 256ull * 1024ull * 1024ull;

struct RetiredFrameUploadBuffer {
    device::GpuAllocator* allocator = nullptr;
    device::BufferResource buffer{};
};

struct BufferRetireResult {
    std::size_t retired = 0;
    std::size_t recycled_uploads = 0;
    std::size_t evicted_recycled_uploads = 0;
    std::size_t destroyed = 0;
};

bool buffer_resource_has_handle(const device::BufferResource& buffer) {
    return buffer.buffer != VK_NULL_HANDLE || buffer.memory != VK_NULL_HANDLE;
}

bool buffer_resource_is_recyclable_upload(const device::BufferResource& buffer) {
    return buffer.buffer != VK_NULL_HANDLE
        && buffer.memory != VK_NULL_HANDLE
        && buffer.mapped != nullptr
        && buffer.size > 0
        && (buffer.memory_properties & k_recyclable_upload_memory_properties)
            == k_recyclable_upload_memory_properties;
}

bool acceleration_resource_has_handle(const FrameRetireAccelerationResource& acceleration) {
    return acceleration.handle != VK_NULL_HANDLE || buffer_resource_has_handle(acceleration.storage)
        || acceleration.micromap != VK_NULL_HANDLE || buffer_resource_has_handle(acceleration.micromap_storage);
}

bool image_resource_has_handle(const device::ImageResource& image) {
    return image.image != VK_NULL_HANDLE
        || image.memory != VK_NULL_HANDLE
        || image.view != VK_NULL_HANDLE;
}

bool external_release_has_object(const FrameRetireExternalRelease& release) {
    return release.release != nullptr;
}

std::size_t run_external_releases(std::vector<FrameRetireExternalRelease>& releases) noexcept {
    std::size_t released = 0;
    for (FrameRetireExternalRelease& entry : releases) {
        if (entry.release != nullptr) {
            entry.release(entry.object);
            ++released;
        }
        entry = {};
    }
    releases.clear();
    return released;
}

void destroy_image_resources(
    const FrameRetireDestroyContext& destroy,
    std::vector<device::ImageResource>& images) {
    for (device::ImageResource& image : images) {
        if (destroy.device != VK_NULL_HANDLE && image.view != VK_NULL_HANDLE) {
            vkDestroyImageView(destroy.device, image.view, nullptr);
        }
        if (destroy.allocator != nullptr) {
            destroy.allocator->destroy_image(image.image, image.memory);
        }
        image = {};
    }
    images.clear();
}

std::vector<RetiredFrameUploadBuffer>& retired_frame_upload_buffers() {
    static std::vector<RetiredFrameUploadBuffer> buffers;
    return buffers;
}

std::mutex& retired_frame_upload_buffers_mutex() {
    static std::mutex mutex;
    return mutex;
}

using device::destroy_completed_buffer;

std::size_t pooled_upload_buffer_count_locked(device::GpuAllocator* allocator) {
    return static_cast<std::size_t>(std::count_if(
        retired_frame_upload_buffers().begin(),
        retired_frame_upload_buffers().end(),
        [allocator](const RetiredFrameUploadBuffer& pooled) {
            return pooled.allocator == allocator
                && buffer_resource_is_recyclable_upload(pooled.buffer);
        }));
}

VkDeviceSize pooled_upload_buffer_bytes_locked(device::GpuAllocator* allocator) {
    VkDeviceSize bytes = 0;
    for (const RetiredFrameUploadBuffer& pooled : retired_frame_upload_buffers()) {
        if (pooled.allocator == allocator && buffer_resource_is_recyclable_upload(pooled.buffer)) {
            bytes += pooled.buffer.size;
        }
    }
    return bytes;
}

bool retired_frame_upload_pool_has_room_locked(
    device::GpuAllocator* allocator,
    const device::BufferResource& buffer) {
    if (buffer.size > k_max_recycled_upload_bytes_per_device) {
        return false;
    }
    return pooled_upload_buffer_count_locked(allocator) < k_max_recycled_upload_buffers_per_device
        && pooled_upload_buffer_bytes_locked(allocator)
            <= k_max_recycled_upload_bytes_per_device - buffer.size;
}

bool make_retired_frame_upload_pool_room_locked(
    device::GpuAllocator* allocator,
    const device::BufferResource& incoming,
    std::vector<device::BufferResource>& evicted_buffers) {
    if (incoming.size > k_max_recycled_upload_bytes_per_device) {
        return false;
    }
    if (retired_frame_upload_pool_has_room_locked(allocator, incoming)) {
        return true;
    }

    std::vector<RetiredFrameUploadBuffer>& pool = retired_frame_upload_buffers();
    std::vector<std::size_t> candidates;
    std::size_t projected_count = 0;
    VkDeviceSize projected_bytes = 0;
    for (std::size_t index = 0; index < pool.size(); ++index) {
        const RetiredFrameUploadBuffer& pooled = pool[index];
        if (pooled.allocator != allocator || !buffer_resource_is_recyclable_upload(pooled.buffer)) {
            continue;
        }
        ++projected_count;
        projected_bytes += pooled.buffer.size;
        if (pooled.buffer.size < incoming.size) {
            candidates.push_back(index);
        }
    }

    const bool byte_capacity_limited =
        projected_bytes > k_max_recycled_upload_bytes_per_device - incoming.size;
    std::sort(
        candidates.begin(),
        candidates.end(),
        [&pool, byte_capacity_limited](std::size_t a, std::size_t b) {
            const VkDeviceSize a_size = pool[a].buffer.size;
            const VkDeviceSize b_size = pool[b].buffer.size;
            if (a_size == b_size) {
                return a < b;
            }
            return byte_capacity_limited ? a_size > b_size : a_size < b_size;
        });

    std::vector<std::size_t> chosen;
    for (std::size_t index : candidates) {
        if (projected_count < k_max_recycled_upload_buffers_per_device
            && projected_bytes <= k_max_recycled_upload_bytes_per_device - incoming.size) {
            break;
        }
        chosen.push_back(index);
        --projected_count;
        projected_bytes -= pool[index].buffer.size;
    }

    if (projected_count >= k_max_recycled_upload_buffers_per_device
        || projected_bytes > k_max_recycled_upload_bytes_per_device - incoming.size) {
        return false;
    }

    std::sort(chosen.begin(), chosen.end(), std::greater<std::size_t>{});
    for (std::size_t index : chosen) {
        evicted_buffers.push_back(std::move(pool[index].buffer));
        pool.erase(pool.begin() + static_cast<std::ptrdiff_t>(index));
    }
    return true;
}

bool recycle_upload_buffer_into_pool(
    device::GpuAllocator* allocator,
    device::BufferResource& buffer,
    std::size_t* evicted_buffer_count) {
    if (evicted_buffer_count != nullptr) {
        *evicted_buffer_count = 0;
    }
    if (!buffer_resource_is_recyclable_upload(buffer)) {
        return false;
    }

    std::vector<device::BufferResource> evicted_buffers;
    {
        std::lock_guard<std::mutex> lock(retired_frame_upload_buffers_mutex());
        if (!make_retired_frame_upload_pool_room_locked(
                allocator,
                buffer,
                evicted_buffers)) {
            return false;
        }

        RetiredFrameUploadBuffer pooled{};
        pooled.allocator = allocator;
        pooled.buffer = std::move(buffer);
        buffer = {};
        retired_frame_upload_buffers().push_back(std::move(pooled));
    }

    for (device::BufferResource& evicted : evicted_buffers) {
        destroy_completed_buffer(allocator, evicted);
    }
    if (evicted_buffer_count != nullptr) {
        *evicted_buffer_count = evicted_buffers.size();
    }
    return true;
}

BufferRetireResult retire_buffer_resources(
    const FrameRetireDestroyContext& destroy,
    std::vector<device::BufferResource>& buffers,
    bool recycle_upload_buffers) {
    BufferRetireResult result{};
    for (device::BufferResource& buffer : buffers) {
        if (buffer_resource_has_handle(buffer)) {
            ++result.retired;
            std::size_t evicted_uploads = 0;
            if (recycle_upload_buffers
                && recycle_retired_frame_upload_buffer(
                    destroy.allocator,
                    buffer,
                    &evicted_uploads)) {
                ++result.recycled_uploads;
                result.evicted_recycled_uploads += evicted_uploads;
                result.destroyed += evicted_uploads;
                continue;
            }
            ++result.destroyed;
        }
        destroy_completed_buffer(destroy.allocator, buffer);
    }
    buffers.clear();
    return result;
}

void destroy_acceleration_resource(
    const FrameRetireDestroyContext& destroy,
    FrameRetireAccelerationResource& acceleration) {
    if (destroy.device != VK_NULL_HANDLE
        && acceleration.handle != VK_NULL_HANDLE
        && destroy.destroy_acceleration_structure != nullptr) {
        destroy.destroy_acceleration_structure(destroy.device, acceleration.handle, nullptr);
    }
    acceleration.handle = VK_NULL_HANDLE;
    destroy_completed_buffer(destroy.allocator, acceleration.storage);
    if (destroy.device != VK_NULL_HANDLE
        && acceleration.micromap != VK_NULL_HANDLE
        && destroy.destroy_micromap != nullptr) {
        destroy.destroy_micromap(destroy.device, acceleration.micromap, nullptr);
    }
    acceleration.micromap = VK_NULL_HANDLE;
    destroy_completed_buffer(destroy.allocator, acceleration.micromap_storage);
}

std::size_t destroy_acceleration_resources(
    const FrameRetireDestroyContext& destroy,
    std::vector<FrameRetireAccelerationResource>& accelerations) {
    std::size_t destroyed = 0;
    for (FrameRetireAccelerationResource& acceleration : accelerations) {
        if (acceleration_resource_has_handle(acceleration)) {
            ++destroyed;
        }
        destroy_acceleration_resource(destroy, acceleration);
    }
    accelerations.clear();
    return destroyed;
}

bool frame_retire_batch_ready(
    const FrameRetireBatch& batch,
    const std::uint64_t completed_timeline_value) {
    return batch.retire_signal_value <= completed_timeline_value;
}

struct BatchRetireResult {
    BufferRetireResult buffers{};
    std::size_t acceleration_structures = 0;
    std::size_t external_releases = 0;
};

// Acceleration structures go before nothing else they depend on: each one is
// destroyed ahead of its own storage buffer. External objects are released
// first, ahead of any buffer or image of the batch they may still reference.
BatchRetireResult destroy_frame_retire_batch(
    const FrameRetireDestroyContext& destroy,
    FrameRetireBatch& batch,
    const bool recycle_upload_buffers) {
    BatchRetireResult result{};
    result.external_releases = run_external_releases(batch.external_releases);
    result.buffers = retire_buffer_resources(
        destroy,
        batch.buffers,
        recycle_upload_buffers && batch.recycle_upload_buffers);
    result.acceleration_structures = destroy_acceleration_resources(
        destroy,
        batch.acceleration_structures);
    destroy_image_resources(destroy, batch.images);
    return result;
}

void count_batch_retire(
    FrameRetireQueue& queue,
    const BatchRetireResult& result) {
    queue.retired_buffer_count +=
        static_cast<std::uint64_t>(result.buffers.retired);
    queue.recycled_upload_buffer_count +=
        static_cast<std::uint64_t>(result.buffers.recycled_uploads);
    queue.evicted_recycled_upload_buffer_count +=
        static_cast<std::uint64_t>(result.buffers.evicted_recycled_uploads);
    queue.destroyed_buffer_count +=
        static_cast<std::uint64_t>(result.buffers.destroyed);
    queue.retired_acceleration_structure_count +=
        static_cast<std::uint64_t>(result.acceleration_structures);
}

std::size_t batch_retire_work(const BatchRetireResult& result) {
    return result.buffers.retired
        + result.buffers.evicted_recycled_uploads
        + result.acceleration_structures
        + result.external_releases;
}

void lower_current_thread_priority() noexcept {
#if defined(_WIN32)
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

}  // namespace

bool frame_retire_batch_empty(const FrameRetireBatch& batch) {
    return std::none_of(
        batch.buffers.begin(),
        batch.buffers.end(),
        buffer_resource_has_handle)
        && std::none_of(
            batch.acceleration_structures.begin(),
            batch.acceleration_structures.end(),
            acceleration_resource_has_handle)
        && std::none_of(
            batch.images.begin(),
            batch.images.end(),
            image_resource_has_handle)
        && std::none_of(
            batch.external_releases.begin(),
            batch.external_releases.end(),
            external_release_has_object);
}

device::BufferResource acquire_retired_frame_upload_buffer(
    device::GpuAllocator* allocator,
    VkDeviceSize required_size) {
    if (required_size == 0) {
        return {};
    }

    std::lock_guard<std::mutex> lock(retired_frame_upload_buffers_mutex());
    std::vector<RetiredFrameUploadBuffer>& pool = retired_frame_upload_buffers();
    auto best = pool.end();
    for (auto it = pool.begin(); it != pool.end(); ++it) {
        if (it->allocator != allocator
            || !buffer_resource_is_recyclable_upload(it->buffer)
            || it->buffer.size < required_size) {
            continue;
        }
        if (best == pool.end() || it->buffer.size < best->buffer.size) {
            best = it;
        }
    }
    if (best == pool.end()) {
        return {};
    }

    device::BufferResource buffer = std::move(best->buffer);
    pool.erase(best);
    return buffer;
}

bool recycle_retired_frame_upload_buffer(
    device::GpuAllocator* allocator,
    device::BufferResource& buffer,
    std::size_t* evicted_buffer_count) {
    return recycle_upload_buffer_into_pool(
        allocator,
        buffer,
        evicted_buffer_count);
}

std::size_t retired_frame_upload_buffer_pool_size(device::GpuAllocator* allocator) {
    std::lock_guard<std::mutex> lock(retired_frame_upload_buffers_mutex());
    return pooled_upload_buffer_count_locked(allocator);
}

std::size_t destroy_retired_frame_upload_buffer_pool(device::GpuAllocator* allocator) {
    std::lock_guard<std::mutex> lock(retired_frame_upload_buffers_mutex());
    std::vector<RetiredFrameUploadBuffer>& pool = retired_frame_upload_buffers();
    std::size_t destroyed = 0;
    auto write = pool.begin();
    for (auto read = pool.begin(); read != pool.end(); ++read) {
        if (read->allocator == allocator) {
            if (buffer_resource_has_handle(read->buffer)) {
                ++destroyed;
            }
            destroy_completed_buffer(allocator, read->buffer);
        } else {
            if (write != read) {
                *write = std::move(*read);
            }
            ++write;
        }
    }
    pool.erase(write, pool.end());
    return destroyed;
}

void add_frame_retire_buffers(
    FrameRetireBatch& batch,
    std::vector<device::BufferResource>&& buffers) {
    batch.buffers.insert(
        batch.buffers.end(),
        std::make_move_iterator(buffers.begin()),
        std::make_move_iterator(buffers.end()));
}

void add_frame_retire_acceleration_structure(
    FrameRetireBatch& batch,
    FrameRetireAccelerationResource&& acceleration_structure) {
    if (!acceleration_resource_has_handle(acceleration_structure)) {
        return;
    }
    batch.acceleration_structures.push_back(std::move(acceleration_structure));
}

void reserve_frame_retire_batches(
    FrameRetireQueue& queue,
    const std::size_t additional_batch_count) {
    if (additional_batch_count == 0) {
        return;
    }
    if (additional_batch_count
        > queue.pending.max_size() - queue.pending.size()) {
        throw std::length_error("frame-retire-batch-reservation-overflow");
    }
    queue.pending.reserve(queue.pending.size() + additional_batch_count);
}

bool enqueue_frame_retire_batch(FrameRetireQueue& queue, FrameRetireBatch&& batch) {
    if (frame_retire_batch_empty(batch)) {
        return false;
    }
    const std::uint64_t enqueued_buffers = static_cast<std::uint64_t>(std::count_if(
        batch.buffers.begin(),
        batch.buffers.end(),
        buffer_resource_has_handle));
    const std::uint64_t enqueued_acceleration_structures =
        static_cast<std::uint64_t>(std::count_if(
        batch.acceleration_structures.begin(),
        batch.acceleration_structures.end(),
        acceleration_resource_has_handle));
    reserve_frame_retire_batches(queue, 1);
    queue.pending.push_back(std::move(batch));
    queue.enqueued_buffer_count += enqueued_buffers;
    queue.enqueued_acceleration_structure_count += enqueued_acceleration_structures;
    return true;
}

std::size_t retire_completed_frame_transients(
    FrameRetireQueue& queue,
    const FrameRetireDestroyContext& destroy,
    const std::uint64_t completed_timeline_value) {
    std::size_t work = 0;
    auto write = queue.pending.begin();
    for (auto read = queue.pending.begin(); read != queue.pending.end(); ++read) {
        if (frame_retire_batch_ready(*read, completed_timeline_value)) {
            const BatchRetireResult result =
                destroy_frame_retire_batch(destroy, *read, true);
            count_batch_retire(queue, result);
            work += batch_retire_work(result);
            continue;
        }
        if (write != read) {
            *write = std::move(*read);
        }
        ++write;
    }
    queue.pending.erase(write, queue.pending.end());
    return work;
}

std::size_t destroy_all_frame_retire_queue_transients(
    FrameRetireQueue& queue,
    const FrameRetireDestroyContext& destroy) {
    BufferRetireResult buffer_retire{};
    std::size_t retired_accelerations = 0;
    std::size_t external_releases = 0;
    for (FrameRetireBatch& batch : queue.pending) {
        external_releases += run_external_releases(batch.external_releases);
        const BufferRetireResult batch_retire =
            retire_buffer_resources(destroy, batch.buffers, false);
        buffer_retire.retired += batch_retire.retired;
        buffer_retire.evicted_recycled_uploads += batch_retire.evicted_recycled_uploads;
        buffer_retire.destroyed += batch_retire.destroyed;
        retired_accelerations += destroy_acceleration_resources(
            destroy,
            batch.acceleration_structures);
        destroy_image_resources(destroy, batch.images);
    }
    queue.pending.clear();
    const std::size_t pooled_destroyed =
        destroy_retired_frame_upload_buffer_pool(destroy.allocator);
    queue.retired_buffer_count += static_cast<std::uint64_t>(buffer_retire.retired);
    queue.evicted_recycled_upload_buffer_count +=
        static_cast<std::uint64_t>(buffer_retire.evicted_recycled_uploads);
    queue.destroyed_buffer_count += static_cast<std::uint64_t>(
        buffer_retire.destroyed + pooled_destroyed);
    queue.retired_acceleration_structure_count += static_cast<std::uint64_t>(retired_accelerations);
    return buffer_retire.retired + retired_accelerations + pooled_destroyed + external_releases;
}

FrameRetireThread::~FrameRetireThread() {
    stop();
}

void FrameRetireThread::start(FrameRetireThreadConfig config) {
    stop();
    if (config.completed_value == nullptr || config.poll_interval.count() <= 0) {
        throw std::invalid_argument("frame-retire-thread-config-incomplete");
    }
    {
        const std::scoped_lock lock(mutex_);
        config_ = config;
        stop_requested_.store(false, std::memory_order_release);
    }
    thread_ = std::thread(&FrameRetireThread::run, this);
    diag::name_thread(thread_, L"r2-retire");
}

void FrameRetireThread::stop() noexcept {
    {
        const std::scoped_lock lock(mutex_);
        stop_requested_.store(true, std::memory_order_release);
    }
    wake_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

bool FrameRetireThread::reserve(const std::size_t batches) noexcept {
    try {
        const std::scoped_lock lock(mutex_);
        reserve_frame_retire_batches(queue_, detached_ + batches);
        return true;
    } catch (...) {
        return false;
    }
}

void FrameRetireThread::enqueue(FrameRetireBatch&& batch) {
    bool was_empty = false;
    {
        const std::scoped_lock lock(mutex_);
        was_empty = queue_.pending.empty();
        (void)enqueue_frame_retire_batch(queue_, std::move(batch));
    }
    if (was_empty) {
        wake_.notify_one();
    }
}

void FrameRetireThread::enqueue(std::vector<FrameRetireBatch>&& batches) {
    if (batches.empty()) {
        return;
    }
    bool was_empty = false;
    {
        const std::scoped_lock lock(mutex_);
        was_empty = queue_.pending.empty();
        reserve_frame_retire_batches(queue_, batches.size());
        for (FrameRetireBatch& batch : batches) {
            (void)enqueue_frame_retire_batch(queue_, std::move(batch));
        }
    }
    batches.clear();
    if (was_empty) {
        wake_.notify_one();
    }
}

FrameRetireQueue FrameRetireThread::take_queue() {
    if (thread_.joinable()) {
        throw std::logic_error("frame-retire-thread-still-running");
    }
    const std::scoped_lock lock(mutex_);
    FrameRetireQueue taken = std::move(queue_);
    queue_ = {};
    return taken;
}

std::size_t FrameRetireThread::pending_count() const {
    const std::scoped_lock lock(mutex_);
    return queue_.pending.size();
}

std::uint64_t FrameRetireThread::destroyed_batch_count() const {
    const std::scoped_lock lock(mutex_);
    return destroyed_batch_count_;
}

void FrameRetireThread::run() {
    lower_current_thread_priority();
    std::vector<FrameRetireBatch> ready;
    std::unique_lock lock(mutex_);
    while (!stop_requested_.load(std::memory_order_acquire)) {
        if (queue_.pending.empty()) {
            wake_.wait(lock, [this] {
                return stop_requested_.load(std::memory_order_acquire)
                    || !queue_.pending.empty();
            });
            continue;
        }
        lock.unlock();
        const bool blocked =
            config_.device_blocked != nullptr && config_.device_blocked();
        const std::uint64_t completed = blocked ? 0 : config_.completed_value();
        lock.lock();
        if (!blocked) {
            // Oldest first: keep enqueue order among the batches taken.
            auto write = queue_.pending.begin();
            for (auto read = queue_.pending.begin(); read != queue_.pending.end(); ++read) {
                if (frame_retire_batch_ready(*read, completed)) {
                    ready.push_back(std::move(*read));
                    continue;
                }
                if (write != read) {
                    *write = std::move(*read);
                }
                ++write;
            }
            queue_.pending.erase(write, queue_.pending.end());
        }
        if (!ready.empty()) {
            detached_ = ready.size();
            lock.unlock();
            destroy_ready_batches(ready);
            lock.lock();
            if (!ready.empty()) {
                queue_.pending.insert(
                    queue_.pending.begin(),
                    std::make_move_iterator(ready.begin()),
                    std::make_move_iterator(ready.end()));
                ready.clear();
            }
            detached_ = 0;
            continue;
        }
        wake_.wait_for(lock, config_.poll_interval, [this] {
            return stop_requested_.load(std::memory_order_acquire);
        });
    }
}

// Destroys the ready batches one at a time with a yield between them. What
// is left when the thread stops or the device turns terminal stays in
// `ready` for the caller to requeue.
void FrameRetireThread::destroy_ready_batches(std::vector<FrameRetireBatch>& ready) {
    std::size_t done = 0;
    for (; done < ready.size(); ++done) {
        if (stop_requested_.load(std::memory_order_acquire)
            || (config_.device_blocked != nullptr && config_.device_blocked())) {
            break;
        }
        FrameRetireBatch& batch = ready[done];
        try {
            const BatchRetireResult result =
                destroy_frame_retire_batch(config_.destroy, batch, true);
            const std::scoped_lock lock(mutex_);
            count_batch_retire(queue_, result);
            ++destroyed_batch_count_;
        } catch (const std::exception& error) {
            // A failed destruction is a logic error; the batch's remaining
            // handles are dropped rather than retried forever.
            if (config_.report_error != nullptr) {
                config_.report_error(error.what());
            }
        } catch (...) {
            if (config_.report_error != nullptr) {
                config_.report_error("frame-retire-thread-unknown-failure");
            }
        }
        batch = {};
        std::this_thread::yield();
    }
    ready.erase(
        ready.begin(),
        ready.begin() + static_cast<std::ptrdiff_t>(done));
}

}  // namespace renderer::frame
