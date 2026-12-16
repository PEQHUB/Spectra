#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_POOL_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_POOL_H

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"

namespace renderer::scene_async {

struct SceneResidencyGpuArenaRequest {
    VkDeviceSize staging_bytes = 0;
    VkDeviceSize scratch_bytes = 0;
};

struct SceneResidencyGpuArenaSlice {
    VkDeviceSize staging_offset = 0;
    VkDeviceSize staging_bytes = 0;
    VkDeviceSize scratch_offset = 0;
    VkDeviceSize scratch_bytes = 0;
};

struct SceneResidencyGpuArenaPlan {
    std::vector<SceneResidencyGpuArenaSlice> slices;
    VkDeviceSize staging_bytes = 0;
    VkDeviceSize scratch_payload_bytes = 0;
    VkDeviceSize scratch_allocation_bytes = 0;
};

SceneResidencyGpuArenaPlan plan_scene_residency_gpu_arena(
    const std::vector<SceneResidencyGpuArenaRequest>& requests,
    VkDeviceSize scratch_alignment);

VkDeviceSize scene_residency_gpu_pool_growth_capacity(
    VkDeviceSize current_capacity,
    VkDeviceSize required_capacity);

class SceneResidencyGpuPool;

class SceneResidencyGpuPoolLease {
public:
    SceneResidencyGpuPoolLease() = default;
    SceneResidencyGpuPoolLease(const SceneResidencyGpuPoolLease&) = delete;
    SceneResidencyGpuPoolLease& operator=(const SceneResidencyGpuPoolLease&) = delete;
    SceneResidencyGpuPoolLease(SceneResidencyGpuPoolLease&& other) noexcept;
    SceneResidencyGpuPoolLease& operator=(SceneResidencyGpuPoolLease&& other) noexcept;
    ~SceneResidencyGpuPoolLease();

    bool valid() const noexcept;
    VkCommandBuffer command_buffer() const;
    renderer::device::BufferResource& staging_buffer();
    renderer::device::BufferResource& scratch_buffer();
    const renderer::device::BufferResource& staging_buffer() const;
    const renderer::device::BufferResource& scratch_buffer() const;
    VkDeviceSize requested_staging_bytes() const noexcept;
    VkDeviceSize requested_scratch_bytes() const noexcept;
    void mark_submitted(
        const renderer::device::TimelineSemaphore& timeline,
        std::uint64_t signal_value);
    void release_completed(renderer::device::GpuRuntimeContext& runtime);
    void abandon() noexcept;

private:
    SceneResidencyGpuPoolLease(
        SceneResidencyGpuPool* owner,
        std::size_t slot_index,
        std::uint64_t generation,
        VkDeviceSize requested_staging_bytes,
        VkDeviceSize requested_scratch_bytes) noexcept;
    void clear() noexcept;

    SceneResidencyGpuPool* owner_ = nullptr;
    std::size_t slot_index_ = 0;
    std::uint64_t generation_ = 0;
    VkDeviceSize requested_staging_bytes_ = 0;
    VkDeviceSize requested_scratch_bytes_ = 0;
    VkSemaphore submitted_timeline_ = VK_NULL_HANDLE;
    std::uint64_t submitted_signal_value_ = 0;

    friend class SceneResidencyGpuPool;
};

class SceneResidencyGpuPool {
public:
    SceneResidencyGpuPool() = default;
    SceneResidencyGpuPool(const SceneResidencyGpuPool&) = delete;
    SceneResidencyGpuPool& operator=(const SceneResidencyGpuPool&) = delete;

    // scratch_usage: usage the scratch buffers take besides a build's own.
    void configure(std::size_t max_slots, VkBufferUsageFlags scratch_usage = 0);
    // Every slot's staging and scratch made at least this large now, before
    // any batch asks; a batch that asks for more grows its slot as before.
    void reserve(renderer::device::GpuRuntimeContext& runtime, VkDeviceSize staging_bytes, VkDeviceSize scratch_bytes);
    // True when acquire() would find a slot; frees abandoned slots it may.
    bool has_free_slot(renderer::device::GpuRuntimeContext& runtime);
    SceneResidencyGpuPoolLease acquire(
        renderer::device::GpuRuntimeContext& runtime,
        VkDeviceSize staging_bytes,
        VkDeviceSize scratch_bytes);
    void mark_submitted(
        SceneResidencyGpuPoolLease& lease,
        const renderer::device::TimelineSemaphore& timeline,
        std::uint64_t signal_value);
    void release_completed(
        renderer::device::GpuRuntimeContext& runtime,
        SceneResidencyGpuPoolLease& lease);
    // Invalidates the stack lease without touching Vulkan; device loss makes
    // reset/free/destroy unsafe. The slot returns to the pool once the timeline
    // passes the value the lease was submitted for, or at once if never
    // submitted.
    void abandon(SceneResidencyGpuPoolLease& lease) noexcept;
    void abandon_without_gpu_cleanup() noexcept;
    void destroy(renderer::device::GpuRuntimeContext& runtime);

private:
    struct Slot {
        renderer::device::BufferResource staging{};
        renderer::device::BufferResource scratch{};
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        std::uint64_t generation = 0;
        VkSemaphore abandoned_timeline = VK_NULL_HANDLE;
        std::uint64_t abandoned_signal_value = 0;
        bool checked_out = false;
        bool abandoned = false;
    };

    Slot& checked_slot(const SceneResidencyGpuPoolLease& lease);
    const Slot& checked_slot(const SceneResidencyGpuPoolLease& lease) const;
    bool slot_free(renderer::device::GpuRuntimeContext& runtime, Slot& slot);
    void resize_slot_buffers(
        renderer::device::GpuRuntimeContext& runtime,
        Slot& slot,
        VkDeviceSize staging_bytes,
        VkDeviceSize scratch_bytes);

    mutable std::recursive_mutex mutex_;
    std::vector<Slot> slots_;
    bool configured_ = false;
    VkBufferUsageFlags scratch_usage_ = 0;

    friend class SceneResidencyGpuPoolLease;
};

}  // namespace renderer::scene_async

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_POOL_H
