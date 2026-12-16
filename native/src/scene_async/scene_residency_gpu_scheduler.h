#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_SCHEDULER_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_SCHEDULER_H

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "../device/gpu_runtime.h"
#include "../scene/section_store.h"
#include "scene_residency_gpu_config.h"
#include "scene_residency_gpu_pool.h"
#include "scene_residency_proxy_batch.h"
#include "scene_residency_worker.h"

namespace renderer::scene_async {

class SceneResidencyGpuScheduler {
public:
    SceneResidencyGpuScheduler() = default;
    SceneResidencyGpuScheduler(const SceneResidencyGpuScheduler&) = delete;
    SceneResidencyGpuScheduler& operator=(const SceneResidencyGpuScheduler&) = delete;

    void start(
        SceneResidencyGpuLaneConfig config,
        renderer::device::GpuRuntimeContext& runtime);
    std::string cleanup_submitted_proxy_batches(
        renderer::device::GpuRuntimeContext& runtime,
        bool wait_for_completion);
    std::string cleanup_retiring_proxy_batches(
        renderer::device::GpuRuntimeContext& runtime,
        bool wait_for_completion);
    void abandon_without_gpu_cleanup() noexcept;
    void destroy_timeline(renderer::device::GpuRuntimeContext& runtime);
    VkSemaphore timeline_semaphore() const;

    // 0 when every GPU pool slot is still taken: nothing was submitted.
    std::uint64_t submit_proxy_resource_batch(
        renderer::device::GpuRuntimeContext& runtime,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots);
    // Blocks until the batch's timeline value is signalled or timeout_ns
    // passes; returns at once for a batch no longer submitted.
    void wait_proxy_resource_batch(
        renderer::device::GpuRuntimeContext& runtime,
        std::uint64_t batch_id,
        std::uint64_t timeout_ns);
    SceneResidencySubmittedBatchState poll_proxy_resource_batch(
        renderer::device::GpuRuntimeContext& runtime,
        std::uint64_t batch_id,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
        std::vector<std::uint64_t>& build_micros,
        std::string& error);
    void retire_proxy_resource_batch(
        renderer::device::GpuRuntimeContext& runtime,
        std::uint64_t batch_id);

private:
    // Destroys the retiring batches the timeline has passed, without waiting.
    void retire_finished_proxy_batches(renderer::device::GpuRuntimeContext& runtime);
    std::uint64_t reserve_timeline_signal_value();

    SceneResidencyGpuLaneConfig config_{};
    renderer::device::TimelineSemaphore timeline_{};
    SceneResidencyGpuPool gpu_pool_{};
    mutable std::mutex in_flight_mutex_;
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch> submitted_proxy_batches_;
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch> retiring_proxy_batches_;
    std::uint64_t next_submitted_proxy_batch_id_ = 0;
    std::uint64_t next_timeline_signal_value_ = 0;
    bool configured_ = false;
};

}  // namespace renderer::scene_async

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_SCHEDULER_H
