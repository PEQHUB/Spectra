#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_LANE_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_LANE_H

#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "../device/command_context.h"
#include "../device/gpu_runtime.h"
#include "scene_residency_gpu_config.h"
#include "scene_residency_gpu_scheduler.h"
#include "scene_residency_worker.h"

namespace renderer::scene_async {

class SceneResidencyGpuLane {
public:
    SceneResidencyGpuLane() = default;
    SceneResidencyGpuLane(const SceneResidencyGpuLane&) = delete;
    SceneResidencyGpuLane& operator=(const SceneResidencyGpuLane&) = delete;
    ~SceneResidencyGpuLane();

    void start(SceneResidencyGpuLaneConfig config);
    void stop();
    void clear();
    void reset_counters();
    void destroy_command_context();
    void abandon_without_gpu_cleanup() noexcept;
    VkSemaphore timeline_semaphore() const;
    void cleanup_retire_queue(bool force_after_idle);
    std::uint64_t retire_ready_in_flight();

    void enqueue(SceneResidencyCandidate candidate);
    void enqueue_many(std::vector<SceneResidencyCandidate> candidates);
    bool remove_identity(std::string_view identity_key);
    std::uint64_t remove_identities(const std::vector<std::string>& identity_keys);
    void update_camera(SceneResidencyCamera camera);
    void set_flat_out(bool flat_out);
    SceneResidencyDrain drain_ready(std::size_t max_count = 0);
    SceneResidencyDrain drain_ready_window(std::size_t count);
    bool claim_ready(std::string_view identity_key, std::uint64_t sequence);
    void begin_ready_publication_pass();
    void requeue_ready_front(std::vector<SceneResidencyReady> ready);
    void requeue_ready_back(std::vector<SceneResidencyReady> ready);
    SceneResidencyCounts counts() const;

private:
    renderer::device::GpuRuntimeContext runtime_context();
    void destroy_proxy_resource(renderer::scene::NativeSectionProxySlot& slot) const;

    std::uint64_t submit_proxy_resource_batch(
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots);
    void wait_proxy_resource_batch(std::uint64_t batch_id, std::uint64_t timeout_ns);
    SceneResidencySubmittedBatchState poll_proxy_resource_batch(
        std::uint64_t batch_id,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
        std::vector<std::uint64_t>& build_micros,
        std::string& error);
    void retire_proxy_resource_batch(std::uint64_t batch_id);
    bool terminal_blocked() const;

    static std::uint64_t submit_proxy_resource_batch_callback(
        void* user,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots);
    static void wait_proxy_resource_batch_callback(
        void* user,
        std::uint64_t batch_id,
        std::uint64_t timeout_ns);
    static SceneResidencySubmittedBatchState poll_proxy_resource_batch_callback(
        void* user,
        std::uint64_t batch_id,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
        std::vector<std::uint64_t>& build_micros,
        std::string& error);
    static void retire_proxy_resource_batch_callback(
        void* user,
        std::uint64_t batch_id);
    static void destroy_proxy_resource_callback(
        void* user,
        renderer::scene::NativeSectionProxySlot& slot);
    static bool terminal_blocked_callback(void* user);

    SceneResidencyWorker worker_;
    renderer::device::CommandContext commands_;
    SceneResidencyGpuScheduler scheduler_;
    SceneResidencyGpuLaneConfig config_{};
    bool configured_ = false;
};

}  // namespace renderer::scene_async

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_GPU_LANE_H
