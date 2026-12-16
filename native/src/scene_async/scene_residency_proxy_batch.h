#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_PROXY_BATCH_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_PROXY_BATCH_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "../device/gpu_runtime.h"
#include "../scene/section_store.h"
#include "scene_residency_gpu_config.h"
#include "scene_residency_gpu_pool.h"

namespace renderer::scene_async {

// GPU time of every committed proxy batch's BLAS builds and of its vertex
// uploads since start, in microseconds (the bench's streaming cost).
std::uint64_t scene_residency_build_gpu_micros();
std::uint64_t scene_residency_upload_gpu_micros();

// Where the host's preparation of every proxy batch since start went, in
// microseconds (TERRAIN_PIPE): its sections' texture uploads, their payloads
// (across cores), their own buffers, the batch's arena and the recording and
// queue submission of its commands.
struct SceneResidencyProxyBatchPrepMicros {
    std::uint64_t textures = 0;
    std::uint64_t payloads = 0;
    std::uint64_t buffers = 0;
    std::uint64_t arena = 0;
    std::uint64_t submit = 0;
};
SceneResidencyProxyBatchPrepMicros scene_residency_proxy_batch_prep_micros() noexcept;

struct SceneResidencyProxyBatchCostTelemetry {
    std::uint64_t slot_count = 0;
    std::uint64_t primitive_count = 0;
    std::uint64_t vertex_upload_bytes = 0;
    std::uint64_t blas_storage_bytes = 0;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t timeline_signal_value = 0;
};

class SceneResidencyProxySubmittedBatch {
public:
    SceneResidencyProxySubmittedBatch();
    ~SceneResidencyProxySubmittedBatch();

    SceneResidencyProxySubmittedBatch(SceneResidencyProxySubmittedBatch&& other) noexcept;
    SceneResidencyProxySubmittedBatch& operator=(
        SceneResidencyProxySubmittedBatch&& other) noexcept;

    SceneResidencyProxySubmittedBatch(const SceneResidencyProxySubmittedBatch&) = delete;
    SceneResidencyProxySubmittedBatch& operator=(
        const SceneResidencyProxySubmittedBatch&) = delete;

    bool valid() const;
    std::uint64_t timeline_signal_value() const;

private:
    struct State;

    explicit SceneResidencyProxySubmittedBatch(std::unique_ptr<State> state);

    std::unique_ptr<State> state_;

    friend SceneResidencyProxySubmittedBatch submit_scene_residency_proxy_batch(
        const SceneResidencyGpuLaneConfig& config,
        renderer::device::GpuRuntimeContext& runtime,
        SceneResidencyGpuPool& gpu_pool,
        const renderer::device::TimelineSemaphore& timeline,
        std::uint64_t signal_value,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots);
    friend bool scene_residency_proxy_batch_ready(
        renderer::device::GpuRuntimeContext& runtime,
        const SceneResidencyProxySubmittedBatch& batch);
    friend void commit_scene_residency_proxy_batch(
        const SceneResidencyGpuLaneConfig& config,
        renderer::device::GpuRuntimeContext& runtime,
        SceneResidencyProxySubmittedBatch& batch,
        std::vector<std::uint64_t>& build_micros);
    friend void commit_scene_residency_proxy_batch_to_slots(
        const SceneResidencyGpuLaneConfig& config,
        renderer::device::GpuRuntimeContext& runtime,
        SceneResidencyProxySubmittedBatch& batch,
        std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
        std::vector<std::uint64_t>& build_micros);
    friend void destroy_scene_residency_proxy_batch(
        const SceneResidencyGpuLaneConfig& config,
        renderer::device::GpuRuntimeContext& runtime,
        SceneResidencyProxySubmittedBatch& batch);
    friend void abandon_scene_residency_proxy_batch(
        SceneResidencyProxySubmittedBatch& batch) noexcept;
};

SceneResidencyProxySubmittedBatch submit_scene_residency_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyGpuPool& gpu_pool,
    const renderer::device::TimelineSemaphore& timeline,
    std::uint64_t signal_value,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots);

bool scene_residency_proxy_batch_ready(
    renderer::device::GpuRuntimeContext& runtime,
    const SceneResidencyProxySubmittedBatch& batch);

void commit_scene_residency_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyProxySubmittedBatch& batch,
    std::vector<std::uint64_t>& build_micros);

void commit_scene_residency_proxy_batch_to_slots(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyProxySubmittedBatch& batch,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
    std::vector<std::uint64_t>& build_micros);

void destroy_scene_residency_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyProxySubmittedBatch& batch);

void abandon_scene_residency_proxy_batch(
    SceneResidencyProxySubmittedBatch& batch) noexcept;

#if defined(NATIVE_RENDERER_TESTING)
struct SceneResidencyProxyScratchPreparation {
    VkDeviceSize allocation_size = 0;
    VkDeviceAddress scratch_address = 0;
};

SceneResidencyProxyScratchPreparation
prepare_scene_residency_proxy_scratch_for_test(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    renderer::scene::NativeSectionProxySlot& slot);
#endif

}  // namespace renderer::scene_async

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_PROXY_BATCH_H
