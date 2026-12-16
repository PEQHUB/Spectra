#include "scene_async/scene_residency_gpu_scheduler.h"

#include <stdexcept>
#include <utility>

namespace renderer::scene_async {
namespace {

bool terminal_blocked(const SceneResidencyGpuLaneConfig& config) {
    return config.terminal_blocked != nullptr
        && config.terminal_blocked(config.callback_user);
}

void abandon_proxy_batches(
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch>& batches)
    noexcept {
    for (auto& entry : batches) {
        abandon_scene_residency_proxy_batch(entry.second);
    }
    batches.clear();
}

}  // namespace

std::string SceneResidencyGpuScheduler::cleanup_submitted_proxy_batches(
    renderer::device::GpuRuntimeContext& runtime,
    bool wait_for_completion) {
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch> batches;
    {
        std::scoped_lock lock(in_flight_mutex_);
        batches.swap(submitted_proxy_batches_);
    }

    std::string first_error;
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch> retained_batches;
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch> deferred_batches;
    for (auto& entry : batches) {
        SceneResidencyProxySubmittedBatch& batch = entry.second;
        if (!batch.valid()) {
            continue;
        }
        try {
            if (!wait_for_completion
                && !scene_residency_proxy_batch_ready(runtime, batch)) {
                deferred_batches.emplace(entry.first, std::move(batch));
                continue;
            }
            destroy_scene_residency_proxy_batch(config_, runtime, batch);
        } catch (const renderer::device::VulkanDeviceLostError& error) {
            if (config_.mark_device_blocked != nullptr) {
                config_.mark_device_blocked(config_.callback_user, error.what());
            }
            abandon_proxy_batches(batches);
            abandon_proxy_batches(retained_batches);
            abandon_proxy_batches(deferred_batches);
            abandon_without_gpu_cleanup();
            throw;
        } catch (const std::exception& error) {
            if (terminal_blocked(config_)) {
                abandon_proxy_batches(batches);
                abandon_proxy_batches(retained_batches);
                abandon_proxy_batches(deferred_batches);
                abandon_without_gpu_cleanup();
                throw renderer::device::VulkanDeviceLostError(error.what());
            }
            retained_batches.emplace(entry.first, std::move(batch));
            if (first_error.empty()) {
                first_error = std::string(
                    "SceneResidencyGpuScheduler submitted batch cleanup failed: ")
                    + error.what();
            }
        } catch (...) {
            if (terminal_blocked(config_)) {
                abandon_proxy_batches(batches);
                abandon_proxy_batches(retained_batches);
                abandon_proxy_batches(deferred_batches);
                abandon_without_gpu_cleanup();
                throw renderer::device::VulkanDeviceLostError(
                    "scene residency submitted cleanup became terminal");
            }
            retained_batches.emplace(entry.first, std::move(batch));
            if (first_error.empty()) {
                first_error =
                    "SceneResidencyGpuScheduler submitted batch cleanup failed";
            }
        }
    }
    if (!retained_batches.empty()) {
        std::scoped_lock lock(in_flight_mutex_);
        for (auto& entry : retained_batches) {
            submitted_proxy_batches_.emplace(entry.first, std::move(entry.second));
        }
    }
    if (!deferred_batches.empty()) {
        std::scoped_lock lock(in_flight_mutex_);
        for (auto& entry : deferred_batches) {
            retiring_proxy_batches_.emplace(entry.first, std::move(entry.second));
        }
    }
    return first_error;
}

std::string SceneResidencyGpuScheduler::cleanup_retiring_proxy_batches(
    renderer::device::GpuRuntimeContext& runtime,
    bool wait_for_completion) {
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch> batches;
    {
        std::scoped_lock lock(in_flight_mutex_);
        batches.swap(retiring_proxy_batches_);
    }

    std::string first_error;
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch> retained_batches;
    for (auto& entry : batches) {
        SceneResidencyProxySubmittedBatch& batch = entry.second;
        if (!batch.valid()) {
            continue;
        }
        try {
            if (!wait_for_completion
                && !scene_residency_proxy_batch_ready(runtime, batch)) {
                retained_batches.emplace(entry.first, std::move(batch));
                continue;
            }
            destroy_scene_residency_proxy_batch(config_, runtime, batch);
        } catch (const renderer::device::VulkanDeviceLostError& error) {
            if (config_.mark_device_blocked != nullptr) {
                config_.mark_device_blocked(config_.callback_user, error.what());
            }
            abandon_proxy_batches(batches);
            abandon_proxy_batches(retained_batches);
            abandon_without_gpu_cleanup();
            throw;
        } catch (const std::exception& error) {
            if (terminal_blocked(config_)) {
                abandon_proxy_batches(batches);
                abandon_proxy_batches(retained_batches);
                abandon_without_gpu_cleanup();
                throw renderer::device::VulkanDeviceLostError(error.what());
            }
            retained_batches.emplace(entry.first, std::move(batch));
            if (first_error.empty()) {
                first_error = std::string(
                    "SceneResidencyGpuScheduler retiring batch cleanup failed: ")
                    + error.what();
            }
        } catch (...) {
            if (terminal_blocked(config_)) {
                abandon_proxy_batches(batches);
                abandon_proxy_batches(retained_batches);
                abandon_without_gpu_cleanup();
                throw renderer::device::VulkanDeviceLostError(
                    "scene residency retiring cleanup became terminal");
            }
            retained_batches.emplace(entry.first, std::move(batch));
            if (first_error.empty()) {
                first_error =
                    "SceneResidencyGpuScheduler retiring batch cleanup failed";
            }
        }
    }
    if (!retained_batches.empty()) {
        std::scoped_lock lock(in_flight_mutex_);
        for (auto& entry : retained_batches) {
            retiring_proxy_batches_.emplace(entry.first, std::move(entry.second));
        }
    }
    return first_error;
}

void SceneResidencyGpuScheduler::abandon_without_gpu_cleanup() noexcept {
    try {
        std::scoped_lock lock(in_flight_mutex_);
        abandon_proxy_batches(submitted_proxy_batches_);
        abandon_proxy_batches(retiring_proxy_batches_);
        gpu_pool_.abandon_without_gpu_cleanup();
        timeline_ = {};
        config_ = {};
        next_submitted_proxy_batch_id_ = 0;
        next_timeline_signal_value_ = 0;
        configured_ = false;
    } catch (...) {
        // Terminal device loss has no legal Vulkan cleanup path.
    }
}

}  // namespace renderer::scene_async
