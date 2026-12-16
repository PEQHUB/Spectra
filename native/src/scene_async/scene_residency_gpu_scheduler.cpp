#include "scene_residency_gpu_scheduler.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace renderer::scene_async {
namespace {

bool terminal_blocked(const SceneResidencyGpuLaneConfig& config) {
    return config.terminal_blocked != nullptr
        && config.terminal_blocked(config.callback_user);
}

std::size_t normalized_pool_slot_count(
    const SceneResidencyGpuLaneConfig& config) {
    constexpr std::size_t kDefaultMaxInFlightBatches = 4;
    return config.max_in_flight_batches == 0
        ? kDefaultMaxInFlightBatches
        : config.max_in_flight_batches;
}

}  // namespace

void SceneResidencyGpuScheduler::start(
    SceneResidencyGpuLaneConfig config,
    renderer::device::GpuRuntimeContext& runtime) {
    if (configured_) {
        throw std::logic_error("Scene residency GPU scheduler is already configured");
    }
    const std::size_t pool_slots = normalized_pool_slot_count(config);
    submitted_proxy_batches_.reserve(pool_slots);
    retiring_proxy_batches_.reserve(pool_slots);
    config_ = config;
    try {
        // Micromaps build from inputs in the pooled scratch.
        gpu_pool_.configure(pool_slots,
            config.cmd_build_micromaps != nullptr ? VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT : 0u);
        if (config.slot_staging_bytes != 0 && config.slot_scratch_bytes != 0) {
            try {
                gpu_pool_.reserve(runtime, config.slot_staging_bytes, config.slot_scratch_bytes);
            } catch (const renderer::device::VulkanDeviceLostError&) {
                throw;
            } catch (const std::exception&) {
                // No memory for them now: the slots grow as batches ask.
            }
        }
        timeline_ = renderer::device::create_timeline_semaphore(runtime, 0);
    } catch (const renderer::device::VulkanDeviceLostError&) {
        gpu_pool_.abandon_without_gpu_cleanup();
        timeline_ = {};
        config_ = {};
        throw;
    } catch (...) {
        gpu_pool_.destroy(runtime);
        timeline_ = {};
        config_ = {};
        throw;
    }
    next_timeline_signal_value_ = 0;
    next_submitted_proxy_batch_id_ = 0;
    configured_ = true;
}

void SceneResidencyGpuScheduler::destroy_timeline(
    renderer::device::GpuRuntimeContext& runtime) {
    if (!configured_) {
        return;
    }
    gpu_pool_.destroy(runtime);
    renderer::device::destroy_timeline_semaphore(runtime, timeline_);
    configured_ = false;
    next_submitted_proxy_batch_id_ = 0;
    next_timeline_signal_value_ = 0;
    config_ = {};
}

VkSemaphore SceneResidencyGpuScheduler::timeline_semaphore() const {
    std::scoped_lock lock(in_flight_mutex_);
    return timeline_.semaphore;
}

std::uint64_t SceneResidencyGpuScheduler::reserve_timeline_signal_value() {
    std::scoped_lock lock(in_flight_mutex_);
    if (next_timeline_signal_value_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("scene residency timeline signal overflow");
    }
    return ++next_timeline_signal_value_;
}

std::uint64_t SceneResidencyGpuScheduler::submit_proxy_resource_batch(
    renderer::device::GpuRuntimeContext& runtime,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots) {
    if (slots.empty()) {
        return 0;
    }
    // A batch cleared or retired before the GPU finished it keeps its pool
    // slot until then. With every slot still taken, 0 hands the batch back.
    retire_finished_proxy_batches(runtime);
    if (!gpu_pool_.has_free_slot(runtime)) {
        return 0;
    }
    const std::uint64_t signal_value = reserve_timeline_signal_value();
    std::uint64_t batch_id = 0;
    {
        std::scoped_lock lock(in_flight_mutex_);
        if (next_submitted_proxy_batch_id_
            == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("scene residency proxy batch id overflow");
        }
        batch_id = ++next_submitted_proxy_batch_id_;
    }
    std::unordered_map<std::uint64_t, SceneResidencyProxySubmittedBatch>
        preallocated_owner;
    preallocated_owner.reserve(1);
    preallocated_owner.try_emplace(batch_id);
    auto owner_node = preallocated_owner.extract(batch_id);
    SceneResidencyProxySubmittedBatch batch;
    try {
        batch = submit_scene_residency_proxy_batch(
            config_,
            runtime,
            gpu_pool_,
            timeline_,
            signal_value,
            slots);
    } catch (const renderer::device::VulkanDeviceLostError& error) {
        if (config_.mark_device_blocked != nullptr) {
            config_.mark_device_blocked(config_.callback_user, error.what());
        }
        throw;
    }
    owner_node.mapped() = std::move(batch);
    std::scoped_lock lock(in_flight_mutex_);
    auto inserted = submitted_proxy_batches_.insert(std::move(owner_node));
    if (!inserted.inserted) {
        abandon_scene_residency_proxy_batch(inserted.node.mapped());
        throw std::logic_error("scene residency proxy batch id collision");
    }
    return batch_id;
}

void SceneResidencyGpuScheduler::wait_proxy_resource_batch(
    renderer::device::GpuRuntimeContext& runtime,
    const std::uint64_t batch_id,
    const std::uint64_t timeout_ns) {
    renderer::device::TimelineSemaphore timeline{};
    std::uint64_t signal_value = 0;
    {
        std::scoped_lock lock(in_flight_mutex_);
        const auto it = submitted_proxy_batches_.find(batch_id);
        if (it == submitted_proxy_batches_.end()) {
            return;
        }
        timeline = timeline_;
        signal_value = it->second.timeline_signal_value();
    }
    if (signal_value == 0 || timeline.semaphore == VK_NULL_HANDLE) {
        return;
    }
    try {
        (void)renderer::device::wait_timeline_semaphore_for(
            runtime,
            timeline,
            signal_value,
            timeout_ns,
            "vkWaitSemaphores scene residency batch");
    } catch (const renderer::device::VulkanDeviceLostError& error) {
        // The wait runs without the lock, and a clear() that meets device
        // loss meanwhile resets config_; runtime holds its own copies.
        if (runtime.mark_device_blocked != nullptr) {
            runtime.mark_device_blocked(runtime.callback_user, error.what());
        }
        throw;
    }
}

SceneResidencySubmittedBatchState SceneResidencyGpuScheduler::poll_proxy_resource_batch(
    renderer::device::GpuRuntimeContext& runtime,
    std::uint64_t batch_id,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
    std::vector<std::uint64_t>& build_micros,
    std::string& error) {
    SceneResidencyProxySubmittedBatch batch;
    {
        std::scoped_lock lock(in_flight_mutex_);
        auto it = submitted_proxy_batches_.find(batch_id);
        if (it == submitted_proxy_batches_.end()) {
            error = "scene residency submitted proxy batch is missing";
            return SceneResidencySubmittedBatchState::Failed;
        }
        batch = std::move(it->second);
        submitted_proxy_batches_.erase(it);
    }

    SceneResidencySubmittedBatchState result =
        SceneResidencySubmittedBatchState::Pending;
    try {
        if (!scene_residency_proxy_batch_ready(runtime, batch)) {
            result = SceneResidencySubmittedBatchState::Pending;
        } else {
            commit_scene_residency_proxy_batch_to_slots(
                config_,
                runtime,
                batch,
                slots,
                build_micros);
            result = SceneResidencySubmittedBatchState::Ready;
        }
    } catch (const renderer::device::VulkanDeviceLostError& caught) {
        if (config_.mark_device_blocked != nullptr) {
            config_.mark_device_blocked(config_.callback_user, caught.what());
        }
        abandon_scene_residency_proxy_batch(batch);
        abandon_without_gpu_cleanup();
        throw;
    } catch (const std::exception& e) {
        if (terminal_blocked(config_)) {
            abandon_scene_residency_proxy_batch(batch);
            abandon_without_gpu_cleanup();
            throw renderer::device::VulkanDeviceLostError(e.what());
        }
        error = e.what();
        result = SceneResidencySubmittedBatchState::Failed;
    } catch (...) {
        if (terminal_blocked(config_)) {
            abandon_scene_residency_proxy_batch(batch);
            abandon_without_gpu_cleanup();
            throw renderer::device::VulkanDeviceLostError(
                "scene residency submitted batch poll became terminal");
        }
        error = "scene residency submitted proxy batch poll failed";
        result = SceneResidencySubmittedBatchState::Failed;
    }

    if (result == SceneResidencySubmittedBatchState::Pending
        || result == SceneResidencySubmittedBatchState::Failed) {
        std::scoped_lock lock(in_flight_mutex_);
        submitted_proxy_batches_.emplace(batch_id, std::move(batch));
    }
    return result;
}

void SceneResidencyGpuScheduler::retire_proxy_resource_batch(
    renderer::device::GpuRuntimeContext& runtime,
    std::uint64_t batch_id) {
    SceneResidencyProxySubmittedBatch batch;
    {
        std::scoped_lock lock(in_flight_mutex_);
        auto it = submitted_proxy_batches_.find(batch_id);
        if (it == submitted_proxy_batches_.end()) {
            return;
        }
        batch = std::move(it->second);
        submitted_proxy_batches_.erase(it);
    }
    if (batch.valid()) {
        try {
            if (scene_residency_proxy_batch_ready(runtime, batch)) {
                destroy_scene_residency_proxy_batch(config_, runtime, batch);
            } else {
                std::scoped_lock lock(in_flight_mutex_);
                retiring_proxy_batches_.emplace(batch_id, std::move(batch));
            }
        } catch (const renderer::device::VulkanDeviceLostError& error) {
            if (config_.mark_device_blocked != nullptr) {
                config_.mark_device_blocked(config_.callback_user, error.what());
            }
            abandon_scene_residency_proxy_batch(batch);
            abandon_without_gpu_cleanup();
            throw;
        } catch (const std::exception& error) {
            if (terminal_blocked(config_)) {
                abandon_scene_residency_proxy_batch(batch);
                abandon_without_gpu_cleanup();
                throw renderer::device::VulkanDeviceLostError(error.what());
            }
            if (config_.log_line != nullptr) {
                const std::string message =
                    std::string("SceneResidencyGpuScheduler deferred proxy-batch cleanup failed: ")
                    + error.what();
                config_.log_line(config_.callback_user, message.c_str());
            }
            std::scoped_lock lock(in_flight_mutex_);
            retiring_proxy_batches_.emplace(batch_id, std::move(batch));
        } catch (...) {
            if (terminal_blocked(config_)) {
                abandon_scene_residency_proxy_batch(batch);
                abandon_without_gpu_cleanup();
                throw renderer::device::VulkanDeviceLostError(
                    "scene residency deferred cleanup became terminal");
            }
            if (config_.log_line != nullptr) {
                config_.log_line(
                    config_.callback_user,
                    "SceneResidencyGpuScheduler deferred proxy-batch cleanup failed");
            }
            std::scoped_lock lock(in_flight_mutex_);
            retiring_proxy_batches_.emplace(batch_id, std::move(batch));
        }
    }
    retire_finished_proxy_batches(runtime);
}

void SceneResidencyGpuScheduler::retire_finished_proxy_batches(
    renderer::device::GpuRuntimeContext& runtime) {
    const std::string error = cleanup_retiring_proxy_batches(runtime, false);
    if (!error.empty() && config_.log_line != nullptr) {
        config_.log_line(config_.callback_user, error.c_str());
    }
}

}  // namespace renderer::scene_async
