#include "scene_residency_proxy_batch.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <execution>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "scene_residency_proxy_batch_internal.h"
#include "texture/texture_store.h"

namespace renderer::scene_async {
namespace {

std::atomic<std::uint64_t> g_prep_texture_micros{0};
std::atomic<std::uint64_t> g_prep_payload_micros{0};
std::atomic<std::uint64_t> g_prep_buffer_micros{0};
std::atomic<std::uint64_t> g_prep_arena_micros{0};
// The arena's and the submission's together.
std::atomic<std::uint64_t> g_prep_submit_micros{0};

// Adds the time since `since` to `total`, and moves `since` to now.
void add_prep_micros(std::atomic<std::uint64_t>& total, std::chrono::steady_clock::time_point& since) {
    const auto now = std::chrono::steady_clock::now();
    total.fetch_add(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - since).count()),
        std::memory_order_relaxed);
    since = now;
}

}  // namespace

namespace detail {

void add_proxy_batch_arena_micros(const std::uint64_t micros) noexcept {
    g_prep_arena_micros.fetch_add(micros, std::memory_order_relaxed);
}

}  // namespace detail

SceneResidencyProxyBatchPrepMicros scene_residency_proxy_batch_prep_micros() noexcept {
    SceneResidencyProxyBatchPrepMicros micros{};
    micros.textures = g_prep_texture_micros.load(std::memory_order_relaxed);
    micros.payloads = g_prep_payload_micros.load(std::memory_order_relaxed);
    micros.buffers = g_prep_buffer_micros.load(std::memory_order_relaxed);
    micros.arena = g_prep_arena_micros.load(std::memory_order_relaxed);
    const std::uint64_t submit = g_prep_submit_micros.load(std::memory_order_relaxed);
    micros.submit = submit > micros.arena ? submit - micros.arena : 0;
    return micros;
}

struct SceneResidencyProxySubmittedBatch::State {
    detail::SubmittedProxyBuildBatch batch{};
};

SceneResidencyProxySubmittedBatch::SceneResidencyProxySubmittedBatch() = default;
SceneResidencyProxySubmittedBatch::~SceneResidencyProxySubmittedBatch() = default;

SceneResidencyProxySubmittedBatch::SceneResidencyProxySubmittedBatch(
    SceneResidencyProxySubmittedBatch&& other) noexcept = default;

SceneResidencyProxySubmittedBatch& SceneResidencyProxySubmittedBatch::operator=(
    SceneResidencyProxySubmittedBatch&& other) noexcept = default;

SceneResidencyProxySubmittedBatch::SceneResidencyProxySubmittedBatch(
    std::unique_ptr<State> state)
    : state_(std::move(state)) {}

bool SceneResidencyProxySubmittedBatch::valid() const {
    return state_ != nullptr;
}

std::uint64_t SceneResidencyProxySubmittedBatch::timeline_signal_value() const {
    return state_ == nullptr ? 0 : state_->batch.timeline_signal_value;
}

SceneResidencyProxySubmittedBatch submit_scene_residency_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyGpuPool& gpu_pool,
    const renderer::device::TimelineSemaphore& timeline,
    const std::uint64_t signal_value,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots) {
    if (slots.empty()) {
        return {};
    }

    const auto started = std::chrono::steady_clock::now();
    std::vector<detail::PreparedProxyBuild> prepared;
    prepared.reserve(slots.size());
    try {
        for (const renderer::scene::NativeSectionProxySlot* slot : slots) {
            if (slot == nullptr) {
                throw std::runtime_error(
                    "SceneResidencyGpuLane batch contains a null slot");
            }
        }
        // The sections' textures upload first, so that the lights their
        // payloads build leave out what failed to upload, as their surfaces
        // do (TextureStore::texels); the batch's build waits for them.
        std::vector<renderer::texture::TextureStore*> stores;
        std::vector<const std::vector<std::uint32_t>*> texture_slots;
        stores.reserve(slots.size());
        texture_slots.reserve(slots.size());
        for (const renderer::scene::NativeSectionProxySlot* slot : slots) {
            stores.push_back(slot->textures.get());
            texture_slots.push_back(&slot->texture_slots);
        }
        auto phase = started;
        const renderer::device::TimelineWait textures =
            renderer::texture::upload_texture_batches(stores, texture_slots);
        add_prep_micros(g_prep_texture_micros, phase);
        // A payload is CPU work on its own slot alone and costs most of a
        // section's residency time, so the batch builds them across cores
        // instead of one after another on this thread. The Vulkan calls stay
        // here.
        std::vector<renderer::scene::SectionProxyResourcePayload> payloads(slots.size());
        std::vector<std::exception_ptr> failures(slots.size());
        std::vector<std::size_t> indices(slots.size());
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        std::for_each(std::execution::par, indices.begin(), indices.end(),
            [&](const std::size_t index) noexcept {
                try {
                    payloads[index] = renderer::scene::build_section_proxy_resource_payload(
                        *slots[index], config.opacity_micromap ? config.opacity_micromap_max_level : 0u);
                } catch (...) {
                    failures[index] = std::current_exception();
                }
            });
        add_prep_micros(g_prep_payload_micros, phase);
        for (std::size_t index = 0; index < slots.size(); ++index) {
            if (failures[index] != nullptr) {
                std::rethrow_exception(failures[index]);
            }
            prepared.push_back(detail::prepare_proxy_build(
                config, runtime, *slots[index], std::move(payloads[index])));
        }
        add_prep_micros(g_prep_buffer_micros, phase);
        auto state = std::make_unique<SceneResidencyProxySubmittedBatch::State>();
        state->batch = detail::submit_prepared_proxy_batch(
            config,
            runtime,
            gpu_pool,
            timeline,
            signal_value,
            std::move(prepared),
            started,
            textures);
        add_prep_micros(g_prep_submit_micros, phase);
        return SceneResidencyProxySubmittedBatch(std::move(state));
    } catch (const renderer::device::VulkanDeviceLostError&) {
        throw;
    } catch (...) {
        detail::destroy_prepared_proxy_resources(
            runtime,
            config.destroy_context,
            prepared);
        throw;
    }
}

bool scene_residency_proxy_batch_ready(
    renderer::device::GpuRuntimeContext& runtime,
    const SceneResidencyProxySubmittedBatch& batch) {
    if (batch.state_ == nullptr) {
        return true;
    }
    return renderer::device::timeline_semaphore_reached(
        runtime,
        batch.state_->batch.timeline,
        batch.state_->batch.timeline_signal_value);
}

void commit_scene_residency_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyProxySubmittedBatch& batch,
    std::vector<std::uint64_t>& build_micros) {
    std::unique_lock<std::recursive_mutex> terminal_lock;
    if (config.device_terminal_mutex != nullptr) {
        terminal_lock = std::unique_lock<std::recursive_mutex>(
            *config.device_terminal_mutex);
    }
    if (config.terminal_blocked != nullptr
        && config.terminal_blocked(config.callback_user)) {
        throw renderer::device::VulkanDeviceLostError(
            "scene residency commit blocked by terminal Vulkan device state");
    }
    if (batch.state_ == nullptr) {
        return;
    }
    if (!scene_residency_proxy_batch_ready(runtime, batch)) {
        throw std::runtime_error("Scene residency proxy batch is not ready to commit");
    }
    detail::commit_submitted_proxy_batch(
        config,
        runtime,
        batch.state_->batch,
        build_micros);
    batch.state_.reset();
}

void commit_scene_residency_proxy_batch_to_slots(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyProxySubmittedBatch& batch,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
    std::vector<std::uint64_t>& build_micros) {
    if (batch.state_ != nullptr) {
        if (slots.size() != batch.state_->batch.prepared.size()) {
            throw std::runtime_error(
                "Scene residency proxy batch slot count changed before commit");
        }
        for (std::size_t index = 0; index < slots.size(); ++index) {
            if (slots[index] == nullptr) {
                throw std::runtime_error(
                    "Scene residency proxy batch commit slot is null");
            }
            batch.state_->batch.prepared[index].slot = slots[index];
        }
    }
    commit_scene_residency_proxy_batch(config, runtime, batch, build_micros);
}

void destroy_scene_residency_proxy_batch(
    const SceneResidencyGpuLaneConfig& config,
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyProxySubmittedBatch& batch) {
    std::unique_lock<std::recursive_mutex> terminal_lock;
    if (config.device_terminal_mutex != nullptr) {
        terminal_lock = std::unique_lock<std::recursive_mutex>(
            *config.device_terminal_mutex);
    }
    if (config.terminal_blocked != nullptr
        && config.terminal_blocked(config.callback_user)) {
        throw renderer::device::VulkanDeviceLostError(
            "scene residency cleanup blocked by terminal Vulkan device state");
    }
    if (batch.state_ == nullptr) {
        return;
    }
    if (!scene_residency_proxy_batch_ready(runtime, batch)) {
        detail::wait_submitted_proxy_batch(runtime, batch.state_->batch);
    }
    detail::destroy_submitted_proxy_batch(
        config,
        runtime,
        batch.state_->batch);
    batch.state_.reset();
}

void abandon_scene_residency_proxy_batch(
    SceneResidencyProxySubmittedBatch& batch) noexcept {

    if (batch.state_ == nullptr) {
        return;
    }
    batch.state_->batch.pool_lease.abandon();
    batch.state_.reset();
}

}  // namespace renderer::scene_async
