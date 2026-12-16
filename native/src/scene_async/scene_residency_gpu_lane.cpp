#include "scene_residency_gpu_lane.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace renderer::scene_async {
namespace {

constexpr std::size_t kSceneResidencyGpuBatchSize = 8;
constexpr std::size_t kSceneResidencyGpuMaxInFlightBatches = 4;
constexpr std::size_t kSceneResidencyGpuMaxInFlightSlots =
    kSceneResidencyGpuBatchSize * kSceneResidencyGpuMaxInFlightBatches;
constexpr std::uint64_t kSceneResidencyGpuBatchPrimitiveBudget = 262144;
constexpr std::uint64_t kSceneResidencyGpuBatchVertexUploadByteBudget = 8ull * 1024ull * 1024ull;
constexpr std::uint64_t kSceneResidencyGpuMaxInFlightPrimitiveBudget =
    kSceneResidencyGpuBatchPrimitiveBudget * kSceneResidencyGpuMaxInFlightBatches;
constexpr std::uint64_t kSceneResidencyGpuMaxInFlightVertexUploadByteBudget =
    kSceneResidencyGpuBatchVertexUploadByteBudget * kSceneResidencyGpuMaxInFlightBatches;

void validate_config(const SceneResidencyGpuLaneConfig& config) {
    if (config.device == VK_NULL_HANDLE
        || config.queue == VK_NULL_HANDLE
        || config.queue_family == UINT32_MAX
        || config.create_acceleration_structure == nullptr
        || config.get_acceleration_structure_build_sizes == nullptr
        || config.cmd_build_acceleration_structures == nullptr
        || config.get_acceleration_structure_device_address == nullptr
        || config.acceleration_structure_scratch_alignment == 0
        || config.destroy_context.destroy_acceleration_structure == nullptr) {
        throw std::invalid_argument("SceneResidencyGpuLane requires a valid device, queue, queue family, and ray tracing entry points");
    }
}

std::size_t normalized_batch_size(const SceneResidencyGpuLaneConfig& config) {
    return config.max_batch_size == 0
        ? kSceneResidencyGpuBatchSize
        : config.max_batch_size;
}

std::size_t normalized_max_in_flight_batches(
    const SceneResidencyGpuLaneConfig& config) {
    return config.max_in_flight_batches == 0
        ? kSceneResidencyGpuMaxInFlightBatches
        : config.max_in_flight_batches;
}

std::size_t normalized_max_in_flight_slots(
    const SceneResidencyGpuLaneConfig& config) {
    return config.max_in_flight_slots == 0
        ? kSceneResidencyGpuMaxInFlightSlots
        : config.max_in_flight_slots;
}

std::uint64_t normalized_batch_primitive_budget(
    const SceneResidencyGpuLaneConfig& config) {
    return config.max_batch_primitive_count == 0
        ? kSceneResidencyGpuBatchPrimitiveBudget
        : config.max_batch_primitive_count;
}

std::uint64_t normalized_batch_vertex_upload_byte_budget(
    const SceneResidencyGpuLaneConfig& config) {
    return config.max_batch_vertex_upload_bytes == 0
        ? kSceneResidencyGpuBatchVertexUploadByteBudget
        : config.max_batch_vertex_upload_bytes;
}

std::uint64_t normalized_max_in_flight_primitive_budget(
    const SceneResidencyGpuLaneConfig& config) {
    return config.max_in_flight_primitive_count == 0
        ? kSceneResidencyGpuMaxInFlightPrimitiveBudget
        : config.max_in_flight_primitive_count;
}

std::uint64_t normalized_max_in_flight_vertex_upload_byte_budget(
    const SceneResidencyGpuLaneConfig& config) {
    return config.max_in_flight_vertex_upload_bytes == 0
        ? kSceneResidencyGpuMaxInFlightVertexUploadByteBudget
        : config.max_in_flight_vertex_upload_bytes;
}

}  // namespace

SceneResidencyGpuLane::~SceneResidencyGpuLane() {
    stop();
}

void SceneResidencyGpuLane::start(SceneResidencyGpuLaneConfig config) {
    validate_config(config);
    config_ = config;
    configured_ = true;
    renderer::device::GpuRuntimeContext runtime = runtime_context();
    renderer::device::ensure_command_pool(runtime);
    scheduler_.start(config_, runtime);
    const std::size_t batch_size = normalized_batch_size(config_);
    const std::size_t max_in_flight_batches =
        normalized_max_in_flight_batches(config_);
    const std::size_t max_in_flight_slots =
        normalized_max_in_flight_slots(config_);
    const std::uint64_t batch_primitive_budget =
        normalized_batch_primitive_budget(config_);
    const std::uint64_t batch_vertex_upload_byte_budget =
        normalized_batch_vertex_upload_byte_budget(config_);
    const std::uint64_t in_flight_primitive_budget =
        normalized_max_in_flight_primitive_budget(config_);
    const std::uint64_t in_flight_vertex_upload_byte_budget =
        normalized_max_in_flight_vertex_upload_byte_budget(config_);
    SceneResidencyContext worker_context{
            this,
            submit_proxy_resource_batch_callback,
            poll_proxy_resource_batch_callback,
            retire_proxy_resource_batch_callback,
            wait_proxy_resource_batch_callback,
            destroy_proxy_resource_callback,
            batch_size,
            max_in_flight_batches,
            max_in_flight_slots,
            batch_primitive_budget,
            batch_vertex_upload_byte_budget,
            in_flight_primitive_budget,
            in_flight_vertex_upload_byte_budget,
            terminal_blocked_callback};
    worker_context.batch_backlog_share = config_.batch_backlog_share;
    worker_context.smallest_batch_size = config_.smallest_batch_size;
    worker_context.batch_interval_micros = config_.batch_interval_micros;
    worker_.start(worker_context);
}

void SceneResidencyGpuLane::stop() {
    worker_.stop();
}

void SceneResidencyGpuLane::clear() {
    worker_.clear();
    std::string cleanup_error;
    if (configured_ && !terminal_blocked()) {
        renderer::device::GpuRuntimeContext runtime = runtime_context();
        cleanup_error = scheduler_.cleanup_submitted_proxy_batches(runtime, false);
        const std::string retire_error =
            scheduler_.cleanup_retiring_proxy_batches(runtime, false);
        if (cleanup_error.empty()) {
            cleanup_error = retire_error;
        }
    }
    if (!cleanup_error.empty() && config_.log_line != nullptr) {
        config_.log_line(config_.callback_user, cleanup_error.c_str());
    }
}

void SceneResidencyGpuLane::reset_counters() {
    worker_.reset_counters();
}

void SceneResidencyGpuLane::destroy_command_context() {
    stop();
    renderer::device::GpuRuntimeContext runtime{};
    if (configured_) {
        runtime = runtime_context();
    }
    if (configured_) {
        worker_.clear();
    }
    if (configured_) {
        retire_ready_in_flight();
    }
    std::string cleanup_error;
    if (configured_) {
        cleanup_error = scheduler_.cleanup_submitted_proxy_batches(runtime, true);
        const std::string retire_error =
            scheduler_.cleanup_retiring_proxy_batches(runtime, true);
        if (cleanup_error.empty()) {
            cleanup_error = retire_error;
        }
    }
    if (!cleanup_error.empty() && config_.log_line != nullptr) {
        config_.log_line(config_.callback_user, cleanup_error.c_str());
    }
    if (!cleanup_error.empty()) {
        return;
    }
    if (configured_) {
        scheduler_.destroy_timeline(runtime);
        renderer::device::destroy_command_context(config_.device, commands_);
    }
    configured_ = false;
    config_ = {};
}

void SceneResidencyGpuLane::abandon_without_gpu_cleanup() noexcept {
    try {
        stop();
    } catch (...) {
    }
    try {
        worker_.clear();
    } catch (...) {
    }
    scheduler_.abandon_without_gpu_cleanup();
    commands_ = {};
    config_ = {};
    configured_ = false;
}

VkSemaphore SceneResidencyGpuLane::timeline_semaphore() const {
    return scheduler_.timeline_semaphore();
}

void SceneResidencyGpuLane::cleanup_retire_queue(bool force_after_idle) {
    if (!configured_ || terminal_blocked()) {
        return;
    }
    renderer::device::GpuRuntimeContext runtime = runtime_context();
    renderer::device::cleanup_one_time_command_retire_queue(
        runtime,
        renderer::device::one_time_command_retire_queue(commands_),
        force_after_idle);
}

std::uint64_t SceneResidencyGpuLane::retire_ready_in_flight() {
    if (!configured_ || terminal_blocked()) {
        return 0;
    }
    const std::uint64_t worker_retired_count = worker_.retire_ready_in_flight();
    if (terminal_blocked()) {
        return worker_retired_count;
    }
    renderer::device::GpuRuntimeContext runtime = runtime_context();
    const std::string cleanup_error =
        scheduler_.cleanup_retiring_proxy_batches(runtime, false);
    if (!cleanup_error.empty() && config_.log_line != nullptr) {
        config_.log_line(config_.callback_user, cleanup_error.c_str());
    }
    return worker_retired_count;
}

void SceneResidencyGpuLane::enqueue(SceneResidencyCandidate candidate) {
    worker_.enqueue(std::move(candidate));
}

void SceneResidencyGpuLane::enqueue_many(std::vector<SceneResidencyCandidate> candidates) {
    worker_.enqueue_many(std::move(candidates));
}

bool SceneResidencyGpuLane::remove_identity(std::string_view identity_key) {
    return worker_.remove_identity(identity_key);
}

std::uint64_t SceneResidencyGpuLane::remove_identities(
    const std::vector<std::string>& identity_keys) {
    return worker_.remove_identities(identity_keys);
}

void SceneResidencyGpuLane::set_flat_out(const bool flat_out) {
    worker_.set_flat_out(flat_out);
}

void SceneResidencyGpuLane::update_camera(SceneResidencyCamera camera) {
    worker_.update_camera(camera);
}

SceneResidencyDrain SceneResidencyGpuLane::drain_ready(std::size_t max_count) {
    return worker_.drain_ready(max_count);
}

SceneResidencyDrain SceneResidencyGpuLane::drain_ready_window(std::size_t count) {
    return worker_.drain_ready_window(count);
}

void SceneResidencyGpuLane::begin_ready_publication_pass() {
    worker_.begin_ready_publication_pass();
}

bool SceneResidencyGpuLane::claim_ready(
    std::string_view identity_key,
    std::uint64_t sequence) {
    return worker_.claim_ready(identity_key, sequence);
}

void SceneResidencyGpuLane::requeue_ready_front(std::vector<SceneResidencyReady> ready) {
    worker_.requeue_ready_front(std::move(ready));
}

void SceneResidencyGpuLane::requeue_ready_back(std::vector<SceneResidencyReady> ready) {
    worker_.requeue_ready_back(std::move(ready));
}

SceneResidencyCounts SceneResidencyGpuLane::counts() const {
    return worker_.counts();
}

renderer::device::GpuRuntimeContext SceneResidencyGpuLane::runtime_context() {
    renderer::device::GpuRuntimeContext runtime{};
    runtime.physical_device = config_.physical_device;
    runtime.device = config_.device;
    runtime.queue = config_.queue;
    runtime.command_pool = renderer::device::command_pool_slot(commands_);
    runtime.queue_family = config_.queue_family;
    runtime.gpu_timestamps_available = config_.gpu_timestamps_available;
    runtime.gpu_timestamp_period_ns = config_.gpu_timestamp_period_ns;
    runtime.one_time_command_wait_timeout_ns = config_.one_time_command_wait_timeout_ns;
    runtime.mark_device_blocked = config_.mark_device_blocked;
    runtime.log_line = config_.log_line;
    runtime.one_time_command_retire_queue =
        &renderer::device::one_time_command_retire_queue(commands_);
    runtime.queue_submit_mutex = config_.queue_submit_mutex;
    runtime.terminal_blocked = config_.terminal_blocked;
    runtime.allocator = config_.destroy_context.allocator;
    runtime.callback_user = config_.callback_user;
    return runtime;
}

void SceneResidencyGpuLane::destroy_proxy_resource(
    renderer::scene::NativeSectionProxySlot& slot) const {
    std::unique_lock<std::recursive_mutex> terminal_lock;
    if (config_.device_terminal_mutex != nullptr) {
        terminal_lock = std::unique_lock<std::recursive_mutex>(
            *config_.device_terminal_mutex);
    }
    if (terminal_blocked()) {
        return;
    }
    const renderer::scene::SceneState scene_state{
        config_.destroy_context};
    scene_state.destroy_section_proxy(slot);
}

std::uint64_t SceneResidencyGpuLane::submit_proxy_resource_batch(
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots) {
    if (terminal_blocked()) {
        throw renderer::device::VulkanDeviceLostError(
            "scene residency GPU lane is terminally blocked");
    }
    renderer::device::GpuRuntimeContext runtime = runtime_context();
    return scheduler_.submit_proxy_resource_batch(runtime, slots);
}

void SceneResidencyGpuLane::wait_proxy_resource_batch(
    const std::uint64_t batch_id,
    const std::uint64_t timeout_ns) {
    if (terminal_blocked()) {
        return;
    }
    renderer::device::GpuRuntimeContext runtime = runtime_context();
    scheduler_.wait_proxy_resource_batch(runtime, batch_id, timeout_ns);
}

SceneResidencySubmittedBatchState SceneResidencyGpuLane::poll_proxy_resource_batch(
    std::uint64_t batch_id,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
    std::vector<std::uint64_t>& build_micros,
    std::string& error) {
    if (terminal_blocked()) {
        throw renderer::device::VulkanDeviceLostError(
            "scene residency GPU lane is terminally blocked");
    }
    renderer::device::GpuRuntimeContext runtime = runtime_context();
    return scheduler_.poll_proxy_resource_batch(
        runtime,
        batch_id,
        slots,
        build_micros,
        error);
}

void SceneResidencyGpuLane::retire_proxy_resource_batch(std::uint64_t batch_id) {
    if (terminal_blocked()) {
        return;
    }
    renderer::device::GpuRuntimeContext runtime = runtime_context();
    scheduler_.retire_proxy_resource_batch(runtime, batch_id);
}

bool SceneResidencyGpuLane::terminal_blocked() const {
    return config_.terminal_blocked != nullptr
        && config_.terminal_blocked(config_.callback_user);
}

std::uint64_t SceneResidencyGpuLane::submit_proxy_resource_batch_callback(
    void* user,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots) {
    auto* lane = static_cast<SceneResidencyGpuLane*>(user);
    if (lane == nullptr) {
        throw std::runtime_error("SceneResidencyGpuLane submit callback missing lane");
    }
    return lane->submit_proxy_resource_batch(slots);
}

void SceneResidencyGpuLane::wait_proxy_resource_batch_callback(
    void* user,
    const std::uint64_t batch_id,
    const std::uint64_t timeout_ns) {
    auto* lane = static_cast<SceneResidencyGpuLane*>(user);
    if (lane != nullptr) {
        lane->wait_proxy_resource_batch(batch_id, timeout_ns);
    }
}

SceneResidencySubmittedBatchState SceneResidencyGpuLane::poll_proxy_resource_batch_callback(
    void* user,
    std::uint64_t batch_id,
    std::vector<renderer::scene::NativeSectionProxySlot*>& slots,
    std::vector<std::uint64_t>& build_micros,
    std::string& error) {
    auto* lane = static_cast<SceneResidencyGpuLane*>(user);
    if (lane == nullptr) {
        error = "SceneResidencyGpuLane poll callback missing lane";
        return SceneResidencySubmittedBatchState::Failed;
    }
    return lane->poll_proxy_resource_batch(batch_id, slots, build_micros, error);
}

void SceneResidencyGpuLane::retire_proxy_resource_batch_callback(
    void* user,
    std::uint64_t batch_id) {
    auto* lane = static_cast<SceneResidencyGpuLane*>(user);
    if (lane == nullptr) {
        return;
    }
    lane->retire_proxy_resource_batch(batch_id);
}

void SceneResidencyGpuLane::destroy_proxy_resource_callback(
    void* user,
    renderer::scene::NativeSectionProxySlot& slot) {
    auto* lane = static_cast<SceneResidencyGpuLane*>(user);
    if (lane != nullptr) {
        lane->destroy_proxy_resource(slot);
    }
}

bool SceneResidencyGpuLane::terminal_blocked_callback(void* user) {
    auto* lane = static_cast<SceneResidencyGpuLane*>(user);
    return lane != nullptr && lane->terminal_blocked();
}

}  // namespace renderer::scene_async
