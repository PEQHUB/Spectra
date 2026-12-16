#include "scene_residency_gpu_pool.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace renderer::scene_async {
namespace {

VkDeviceSize checked_add(
    const VkDeviceSize left,
    const VkDeviceSize right,
    const char* where) {
    if (right > std::numeric_limits<VkDeviceSize>::max() - left) {
        throw std::overflow_error(where);
    }
    return left + right;
}

VkDeviceSize align_up(
    const VkDeviceSize value,
    const VkDeviceSize alignment,
    const char* where) {
    if (alignment == 0) {
        throw std::invalid_argument(where);
    }
    const VkDeviceSize remainder = value % alignment;
    return remainder == 0
        ? value
        : checked_add(value, alignment - remainder, where);
}

}  // namespace

SceneResidencyGpuArenaPlan plan_scene_residency_gpu_arena(
    const std::vector<SceneResidencyGpuArenaRequest>& requests,
    const VkDeviceSize scratch_alignment) {
    if (requests.empty()) {
        return {};
    }
    if (scratch_alignment == 0) {
        throw std::invalid_argument("scene residency arena scratch alignment is zero");
    }

    SceneResidencyGpuArenaPlan plan{};
    plan.slices.reserve(requests.size());
    for (const SceneResidencyGpuArenaRequest& request : requests) {
        if (request.staging_bytes == 0 || request.scratch_bytes == 0) {
            throw std::invalid_argument(
                "scene residency arena request contains a zero-sized region");
        }
        SceneResidencyGpuArenaSlice slice{};
        slice.staging_offset = align_up(
            plan.staging_bytes,
            4,
            "scene residency staging layout overflow");
        slice.staging_bytes = request.staging_bytes;
        plan.staging_bytes = checked_add(
            slice.staging_offset,
            request.staging_bytes,
            "scene residency staging layout overflow");

        slice.scratch_offset = align_up(
            plan.scratch_payload_bytes,
            scratch_alignment,
            "scene residency scratch layout overflow");
        slice.scratch_bytes = request.scratch_bytes;
        plan.scratch_payload_bytes = checked_add(
            slice.scratch_offset,
            request.scratch_bytes,
            "scene residency scratch layout overflow");
        plan.slices.push_back(slice);
    }
    plan.scratch_allocation_bytes = checked_add(
        plan.scratch_payload_bytes,
        scratch_alignment - 1,
        "scene residency scratch allocation overflow");
    return plan;
}

VkDeviceSize scene_residency_gpu_pool_growth_capacity(
    const VkDeviceSize current_capacity,
    const VkDeviceSize required_capacity) {
    if (required_capacity == 0 || current_capacity >= required_capacity) {
        return current_capacity;
    }
    VkDeviceSize capacity = std::max<VkDeviceSize>(1, current_capacity);
    while (capacity < required_capacity) {
        if (capacity > std::numeric_limits<VkDeviceSize>::max() / 2) {
            return required_capacity;
        }
        capacity *= 2;
    }
    return capacity;
}

SceneResidencyGpuPoolLease::SceneResidencyGpuPoolLease(
    SceneResidencyGpuPool* owner,
    const std::size_t slot_index,
    const std::uint64_t generation,
    const VkDeviceSize requested_staging_bytes,
    const VkDeviceSize requested_scratch_bytes) noexcept
    : owner_(owner),
      slot_index_(slot_index),
      generation_(generation),
      requested_staging_bytes_(requested_staging_bytes),
      requested_scratch_bytes_(requested_scratch_bytes) {}

SceneResidencyGpuPoolLease::SceneResidencyGpuPoolLease(
    SceneResidencyGpuPoolLease&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      slot_index_(std::exchange(other.slot_index_, 0)),
      generation_(std::exchange(other.generation_, 0)),
      requested_staging_bytes_(std::exchange(other.requested_staging_bytes_, 0)),
      requested_scratch_bytes_(std::exchange(other.requested_scratch_bytes_, 0)),
      submitted_timeline_(
          std::exchange(other.submitted_timeline_, VK_NULL_HANDLE)),
      submitted_signal_value_(
          std::exchange(other.submitted_signal_value_, 0)) {}

SceneResidencyGpuPoolLease& SceneResidencyGpuPoolLease::operator=(
    SceneResidencyGpuPoolLease&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (valid()) {
        std::terminate();
    }
    owner_ = std::exchange(other.owner_, nullptr);
    slot_index_ = std::exchange(other.slot_index_, 0);
    generation_ = std::exchange(other.generation_, 0);
    requested_staging_bytes_ = std::exchange(other.requested_staging_bytes_, 0);
    requested_scratch_bytes_ = std::exchange(other.requested_scratch_bytes_, 0);
    submitted_timeline_ =
        std::exchange(other.submitted_timeline_, VK_NULL_HANDLE);
    submitted_signal_value_ =
        std::exchange(other.submitted_signal_value_, 0);
    return *this;
}

SceneResidencyGpuPoolLease::~SceneResidencyGpuPoolLease() {
    if (valid()) {
        std::terminate();
    }
}

bool SceneResidencyGpuPoolLease::valid() const noexcept {
    return owner_ != nullptr && generation_ != 0;
}

VkCommandBuffer SceneResidencyGpuPoolLease::command_buffer() const {
    if (owner_ == nullptr) {
        throw std::logic_error("scene residency GPU pool lease is invalid");
    }
    return owner_->checked_slot(*this).command_buffer;
}

renderer::device::BufferResource& SceneResidencyGpuPoolLease::staging_buffer() {
    if (owner_ == nullptr) {
        throw std::logic_error("scene residency GPU pool lease is invalid");
    }
    return owner_->checked_slot(*this).staging;
}

renderer::device::BufferResource& SceneResidencyGpuPoolLease::scratch_buffer() {
    if (owner_ == nullptr) {
        throw std::logic_error("scene residency GPU pool lease is invalid");
    }
    return owner_->checked_slot(*this).scratch;
}

const renderer::device::BufferResource&
SceneResidencyGpuPoolLease::staging_buffer() const {
    if (owner_ == nullptr) {
        throw std::logic_error("scene residency GPU pool lease is invalid");
    }
    return owner_->checked_slot(*this).staging;
}

const renderer::device::BufferResource&
SceneResidencyGpuPoolLease::scratch_buffer() const {
    if (owner_ == nullptr) {
        throw std::logic_error("scene residency GPU pool lease is invalid");
    }
    return owner_->checked_slot(*this).scratch;
}

VkDeviceSize SceneResidencyGpuPoolLease::requested_staging_bytes() const noexcept {
    return requested_staging_bytes_;
}

VkDeviceSize SceneResidencyGpuPoolLease::requested_scratch_bytes() const noexcept {
    return requested_scratch_bytes_;
}

void SceneResidencyGpuPoolLease::mark_submitted(
    const renderer::device::TimelineSemaphore& timeline,
    const std::uint64_t signal_value) {
    if (owner_ == nullptr) {
        throw std::logic_error("scene residency GPU pool lease is invalid");
    }
    owner_->mark_submitted(*this, timeline, signal_value);
}

void SceneResidencyGpuPoolLease::release_completed(
    renderer::device::GpuRuntimeContext& runtime) {
    if (owner_ == nullptr) {
        throw std::logic_error("scene residency GPU pool lease is invalid");
    }
    owner_->release_completed(runtime, *this);
}

void SceneResidencyGpuPoolLease::abandon() noexcept {
    if (owner_ != nullptr) {
        owner_->abandon(*this);
    }
}

void SceneResidencyGpuPoolLease::clear() noexcept {
    owner_ = nullptr;
    slot_index_ = 0;
    generation_ = 0;
    requested_staging_bytes_ = 0;
    requested_scratch_bytes_ = 0;
    submitted_timeline_ = VK_NULL_HANDLE;
    submitted_signal_value_ = 0;
}

void SceneResidencyGpuPool::configure(const std::size_t max_slots, const VkBufferUsageFlags scratch_usage) {
    std::scoped_lock lock(mutex_);
    if (configured_ || max_slots == 0) {
        throw std::logic_error("scene residency GPU pool configuration is invalid");
    }
    slots_.resize(max_slots);
    scratch_usage_ = scratch_usage;
    configured_ = true;
}

void SceneResidencyGpuPool::reserve(
    renderer::device::GpuRuntimeContext& runtime,
    const VkDeviceSize staging_bytes,
    const VkDeviceSize scratch_bytes) {
    std::scoped_lock lock(mutex_);
    if (!configured_) {
        throw std::logic_error("scene residency GPU pool is not configured");
    }
    for (Slot& slot : slots_) {
        resize_slot_buffers(runtime, slot, staging_bytes, scratch_bytes);
    }
}

void SceneResidencyGpuPool::resize_slot_buffers(
    renderer::device::GpuRuntimeContext& runtime,
    Slot& slot,
    const VkDeviceSize staging_bytes,
    const VkDeviceSize scratch_bytes) {
    if (slot.staging.size < staging_bytes) {
        const VkDeviceSize current_capacity = slot.staging.size;
        renderer::device::destroy_buffer(runtime, slot.staging);
        slot.staging = renderer::device::create_buffer(
            runtime,
            scene_residency_gpu_pool_growth_capacity(current_capacity, staging_bytes),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (slot.scratch.size < scratch_bytes) {
        const VkDeviceSize current_capacity = slot.scratch.size;
        renderer::device::destroy_buffer(runtime, slot.scratch);
        slot.scratch = renderer::device::create_buffer(
            runtime,
            scene_residency_gpu_pool_growth_capacity(current_capacity, scratch_bytes),
            // A build's scratch, then the micromap's inputs its build
            // reads, copied in from staging.
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT | scratch_usage_,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            renderer::device::GpuMemoryPool::build_scratch);
    }
}

bool SceneResidencyGpuPool::has_free_slot(
    renderer::device::GpuRuntimeContext& runtime) {
    std::scoped_lock lock(mutex_);
    for (Slot& slot : slots_) {
        if (slot_free(runtime, slot)) {
            return true;
        }
    }
    return false;
}

SceneResidencyGpuPoolLease SceneResidencyGpuPool::acquire(
    renderer::device::GpuRuntimeContext& runtime,
    const VkDeviceSize staging_bytes,
    const VkDeviceSize scratch_bytes) {
    if (staging_bytes == 0 || scratch_bytes == 0) {
        throw std::invalid_argument("scene residency GPU pool request is empty");
    }
    std::scoped_lock lock(mutex_);
    if (!configured_) {
        throw std::logic_error("scene residency GPU pool is not configured");
    }
    for (std::size_t slot_index = 0; slot_index < slots_.size(); ++slot_index) {
        Slot& slot = slots_[slot_index];
        if (!slot_free(runtime, slot)) {
            continue;
        }
        resize_slot_buffers(runtime, slot, staging_bytes, scratch_bytes);
        if (slot.command_buffer == VK_NULL_HANDLE) {
            slot.command_buffer =
                renderer::device::allocate_reusable_command_buffer(runtime);
        }
        renderer::device::reset_and_begin_reusable_command_buffer(
            runtime,
            slot.command_buffer);
        if (slot.generation == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("scene residency GPU pool generation overflow");
        }
        ++slot.generation;
        slot.checked_out = true;
        return SceneResidencyGpuPoolLease(
            this,
            slot_index,
            slot.generation,
            staging_bytes,
            scratch_bytes);
    }
    throw std::runtime_error("scene residency GPU pool has no free timeline-safe slot");
}

void SceneResidencyGpuPool::mark_submitted(
    SceneResidencyGpuPoolLease& lease,
    const renderer::device::TimelineSemaphore& timeline,
    const std::uint64_t signal_value) {
    std::scoped_lock lock(mutex_);
    (void)checked_slot(lease);
    if (timeline.semaphore == VK_NULL_HANDLE
        || signal_value == 0
        || lease.submitted_timeline_ != VK_NULL_HANDLE
        || lease.submitted_signal_value_ != 0) {
        throw std::logic_error(
            "scene residency GPU pool submission identity is invalid");
    }
    lease.submitted_timeline_ = timeline.semaphore;
    lease.submitted_signal_value_ = signal_value;
}

void SceneResidencyGpuPool::release_completed(
    renderer::device::GpuRuntimeContext& runtime,
    SceneResidencyGpuPoolLease& lease) {
    VkSemaphore timeline = VK_NULL_HANDLE;
    std::uint64_t signal_value = 0;
    {
        std::scoped_lock lock(mutex_);
        (void)checked_slot(lease);
        timeline = lease.submitted_timeline_;
        signal_value = lease.submitted_signal_value_;
        if (timeline == VK_NULL_HANDLE || signal_value == 0) {
            throw std::logic_error(
                "scene residency GPU pool lease was never submitted");
        }
    }
    if (!renderer::device::timeline_semaphore_reached(
            runtime,
            renderer::device::TimelineSemaphore{timeline},
            signal_value)) {
        throw std::runtime_error(
            "scene residency GPU pool lease timeline is incomplete");
    }
    std::scoped_lock lock(mutex_);
    Slot& slot = checked_slot(lease);
    if (lease.submitted_timeline_ != timeline
        || lease.submitted_signal_value_ != signal_value) {
        throw std::logic_error(
            "scene residency GPU pool submission identity changed");
    }
    slot.checked_out = false;
    lease.clear();
}

void SceneResidencyGpuPool::abandon(SceneResidencyGpuPoolLease& lease) noexcept {
    try {
        std::scoped_lock lock(mutex_);
        Slot& slot = checked_slot(lease);
        slot.abandoned = true;
        slot.abandoned_timeline = lease.submitted_timeline_;
        slot.abandoned_signal_value = lease.submitted_signal_value_;
        lease.clear();
    } catch (...) {
        lease.clear();
    }
}

void SceneResidencyGpuPool::abandon_without_gpu_cleanup() noexcept {
    try {
        std::scoped_lock lock(mutex_);
        slots_.clear();
        configured_ = false;
    } catch (...) {
        // Terminal device loss has no legal Vulkan cleanup path. Keep any
        // remaining opaque handles process-owned rather than risking a driver
        // call or an exception during shutdown.
    }
}

void SceneResidencyGpuPool::destroy(renderer::device::GpuRuntimeContext& runtime) {
    std::scoped_lock lock(mutex_);
    if (!configured_) {
        return;
    }
    std::vector<VkCommandBuffer> command_buffers;
    command_buffers.reserve(slots_.size());
    for (Slot& slot : slots_) {
        if (!slot_free(runtime, slot)) {
            throw std::runtime_error(
                "scene residency GPU pool destroy found an owned slot");
        }
        if (slot.command_buffer != VK_NULL_HANDLE) {
            command_buffers.push_back(slot.command_buffer);
            slot.command_buffer = VK_NULL_HANDLE;
        }
        renderer::device::destroy_buffer(runtime, slot.staging);
        renderer::device::destroy_buffer(runtime, slot.scratch);
    }
    if (!command_buffers.empty()
        && runtime.command_pool != nullptr
        && *runtime.command_pool != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(
            runtime.device,
            *runtime.command_pool,
            static_cast<std::uint32_t>(command_buffers.size()),
            command_buffers.data());
    }
    slots_.clear();
    configured_ = false;
}

SceneResidencyGpuPool::Slot& SceneResidencyGpuPool::checked_slot(
    const SceneResidencyGpuPoolLease& lease) {
    std::scoped_lock lock(mutex_);
    if (lease.owner_ != this
        || lease.generation_ == 0
        || lease.slot_index_ >= slots_.size()) {
        throw std::logic_error("scene residency GPU pool lease identity is invalid");
    }
    Slot& slot = slots_[lease.slot_index_];
    if (!slot.checked_out || slot.generation != lease.generation_) {
        throw std::logic_error("scene residency GPU pool lease is stale");
    }
    return slot;
}

// The retire rule of release_completed, applied to an abandoned slot: its
// command buffer is free once the timeline passes the value it was submitted
// for. A failed submit's value is passed by the next submit that signals.
bool SceneResidencyGpuPool::slot_free(
    renderer::device::GpuRuntimeContext& runtime,
    Slot& slot) {
    if (!slot.abandoned) {
        return !slot.checked_out;
    }
    if (slot.abandoned_signal_value != 0
        && !renderer::device::timeline_semaphore_reached(
            runtime,
            renderer::device::TimelineSemaphore{slot.abandoned_timeline},
            slot.abandoned_signal_value)) {
        return false;
    }
    slot.checked_out = false;
    slot.abandoned = false;
    slot.abandoned_timeline = VK_NULL_HANDLE;
    slot.abandoned_signal_value = 0;
    return true;
}

const SceneResidencyGpuPool::Slot& SceneResidencyGpuPool::checked_slot(
    const SceneResidencyGpuPoolLease& lease) const {
    return const_cast<SceneResidencyGpuPool*>(this)->checked_slot(lease);
}

}  // namespace renderer::scene_async
