#include "world_rt_frame_resources.h"

#include <cassert>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::frame {
namespace {

bool world_rt_image_matches(
    const WorldRtImageResource& image,
    std::uint32_t width,
    std::uint32_t height) {
    return image.image != VK_NULL_HANDLE
        && image.memory != VK_NULL_HANDLE
        && image.view != VK_NULL_HANDLE
        && image.width == width
        && image.height == height;
}

bool world_rt_present_trace_resource_shape_matches(
    const WorldRtPresentTraceResources& resources,
    const WorldRtFrameResourceShape& shape) {
    const WorldRtFrameResources& frame = resources.frame;
    for (const WorldRtImageResource* image : world_rt_frame_images(frame)) {
        if (!world_rt_image_matches(*image, shape.width, shape.height)) {
            return false;
        }
    }
    // Ray Reconstruction's output exists exactly when the shape has an O.
    const bool output_matches = shape.output_width > 0 && shape.output_height > 0
        ? world_rt_image_matches(frame.rr_output, shape.output_width, shape.output_height)
        : frame.rr_output.image == VK_NULL_HANDLE;
    return output_matches
        && frame.radiance.format == VK_FORMAT_R32G32B32A32_SFLOAT
        && frame.camera_history.buffer != VK_NULL_HANDLE
        && frame.camera_history.memory != VK_NULL_HANDLE
        && frame.camera_history.size >= shape.camera_history_size;
}

WorldRtFrameResourceToken token_for_slot(
    const WorldRtFrameResourcePool& pool,
    std::size_t slot_index) {
    if (slot_index >= pool.slots.size()) {
        return {};
    }
    return WorldRtFrameResourceToken{
        static_cast<std::uint32_t>(slot_index),
        pool.slots[slot_index].generation,
        true,
        reinterpret_cast<std::uintptr_t>(&pool)};
}

bool tokens_match(
    const WorldRtFrameResourceToken& a,
    const WorldRtFrameResourceToken& b) {
    return a.valid
        && b.valid
        && a.owner_identity == b.owner_identity
        && a.slot_index == b.slot_index
        && a.slot_generation == b.slot_generation;
}

void advance_slot_generation(
    WorldRtFrameResourcePoolSlot& slot,
    const char* where) {
    if (slot.generation == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error(
            std::string(where) + " exhausted frame-resource slot generations");
    }
    ++slot.generation;
}

WorldRtFrameResourcePoolSlot& checked_pool_slot(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token,
    const char* where) {
    if (!token.valid
        || token.owner_identity != reinterpret_cast<std::uintptr_t>(&pool)
        || token.slot_index >= pool.slots.size()) {
        throw std::runtime_error(std::string(where) + " has invalid frame-resource token");
    }
    WorldRtFrameResourcePoolSlot& slot = pool.slots[token.slot_index];
    if (slot.generation != token.slot_generation) {
        throw std::runtime_error(std::string(where) + " has stale frame-resource token");
    }
    return slot;
}

const WorldRtFrameResourcePoolSlot* matching_pool_slot(
    const WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token) {
    if (!token.valid
        || token.owner_identity != reinterpret_cast<std::uintptr_t>(&pool)
        || token.slot_index >= pool.slots.size()) {
        return nullptr;
    }
    const WorldRtFrameResourcePoolSlot& slot = pool.slots[token.slot_index];
    if (slot.generation != token.slot_generation) {
        return nullptr;
    }
    return &slot;
}

}  // namespace

WorldRtFrameResourceLease::WorldRtFrameResourceLease(
    WorldRtFrameResourcePool& owner,
    WorldRtFrameResourceToken token) noexcept
    : owner_(&owner), token_(token), state_(State::checked_out) {}

WorldRtFrameResourceLease::WorldRtFrameResourceLease(
    WorldRtFrameResourceLease&& other) noexcept
    : owner_(other.owner_),
      token_(other.token_),
      state_(other.state_) {
    other.clear();
}

WorldRtFrameResourceLease& WorldRtFrameResourceLease::operator=(
    WorldRtFrameResourceLease&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    assert(!valid() && "overwriting a live WORLD frame-resource lease");
    owner_ = other.owner_;
    token_ = other.token_;
    state_ = other.state_;
    other.clear();
    return *this;
}

WorldRtFrameResourceLease::~WorldRtFrameResourceLease() {
    assert(!valid() && "WORLD frame-resource lease escaped without adopt or release");
}

bool WorldRtFrameResourceLease::valid() const noexcept {
    return owner_ != nullptr && token_.valid && state_ != State::invalid;
}

bool WorldRtFrameResourceLease::checked_out() const noexcept {
    return valid() && state_ == State::checked_out;
}

bool WorldRtFrameResourceLease::adopted() const noexcept {
    return valid() && state_ == State::adopted;
}

WorldRtFrameResources& WorldRtFrameResourceLease::resources() {
    if (!checked_out()) {
        throw std::runtime_error("WORLD frame-resource lease is not checked out");
    }
    WorldRtFrameResourcePoolSlot& slot =
        checked_pool_slot(*owner_, token_, "WorldRtFrameResourceLease::resources");
    if (!slot.checked_out) {
        throw std::runtime_error("WORLD frame-resource lease slot is not checked out");
    }
    return slot.checked_out_resources;
}

const WorldRtFrameResources& WorldRtFrameResourceLease::resources() const {
    if (!checked_out()) {
        throw std::runtime_error("WORLD frame-resource lease is not checked out");
    }
    const WorldRtFrameResourcePoolSlot* slot = matching_pool_slot(*owner_, token_);
    if (slot == nullptr || !slot->checked_out) {
        throw std::runtime_error("WORLD frame-resource lease slot is not checked out");
    }
    return slot->checked_out_resources;
}

const WorldRtFrameResourceToken& WorldRtFrameResourceLease::token() const noexcept {
    return token_;
}

WorldRtDescriptorCache* WorldRtFrameResourceLease::descriptor_cache() const noexcept {
    if (!checked_out() || token_.slot_index >= owner_->slots.size()) {
        return nullptr;
    }
    WorldRtFrameResourcePoolSlot& slot = owner_->slots[token_.slot_index];
    if (!slot.checked_out || slot.generation != token_.slot_generation) {
        return nullptr;
    }
    return &slot.descriptor_cache;
}

void WorldRtFrameResourceLease::clear() noexcept {
    owner_ = nullptr;
    token_ = {};
    state_ = State::invalid;
}

void destroy_world_rt_frame_resource_pool(
    renderer::device::GpuRuntimeContext& context,
    WorldRtFrameResourcePool& pool) {
    for (WorldRtFrameResourcePoolSlot& slot : pool.slots) {
        destroy_world_rt_frame_resources(context, slot.checked_out_resources);
        destroy_world_rt_present_trace_resources(context, slot.resources);
        destroy_world_rt_descriptor_cache(slot.descriptor_cache, context.device);
        slot.checked_out = false;
    }
    pool = {};
}

bool reusable_world_rt_present_trace_resources(
    const WorldRtPresentTraceResources& resources,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value) {
    return world_rt_present_trace_resource_reuse_state(
        resources,
        shape,
        completed_frame_retire_signal_value)
        == WorldRtPresentTraceResourceReuseState::kReusable;
}

WorldRtPresentTraceResourceReuseState world_rt_present_trace_resource_reuse_state(
    const WorldRtPresentTraceResources& resources,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value) {
    if (!resources.active) {
        return WorldRtPresentTraceResourceReuseState::kUnavailable;
    }
    if (resources.last_submitted_frame_retire_signal_value > completed_frame_retire_signal_value) {
        return WorldRtPresentTraceResourceReuseState::kInFlight;
    }
    if (!world_rt_present_trace_resource_shape_matches(resources, shape)) {
        return WorldRtPresentTraceResourceReuseState::kUnavailable;
    }
    return WorldRtPresentTraceResourceReuseState::kReusable;
}

WorldRtFrameResourcePoolAcquireResult acquire_world_rt_frame_resource_pool_slot(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value,
    std::size_t max_slots) {
    if (max_slots == 0) {
        throw std::invalid_argument("WORLD frame-resource pool has zero capacity");
    }

    auto checkout_existing = [&pool](std::size_t index) {
        WorldRtFrameResourcePoolAcquireResult result{};
        WorldRtFrameResourcePoolSlot& slot = pool.slots[index];
        slot.checked_out = true;
        slot.checked_out_resources =
            take_world_rt_present_trace_resources(slot.resources);
        result.lease = WorldRtFrameResourceLease(
            pool,
            token_for_slot(pool, index));
        result.reused = true;
        return result;
    };

    for (std::size_t i = 0; i < pool.slots.size(); ++i) {
        WorldRtFrameResourcePoolSlot& slot = pool.slots[i];
        if (slot.checked_out) {
            continue;
        }
        if (world_rt_present_trace_resource_reuse_state(
                slot.resources,
                shape,
                completed_frame_retire_signal_value)
            == WorldRtPresentTraceResourceReuseState::kReusable) {
            return checkout_existing(i);
        }
    }

    for (std::size_t i = 0; i < pool.slots.size(); ++i) {
        WorldRtFrameResourcePoolSlot& slot = pool.slots[i];
        if (!slot.checked_out && !slot.resources.active) {
            slot.checked_out = true;
            WorldRtFrameResourcePoolAcquireResult result{};
            result.lease = WorldRtFrameResourceLease(
                pool,
                token_for_slot(pool, i));
            result.create_required = true;
            return result;
        }
    }

    for (std::size_t i = 0; i < pool.slots.size(); ++i) {
        WorldRtFrameResourcePoolSlot& slot = pool.slots[i];
        if (slot.checked_out || !slot.resources.active) {
            continue;
        }
        if (world_rt_present_trace_resource_reuse_state(
                slot.resources,
                shape,
                completed_frame_retire_signal_value)
            != WorldRtPresentTraceResourceReuseState::kUnavailable) {
            continue;
        }

        WorldRtFrameResourcePoolAcquireResult result{};
        advance_slot_generation(slot, "acquire_world_rt_frame_resource_pool_slot");
        result.retired_replaced_resources = std::exchange(slot.resources, {});
        clear_world_rt_descriptor_cache_key(slot.descriptor_cache);
        slot.checked_out = true;
        const WorldRtFrameResourceToken token = token_for_slot(pool, i);
        result.lease = WorldRtFrameResourceLease(pool, token);
        result.create_required = true;
        result.recreated_retired = true;
        if (tokens_match(pool.last_successful, WorldRtFrameResourceToken{
                static_cast<std::uint32_t>(i),
                token.slot_generation - 1,
                true,
                reinterpret_cast<std::uintptr_t>(&pool)})) {
            pool.last_successful = {};
        }
        return result;
    }

    if (pool.slots.size() < max_slots) {
        pool.slots.push_back(WorldRtFrameResourcePoolSlot{});
        WorldRtFrameResourcePoolSlot& slot = pool.slots.back();
        slot.checked_out = true;
        WorldRtFrameResourcePoolAcquireResult result{};
        result.lease = WorldRtFrameResourceLease(
            pool,
            token_for_slot(pool, pool.slots.size() - 1));
        result.create_required = true;
        return result;
    }

    WorldRtFrameResourcePoolAcquireResult result{};
    result.pool_exhausted_in_flight = true;
    return result;
}

std::size_t reusable_world_rt_frame_resource_pool_slot_count(
    const WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value) {
    std::size_t count = 0;
    for (const WorldRtFrameResourcePoolSlot& slot : pool.slots) {
        if (slot.checked_out) {
            continue;
        }
        if (world_rt_present_trace_resource_reuse_state(
                slot.resources,
                shape,
                completed_frame_retire_signal_value)
            == WorldRtPresentTraceResourceReuseState::kReusable) {
            ++count;
        }
    }
    return count;
}

WorldRtFrameResourcePoolAcquireResult reserve_world_rt_frame_resource_pool_prewarm_slot(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceShape& shape,
    std::uint64_t completed_frame_retire_signal_value,
    std::size_t max_slots) {
    if (max_slots == 0) {
        throw std::invalid_argument("WORLD frame-resource pool has zero capacity");
    }
    if (reusable_world_rt_frame_resource_pool_slot_count(
            pool,
            shape,
            completed_frame_retire_signal_value)
        >= max_slots) {
        return {};
    }

    for (std::size_t i = 0; i < pool.slots.size(); ++i) {
        WorldRtFrameResourcePoolSlot& slot = pool.slots[i];
        if (!slot.checked_out && !slot.resources.active) {
            slot.checked_out = true;
            WorldRtFrameResourcePoolAcquireResult result{};
            result.lease = WorldRtFrameResourceLease(
                pool,
                token_for_slot(pool, i));
            result.create_required = true;
            return result;
        }
    }

    bool blocked_by_in_flight = false;
    for (std::size_t i = 0; i < pool.slots.size(); ++i) {
        WorldRtFrameResourcePoolSlot& slot = pool.slots[i];
        if (slot.checked_out || !slot.resources.active) {
            continue;
        }
        const WorldRtPresentTraceResourceReuseState state =
            world_rt_present_trace_resource_reuse_state(
                slot.resources,
                shape,
                completed_frame_retire_signal_value);
        if (state == WorldRtPresentTraceResourceReuseState::kReusable) {
            continue;
        }
        if (state == WorldRtPresentTraceResourceReuseState::kInFlight) {
            if (pool.slots.size() >= max_slots) {
                blocked_by_in_flight = true;
            }
            continue;
        }

        WorldRtFrameResourcePoolAcquireResult result{};
        advance_slot_generation(
            slot,
            "reserve_world_rt_frame_resource_pool_prewarm_slot");
        result.retired_replaced_resources = std::exchange(slot.resources, {});
        clear_world_rt_descriptor_cache_key(slot.descriptor_cache);
        slot.checked_out = true;
        const WorldRtFrameResourceToken token = token_for_slot(pool, i);
        result.lease = WorldRtFrameResourceLease(pool, token);
        result.create_required = true;
        result.recreated_retired = true;
        if (tokens_match(pool.last_successful, WorldRtFrameResourceToken{
                static_cast<std::uint32_t>(i),
                token.slot_generation - 1,
                true,
                reinterpret_cast<std::uintptr_t>(&pool)})) {
            pool.last_successful = {};
        }
        return result;
    }

    if (pool.slots.size() < max_slots) {
        pool.slots.push_back(WorldRtFrameResourcePoolSlot{});
        WorldRtFrameResourcePoolSlot& slot = pool.slots.back();
        slot.checked_out = true;
        WorldRtFrameResourcePoolAcquireResult result{};
        result.lease = WorldRtFrameResourceLease(
            pool,
            token_for_slot(pool, pool.slots.size() - 1));
        result.create_required = true;
        return result;
    }

    if (blocked_by_in_flight) {
        WorldRtFrameResourcePoolAcquireResult result{};
        result.pool_exhausted_in_flight = true;
        return result;
    }

    return {};
}

WorldRtFrameResourceToken adopt_world_rt_frame_resources(
    WorldRtFrameResourceLease& lease) {
    if (!lease.valid()) {
        throw std::runtime_error("adopt_world_rt_frame_resources has invalid lease");
    }
    WorldRtFrameResourcePool& pool = *lease.owner_;
    const WorldRtFrameResourceToken token = lease.token_;
    WorldRtFrameResourcePoolSlot& slot =
        checked_pool_slot(pool, token, "adopt_world_rt_frame_resources");
    if (!slot.checked_out) {
        throw std::runtime_error("adopt_world_rt_frame_resources slot is not checked out");
    }
    adopt_world_rt_frame_resources(slot.resources, slot.checked_out_resources);
    slot.checked_out = false;
    lease.state_ = WorldRtFrameResourceLease::State::adopted;
    return token;
}

WorldRtFrameResourceToken release_adopted_world_rt_frame_resource_token(
    WorldRtFrameResourceLease& lease) {
    if (!lease.adopted()) {
        throw std::runtime_error(
            "release_adopted_world_rt_frame_resource_token has no adopted lease");
    }
    const WorldRtFrameResourceToken token = lease.token_;
    lease.clear();
    return token;
}

void mark_world_rt_frame_resources_submitted(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token,
    std::uint64_t frame_retire_signal_value) {
    WorldRtFrameResourcePoolSlot& slot =
        checked_pool_slot(pool, token, "mark_world_rt_frame_resources_submitted");
    if (slot.checked_out || !slot.resources.active) {
        throw std::runtime_error("mark_world_rt_frame_resources_submitted slot is not adopted");
    }
    mark_world_rt_present_trace_resources_submitted(
        slot.resources,
        frame_retire_signal_value);
    pool.last_successful = token;
}

static WorldRtPresentTraceResources release_world_rt_frame_resources_after_record_failure_impl(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token) {
    WorldRtPresentTraceResources abandoned{};
    if (!token.valid
        || token.owner_identity != reinterpret_cast<std::uintptr_t>(&pool)
        || token.slot_index >= pool.slots.size()) {
        return abandoned;
    }
    WorldRtFrameResourcePoolSlot& slot = pool.slots[token.slot_index];
    if (slot.generation != token.slot_generation) {
        return abandoned;
    }
    if (slot.checked_out) {
        advance_slot_generation(
            slot,
            "release_world_rt_frame_resources_after_record_failure");
        slot.checked_out = false;
        slot.checked_out_resources = {};
        slot.resources = {};
        clear_world_rt_descriptor_cache_key(slot.descriptor_cache);
    } else if (slot.resources.active && slot.resources.last_submitted_frame_retire_signal_value == 0) {
        advance_slot_generation(
            slot,
            "release_world_rt_frame_resources_after_record_failure");
        abandoned = std::exchange(slot.resources, {});
        clear_world_rt_descriptor_cache_key(slot.descriptor_cache);
    }
    if (tokens_match(pool.last_successful, token)) {
        pool.last_successful = {};
    }
    return abandoned;
}

WorldRtPresentTraceResources release_world_rt_frame_resources_after_record_failure(
    WorldRtFrameResourceLease& lease) {
    if (!lease.valid()) {
        return {};
    }
    WorldRtFrameResourcePool& pool = *lease.owner_;
    const WorldRtFrameResourceToken token = lease.token_;
    WorldRtPresentTraceResources abandoned =
        release_world_rt_frame_resources_after_record_failure_impl(pool, token);
    lease.clear();
    return abandoned;
}

WorldRtPresentTraceResources release_world_rt_frame_resources_after_record_failure(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& adopted_token) {
    return release_world_rt_frame_resources_after_record_failure_impl(
        pool,
        adopted_token);
}

void release_and_destroy_world_rt_frame_resources_after_record_failure(
    renderer::device::GpuRuntimeContext& context,
    WorldRtFrameResourceLease& lease) {
    if (!lease.valid()) {
        return;
    }
    if (lease.checked_out()) {
        destroy_world_rt_frame_resources(context, lease.resources());
    }
    WorldRtPresentTraceResources abandoned =
        release_world_rt_frame_resources_after_record_failure(lease);
    if (abandoned.active) {
        destroy_world_rt_present_trace_resources(context, abandoned);
    }
}

const WorldRtPresentTraceResources* adopted_world_rt_frame_resources(
    const WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token) {
    const WorldRtFrameResourcePoolSlot* slot = matching_pool_slot(pool, token);
    if (slot == nullptr || slot->checked_out || !slot->resources.active) {
        return nullptr;
    }
    return &slot->resources;
}

WorldRtDescriptorCache* world_rt_frame_resource_pool_descriptor_cache(
    WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token) {
    if (!token.valid
        || token.owner_identity != reinterpret_cast<std::uintptr_t>(&pool)
        || token.slot_index >= pool.slots.size()) {
        return nullptr;
    }
    WorldRtFrameResourcePoolSlot& slot = pool.slots[token.slot_index];
    if (slot.generation != token.slot_generation) {
        return nullptr;
    }
    return &slot.descriptor_cache;
}

const WorldRtDescriptorCache* world_rt_frame_resource_pool_descriptor_cache(
    const WorldRtFrameResourcePool& pool,
    const WorldRtFrameResourceToken& token) {
    if (!token.valid
        || token.owner_identity != reinterpret_cast<std::uintptr_t>(&pool)
        || token.slot_index >= pool.slots.size()) {
        return nullptr;
    }
    const WorldRtFrameResourcePoolSlot& slot = pool.slots[token.slot_index];
    if (slot.generation != token.slot_generation) {
        return nullptr;
    }
    return &slot.descriptor_cache;
}

const WorldRtPresentTraceResources* last_successful_world_rt_present_trace_resources(
    const WorldRtFrameResourcePool& pool) {
    const WorldRtFrameResourcePoolSlot* slot =
        matching_pool_slot(pool, pool.last_successful);
    if (slot == nullptr || slot->checked_out || !slot->resources.active) {
        return nullptr;
    }
    return &slot->resources;
}

}  // namespace renderer::frame
