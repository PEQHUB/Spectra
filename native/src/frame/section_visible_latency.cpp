#include "section_visible_latency.h"

#include <functional>
#include <string>
#include <utility>

#include "../scene/committed_scene_generation.h"
#include "../scene/section_trace_readiness.h"

namespace renderer::frame {
namespace {

std::uint64_t identity_hash(std::string_view identity_key) noexcept {
    return static_cast<std::uint64_t>(std::hash<std::string_view>{}(identity_key));
}

}  // namespace

void SectionVisibleLatency::received(
    std::string_view identity_key,
    std::uint64_t sequence_id,
    Clock::time_point when,
    std::uint64_t dimension_hash,
    std::int32_t x,
    std::int32_t y,
    std::int32_t z) noexcept {
    if (identity_key.empty()) {
        return;
    }
    const std::uint64_t identity = identity_hash(identity_key);
    const Wait wait{sequence_id, when, false, 0, dimension_hash, x, y, z};
    try {
        const std::scoped_lock lock(mutex_);
        const auto found = waiting_.find(identity);
        if (found != waiting_.end()) {
            found->second = wait;
        } else if (waiting_.size() < k_section_visible_wait_capacity) {
            waiting_.emplace(identity, wait);
        }
    } catch (...) {
    }
}

void SectionVisibleLatency::removed(std::string_view identity_key) noexcept {
    const std::uint64_t identity = identity_hash(identity_key);
    try {
        const std::scoped_lock lock(mutex_);
        waiting_.erase(identity);
    } catch (...) {
    }
}

void SectionVisibleLatency::clear() noexcept {
    try {
        const std::scoped_lock lock(mutex_);
        waiting_.clear();
        trace_ready_.clear();
        visible_.clear();
    } catch (...) {
    }
}

void SectionVisibleLatency::published(
    const renderer::scene::CommittedSceneGeneration& committed) noexcept {
    try {
        {
            const std::scoped_lock lock(mutex_);
            if (waiting_.empty()) {
                return;
            }
        }
        // Hash outside the lock. Only records the frame selection may trace
        // can end a wait: the selection takes every trace-ready slot.
        std::vector<std::pair<std::uint64_t, std::uint64_t>> traced;
        traced.reserve(committed.copied_slot_indices.size());
        for (const std::size_t index : committed.copied_slot_indices) {
            const renderer::scene::NativeSectionProxySlot& slot = committed.active_slots[index];
            if (slot.palette_identity_key.empty()
                || !renderer::scene::section_proxy_trace_resources_ready(slot)) {
                continue;
            }
            traced.emplace_back(identity_hash(slot.palette_identity_key), slot.palette_sequence_id);
        }
        if (traced.empty()) {
            return;
        }
        const std::scoped_lock lock(mutex_);
        for (const auto& [identity, sequence_id] : traced) {
            const auto found = waiting_.find(identity);
            if (found == waiting_.end()
                || found->second.trace_ready
                || sequence_id < found->second.sequence_id) {
                continue;
            }
            found->second.trace_ready = true;
            found->second.trace_ready_generation = committed.scene_generation;
            if (trace_ready_.size() >= k_section_visible_wait_capacity) {
                trace_ready_.pop_front();
            }
            trace_ready_.push_back(TraceReady{
                committed.world_generation,
                committed.scene_generation,
                identity});
        }
    } catch (...) {
    }
}

void SectionVisibleLatency::frame_submitted(
    std::uint64_t world_generation,
    std::uint64_t scene_generation,
    Clock::time_point when) noexcept {
    try {
        const std::scoped_lock lock(mutex_);
        while (!trace_ready_.empty()) {
            const TraceReady ready = trace_ready_.front();
            if (ready.world_generation == world_generation
                && ready.scene_generation > scene_generation) {
                break;
            }
            trace_ready_.pop_front();
            if (ready.world_generation != world_generation) {
                continue;
            }
            const auto found = waiting_.find(ready.identity);
            if (found == waiting_.end()
                || !found->second.trace_ready
                || found->second.trace_ready_generation != ready.scene_generation) {
                continue;
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                when - found->second.received).count();
            if (samples_.size() >= k_section_visible_sample_capacity) {
                samples_.pop_front();
            }
            samples_.push_back(elapsed > 0 ? static_cast<std::uint64_t>(elapsed) : 0);
            if (visible_.size() >= k_section_visible_sample_capacity) {
                visible_.pop_front();
            }
            const Wait& wait = found->second;
            visible_.push_back(Visible{wait.dimension_hash, wait.x, wait.y, wait.z, wait.received});
            waiting_.erase(found);
        }
    } catch (...) {
    }
}

std::vector<SectionVisibleLatency::Visible> SectionVisibleLatency::drain_visible() noexcept {
    std::vector<Visible> visible;
    try {
        const std::scoped_lock lock(mutex_);
        visible.assign(visible_.begin(), visible_.end());
        visible_.clear();
    } catch (...) {
        visible.clear();
    }
    return visible;
}

std::vector<std::uint64_t> SectionVisibleLatency::drain() noexcept {
    std::vector<std::uint64_t> samples;
    try {
        const std::scoped_lock lock(mutex_);
        samples.assign(samples_.begin(), samples_.end());
        samples_.clear();
    } catch (...) {
        samples.clear();
    }
    return samples;
}

}  // namespace renderer::frame
