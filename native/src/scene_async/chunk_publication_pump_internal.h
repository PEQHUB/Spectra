#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include "scene_async/chunk_publication_pump.h"

namespace renderer::scene_async::chunk_publication_detail {
constexpr std::uint64_t kTightPublishWallBudgetMicros = 500;
constexpr std::uint64_t kModeratePublishWallBudgetMicros = 1'000;
constexpr std::uint64_t kNormalPublishWallBudgetMicros = 2'000;

inline std::uint64_t elapsed_micros(
    const std::chrono::steady_clock::time_point started) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started)
            .count());
}

inline bool should_log_count(const std::uint64_t count) {
    return count <= 4 || (count & (count - 1)) == 0;
}

inline bool budget_would_exceed(
    const std::uint64_t current,
    const std::uint64_t next,
    const std::uint64_t budget) {
    if (budget == 0 || next == 0) {
        return false;
    }
    if (current >= budget) {
        return true;
    }
    return next > budget - current;
}

inline std::size_t wall_limited_publish_window_size(
    const std::size_t configured,
    const std::uint64_t wall_budget_micros) {
    if (configured <= 1) {
        return configured;
    }
    if (wall_budget_micros <= kTightPublishWallBudgetMicros) {
        return 1;
    }
    if (wall_budget_micros <= kModeratePublishWallBudgetMicros) {
        return std::min<std::size_t>(configured, 2);
    }
    if (wall_budget_micros <= kNormalPublishWallBudgetMicros) {
        return std::min<std::size_t>(configured, 4);
    }
    return configured;
}

inline void require_pump(const ChunkPublicationPump& pump) {
    if (pump.palette_lane == nullptr
        || pump.residency_lane == nullptr
        || pump.proxy_store == nullptr
        || pump.budgets == nullptr
        || pump.mark_device_blocked == nullptr
        || pump.require_device_ready == nullptr
        || pump.log_line == nullptr
        || pump.log_hitch == nullptr
        || pump.section_authority == nullptr
        || pump.destroy_proxy_slot == nullptr) {
        throw std::logic_error("chunk publication pump is not fully configured");
    }
}

inline void log_line(const ChunkPublicationPump& pump, const std::string& text) {
    pump.log_line(pump.callback_user, text);
}

inline void log_hitch(
    const ChunkPublicationPump& pump,
    const std::string_view stage,
    const std::uint64_t elapsed,
    const std::string_view detail) {
    pump.log_hitch(pump.callback_user, stage, elapsed, detail);
}

class ScopedPublishPerf {
public:
    ScopedPublishPerf(
        ChunkPublicationPump& pump,
        std::string_view stage)
        : pump_(pump),
          stage_(stage),
          started_(std::chrono::steady_clock::now()) {}

    void set_detail(std::string detail) {
        detail_ = std::move(detail);
    }

    ~ScopedPublishPerf() noexcept {
        try {
            const std::uint64_t elapsed = elapsed_micros(started_);
            log_hitch(pump_, stage_, elapsed, detail_);
        } catch (...) {
        }
    }

private:
    ChunkPublicationPump& pump_;
    std::string_view stage_;
    std::chrono::steady_clock::time_point started_;
    std::string detail_ = "ready=unknown";
};
}  // namespace renderer::scene_async::chunk_publication_detail
