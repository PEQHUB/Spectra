#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace renderer::scene {
struct CommittedSceneGeneration;
}

namespace renderer::frame {

inline constexpr std::size_t k_section_visible_wait_capacity = 131'072;
inline constexpr std::size_t k_section_visible_sample_capacity = 65'536;

// Microseconds from a section's latest accepted packet to the queue submit of
// the first frame whose TLAS holds that section's BLAS. Only sections still
// waiting are tracked, and a frame looks only at waits that became
// trace-ready, so no step walks the resident sections.
class SectionVisibleLatency {
public:
    using Clock = std::chrono::steady_clock;

    // A section whose latest packet a submitted frame first traced: its
    // dimension (the packets' FNV-1a 64 of its name), its coordinates, and
    // when that packet came (submitTerrainPacket).
    struct Visible {
        std::uint64_t dimension_hash = 0;
        std::int32_t x = 0;
        std::int32_t y = 0;
        std::int32_t z = 0;
        Clock::time_point received{};
    };

    // An accepted packet restarts the section's wait.
    void received(
        std::string_view identity_key,
        std::uint64_t sequence_id,
        Clock::time_point when,
        std::uint64_t dimension_hash,
        std::int32_t x,
        std::int32_t y,
        std::int32_t z) noexcept;
    // A removed section stops waiting.
    void removed(std::string_view identity_key) noexcept;
    // A world change ends every wait.
    void clear() noexcept;
    // A just-published committed generation: each changed record that traces
    // a waiting section's packet, or a newer one, makes that wait trace-ready
    // at this generation.
    void published(const renderer::scene::CommittedSceneGeneration& committed) noexcept;
    // A frame traced from this committed generation, with every trace-ready
    // section in its TLAS, was queue-submitted at `when`.
    void frame_submitted(
        std::uint64_t world_generation,
        std::uint64_t scene_generation,
        Clock::time_point when) noexcept;
    // Samples since the last drain, oldest first.
    std::vector<std::uint64_t> drain() noexcept;
    // Sections that became visible since the last call, oldest first.
    std::vector<Visible> drain_visible() noexcept;

private:
    struct Wait {
        std::uint64_t sequence_id = 0;
        Clock::time_point received{};
        bool trace_ready = false;
        std::uint64_t trace_ready_generation = 0;
        std::uint64_t dimension_hash = 0;
        std::int32_t x = 0;
        std::int32_t y = 0;
        std::int32_t z = 0;
    };

    struct TraceReady {
        std::uint64_t world_generation = 0;
        std::uint64_t scene_generation = 0;
        std::uint64_t identity = 0;
    };

    std::mutex mutex_;
    std::unordered_map<std::uint64_t, Wait> waiting_;
    // Ascending generation: publications are serialized and never go back.
    std::deque<TraceReady> trace_ready_;
    std::deque<std::uint64_t> samples_;
    std::deque<Visible> visible_;
};

}  // namespace renderer::frame
