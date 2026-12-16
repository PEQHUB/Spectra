#pragma once

#include <cstddef>
#include <cstdint>

#include <vulkan/vulkan.h>

// The Vulkan trace and the Streamline DXGI presenter run on different
// queues. Plan the final input poll just in time for each rendered frame,
// using retired Vulkan timestamps and observed CPU submission time. The
// presenter still calls Reflex sleep, including for the game's frame limit.
//
// The clock is QueryPerformanceCounter's, in nanoseconds; the trace's
// timestamps come to it through VK_KHR_calibrated_timestamps (or EXT).
// Without either, with Reflex's low latency off, or until enough frames
// were measured, frames are not delayed here. Render thread only; nothing
// throws.
namespace renderer::present::pacer {

// The game's ticks around this frame (Minecraft's game clock): those it ran
// before its wait, and those the next frame will run before its own.
struct Ticks {
    std::uint32_t this_frame = 0;
    std::uint32_t next_frame = 0;
};

// The pacer can plan the next frame: the clock is calibrated, enough frames
// were measured, and the last frame traced. Until then the presenter keeps
// the frame-latency waitable.
bool can_pace() noexcept;
// The frame's wait, after its ticks: returns at its wake time when `paced`.
void begin_frame(bool paced, Ticks ticks, bool generated) noexcept;
// After Reflex sleep and the last SDL poll, just before consuming mouse input.
void input_polled() noexcept;
// The frame's trace was submitted. Its command buffer's first and last
// timestamps (BOTTOM_OF_PIPE, frame/frame_gpu_timestamps.h) are in `pool`,
// with the pool's tick length and valid bits, and are the trace's once
// `retire` reaches `retire_value`.
void trace_submitted(VkQueryPool pool, std::uint32_t begin_query, std::uint32_t end_query,
    double period_ns, std::uint64_t valid_mask, VkSemaphore retire, std::uint64_t retire_value) noexcept;
// The frame's present returned.
void presented() noexcept;
// The presenter stops: the frames, the clock and the timer are forgotten.
void reset() noexcept;

// Counts since the last drain.
struct Stats {
    std::uint64_t paced = 0;          // frames that slept
    std::uint64_t sleep_ns_sum = 0;
    std::uint64_t sleep_ns_max = 0;
    std::uint64_t traces = 0;         // traces whose GPU times were read
    std::uint64_t queued_ns_sum = 0;  // from their submit to their GPU start
    std::uint64_t starved = 0;        // traces that began after the queue idled
    std::uint64_t idle_ns_sum = 0;    // their idle: the previous trace's end to their start
    std::uint64_t timer_failures = 0; // waits ended early: the timer could not be armed
};
Stats drain_stats() noexcept;

// Bench: one frame whose trace was timed, on the CPU's clock in nanoseconds:
// when it reached its wait, when it planned to wake (0: not planned) and
// woke, when its trace was submitted and its present returned, and its
// trace on the GPU; with its ticks and those it expected the next frame to
// run. Input is the end of the last poll. Generated describes recent real
// presents, including when Dynamic elects to generate no frames.
struct FrameRecord {
    std::int64_t arrive = 0;
    std::int64_t target = 0;
    std::int64_t wake = 0;
    std::int64_t submit = 0;
    std::int64_t present = 0;
    std::int64_t gpu_begin = 0;
    std::int64_t gpu_end = 0;
    std::uint32_t ticks = 0;
    std::uint32_t ticks_next = 0;
    std::int64_t input = 0;
    std::uint32_t generated = 0;
};
// Oldest first, at most `capacity`; the count written.
std::size_t drain_frames(FrameRecord* records, std::size_t capacity) noexcept;

}  // namespace renderer::present::pacer
