#include "frame_pacer.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "../device/shared_device.h"

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace renderer::present::pacer {
namespace {

// Conservative lead until there are enough back-to-back traces.
constexpr std::int64_t kMarginNs = 250'000;
// Shorter waits are not worth a sleep; longer ones are a misjudged frame.
constexpr std::int64_t kMinSleepNs = 50'000;
constexpr std::int64_t kMaxSleepNs = 25'000'000;
// A gap this long before a trace means its queue ran dry.
constexpr std::int64_t kStarvedNs = 100'000;
// GPU and CPU clocks drift apart by parts per million: calibrate often.
constexpr std::int64_t kCalibrationNs = 250'000'000;
// The waitable timer sleeps only stretches longer than this.
constexpr std::int64_t kTimerMinNs = 200'000;

// The last few samples of one duration, for bounds that follow a change
// within a few frames and ignore a single outlier.
struct Recent {
    static constexpr std::size_t kSize = 8;
    std::array<std::int64_t, kSize> values{};
    std::size_t count = 0;
    std::size_t next = 0;

    void add(std::int64_t value) {
        values[next] = value;
        next = (next + 1) % kSize;
        count = std::min(count + 1, kSize);
    }
    // The second smallest, or the smallest of fewer than four.
    std::int64_t low() const { return nth(count < 4 ? 0 : 1); }
    // The second largest, or the largest of fewer than four.
    std::int64_t high() const { return nth(count < 4 ? count - 1 : count - 2); }

private:
    std::int64_t nth(std::size_t k) const {
        std::array<std::int64_t, kSize> sorted = values;
        const auto end = sorted.begin() + static_cast<std::ptrdiff_t>(count);
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(k), end);
        return sorted[k];
    }
};

// One frame of the loop, on the CPU's clock; 0 is unknown.
struct Frame {
    std::int64_t arrive = 0;     // it reached its wait
    std::int64_t target = 0;     // the wake it planned
    std::int64_t wake = 0;       // its wait ended
    std::int64_t submit = 0;     // its trace was submitted
    std::int64_t present = 0;    // its present returned
    std::int64_t gpu_begin = 0;  // its trace on the GPU
    std::int64_t gpu_end = 0;
    // Where the trace's timestamps are until both are read, and the retire
    // value from which they are its own: before the frame that reuses the
    // slot runs its reset, the slot still holds the earlier trace's.
    VkQueryPool pool = VK_NULL_HANDLE;
    std::uint32_t begin_query = 0;
    std::uint32_t end_query = 0;
    double period_ns = 0.0;
    std::uint64_t valid_mask = 0;
    VkSemaphore retire = VK_NULL_HANDLE;
    std::uint64_t retire_value = 0;
    Ticks ticks;
    std::int64_t input = 0;
    std::uint32_t generated = 0;
};

struct Pacer {
    std::uint64_t qpc_hz = 0;
    // The calibrated-timestamps clock (init_clock).
    bool clock_tried = false;
    bool clock_ready = false;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetCalibratedTimestampsKHR calibrate = nullptr;
    std::uint64_t gpu_at = 0;      // the device's ticks ...
    std::int64_t cpu_at = 0;       // ... and the CPU's nanoseconds at the same instant
    std::int64_t calibrated_at = 0;
    // Frames begun so far; frame n is frames[n % size].
    std::uint64_t count = 0;
    std::array<Frame, 16> frames{};
    Recent gpu;         // a trace on the GPU
    Recent between;     // work separating traces already in the queue
    std::uint64_t last_between = 0;
    Recent to_submit;   // the wake to the trace's submit
    Recent to_present;  // the trace's submit to the present's return
    // The present's return to the next frame's wait, without and with ticks.
    std::array<Recent, 2> before_wait{};
    HANDLE timer = nullptr;
    std::int64_t timer_late_ns = 0;
    std::int64_t spin_ns = 300'000;
    Stats stats;
    // Timed frames for the bench, a ring.
    std::array<FrameRecord, 4096> records{};
    std::size_t record_count = 0;
    std::size_t record_next = 0;
};

Pacer g;

Frame& frame_at(std::uint64_t n) { return g.frames[n % g.frames.size()]; }

std::int64_t to_ns(std::uint64_t qpc) {
    const std::uint64_t hz = g.qpc_hz;
    return static_cast<std::int64_t>((qpc / hz) * 1'000'000'000ull + (qpc % hz) * 1'000'000'000ull / hz);
}

std::int64_t now_ns() {
    if (g.qpc_hz == 0) {
        LARGE_INTEGER hz{};
        QueryPerformanceFrequency(&hz);
        g.qpc_hz = static_cast<std::uint64_t>(hz.QuadPart);
    }
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    return to_ns(static_cast<std::uint64_t>(now.QuadPart));
}

// The shared device's calibrated timestamps, with the device and
// QueryPerformanceCounter time domains (VK_KHR_calibrated_timestamps).
bool init_clock() {
    if (g.clock_tried) return g.clock_ready;
    g.clock_tried = true;
    try {
        const device::SharedDeviceRecord shared = device::shared_device_record();
        if (shared.instance == VK_NULL_HANDLE || shared.physical_device == VK_NULL_HANDLE
            || shared.device == VK_NULL_HANDLE
            || shared.calibrated_timestamps == device::CalibratedTimestamps::none) {
            return false;
        }
        const bool khr = shared.calibrated_timestamps == device::CalibratedTimestamps::khr;
        const auto domains = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
            vkGetInstanceProcAddr(shared.instance, khr ? "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR"
                                                       : "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"));
        const auto calibrate = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
            vkGetDeviceProcAddr(shared.device, khr ? "vkGetCalibratedTimestampsKHR" : "vkGetCalibratedTimestampsEXT"));
        std::uint32_t count = 0;
        if (domains == nullptr || calibrate == nullptr
            || domains(shared.physical_device, &count, nullptr) != VK_SUCCESS || count == 0) {
            return false;
        }
        std::vector<VkTimeDomainKHR> supported(count);
        if (domains(shared.physical_device, &count, supported.data()) != VK_SUCCESS) return false;
        supported.resize(count);
        const auto has = [&supported](VkTimeDomainKHR domain) {
            return std::find(supported.begin(), supported.end(), domain) != supported.end();
        };
        if (!has(VK_TIME_DOMAIN_DEVICE_KHR) || !has(VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR)) return false;
        // A high-resolution waitable timer sleeps all but the last stretch of
        // a frame's wait; without one, frames are not delayed here.
        g.timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (g.timer == nullptr) return false;
        g.device = shared.device;
        g.calibrate = calibrate;
        g.clock_ready = true;
        return true;
    } catch (...) {
        return false;
    }
}

bool calibrate(std::int64_t now) {
    if (g.calibrated_at != 0 && now - g.calibrated_at < kCalibrationNs) return true;
    std::array<VkCalibratedTimestampInfoKHR, 2> infos{};
    infos[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
    infos[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[1].timeDomain = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;
    std::array<std::uint64_t, 2> stamps{};
    std::uint64_t deviation = 0;
    if (g.calibrate(g.device, 2, infos.data(), stamps.data(), &deviation) != VK_SUCCESS) {
        return g.calibrated_at != 0;
    }
    g.gpu_at = stamps[0];
    g.cpu_at = to_ns(stamps[1]);
    g.calibrated_at = now;
    return true;
}

// A device timestamp on the CPU's clock: its distance from the calibration
// in ticks of valid_mask's width, signed, times the tick length.
std::int64_t cpu_time(std::uint64_t ticks, const Frame& frame) {
    const std::uint64_t delta = (ticks - g.gpu_at) & frame.valid_mask;
    std::int64_t signed_delta = static_cast<std::int64_t>(delta);
    if (frame.valid_mask != ~std::uint64_t{0} && delta > (frame.valid_mask >> 1)) {
        signed_delta = static_cast<std::int64_t>(delta - frame.valid_mask - 1);
    }
    return g.cpu_at + std::llround(static_cast<double>(signed_delta) * frame.period_ns);
}

// Frame n's trace on the CPU's clock, once the trace has retired: then both
// its timestamps are written and are its own.
void read_gpu(std::uint64_t n) {
    Frame& frame = frame_at(n);
    if (frame.pool == VK_NULL_HANDLE) return;
    std::uint64_t retired = 0;
    if (vkGetSemaphoreCounterValue(g.device, frame.retire, &retired) != VK_SUCCESS
        || retired < frame.retire_value) {
        return;
    }
    const auto read = [&frame](std::uint32_t query, std::int64_t& at) {
        std::array<std::uint64_t, 2> result{};  // the value, then its availability
        const VkResult status = vkGetQueryPoolResults(g.device, frame.pool, query, 1, sizeof(result),
            result.data(), sizeof(result), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if ((status == VK_SUCCESS || status == VK_NOT_READY) && result[1] != 0) at = cpu_time(result[0], frame);
    };
    read(frame.begin_query, frame.gpu_begin);
    read(frame.end_query, frame.gpu_end);
    frame.pool = VK_NULL_HANDLE;
    if (frame.gpu_begin == 0 || frame.gpu_end == 0) {
        frame.gpu_begin = 0;
        frame.gpu_end = 0;
        return;
    }
    g.records[g.record_next] = FrameRecord{frame.arrive, frame.target, frame.wake, frame.submit, frame.present,
        frame.gpu_begin, frame.gpu_end, frame.ticks.this_frame, frame.ticks.next_frame,
        frame.input, frame.generated};
    g.record_next = (g.record_next + 1) % g.records.size();
    g.record_count = std::min(g.record_count + 1, g.records.size());
    g.gpu.add(frame.gpu_end - frame.gpu_begin);
    ++g.stats.traces;
    if (frame.submit != 0) g.stats.queued_ns_sum += std::max<std::int64_t>(0, frame.gpu_begin - frame.submit);
    const Frame& before = frame_at(n - 1);
    // A gap includes the composite and other work outside the trace.
    // Learn it only when the next trace was already submitted, otherwise
    // a late CPU submission would teach the pacer to wait even longer.
    if (before.gpu_end > 0 && frame.submit > 0 && frame.submit < before.gpu_end
        && before.generated == frame.generated && frame.gpu_begin >= before.gpu_end) {
        g.between.add(frame.gpu_begin - before.gpu_end);
        g.last_between = n;
    }
    if (before.gpu_end != 0 && frame.gpu_begin - before.gpu_end > kStarvedNs) {
        ++g.stats.starved;
        g.stats.idle_ns_sum += static_cast<std::uint64_t>(frame.gpu_begin - before.gpu_end);
    }
}

// When frame n should wake, 0 when there is nothing to plan by.
std::int64_t wake_time(std::uint64_t n, Ticks ticks) {
    if (g.gpu.count < 4 || g.to_submit.count < 4 || g.to_present.count < 4) return 0;
    const Frame& previous = frame_at(n - 1);
    if (previous.submit == 0) return 0;
    const std::int64_t trace = g.gpu.low();
    // Revert to the early wake after a run of CPU-bound frames. A stall
    // or unusually slow compositing must never buy another trace of sleep.
    const bool sampled = g.between.count >= 4 && n - g.last_between <= 2 * Recent::kSize;
    const std::int64_t gap = sampled ? std::min(g.between.low(), trace / 4) : 0;
    std::int64_t free = previous.gpu_end;
    if (free == 0) {
        const Frame& earlier = frame_at(n - 2);
        std::int64_t start = previous.submit;
        if (earlier.gpu_end != 0) start = std::max(start, earlier.gpu_end + gap);
        else if (earlier.gpu_begin != 0) start = std::max(start, earlier.gpu_begin + trace);
        free = start + trace;
    }
    const std::int64_t to_submit = g.to_submit.high();
    // Keep headroom for submission jitter. The earlier trace's gap above
    // predicts where the previous trace started. Only a fraction of the
    // following gap can be used before this frame needs to be queued.
    const bool generated = frame_at(n).generated != 0;
    const std::int64_t slack = generated ? 0 : gap / 2;
    std::int64_t wake = free - to_submit + (sampled ? slack : -kMarginNs);
    // Streamline can block inside Present to pace generated frames. Its
    // duration overlaps the trace, so do not budget it again as CPU work.
    if (generated) return wake;
    // The next frame's trace is due a trace later. What the CPU does until
    // then (this frame after its submit, the next one's ticks and its work up
    // to its own submit) and does not fit in that trace starts this frame
    // earlier instead of starving the GPU.
    const Recent& before_next = g.before_wait[ticks.next_frame > 0 ? 1 : 0];
    if (before_next.count >= 2) {
        const std::int64_t over = g.to_present.high() + before_next.high() + to_submit - trace;
        if (over > 0) wake -= over;
    }
    return wake;
}

// The timer for all but the last stretch, which spins: the timer may wake a
// few hundred microseconds late. A timer that cannot be armed ends the wait
// at once rather than spinning it whole.
void sleep_until(std::int64_t target) {
    std::int64_t now = now_ns();
    const std::int64_t coarse = target - g.spin_ns;
    if (coarse - now > kTimerMinNs) {
        LARGE_INTEGER due{};
        due.QuadPart = -static_cast<LONGLONG>((coarse - now) / 100);  // relative, in 100 ns
        if (!SetWaitableTimer(g.timer, &due, 0, nullptr, nullptr, FALSE)) {
            ++g.stats.timer_failures;
            return;
        }
        WaitForSingleObject(g.timer, static_cast<DWORD>((coarse - now) / 1'000'000 + 50));
        now = now_ns();
        g.timer_late_ns += (std::max<std::int64_t>(0, now - coarse) - g.timer_late_ns) / 8;
        g.spin_ns = std::clamp<std::int64_t>(2 * g.timer_late_ns + 50'000, 100'000, 1'000'000);
    }
    while (now_ns() < target) YieldProcessor();
}

}  // namespace

bool can_pace() noexcept {
    return g.clock_ready && g.gpu.count >= 4 && g.to_submit.count >= 4 && g.to_present.count >= 4
        && g.count != 0 && frame_at(g.count).submit != 0;
}

void begin_frame(bool paced, Ticks ticks, bool generated) noexcept {
    const std::int64_t now = now_ns();
    const std::uint64_t n = ++g.count;
    const Frame& before = frame_at(n - 1);
    if (before.present != 0) g.before_wait[ticks.this_frame > 0 ? 1 : 0].add(now - before.present);
    Frame& frame = frame_at(n);
    frame = Frame{};
    frame.arrive = now;
    frame.generated = generated ? 1u : 0u;
    frame.ticks = ticks;
    if (init_clock() && calibrate(now)) {
        read_gpu(n - 2);
        read_gpu(n - 1);
        if (frame.generated != before.generated) {
            g.gpu = {};
            g.between = {};
            g.last_between = 0;
            g.to_submit = {};
            g.to_present = {};
            g.before_wait = {};
        }
        const std::int64_t wake = paced ? wake_time(n, ticks) : 0;
        frame.target = wake;
        if (wake > now + kMinSleepNs) {
            sleep_until(std::min(wake, now + kMaxSleepNs));
            const auto slept = static_cast<std::uint64_t>(now_ns() - now);
            ++g.stats.paced;
            g.stats.sleep_ns_sum += slept;
            g.stats.sleep_ns_max = std::max(g.stats.sleep_ns_max, slept);
        }
    }
    frame.wake = now_ns();
}

void input_polled() noexcept {
    if (g.count != 0 && frame_at(g.count).input == 0) frame_at(g.count).input = now_ns();
}

void trace_submitted(VkQueryPool pool, std::uint32_t begin_query, std::uint32_t end_query,
    double period_ns, std::uint64_t valid_mask, VkSemaphore retire, std::uint64_t retire_value) noexcept {
    Frame& frame = frame_at(g.count);
    // A frame Minecraft renders outside its loop has not begun here.
    if (g.count == 0 || frame.submit != 0) return;
    frame.submit = now_ns();
    g.to_submit.add(frame.submit - frame.wake);
    if (pool != VK_NULL_HANDLE && period_ns > 0.0 && valid_mask != 0 && retire != VK_NULL_HANDLE) {
        frame.pool = pool;
        frame.begin_query = begin_query;
        frame.end_query = end_query;
        frame.period_ns = period_ns;
        frame.valid_mask = valid_mask;
        frame.retire = retire;
        frame.retire_value = retire_value;
    }
}

void presented() noexcept {
    Frame& frame = frame_at(g.count);
    if (g.count == 0 || frame.present != 0) return;
    frame.present = now_ns();
    if (frame.submit != 0) g.to_present.add(frame.present - frame.submit);
}

void reset() noexcept {
    if (g.timer != nullptr) CloseHandle(g.timer);
    const std::uint64_t qpc_hz = g.qpc_hz;
    g = Pacer{};
    g.qpc_hz = qpc_hz;
}

Stats drain_stats() noexcept {
    const Stats drained = g.stats;
    g.stats = Stats{};
    return drained;
}

std::size_t drain_frames(FrameRecord* records, std::size_t capacity) noexcept {
    const std::size_t count = std::min(capacity, g.record_count);
    for (std::size_t i = 0; i < count; ++i) {
        records[i] = g.records[(g.record_next + g.records.size() - g.record_count + i) % g.records.size()];
    }
    g.record_count -= count;
    return count;
}

}  // namespace renderer::present::pacer
