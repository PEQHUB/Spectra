#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace renderer::scene_async {

struct ChunkPublicationWorkerConfig {
    std::mutex* scene_mutex = nullptr;
    std::function<bool()> has_work;
    std::function<bool()> can_publish;
    std::function<void()> publish_once;
    std::function<void(const std::string&)> report_error;
    std::chrono::microseconds poll_interval{1'000};
};

struct ChunkPublicationWorkerCounts {
    bool running = false;
    std::uint64_t publish_cycle_count = 0;
    std::uint64_t lock_contention_count = 0;
    std::uint64_t failure_count = 0;
    // Since start: microseconds spent publishing, and waiting between passes
    // while work was left and while none was.
    std::uint64_t publish_micros = 0;
    std::uint64_t work_wait_micros = 0;
    std::uint64_t idle_wait_micros = 0;
};

class ChunkPublicationWorkerGate {
public:
    void reset();
    void enable();
    bool enable_if_no_failure();
    void disable();
    bool enabled() const noexcept;
    void report_failure(std::string error);
    std::string take_failure();

private:
    std::atomic_bool enabled_{false};
    std::mutex failure_mutex_;
    std::string pending_failure_;
};

class ChunkPublicationWorker {
public:
    ChunkPublicationWorker() = default;
    ~ChunkPublicationWorker();

    ChunkPublicationWorker(const ChunkPublicationWorker&) = delete;
    ChunkPublicationWorker& operator=(const ChunkPublicationWorker&) = delete;

    void start(ChunkPublicationWorkerConfig config);
    void stop();
    ChunkPublicationWorkerCounts counts() const;

private:
    void run();
    void record_failure(const std::string& error);

    ChunkPublicationWorkerConfig config_{};
    std::thread thread_;
    std::atomic_bool running_{false};
    std::atomic_bool stop_requested_{false};
    std::atomic<std::uint64_t> publish_cycle_count_{0};
    std::atomic<std::uint64_t> lock_contention_count_{0};
    std::atomic<std::uint64_t> failure_count_{0};
    std::atomic<std::uint64_t> publish_micros_{0};
    std::atomic<std::uint64_t> work_wait_micros_{0};
    std::atomic<std::uint64_t> idle_wait_micros_{0};
    std::mutex wait_mutex_;
    std::condition_variable wait_condition_;
};

}  // namespace renderer::scene_async
