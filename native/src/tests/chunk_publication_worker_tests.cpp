#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "../scene_async/chunk_publication_worker.h"
#include "test_support.h"

namespace {

using renderer::tests::require;
using namespace std::chrono_literals;

bool wait_until(const std::function<bool()>& condition) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(1ms);
    }
    return condition();
}

void test_publication_runs_outside_frame_owner() {
    std::mutex frame_owner_mutex;
    std::mutex scene_commit_mutex;
    std::atomic_bool has_work{false};
    std::atomic_int publish_count{0};
    std::atomic_int error_count{0};
    renderer::scene_async::ChunkPublicationWorker worker;
    worker.start(renderer::scene_async::ChunkPublicationWorkerConfig{
        &scene_commit_mutex,
        [&] { return has_work.load(std::memory_order_acquire); },
        [&] { return true; },
        [&] {
            publish_count.fetch_add(1, std::memory_order_relaxed);
            has_work.store(false, std::memory_order_release);
        },
        [&](const std::string&) { error_count.fetch_add(1, std::memory_order_relaxed); },
        100us});

    has_work.store(true, std::memory_order_release);
    require(
        wait_until([&] { return publish_count.load(std::memory_order_relaxed) == 1; }),
        "chunk publication worker drains ready work");

    {
        const std::scoped_lock lock(frame_owner_mutex);
        has_work.store(true, std::memory_order_release);
        require(
            wait_until([&] { return publish_count.load(std::memory_order_relaxed) == 2; }),
            "chunk publication worker publishes while the frame owner lock is held");
    }

    {
        const std::scoped_lock lock(scene_commit_mutex);
        has_work.store(true, std::memory_order_release);
        require(
            wait_until([&] {
                return worker.counts().lock_contention_count > 0;
            }),
            "chunk publication worker counts lock contention while scene owner lock is held");
        require(
            publish_count.load(std::memory_order_relaxed) == 2,
            "chunk publication worker never mutates a scene without its commit lock");
    }
    require(
        wait_until([&] { return publish_count.load(std::memory_order_relaxed) == 3; }),
        "chunk publication worker resumes after scene commit lock contention");

    const auto status = worker.counts();
    require(status.running, "chunk publication worker reports running");
    require(status.publish_cycle_count >= 3, "chunk publication worker counts publish cycles");
    require(status.failure_count == 0, "chunk publication worker has no unexpected failures");
    require(error_count.load(std::memory_order_relaxed) == 0, "chunk publication worker reports no error");
    worker.stop();
    require(!worker.counts().running, "chunk publication worker stops cleanly");
}

void test_publication_failure_is_reported() {
    std::mutex scene_mutex;
    std::atomic_bool has_work{true};
    std::atomic_int error_count{0};
    renderer::scene_async::ChunkPublicationWorker worker;
    worker.start(renderer::scene_async::ChunkPublicationWorkerConfig{
        &scene_mutex,
        [&] { return has_work.load(std::memory_order_acquire); },
        [&] { return true; },
        [&] {
            has_work.store(false, std::memory_order_release);
            throw std::runtime_error("publication-test-failure");
        },
        [&](const std::string& error) {
            if (error == "publication-test-failure") {
                error_count.fetch_add(1, std::memory_order_relaxed);
            }
        },
        100us});

    require(
        wait_until([&] { return error_count.load(std::memory_order_relaxed) == 1; }),
        "chunk publication worker reports publication failures");
    const auto status = worker.counts();
    require(status.failure_count == 1, "chunk publication worker counts publication failures");
    worker.stop();
}

void test_worker_gate_is_nonblocking_and_fail_closed() {
    renderer::scene_async::ChunkPublicationWorkerGate gate;
    gate.reset();
    require(!gate.enabled(), "publication worker gate starts disabled");
    require(gate.take_failure().empty(), "publication worker gate starts without failure");

    gate.enable();
    require(gate.enabled(), "publication worker gate enables worker publication");

    std::thread reporter([&] { gate.report_failure("first-publication-failure"); });
    reporter.join();
    gate.report_failure("later-publication-failure");

    require(!gate.enabled(), "publication failure disables worker publication");
    require(
        gate.take_failure() == "first-publication-failure",
        "publication worker gate preserves the originating failure");
    require(gate.take_failure().empty(), "publication failure is consumed once");

    gate.enable();
    gate.report_failure("");
    require(
        gate.take_failure() == "unknown chunk publication worker failure",
        "publication worker gate gives empty failures an actionable reason");
    gate.reset();
    require(!gate.enabled(), "publication worker gate reset disables publication");
    require(gate.take_failure().empty(), "publication worker gate reset clears stale failure");
}

void test_worker_gate_cannot_reopen_over_concurrent_failure() {
    renderer::scene_async::ChunkPublicationWorkerGate gate;
    for (int iteration = 0; iteration < 1'000; ++iteration) {
        gate.reset();
        std::atomic_bool start{false};
        std::thread reporter([&] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            gate.report_failure("concurrent-publication-failure");
        });
        std::thread enabler([&] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            (void)gate.enable_if_no_failure();
        });
        start.store(true, std::memory_order_release);
        reporter.join();
        enabler.join();

        require(
            !gate.enabled(),
            "concurrent publication failure always leaves the worker gate disabled");
        require(
            gate.take_failure() == "concurrent-publication-failure",
            "concurrent publication failure remains visible to the lifecycle owner");
    }
}

}  // namespace

int main() {
    try {
        test_publication_runs_outside_frame_owner();
        test_publication_failure_is_reported();
        test_worker_gate_is_nonblocking_and_fail_closed();
        test_worker_gate_cannot_reopen_over_concurrent_failure();
        std::cout << "chunk_publication_worker_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chunk_publication_worker_tests failed: " << error.what() << '\n';
        return 1;
    }
}
