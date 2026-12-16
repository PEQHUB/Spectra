#include "chunk_publication_worker.h"

#include <exception>
#include <stdexcept>
#include <utility>

#include "../diag/thread_cpu.h"

namespace {

std::uint64_t micros_since(const std::chrono::steady_clock::time_point started) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started)
            .count());
}

}  // namespace

namespace renderer::scene_async {

void ChunkPublicationWorkerGate::reset() {
    const std::scoped_lock lock(failure_mutex_);
    enabled_.store(false, std::memory_order_release);
    pending_failure_.clear();
}

void ChunkPublicationWorkerGate::enable() {
    (void)enable_if_no_failure();
}

bool ChunkPublicationWorkerGate::enable_if_no_failure() {
    const std::scoped_lock lock(failure_mutex_);
    if (!pending_failure_.empty()) {
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    enabled_.store(true, std::memory_order_release);
    return true;
}

void ChunkPublicationWorkerGate::disable() {
    enabled_.store(false, std::memory_order_release);
}

bool ChunkPublicationWorkerGate::enabled() const noexcept {
    return enabled_.load(std::memory_order_acquire);
}

void ChunkPublicationWorkerGate::report_failure(std::string error) {
    const std::scoped_lock lock(failure_mutex_);
    enabled_.store(false, std::memory_order_release);
    if (pending_failure_.empty()) {
        pending_failure_ = error.empty()
            ? "unknown chunk publication worker failure"
            : std::move(error);
    }
}

std::string ChunkPublicationWorkerGate::take_failure() {
    const std::scoped_lock lock(failure_mutex_);
    std::string failure = std::move(pending_failure_);
    pending_failure_.clear();
    return failure;
}

ChunkPublicationWorker::~ChunkPublicationWorker() {
    stop();
}

void ChunkPublicationWorker::start(ChunkPublicationWorkerConfig config) {
    stop();
    if (config.scene_mutex == nullptr
        || !config.has_work
        || !config.can_publish
        || !config.publish_once
        || config.poll_interval.count() <= 0) {
        throw std::invalid_argument("chunk publication worker configuration is incomplete");
    }

    config_ = std::move(config);
    stop_requested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    thread_ = std::thread(&ChunkPublicationWorker::run, this);
    diag::name_thread(thread_, L"r2-publication");
}

void ChunkPublicationWorker::stop() {
    stop_requested_.store(true, std::memory_order_release);
    wait_condition_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
    running_.store(false, std::memory_order_release);
    config_ = {};
}

ChunkPublicationWorkerCounts ChunkPublicationWorker::counts() const {
    ChunkPublicationWorkerCounts result{};
    result.running = running_.load(std::memory_order_acquire);
    result.publish_cycle_count = publish_cycle_count_.load(std::memory_order_relaxed);
    result.lock_contention_count = lock_contention_count_.load(std::memory_order_relaxed);
    result.failure_count = failure_count_.load(std::memory_order_relaxed);
    result.publish_micros = publish_micros_.load(std::memory_order_relaxed);
    result.work_wait_micros = work_wait_micros_.load(std::memory_order_relaxed);
    result.idle_wait_micros = idle_wait_micros_.load(std::memory_order_relaxed);
    return result;
}

void ChunkPublicationWorker::run() {
    // The last wait, counted once the next pass knows whether work waited.
    std::uint64_t waited = 0;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        try {
            if (config_.has_work() && config_.can_publish()) {
                work_wait_micros_.fetch_add(std::exchange(waited, 0), std::memory_order_relaxed);
                std::unique_lock scene_lock(*config_.scene_mutex, std::try_to_lock);
                if (!scene_lock.owns_lock()) {
                    lock_contention_count_.fetch_add(1, std::memory_order_relaxed);
                } else if (!stop_requested_.load(std::memory_order_acquire)
                    && config_.can_publish()
                    && config_.has_work()) {
                    const auto publishing = std::chrono::steady_clock::now();
                    config_.publish_once();
                    publish_micros_.fetch_add(micros_since(publishing), std::memory_order_relaxed);
                    publish_cycle_count_.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                idle_wait_micros_.fetch_add(std::exchange(waited, 0), std::memory_order_relaxed);
            }
        } catch (const std::exception& error) {
            record_failure(error.what());
        } catch (...) {
            record_failure("unknown chunk publication worker failure");
        }

        const auto waiting = std::chrono::steady_clock::now();
        std::unique_lock wait_lock(wait_mutex_);
        wait_condition_.wait_for(
            wait_lock,
            config_.poll_interval,
            [this] { return stop_requested_.load(std::memory_order_acquire); });
        waited = micros_since(waiting);
    }
    running_.store(false, std::memory_order_release);
}

void ChunkPublicationWorker::record_failure(const std::string& error) {
    failure_count_.fetch_add(1, std::memory_order_relaxed);
    if (config_.report_error) {
        config_.report_error(error);
    }
}

}  // namespace renderer::scene_async
