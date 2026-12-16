#include "diag/engine_log.h"
#include "diag/thread_cpu.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace renderer::diag {
namespace {

struct EngineLog {
    std::mutex mutex;
    std::condition_variable wake;
    std::vector<std::string> queued;
    std::thread writer;
    bool open = false;
    bool stopping = false;

    // At process exit without engine_log_close, Windows has already ended
    // the writer; a joinable std::thread would terminate the process here.
    ~EngineLog() {
        if (writer.joinable()) {
            writer.detach();
        }
    }
};

EngineLog& engine_log() {
    static EngineLog log;
    return log;
}

std::string stamped(const std::string_view line) {
    const std::time_t now =
        std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
    localtime_s(&local, &now);
    char time[16]{};
    std::strftime(time, sizeof(time), "%H:%M:%S", &local);
    std::string entry;
    entry.reserve(line.size() + 12);
    entry.append("[").append(time).append("] ").append(line);
    return entry;
}

// A session's log stops growing here: a player's disk is not the log's. Past
// it one line says so, and the session's end counts the lines left out.
constexpr std::uintmax_t kSessionLogBytes = 64u * 1024u * 1024u;

// Nothing outside the try allocates: a failed write costs lines, never the
// process.
void write_queued_lines(
    const std::filesystem::path file,
    const std::filesystem::path previous) {
    EngineLog& log = engine_log();
    std::error_code ignored;
    std::filesystem::rename(file, previous, ignored);
    std::optional<std::ofstream> out;
    // The first open truncates, so a failed rename cannot mix this session
    // into the last one; a reopen after a failed write appends.
    std::ios::openmode mode = std::ios::trunc;
    std::vector<std::string> lines;
    std::uintmax_t written = 0;
    std::uintmax_t dropped = 0;
    std::unique_lock lock(log.mutex);
    for (;;) {
        log.wake.wait(lock, [&] { return log.stopping || !log.queued.empty(); });
        lines.swap(log.queued);
        const bool stopping = log.stopping;
        lock.unlock();
        try {
            if (!out || !*out) {
                std::filesystem::create_directories(file.parent_path());
                out.emplace(file, mode);
                if (out->is_open()) {
                    mode = std::ios::app;
                }
            }
            for (const std::string& line : lines) {
                if (written + line.size() + 1u > kSessionLogBytes) {
                    if (dropped++ == 0) {
                        *out << "ENGINE_LOG_CAPPED at " << kSessionLogBytes / (1024u * 1024u)
                             << " MB: later lines are left out\n";
                    }
                    continue;
                }
                *out << line << '\n';
                written += line.size() + 1u;
            }
            if (stopping && dropped > 0) {
                *out << "ENGINE_LOG_DROPPED lines=" << dropped << '\n';
            }
            out->flush();
        } catch (...) {
        }
        lines.clear();
        lock.lock();
        if (stopping && log.queued.empty()) {
            return;
        }
    }
}

}  // namespace

void engine_log_open(const std::filesystem::path& runtime_dir) {
    EngineLog& log = engine_log();
    const std::scoped_lock lock(log.mutex);
    if (log.open) {
        return;
    }
    const std::filesystem::path logs = runtime_dir / "logs";
    log.stopping = false;
    log.writer = std::thread(write_queued_lines, logs / "engine.log", logs / "engine.prev.log");
    name_thread(log.writer, L"r2-log");
    log.open = true;
}

void engine_log_line(const std::string_view line) {
    EngineLog& log = engine_log();
    try {
        std::string entry = stamped(line);
        {
            const std::scoped_lock lock(log.mutex);
            if (!log.open) {
                return;
            }
            log.queued.push_back(std::move(entry));
        }
        log.wake.notify_one();
    } catch (...) {
    }
}

void engine_log_close() {
    EngineLog& log = engine_log();
    {
        const std::scoped_lock lock(log.mutex);
        if (!log.open) {
            return;
        }
        log.open = false;
        log.stopping = true;
    }
    log.wake.notify_one();
    log.writer.join();
}

}  // namespace renderer::diag
