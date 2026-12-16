// Thread names and CPU times for the bench's CPU sampler; see thread_cpu.h.

#include "diag/thread_cpu.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdint>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>

namespace renderer::diag {
namespace {

struct NamedThread {
    NamedThread(HANDLE thread, std::string key) : handle(thread), name(std::move(key)) {}
    NamedThread(NamedThread&& other) noexcept
        : handle(std::exchange(other.handle, nullptr)), name(std::move(other.name)) {}
    NamedThread& operator=(NamedThread&& other) noexcept {
        if (this != &other) {
            if (handle != nullptr) {
                CloseHandle(handle);
            }
            handle = std::exchange(other.handle, nullptr);
            name = std::move(other.name);
        }
        return *this;
    }
    NamedThread(const NamedThread&) = delete;
    NamedThread& operator=(const NamedThread&) = delete;
    ~NamedThread() {
        if (handle != nullptr) {
            CloseHandle(handle);
        }
    }

    HANDLE handle = nullptr;
    // "<name>#<thread id>": a thread started again under the same name is a
    // new thread.
    std::string name;
};

// Every thread named through name_thread, registered as it is named, so the
// sampler sees it from its first second. A thread that has exited is dropped
// when the next one registers.
std::mutex g_mutex;
std::vector<NamedThread> g_threads;

std::uint64_t ticks(const FILETIME& time) {
    return (static_cast<std::uint64_t>(time.dwHighDateTime) << 32) | time.dwLowDateTime;
}

bool exited(HANDLE thread) {
    DWORD code = 0;
    return GetExitCodeThread(thread, &code) && code != STILL_ACTIVE;
}

}  // namespace

void name_thread(std::thread& thread, const wchar_t* name) {
    if (!thread.joinable()) {
        return;
    }
    const auto native = static_cast<HANDLE>(thread.native_handle());
    SetThreadDescription(native, name);
    HANDLE query = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), native, GetCurrentProcess(), &query,
            THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0)) {
        return;
    }
    std::string key;
    for (const wchar_t* c = name; *c != L'\0'; ++c) {
        key.push_back(*c < 0x80 && *c != L'"' && *c != L'\\' && *c != L'#' ? static_cast<char>(*c) : '_');
    }
    key += '#' + std::to_string(GetThreadId(query));
    try {
        const std::scoped_lock lock(g_mutex);
        std::erase_if(g_threads, [](const NamedThread& entry) { return exited(entry.handle); });
        g_threads.emplace_back(query, std::move(key));
    } catch (...) {
        CloseHandle(query);
    }
}

std::string thread_cpu_json() {
    FILETIME created{};
    FILETIME exit_time{};
    FILETIME kernel{};
    FILETIME user{};
    const std::uint64_t process = GetProcessTimes(GetCurrentProcess(), &created, &exit_time, &kernel, &user)
        ? ticks(kernel) + ticks(user)
        : 0;
    std::ostringstream out;
    out << "{\"process\":" << process << ",\"threads\":{";
    const std::scoped_lock lock(g_mutex);
    bool first = true;
    for (const NamedThread& thread : g_threads) {
        if (GetThreadTimes(thread.handle, &created, &exit_time, &kernel, &user)) {
            out << (first ? "" : ",") << '"' << thread.name << "\":" << ticks(kernel) + ticks(user);
            first = false;
        }
    }
    out << "}}";
    return out.str();
}

}  // namespace renderer::diag
