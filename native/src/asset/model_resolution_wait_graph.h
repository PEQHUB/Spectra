#pragma once
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

namespace renderer::asset {
// All methods run under the resolution cache mutex. The wait edge lives only
// across condition-variable wait, including exceptional exit and spurious wake.
class ModelResolutionWaitGraph {
    using Thread = std::thread::id;
    std::map<std::string, Thread> owners_;
    std::map<Thread, std::string> waiting_on_;

    void begin_wait(const std::string& model) {
        const auto caller = std::this_thread::get_id();
        auto owner = owners_.at(model);
        std::set<Thread> visited;
        for (;;) {
            if (owner == caller || !visited.insert(owner).second)
                throw std::runtime_error("block model cached parent wait cycle at: " + model);
            const auto next = waiting_on_.find(owner);
            if (next == waiting_on_.end()) break;
            // A notified waiter may not have reacquired the cache mutex yet.
            // Follow its target's current owner, never the thread that finished it.
            const auto next_owner = owners_.find(next->second);
            if (next_owner == owners_.end()) break;
            owner = next_owner->second;
        }
        waiting_on_[caller] = model;
    }
    void end_wait() noexcept { waiting_on_.erase(std::this_thread::get_id()); }

public:
    bool claim(const std::string& model) {
        return owners_.try_emplace(model,std::this_thread::get_id()).second;
    }
    void release(const std::string& model) { owners_.erase(model); }

    class Wait {
        ModelResolutionWaitGraph& graph_;
    public:
        Wait(ModelResolutionWaitGraph& graph, const std::string& model) : graph_(graph) {
            graph_.begin_wait(model);
        }
        ~Wait() { graph_.end_wait(); }
        Wait(const Wait&) = delete;
        Wait& operator=(const Wait&) = delete;
    };
};
} // namespace renderer::asset
