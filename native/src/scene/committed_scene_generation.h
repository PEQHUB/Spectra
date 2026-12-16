#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "section_proxy_slot_view.h"

namespace renderer::scene {

// A frame sees exactly one immutable publication. Store-side LRU bookkeeping is
// deliberately excluded from the identity. World, resource, and scene
// generations define render-visible content; publication also classifies any
// stale resource-bearing slot once, outside the frame hot path.
struct CommittedSceneGeneration {
    std::uint64_t world_generation = 0;
    std::uint64_t resource_generation = 0;
    std::uint64_t scene_generation = 0;
    std::uint64_t access_generation = 0;
    // Active non-empty slots that can be traced, and those built for another
    // resource generation.
    std::size_t ready_slot_count = 0;
    std::size_t stale_resource_slot_count = 0;
    bool resource_generation_consistent = true;
    CommittedSceneSlotTable active_slots;
    // Slots whose record changed since the previous generation.
    std::vector<std::size_t> copied_slot_indices;
};

enum class CommittedScenePublishResult {
    Published,
    Unchanged,
    RejectedStale,
};

class CommittedSceneGenerationOwner {
public:
    CommittedSceneGenerationOwner();

    std::shared_ptr<const CommittedSceneGeneration> acquire() const;

    // `changed_indices` names the store slots that may differ from the last
    // publication; null means any may (the whole table is compared). A new
    // world or resource generation always compares the whole table.
    CommittedScenePublishResult publish(
        std::uint64_t world_generation,
        std::uint64_t resource_generation,
        std::uint64_t scene_generation,
        std::uint64_t access_generation,
        const std::vector<NativeSectionProxySlot>& active_slots,
        const std::vector<std::size_t>* changed_indices = nullptr);

    // Renderer teardown is terminal with respect to frame ownership. Clear the
    // published handles before the Vulkan resources they describe are destroyed.
    void reset();

private:
    std::atomic<std::shared_ptr<const CommittedSceneGeneration>> current_;
};

}  // namespace renderer::scene
