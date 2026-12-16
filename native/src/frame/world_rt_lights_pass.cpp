#include "world_rt_lights_pass.h"

#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>

#include "../diag/thread_cpu.h"

namespace renderer::frame {

// One request at a time: a newer one replaces a request the thread has not
// taken, and the frame takes only the newest tree.
class WorldRtLightTreeBuilder {
public:
    WorldRtLightTreeBuilder() : thread_([this] { run(); }) {
        diag::name_thread(thread_, L"r2-light-tree");
    }

    WorldRtLightTreeBuilder(const WorldRtLightTreeBuilder&) = delete;
    WorldRtLightTreeBuilder& operator=(const WorldRtLightTreeBuilder&) = delete;

    ~WorldRtLightTreeBuilder() {
        {
            const std::scoped_lock lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }

    // The frame never waits for the thread: false where its lock is taken,
    // and the frame asks again the next frame. A replaced request is freed
    // after the lock.
    bool request(
        const std::uint64_t revision,
        std::vector<std::uint32_t> sections,
        std::vector<scene::LightTreeBounds> roots) {
        Request replaced{revision, std::move(sections), std::move(roots)};
        {
            const std::unique_lock lock(mutex_, std::try_to_lock);
            if (!lock.owns_lock()) {
                return false;
            }
            std::swap(request_, replaced);
            requested_ = true;
        }
        wake_.notify_one();
        return true;
    }

    // The newest tree finished since the last call, if any and if the lock is
    // free; failed where the thread could not build it.
    bool take(std::uint64_t& revision, std::vector<scene::GpuLightTreeNode>& nodes, bool& failed) {
        const std::unique_lock lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock() || !finished_) {
            return false;
        }
        finished_ = false;
        revision = result_.revision;
        failed = result_.failed;
        nodes = std::move(result_.nodes);
        return true;
    }

private:
    struct Request {
        std::uint64_t revision = 0;
        std::vector<std::uint32_t> sections;
        std::vector<scene::LightTreeBounds> roots;
    };
    struct Result {
        std::uint64_t revision = 0;
        bool failed = false;
        std::vector<scene::GpuLightTreeNode> nodes;
    };

    void run() noexcept {
        for (;;) {
            Request request;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [this] { return stopping_ || requested_; });
                if (stopping_) {
                    return;
                }
                request = std::move(request_);
                requested_ = false;
            }
            Result result{request.revision};
            try {
                result.nodes = scene::build_light_tree_top(request.roots).nodes;
                // A leaf names its section by custom index, the row of the
                // section table that locates the section's own tree.
                for (scene::GpuLightTreeNode& node : result.nodes) {
                    if ((node.flags & scene::kLightTreeLeaf) != 0u) {
                        node.child_or_light = request.sections[node.child_or_light];
                    }
                }
            } catch (...) {
                result.failed = true;
                result.nodes.clear();
            }
            // The result it replaces, if the frame never took it, is freed
            // after the lock.
            {
                const std::scoped_lock lock(mutex_);
                std::swap(result_, result);
                finished_ = true;
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    bool requested_ = false;
    Request request_;
    bool finished_ = false;
    Result result_;
    std::thread thread_;
};

namespace {

constexpr std::uint32_t kMinimumNodeCapacity = 256;

// std430 mirror of the head of LightTreeTop in shaders/world_rt_emitters.glsl.
struct LightTreeHeader {
    std::uint32_t node_count = 0;
    std::uint32_t pad[3]{};
};

static_assert(sizeof(LightTreeHeader) == 16, "light tree header changed");

// The new buffer is made before the old one goes, so a failure leaves the
// slot as it was.
void ensure_capacity(
    device::GpuRuntimeContext& runtime,
    WorldRtLightsPass& pass,
    WorldRtLightSlot& slot,
    const std::uint32_t nodes) {
    if (slot.tree.buffer != VK_NULL_HANDLE && slot.node_capacity >= nodes) {
        return;
    }
    const std::uint32_t capacity = std::bit_ceil(std::max(nodes, kMinimumNodeCapacity));
    device::BufferResource tree = device::create_buffer(
        runtime,
        sizeof(LightTreeHeader) + static_cast<VkDeviceSize>(capacity) * sizeof(scene::GpuLightTreeNode),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (tree.mapped == nullptr) {
        device::destroy_buffer(runtime, tree);
        throw std::runtime_error("world-rt-light-tree-not-mapped");
    }
    device::destroy_buffer(runtime, slot.tree);
    slot.tree = tree;
    slot.node_capacity = capacity;
    slot.generation = ++pass.next_generation;
}

void write_tree(WorldRtLightSlot& slot, const std::vector<scene::GpuLightTreeNode>& nodes) {
    // Sequential writes only: the buffer is write-combined memory.
    auto* const bytes = static_cast<std::uint8_t*>(slot.tree.mapped);
    LightTreeHeader header{};
    header.node_count = static_cast<std::uint32_t>(nodes.size());
    std::memcpy(bytes, &header, sizeof(header));
    if (!nodes.empty()) {
        std::memcpy(bytes + sizeof(header), nodes.data(), nodes.size() * sizeof(scene::GpuLightTreeNode));
    }
    slot.node_count = header.node_count;
}

}  // namespace

void create_world_rt_lights_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtLightsPass& pass,
    const std::size_t slot_count) {
    destroy_world_rt_lights_pass(runtime, pass);
    pass.slots.assign(slot_count, WorldRtLightSlot{});
    for (WorldRtLightSlot& slot : pass.slots) {
        ensure_capacity(runtime, pass, slot, kMinimumNodeCapacity);
        write_tree(slot, {});
    }
    pass.builder = std::make_shared<WorldRtLightTreeBuilder>();
}

void destroy_world_rt_lights_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtLightsPass& pass) {
    // Joins the builder's thread.
    pass.builder.reset();
    for (WorldRtLightSlot& slot : pass.slots) {
        device::destroy_buffer(runtime, slot.tree);
    }
    const std::uint64_t next_generation = pass.next_generation;
    pass = {};
    pass.next_generation = next_generation;
}

const WorldRtLightSlot& update_world_rt_lights(
    device::GpuRuntimeContext& runtime,
    WorldRtLightsPass& pass,
    const std::uint32_t slot_index,
    const WorldRtSceneSelection& selection) {
    WorldRtLightSlot& slot = pass.slots.at(slot_index);
    const std::uint64_t revision = selection.emitter_revision();
    try {
        if (pass.builder != nullptr && (!pass.requested || pass.requested_revision != revision)) {
            const std::span<const std::uint32_t> sections = selection.emitter_sections();
            std::vector<scene::LightTreeBounds> roots;
            roots.reserve(sections.size());
            for (const std::uint32_t custom_index : sections) {
                roots.push_back(selection.light_root(custom_index));
            }
            if (pass.builder->request(
                    revision, std::vector<std::uint32_t>(sections.begin(), sections.end()), std::move(roots))) {
                pass.requested = true;
                pass.requested_revision = revision;
            }
        }
        std::uint64_t built = 0;
        std::vector<scene::GpuLightTreeNode> nodes;
        bool failed = false;
        if (pass.builder != nullptr && pass.builder->take(built, nodes, failed)) {
            if (failed) {
                // Asked again the next frame, though the selection rests.
                pass.requested = false;
            } else {
                pass.finished = true;
                pass.finished_revision = built;
                pass.finished_nodes = std::move(nodes);
            }
        }
        if (pass.finished && (!slot.built || slot.emitter_revision != pass.finished_revision)) {
            ensure_capacity(runtime, pass, slot, static_cast<std::uint32_t>(pass.finished_nodes.size()));
            write_tree(slot, pass.finished_nodes);
            slot.built = true;
            slot.emitter_revision = pass.finished_revision;
        }
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (...) {
    }
    if (!slot.built || slot.emitter_revision != revision) {
        ++pass.stale_frames;
    }
    return slot;
}

}  // namespace renderer::frame
