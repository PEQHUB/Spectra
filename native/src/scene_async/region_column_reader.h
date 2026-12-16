#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "scene/region_chunk_decoder.h"
#include "scene/terrain_store.h"
#include "seam/block_state_registry_decoder.h"

namespace renderer::scene_async {

// In a world this game's own server keeps on this disk, the renderer need not wait
// for chunks to come over the connection: it reads the columns of the player's view
// from the region files itself, on its own threads, nearest first and many times
// faster than the server loads, generates light for and sends them. Each is only a
// first copy: the server's packet replaces it (TerrainStore::apply_read_column), and
// what is not on disk, is not finished or does not read cleanly is the server's to
// send, as it is in every other kind of world.
class RegionColumnReader {
public:
    struct World {
        std::filesystem::path region_dir;
        scene::RegionChunkWorld chunks;
        std::uint64_t world_generation = 0;
        std::shared_ptr<const seam::DecodedBlockStateRegistry> registry;
        std::vector<std::string> biomes;  // names, by registry id
    };
    struct Counts {
        std::uint64_t pending = 0;     // asked for and not read yet
        std::uint64_t read = 0;        // on their way to the store
        std::uint64_t absent = 0;      // not on disk
        std::uint64_t not_full = 0;    // on disk, still being generated
        std::uint64_t unreadable = 0;  // on disk, left to the server
    };
    // Called on the reader's threads and under its locks: they only queue.
    struct Target {
        std::function<void(scene::TerrainColumn, std::uint64_t world_generation)> column;
        std::function<void(std::uint64_t dimension_id_hash, int center_x, int center_z, int radius,
            std::uint64_t world_generation)> view;
        std::function<void(const std::string&)> log;
        // The column is in the store already, from an earlier visit: the server's
        // packet checks it as it does a read one, and reading it again changes nothing.
        std::function<bool(std::uint64_t dimension_id_hash, int x, int z)> holds;
    };

    explicit RegionColumnReader(Target target);
    ~RegionColumnReader();
    RegionColumnReader(const RegionColumnReader&) = delete;
    RegionColumnReader& operator=(const RegionColumnReader&) = delete;

    // Any run before it ends first.
    void begin(World world);
    // The server's view of the player, which sets the columns it will send: reads
    // those not read yet, and those that left the view can be read again.
    void view(int center_x, int center_z, int radius);
    // No column of this run reaches the target once it returns.
    void end() noexcept;
    void stop() noexcept;
    Counts counts() const noexcept;

private:
    struct Run;
    struct RegionFile;
    struct Position {
        int x = 0;
        int z = 0;
    };
    struct View {
        bool valid = false;
        int center_x = 0;
        int center_z = 0;
        int radius = 0;
    };

    void worker_main();
    void read_column(Run& run, Position position, std::vector<std::uint8_t>& sectors, std::vector<std::uint8_t>& nbt);
    std::shared_ptr<RegionFile> open_region(Run& run, int region_x, int region_z);
    void deliver(Run& run, scene::TerrainColumn column);
    static bool in_view(const View& view, int x, int z) noexcept;
    static std::uint64_t key_of(int x, int z) noexcept;

    Target target_;
    // Held shared by whoever gives a column to the target, and alone to end a run.
    std::shared_mutex gate_;
    mutable std::mutex mutex_;
    std::condition_variable work_cv_;
    std::vector<std::thread> workers_;
    bool stop_requested_ = false;
    std::shared_ptr<Run> run_;
    View view_;
    std::vector<Position> queue_;  // farthest first: the nearest pops off the back
    std::unordered_set<std::uint64_t> requested_;
    std::size_t in_flight_ = 0;
    // Since the queue last ran dry.
    std::chrono::steady_clock::time_point batch_started_{};
    std::size_t batch_columns_ = 0;
    std::atomic<std::uint64_t> read_{0};
    std::atomic<std::uint64_t> absent_{0};
    std::atomic<std::uint64_t> not_full_{0};
    std::atomic<std::uint64_t> unreadable_{0};
};

}  // namespace renderer::scene_async
