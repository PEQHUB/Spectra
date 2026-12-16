#include "scene_async/region_column_reader.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>
#include <unordered_map>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "diag/thread_cpu.h"
#include "stb_image.h"  // stbi_zlib_decode_buffer

namespace renderer::scene_async {

namespace {

constexpr std::size_t kSectorBytes = 4096;
constexpr std::size_t kHeaderOffsets = 1024;
constexpr std::uint8_t kDeflated = 2;  // RegionFileVersion.VERSION_DEFLATE
constexpr std::size_t kFirstNbtBytes = 256 * 1024;
constexpr std::size_t kMostNbtBytes = 64 * 1024 * 1024;
constexpr std::size_t kColumnsPerClaim = 8;
// A load or a teleport, as against the columns a walk brings into view.
constexpr std::size_t kLoggedBatchColumns = 256;

std::uint32_t big_endian_u32(const std::uint8_t* bytes) noexcept {
    return (std::uint32_t{bytes[0]} << 24) | (std::uint32_t{bytes[1]} << 16)
        | (std::uint32_t{bytes[2]} << 8) | bytes[3];
}

std::size_t reader_thread_count() noexcept {
    return std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2, 2, 16);
}

}  // namespace

// An open r.X.Z.mca and the sectors its header gives each chunk (RegionFile), as
// they stood when opened. The server keeps writing it, so it lives as long as a
// batch of reads and is shared with the server for reading, writing and deleting;
// a chunk it moves in the meantime reads torn and is left to the server.
struct RegionColumnReader::RegionFile {
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
#endif
    std::array<std::uint32_t, kHeaderOffsets> offsets{};

    ~RegionFile() {
#if defined(_WIN32)
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
        }
#endif
    }

    bool open(const std::filesystem::path& path) {
#if defined(_WIN32)
        file = CreateFileW(
            path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            return false;
        }
        std::array<std::uint8_t, kHeaderOffsets * 4> header;
        if (!read_at(0, header.data(), header.size())) {
            return false;
        }
        for (std::size_t i = 0; i < kHeaderOffsets; ++i) {
            offsets[i] = big_endian_u32(header.data() + i * 4);
        }
        return true;
#else
        (void)path;
        return false;
#endif
    }

    bool read_at(const std::uint64_t offset, void* out, const std::size_t bytes) const {
#if defined(_WIN32)
        OVERLAPPED at{};
        at.Offset = static_cast<DWORD>(offset);
        at.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD got = 0;
        return ReadFile(file, out, static_cast<DWORD>(bytes), &got, &at) != 0 && got == bytes;
#else
        (void)offset;
        (void)out;
        (void)bytes;
        return false;
#endif
    }
};

struct RegionColumnReader::Run {
    explicit Run(World next)
        : world(std::move(next)), tables(*world.registry, world.biomes, world.chunks) {}

    World world;
    scene::RegionChunkTables tables;
    bool ended = false;  // under gate_
    std::mutex files_mutex;
    std::unordered_map<std::uint64_t, std::shared_ptr<RegionFile>> files;  // null: none on disk
};

RegionColumnReader::RegionColumnReader(Target target) : target_(std::move(target)) {}

RegionColumnReader::~RegionColumnReader() {
    stop();
}

std::uint64_t RegionColumnReader::key_of(const int x, const int z) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 32)
        | static_cast<std::uint32_t>(z);
}

// ChunkTrackingView.isWithinDistance(..., includeNeighbors = true), what the server
// sends: max(0, |dx| - 2)^2 + max(0, |dz| - 2)^2 < viewDistance^2.
bool RegionColumnReader::in_view(const View& view, const int x, const int z) noexcept {
    const std::int64_t dx = std::max(0, std::abs(x - view.center_x) - 2);
    const std::int64_t dz = std::max(0, std::abs(z - view.center_z) - 2);
    return dx * dx + dz * dz < static_cast<std::int64_t>(view.radius) * view.radius;
}

void RegionColumnReader::begin(World world) {
    end();
    auto run = std::make_shared<Run>(std::move(world));
    std::lock_guard lock(mutex_);
    if (workers_.empty()) {
        stop_requested_ = false;
        const std::size_t count = reader_thread_count();
        workers_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            workers_.emplace_back(&RegionColumnReader::worker_main, this);
            diag::name_thread(workers_.back(), (L"r2-region-" + std::to_wstring(i)).c_str());
        }
    }
    read_.store(0, std::memory_order_relaxed);
    absent_.store(0, std::memory_order_relaxed);
    not_full_.store(0, std::memory_order_relaxed);
    unreadable_.store(0, std::memory_order_relaxed);
    run_ = std::move(run);
}

void RegionColumnReader::view(const int center_x, const int center_z, const int radius) {
    std::lock_guard lock(mutex_);
    if (run_ == nullptr || radius <= 0) {
        return;
    }
    view_ = View{true, center_x, center_z, radius};
    // Before any column of this view: the store takes a column only inside its view.
    target_.view(run_->world.chunks.dimension_id_hash, center_x, center_z, radius, run_->world.world_generation);
    std::erase_if(requested_, [this](const std::uint64_t key) {
        return !in_view(view_, static_cast<int>(key >> 32), static_cast<int>(static_cast<std::uint32_t>(key)));
    });
    std::erase_if(queue_, [this](const Position& position) { return !in_view(view_, position.x, position.z); });
    const bool drained = queue_.empty() && in_flight_ == 0;
    const std::size_t before = queue_.size();
    const std::uint64_t dimension = run_->world.chunks.dimension_id_hash;
    for (int x = center_x - radius - 2; x <= center_x + radius + 2; ++x) {
        for (int z = center_z - radius - 2; z <= center_z + radius + 2; ++z) {
            if (in_view(view_, x, z) && requested_.insert(key_of(x, z)).second
                && !(target_.holds && target_.holds(dimension, x, z))) {
                queue_.push_back(Position{x, z});
            }
        }
    }
    if (queue_.size() == before) {
        return;
    }
    if (drained) {
        batch_started_ = std::chrono::steady_clock::now();
        batch_columns_ = 0;
    }
    batch_columns_ += queue_.size() - before;
    std::sort(queue_.begin(), queue_.end(), [center_x, center_z](const Position& a, const Position& b) {
        const std::int64_t ax = a.x - center_x;
        const std::int64_t az = a.z - center_z;
        const std::int64_t bx = b.x - center_x;
        const std::int64_t bz = b.z - center_z;
        return ax * ax + az * az > bx * bx + bz * bz;
    });
    work_cv_.notify_all();
}

void RegionColumnReader::end() noexcept {
    std::unique_lock gate(gate_);
    std::lock_guard lock(mutex_);
    if (run_ != nullptr) {
        run_->ended = true;
        run_.reset();
    }
    view_ = View{};
    queue_.clear();
    requested_.clear();
}

void RegionColumnReader::stop() noexcept {
    end();
    std::vector<std::thread> workers;
    {
        std::lock_guard lock(mutex_);
        stop_requested_ = true;
        workers.swap(workers_);
    }
    work_cv_.notify_all();
    for (std::thread& worker : workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

RegionColumnReader::Counts RegionColumnReader::counts() const noexcept {
    Counts counts;
    {
        std::lock_guard lock(mutex_);
        counts.pending = queue_.size() + in_flight_;
    }
    counts.read = read_.load(std::memory_order_relaxed);
    counts.absent = absent_.load(std::memory_order_relaxed);
    counts.not_full = not_full_.load(std::memory_order_relaxed);
    counts.unreadable = unreadable_.load(std::memory_order_relaxed);
    return counts;
}

void RegionColumnReader::worker_main() {
#if defined(_WIN32)
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    std::vector<std::uint8_t> sectors;
    std::vector<std::uint8_t> nbt(kFirstNbtBytes);
    std::unique_lock lock(mutex_);
    for (;;) {
        work_cv_.wait(lock, [this] { return stop_requested_ || !queue_.empty(); });
        if (stop_requested_) {
            return;
        }
        const std::shared_ptr<Run> run = run_;
        std::array<Position, kColumnsPerClaim> claim;
        std::size_t claimed = 0;
        while (claimed < claim.size() && !queue_.empty()) {
            claim[claimed++] = queue_.back();
            queue_.pop_back();
        }
        in_flight_ += claimed;
        lock.unlock();
        for (std::size_t i = 0; i < claimed && run != nullptr; ++i) {
            try {
                read_column(*run, claim[i], sectors, nbt);
            } catch (...) {
                unreadable_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        lock.lock();
        in_flight_ -= claimed;
        if (queue_.empty() && in_flight_ == 0 && run != nullptr) {
            // Nothing stays open while nothing is read, and a later batch sees the
            // header as the server has since left it.
            {
                std::lock_guard files(run->files_mutex);
                run->files.clear();
            }
            if (batch_columns_ >= kLoggedBatchColumns && target_.log) {
                const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - batch_started_).count();
                target_.log("NATIVE_RENDERER_REGION_READ columns=" + std::to_string(batch_columns_)
                    + " read=" + std::to_string(read_.load(std::memory_order_relaxed))
                    + " absent=" + std::to_string(absent_.load(std::memory_order_relaxed))
                    + " notFull=" + std::to_string(not_full_.load(std::memory_order_relaxed))
                    + " unreadable=" + std::to_string(unreadable_.load(std::memory_order_relaxed))
                    + " millis=" + std::to_string(millis));
            }
            batch_columns_ = 0;
        }
    }
}

std::shared_ptr<RegionColumnReader::RegionFile> RegionColumnReader::open_region(
    Run& run, const int region_x, const int region_z) {
    const std::uint64_t key = key_of(region_x, region_z);
    std::lock_guard lock(run.files_mutex);
    const auto found = run.files.find(key);
    if (found != run.files.end()) {
        return found->second;
    }
    auto file = std::make_shared<RegionFile>();
    const std::filesystem::path path = run.world.region_dir
        / ("r." + std::to_string(region_x) + "." + std::to_string(region_z) + ".mca");
    if (!file->open(path)) {
        file.reset();
    }
    run.files.emplace(key, file);
    return file;
}

void RegionColumnReader::read_column(
    Run& run,
    const Position position,
    std::vector<std::uint8_t>& sectors,
    std::vector<std::uint8_t>& nbt) {
    const std::shared_ptr<RegionFile> file = open_region(run, position.x >> 5, position.z >> 5);
    const std::uint32_t entry = file == nullptr
        ? 0u : file->offsets[static_cast<std::size_t>((position.x & 31) + (position.z & 31) * 32)];
    const std::size_t first_sector = entry >> 8;
    const std::size_t sector_count = entry & 0xFFu;
    if (first_sector == 0 || sector_count == 0) {
        absent_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // A big-endian length that counts the kind byte, the kind, the compressed bytes.
    sectors.resize(sector_count * kSectorBytes);
    if (!file->read_at(first_sector * kSectorBytes, sectors.data(), sectors.size())) {
        unreadable_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const std::size_t length = big_endian_u32(sectors.data());
    if (length < 2 || length > sectors.size() - 4 || sectors[4] != kDeflated) {
        unreadable_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    int inflated = -1;
    for (;;) {
        inflated = stbi_zlib_decode_buffer(
            reinterpret_cast<char*>(nbt.data()),
            static_cast<int>(nbt.size()),
            reinterpret_cast<const char*>(sectors.data() + 5),
            static_cast<int>(length - 1));
        if (inflated >= 0 || nbt.size() >= kMostNbtBytes) {
            break;
        }
        nbt.resize(nbt.size() * 2);
    }
    if (inflated < 0) {
        unreadable_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    scene::TerrainColumn column;
    switch (scene::decode_region_chunk(
        std::span<const std::uint8_t>(nbt.data(), static_cast<std::size_t>(inflated)),
        run.tables,
        position.x,
        position.z,
        column)) {
    case scene::RegionChunkOutcome::Decoded:
        deliver(run, std::move(column));
        break;
    case scene::RegionChunkOutcome::NotFull:
        not_full_.fetch_add(1, std::memory_order_relaxed);
        break;
    case scene::RegionChunkOutcome::Unreadable:
        unreadable_.fetch_add(1, std::memory_order_relaxed);
        break;
    }
}

void RegionColumnReader::deliver(Run& run, scene::TerrainColumn column) {
    std::shared_lock gate(gate_);
    if (!run.ended) {
        target_.column(std::move(column), run.world.world_generation);
        read_.fetch_add(1, std::memory_order_relaxed);
    }
}

}  // namespace renderer::scene_async
