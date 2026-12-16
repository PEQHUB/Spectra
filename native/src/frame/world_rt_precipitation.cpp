#include "world_rt_precipitation.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include "../device/gpu_allocator.h"
#include "../mesh/biome_climate.h"
#include "../scene/terrain_store.h"

namespace renderer::frame {
namespace {

// The map's tiles (world_rt_precipitation.h): 128 x 128 slots of 16 x 16
// records of 4 bytes; then each slot's 16 cells' cover, then its chunk's,
// 16 bytes each (mesh::PrecipitationCover).
constexpr std::uint32_t kMapChunks = kWorldRtPrecipitationMapSize / 16;
constexpr std::uint32_t kSlots = kMapChunks * kMapChunks;
constexpr VkDeviceSize kTileBytes = 256 * sizeof(std::uint32_t);
constexpr VkDeviceSize kCellsBytes = 16 * sizeof(mesh::PrecipitationCover);
constexpr VkDeviceSize kChunkBytes = sizeof(mesh::PrecipitationCover);
constexpr VkDeviceSize kCellsOffset = kSlots * kTileBytes;
constexpr VkDeviceSize kChunksOffset = kCellsOffset + kSlots * kCellsBytes;
constexpr VkDeviceSize kMapBytes = kChunksOffset + kSlots * kChunkBytes;
// A tile's upload: its records, cells and chunk.
constexpr VkDeviceSize kUploadStride = kTileBytes + kCellsBytes + kChunkBytes;
// Tiles a frame takes in from the terrain and copies to the map: more than
// it sends in one (some 30 at a render distance 32 spawn), so a frame takes
// all of them, and remaking the map takes a few frames rather than one long
// one.
constexpr std::uint32_t kUploadTiles = 1024;

std::uint64_t chunk_key(const int chunk_x, const int chunk_z) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(chunk_x)) << 32)
        | static_cast<std::uint32_t>(chunk_z);
}

// No chunk: the key of chunk x and z INT32_MIN, which no level holds (the
// world's border is 1,875,000 chunks out).
constexpr std::uint64_t kNoChunk = 0x8000000080000000ull;

int chunk_x_of(const std::uint64_t key) noexcept {
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(key >> 32));
}

int chunk_z_of(const std::uint64_t key) noexcept {
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(key));
}

std::uint32_t slot_of(const int chunk_x, const int chunk_z) noexcept {
    return (static_cast<std::uint32_t>(chunk_z) & (kMapChunks - 1)) * kMapChunks
        + (static_cast<std::uint32_t>(chunk_x) & (kMapChunks - 1));
}

// The tag the map keeps with a tile, its chunk's x and z past the 128 its
// slots wrap at, which the trace checks: a slot whose copy has not yet
// replaced another chunk's is not read as this one's.
std::uint32_t chunk_tag(const int chunk_x, const int chunk_z) noexcept {
    return (static_cast<std::uint32_t>(chunk_x >> 7) & 0xFFFFu)
        | ((static_cast<std::uint32_t>(chunk_z >> 7) & 0xFFFFu) << 16);
}

std::uint32_t unknown_records(const std::array<std::uint32_t, 256>& records) noexcept {
    std::uint32_t unknown = 0;
    for (const std::uint32_t record : records) {
        unknown += (record >> 26) == mesh::kPrecipitationUnknown ? 1u : 0u;
    }
    return unknown;
}

// What a frame copied, until it is submitted.
struct FrameUploads {
    bool recorded = false;
    bool cleared = false;
    std::uint32_t count = 0;
    std::array<std::uint16_t, kUploadTiles> slots{};
};

// A batch of tiles from the terrain, and the epoch of the replay it follows.
struct TileBatch {
    std::uint32_t epoch = 0;
    std::vector<scene::TerrainPrecipitationTile> tiles;
};

struct State {
    // From the terrain's ingest thread: its batches of tiles, each copied
    // before the lock, which only moves them in.
    std::mutex inbox_mutex;
    std::vector<TileBatch> inbox;
    std::atomic<bool> lost{false};
    std::atomic<std::uint64_t> tiles_lost{0};
    // Below: the frame thread's. The replay the map needs, and its epoch,
    // which every remake advances. The batches taken from the inbox, the next
    // tile to apply, and the world and dimension the map is of.
    WorldRtPrecipitationReplay replay{};
    std::uint32_t epoch = 0;
    std::vector<TileBatch> taken;
    std::size_t taken_batch = 0;
    std::size_t taken_next = 0;
    std::uint64_t world = 0;
    std::uint64_t dimension = 0;
    std::uint64_t replays = 0;
    // Each slot's chunk and tile, as the map is to hold them, and the
    // unknown columns among them.
    std::vector<std::uint64_t> owners;
    std::vector<scene::TerrainPrecipitationTile> tiles;
    std::vector<std::uint16_t> unknown;
    std::uint64_t unknown_total = 0;
    // The slots to copy to the map, first in first out, each once; and
    // whether the map is to be emptied first.
    std::vector<std::uint16_t> ring;
    std::vector<std::uint8_t> queued;
    std::uint32_t ring_head = 0;
    std::uint32_t ring_count = 0;
    bool clear = true;
    bool bounds_stale = true;
    bool bounds_known = false;
    std::int32_t bounds[4]{};
    bool mapped = false;
    device::BufferResource map{};
    VkDeviceAddress map_address = 0;
    std::vector<device::BufferResource> staging;
    std::vector<FrameUploads> frames;
    std::vector<VkBufferCopy> copies;
};

State& state() {
    static State instance;
    return instance;
}

void queue_back(State& s, const std::uint32_t slot) noexcept {
    if (s.queued[slot] != 0) {
        return;
    }
    s.queued[slot] = 1;
    s.ring[(s.ring_head + s.ring_count) % kSlots] = static_cast<std::uint16_t>(slot);
    ++s.ring_count;
}

void queue_front(State& s, const std::uint32_t slot) noexcept {
    if (s.queued[slot] != 0) {
        return;
    }
    s.queued[slot] = 1;
    s.ring_head = (s.ring_head + kSlots - 1) % kSlots;
    s.ring[s.ring_head] = static_cast<std::uint16_t>(slot);
    ++s.ring_count;
}

// The map emptied, then every slot that holds a chunk copied back in.
void refill(State& s) noexcept {
    s.clear = true;
    std::fill(s.queued.begin(), s.queued.end(), std::uint8_t{0});
    s.ring_head = 0;
    s.ring_count = 0;
    for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
        if (s.owners[slot] != kNoChunk) {
            queue_back(s, slot);
        }
    }
}

// The map made again for `dimension`: emptied, its slots dropped, and the
// terrain asked for the dimension's every tile, in a new epoch. Batches of an
// older one are left out (take): a tile queued before the replay may be of a
// column the terrain has dropped since, whose removal was lost.
void remake(State& s, const std::uint64_t dimension) noexcept {
    std::fill(s.owners.begin(), s.owners.end(), kNoChunk);
    std::fill(s.unknown.begin(), s.unknown.end(), std::uint16_t{0});
    s.unknown_total = 0;
    s.bounds_stale = true;
    s.dimension = dimension;
    ++s.epoch;
    refill(s);
    if (dimension != 0) {
        s.replay = WorldRtPrecipitationReplay{dimension, s.epoch};
        ++s.replays;
    }
}

void apply(State& s, const scene::TerrainPrecipitationTile& tile) noexcept {
    const std::uint64_t key = chunk_key(tile.chunk_x, tile.chunk_z);
    const std::uint32_t slot = slot_of(tile.chunk_x, tile.chunk_z);
    if (tile.removed) {
        // A chunk that left; the slot may hold another by now.
        if (s.owners[slot] != key) {
            return;
        }
        s.owners[slot] = kNoChunk;
        s.bounds_stale = true;
    } else {
        // The latest chunk to arrive holds its slot; the one it replaces, as
        // far off as the slots wrap, is about to leave.
        if (s.owners[slot] != key) {
            s.owners[slot] = key;
            s.bounds_stale = true;
        }
        s.tiles[slot] = tile;
    }
    s.unknown_total -= s.unknown[slot];
    s.unknown[slot] = tile.removed ? 0 : static_cast<std::uint16_t>(unknown_records(tile.records));
    s.unknown_total += s.unknown[slot];
    queue_back(s, slot);
}

// Up to an upload's worth of the tiles from the inbox, in order; those of
// another epoch, world or dimension than the map's are left out, as remaking
// the map brings them all again. The frame never waits on the inbox: one the
// terrain holds is taken the next frame.
void take(State& s) noexcept {
    if (s.taken_batch >= s.taken.size()) {
        // Spent batches are freed here, which cannot fail.
        s.taken.clear();
        s.taken_batch = 0;
        s.taken_next = 0;
        std::unique_lock lock(s.inbox_mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            return;
        }
        s.taken.swap(s.inbox);
    }
    std::uint32_t done = 0;
    while (s.taken_batch < s.taken.size() && done < kUploadTiles) {
        const TileBatch& batch = s.taken[s.taken_batch];
        const std::size_t count = batch.epoch == s.epoch ? batch.tiles.size() : 0;
        for (; s.taken_next < count && done < kUploadTiles; ++s.taken_next, ++done) {
            const scene::TerrainPrecipitationTile& tile = batch.tiles[s.taken_next];
            if (s.dimension != 0 && tile.world_generation == s.world && tile.dimension_id_hash == s.dimension) {
                apply(s, tile);
            }
        }
        if (s.taken_next >= count) {
            ++s.taken_batch;
            s.taken_next = 0;
        }
    }
}

// The chunks the map holds, kept within 63 of the camera's so that no two
// of them share a slot (the slots' tags cover the frames a teleport's
// copies take).
void map_bounds(State& s, const double camera_x, const double camera_z, std::int32_t (&out)[4]) noexcept {
    if (s.bounds_stale) {
        s.bounds_stale = false;
        s.bounds_known = false;
        for (const std::uint64_t owner : s.owners) {
            if (owner == kNoChunk) {
                continue;
            }
            const int x = chunk_x_of(owner);
            const int z = chunk_z_of(owner);
            if (!s.bounds_known) {
                s.bounds[0] = s.bounds[2] = x;
                s.bounds[1] = s.bounds[3] = z;
                s.bounds_known = true;
            }
            s.bounds[0] = std::min(s.bounds[0], x);
            s.bounds[1] = std::min(s.bounds[1], z);
            s.bounds[2] = std::max(s.bounds[2], x);
            s.bounds[3] = std::max(s.bounds[3], z);
        }
    }
    if (!s.bounds_known || !std::isfinite(camera_x) || !std::isfinite(camera_z)) {
        return;
    }
    const auto chunk = [](const double block) {
        return static_cast<std::int32_t>(std::floor(std::clamp(block, -3.0e7, 3.0e7) / 16.0));
    };
    const std::int32_t x = chunk(camera_x);
    const std::int32_t z = chunk(camera_z);
    out[0] = std::max(s.bounds[0], x - 63);
    out[1] = std::max(s.bounds[1], z - 63);
    out[2] = std::min(s.bounds[2], x + 63);
    out[3] = std::min(s.bounds[3], z + 63);
}

// Whether rain, and whether snow, may fall within `reach` of the camera: a
// column that rains or snows near it with its snow line above the reach's
// bottom, or below its top. The drops of each are drawn only where it may.
std::int32_t falling_near(const State& s, const double camera_x, const double camera_y, const double camera_z,
        const double reach) noexcept {
    if (!std::isfinite(camera_x) || !std::isfinite(camera_y) || !std::isfinite(camera_z)) {
        return 0;
    }
    const auto chunk = [](const double block) {
        return static_cast<int>(std::floor(std::clamp(block, -3.0e7, 3.0e7) / 16.0));
    };
    std::int32_t near = 0;
    for (int z = chunk(camera_z - reach); z <= chunk(camera_z + reach); ++z) {
        for (int x = chunk(camera_x - reach); x <= chunk(camera_x + reach); ++x) {
            const std::uint32_t slot = slot_of(x, z);
            const scene::TerrainPrecipitationTile& tile = s.tiles[slot];
            if (s.owners[slot] != chunk_key(x, z) || tile.snow_low > tile.snow_high) {
                continue;
            }
            near |= tile.snow_high > camera_y - reach ? 1 : 0;
            near |= tile.snow_low < camera_y + reach ? 2 : 0;
        }
    }
    return near;
}

}  // namespace

void submit_world_rt_precipitation(
    const std::span<const scene::TerrainPrecipitationTile> tiles, const std::uint32_t epoch) noexcept {
    if (tiles.empty()) {
        return;
    }
    State& s = state();
    try {
        TileBatch batch{epoch, std::vector<scene::TerrainPrecipitationTile>(tiles.begin(), tiles.end())};
        const std::scoped_lock lock(s.inbox_mutex);
        s.inbox.push_back(std::move(batch));
    } catch (...) {
        // Counted, and the map made again from the terrain's tiles.
        s.tiles_lost.fetch_add(tiles.size(), std::memory_order_relaxed);
        s.lost.store(true, std::memory_order_release);
    }
}

void note_world_rt_precipitation_lost() noexcept {
    state().lost.store(true, std::memory_order_release);
}

WorldRtPrecipitationReplay take_world_rt_precipitation_replay() noexcept {
    return std::exchange(state().replay, WorldRtPrecipitationReplay{});
}

void configure_world_rt_precipitation(device::GpuRuntimeContext runtime, const std::size_t slot_count) {
    State& s = state();
    destroy_world_rt_precipitation(runtime);
    s.owners.assign(kSlots, kNoChunk);
    s.tiles.assign(kSlots, scene::TerrainPrecipitationTile{});
    s.unknown.assign(kSlots, 0);
    s.ring.assign(kSlots, 0);
    s.queued.assign(kSlots, 0);
    s.frames.assign(slot_count, FrameUploads{});
    s.copies.assign(3 * kUploadTiles, VkBufferCopy{});
    s.map = device::create_buffer(
        runtime,
        kMapBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        device::GpuMemoryPool::general,
        16);
    s.map_address = device::buffer_address(runtime, s.map);
    s.staging.resize(slot_count);
    for (device::BufferResource& staging : s.staging) {
        staging = device::create_buffer(
            runtime,
            kUploadTiles * kUploadStride,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            device::GpuMemoryPool::general,
            16);
    }
    // A new map holds nothing: its dimension is made again from the
    // terrain's tiles at the next frame.
    s.dimension = 0;
    s.clear = true;
}

WorldRtPrecipitationFrame prepare_world_rt_precipitation(const std::uint64_t world_generation,
    const std::uint64_t dimension, const double camera_x, const double camera_y, const double camera_z,
    const double reach) noexcept {
    State& s = state();
    WorldRtPrecipitationFrame frame{};
    if (s.owners.size() != kSlots) {
        return frame;
    }
    if (world_generation != s.world) {
        s.world = world_generation;
        remake(s, dimension);
    } else if (dimension != 0 && dimension != s.dimension) {
        remake(s, dimension);
    } else if (s.lost.exchange(false, std::memory_order_acq_rel)) {
        remake(s, s.dimension);
    }
    take(s);
    s.mapped = s.dimension != 0 && s.dimension == dimension;
    if (s.mapped) {
        map_bounds(s, camera_x, camera_z, frame.bounds);
        frame.near = falling_near(s, camera_x, camera_y, camera_z, reach);
    }
    frame.mapped = s.mapped;
    frame.unknown_columns = s.mapped ? s.unknown_total : 0;
    frame.tiles_lost = s.tiles_lost.load(std::memory_order_relaxed);
    frame.replays = s.replays;
    return frame;
}

VkDeviceAddress record_world_rt_precipitation(const std::uint32_t slot_index, const VkCommandBuffer cmd) noexcept {
    State& s = state();
    if (s.map.buffer == VK_NULL_HANDLE || slot_index >= s.staging.size() || s.staging[slot_index].mapped == nullptr
        || s.frames.size() != s.staging.size() || s.copies.size() < 3 * kUploadTiles) {
        return 0;
    }
    // A frame recorded and never submitted (each is committed before the
    // next is recorded): what it was to copy is copied again; had it
    // emptied the map, the frames since may have copied over what it was to
    // empty, so the map is filled again from nothing.
    for (FrameUploads& earlier : s.frames) {
        if (!earlier.recorded) {
            continue;
        }
        if (earlier.cleared) {
            refill(s);
        } else {
            for (std::uint32_t i = earlier.count; i > 0; --i) {
                queue_front(s, earlier.slots[i - 1]);
            }
        }
        earlier.recorded = false;
        earlier.cleared = false;
        earlier.count = 0;
    }
    FrameUploads& uploads = s.frames[slot_index];
    uploads.recorded = true;
    auto* const staging = static_cast<std::uint8_t*>(s.staging[slot_index].mapped);
    std::uint32_t copy_count = 0;
    while (s.ring_count > 0 && uploads.count < kUploadTiles) {
        const std::uint32_t slot = s.ring[s.ring_head];
        s.ring_head = (s.ring_head + 1) % kSlots;
        --s.ring_count;
        s.queued[slot] = 0;
        uploads.slots[uploads.count] = static_cast<std::uint16_t>(slot);
        const VkDeviceSize at = uploads.count++ * kUploadStride;
        const std::uint64_t owner = s.owners[slot];
        if (owner != kNoChunk) {
            const scene::TerrainPrecipitationTile& tile = s.tiles[slot];
            mesh::PrecipitationCover chunk = tile.chunk;
            chunk.v[3] = chunk_tag(chunk_x_of(owner), chunk_z_of(owner));
            std::memcpy(staging + at, tile.records.data(), kTileBytes);
            std::memcpy(staging + at + kTileBytes, tile.cells.data(), kCellsBytes);
            std::memcpy(staging + at + kTileBytes + kCellsBytes, &chunk, kChunkBytes);
        } else {
            std::memset(staging + at, 0, kUploadStride);
        }
        s.copies[copy_count++] = VkBufferCopy{at, slot * kTileBytes, kTileBytes};
        s.copies[copy_count++] = VkBufferCopy{at + kTileBytes, kCellsOffset + slot * kCellsBytes, kCellsBytes};
        s.copies[copy_count++] = VkBufferCopy{at + kTileBytes + kCellsBytes, kChunksOffset + slot * kChunkBytes,
            kChunkBytes};
    }
    if (s.clear || copy_count > 0) {
        // Earlier frames' passes may still read the map: the copies wait for
        // them, and this frame's passes for the copies.
        constexpr VkPipelineStageFlags readers =
            VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        vkCmdPipelineBarrier(cmd, readers, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
        if (s.clear) {
            vkCmdFillBuffer(cmd, s.map.buffer, 0, kMapBytes, 0);
            s.clear = false;
            uploads.cleared = true;
            if (copy_count > 0) {
                VkMemoryBarrier filled{};
                filled.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                filled.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                filled.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                    &filled, 0, nullptr, 0, nullptr);
            }
        }
        if (copy_count > 0) {
            vkCmdCopyBuffer(cmd, s.staging[slot_index].buffer, s.map.buffer, copy_count, s.copies.data());
        }
        VkMemoryBarrier copied{};
        copied.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        copied.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        copied.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, readers, 0, 1, &copied, 0, nullptr, 0, nullptr);
    }
    return s.mapped ? s.map_address : 0;
}

void commit_world_rt_precipitation(const std::uint32_t slot_index) noexcept {
    State& s = state();
    if (slot_index < s.frames.size()) {
        FrameUploads& uploads = s.frames[slot_index];
        uploads.recorded = false;
        uploads.cleared = false;
        uploads.count = 0;
    }
}

void destroy_world_rt_precipitation(device::GpuRuntimeContext runtime) {
    State& s = state();
    for (device::BufferResource& staging : s.staging) {
        device::destroy_buffer(runtime, staging);
    }
    device::destroy_buffer(runtime, s.map);
    s.staging.clear();
    s.map_address = 0;
    s.frames.clear();
    s.dimension = 0;
    s.mapped = false;
    s.clear = true;
}

}  // namespace renderer::frame
