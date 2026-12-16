#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <shared_mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mesh/biome_climate.h"
#include "mesh/biome_tint_blend.h"
#include "r2/r2_packet.h"
#include "seam/chunk_section_decoder.h"
#include "seam/decoded_section.h"
#include "seam/terrain_work_rank.h"

// Native block store for the terrain seam (GOAL.md G1 items 1 and 10): one
// record per section, keyed by a packed 64-bit integer, holding the section
// as Minecraft encodes it (palette plus packed longs) and a content hash.
// It decides when a section may be meshed (neighbour rule) and builds the
// mesher input, including native biome tints.
//
// Key layout (TerrainKey):
//   bits 63..56  dimension slot, an index into a small dimensionIdHash table
//   bits 55..44  section Y + 2048
//   bits 43..22  chunk X + 2^21
//   bits 21..0   chunk Z + 2^21
// A column key is a section key with the Y field zero.

namespace renderer::scene {

using TerrainClock = std::chrono::steady_clock;

struct TerrainKey {
    static constexpr int kSlotCount = 256;
    static constexpr int kMinSectionY = -2048;
    static constexpr int kMaxSectionY = 2047;
    static constexpr int kMinChunk = -(1 << 21);
    static constexpr int kMaxChunk = (1 << 21) - 1;

    static bool section_y_in_range(std::int64_t y) noexcept {
        return y >= kMinSectionY && y <= kMaxSectionY;
    }
    static bool chunk_in_range(std::int64_t c) noexcept {
        return c >= kMinChunk && c <= kMaxChunk;
    }
    static std::uint64_t column(std::uint32_t slot, int chunk_x, int chunk_z) noexcept {
        return (static_cast<std::uint64_t>(slot) << 56)
            | (static_cast<std::uint64_t>(chunk_x - kMinChunk) << 22)
            | static_cast<std::uint64_t>(chunk_z - kMinChunk);
    }
    static std::uint64_t section(std::uint64_t column_key, int section_y) noexcept {
        return column_key | (static_cast<std::uint64_t>(section_y - kMinSectionY) << 44);
    }
    static std::uint32_t slot_of(std::uint64_t key) noexcept {
        return static_cast<std::uint32_t>(key >> 56);
    }
    static int section_y_of(std::uint64_t key) noexcept {
        return static_cast<int>((key >> 44) & 0xFFFu) + kMinSectionY;
    }
    static int chunk_x_of(std::uint64_t key) noexcept {
        return static_cast<int>((key >> 22) & 0x3FFFFFu) + kMinChunk;
    }
    static int chunk_z_of(std::uint64_t key) noexcept {
        return static_cast<int>(key & 0x3FFFFFu) + kMinChunk;
    }
    static std::uint64_t column_of(std::uint64_t key) noexcept {
        return key & ~(std::uint64_t{0xFFF} << 44);
    }
};

// A section whose mesh must be (re)built. The epoch is unique and increasing
// across the store; it is the section's mesh revision.
struct TerrainMeshDemand {
    std::uint64_t key = 0;
    std::uint64_t dimension_id_hash = 0;
    int x = 0;
    int y = 0;
    int z = 0;
    std::uint64_t epoch = 0;
    std::uint64_t content_hash = 0;
    // Chebyshev ring and squared distance, in chunks, from the client view
    // centre; meshing runs nearest first.
    std::uint32_t view_ring = seam::kTerrainWorkRingRankUnknown;
    float view_distance_squared = std::numeric_limits<float>::max();
    // Wholly under the column's lowest surface, by a section at least: the terrain's
    // surface goes first (seam::kTerrainWorkFlagUnderground).
    bool underground = false;
    // The section has content no frame has shown yet: its time to visible
    // starts at received_at (the JNI call that delivered the content).
    bool starts_visibility_wait = false;
    TerrainClock::time_point received_at{};
};

// A section that had a mesh demand and left the store.
struct TerrainRemovedSection {
    std::uint64_t key = 0;
    std::uint64_t dimension_id_hash = 0;
    int x = 0;
    int y = 0;
    int z = 0;
};

// A chunk column's precipitation records (mesh/biome_climate.h), index
// (z & 15) << 4 | (x & 15), as the column now stands; or, removed, that it
// left the store.
struct TerrainPrecipitationTile {
    std::uint64_t world_generation = 0;
    std::uint64_t dimension_id_hash = 0;
    int chunk_x = 0;
    int chunk_z = 0;
    bool removed = false;
    std::array<std::uint32_t, 256> records{};
    // The cover of its 4 x 4 cells (cell (z >> 2) << 2 | (x >> 2)) and of
    // the whole chunk; and the lowest and highest y snow starts at over its
    // columns that rain or snow (low past high for none).
    std::array<mesh::PrecipitationCover, 16> cells{};
    mesh::PrecipitationCover chunk{};
    int snow_low = mesh::kSnowNowhere;
    int snow_high = mesh::kSnowEverywhere;
};

// What one or more store operations changed. Within a result every removal
// happened before every demand, so a commit withdraws `removed` first and
// then meshes `demands`. Precipitation tiles are in the order the store
// made them: a later tile of a column replaces an earlier one.
struct TerrainIngestResult {
    std::uint64_t world_generation = 0;
    std::vector<TerrainMeshDemand> demands;
    std::vector<TerrainRemovedSection> removed;
    std::vector<TerrainPrecipitationTile> precipitation;
    // Sections omitted because their bytes did not decode.
    std::uint64_t failed_sections = 0;

    bool empty() const noexcept {
        return demands.empty() && removed.empty() && precipitation.empty() && failed_sections == 0;
    }
    // Adds a result that happened after this one. A later removal drops the
    // earlier demands of that section, so removals-then-demands still gives
    // the order the store saw: a load then a remove leaves the section
    // removed, a remove then a load leaves it removed and demanded again.
    void append(TerrainIngestResult later);
};

// One section of a column on its way to the store, with what the store compares
// its content by.
struct TerrainColumnSection {
    int y = 0;
    bool ok = false;
    seam::ChunkSectionData data;
    std::uint64_t content_hash = 0;
    std::uint64_t biome_hash = 0;
};

// A column decoded outside the store's lock: a chunk packet's, or one read from
// the world's region file (scene/region_chunk_decoder.h).
struct TerrainColumn {
    R2ChunkColumn header{};
    std::vector<TerrainColumnSection> sections;
    // Records of a packet that ran out of bytes.
    std::uint64_t failed_sections = 0;
};

// Hashes the cells, not their encoding, so that the same section hashes the same
// from a packet and from a region file: the server's palette order and storage
// width follow the section's history, and saving packs it afresh.
void hash_terrain_section(TerrainColumnSection& section) noexcept;

enum class TerrainCoverage : std::uint8_t {
    Unknown,       // no record
    SettledEmpty,  // all air: there is nothing to mesh
    Meshed,        // has (or had) a mesh demand; residency decides the rest
    Waiting,       // waiting for its neighbour columns
};

struct TerrainStoreCounts {
    std::uint64_t section_count = 0;
    std::uint64_t waiting_section_count = 0;  // non-empty, column waits for neighbours
    std::uint64_t settled_empty_count = 0;    // all air, no mesh needed
    // Columns read from a region file whose packet has since come, by whether it
    // found every section as read; and the sections it had to change.
    std::uint64_t read_columns_confirmed = 0;
    std::uint64_t read_columns_corrected = 0;
    std::uint64_t read_sections_corrected = 0;
};

// The columns of the view's inner circle, the part of it vanilla draws
// (ChunkTrackingView.isInViewDistance), and how many of them the store holds.
struct TerrainViewColumns {
    std::uint32_t expected = 0;
    std::uint32_t held = 0;
};

class TerrainStore {
public:
    ~TerrainStore();

    // A column waits at most this long for its neighbours before it meshes:
    // about two of the server's chunk batches. A neighbour that comes later
    // (world generation can take seconds) re-meshes the column.
    static constexpr std::chrono::milliseconds kNeighbourWait{100};

    // One R2_PKT_CHUNK_COLUMN payload (the bytes after the packet header).
    // Never throws for bad content: undecodable sections are omitted and
    // counted in failed_sections.
    TerrainIngestResult apply_column(
        std::span<const std::uint8_t> payload,
        std::uint64_t world_generation,
        TerrainClock::time_point received_at,
        TerrainClock::time_point now);
    // A column read from the world's region file, while the store has none: the
    // packet is the server's word and may already be newer than the disk, so the
    // read one never replaces it, and it replaces the read one.
    TerrainIngestResult apply_read_column(
        TerrainColumn column,
        std::uint64_t world_generation,
        TerrainClock::time_point received_at,
        TerrainClock::time_point now);
    // The view the columns are read for, which the server is about to send too.
    TerrainIngestResult set_view(
        std::uint64_t dimension_id_hash,
        int center_x,
        int center_z,
        int radius,
        std::uint64_t world_generation);
    // One R2_PKT_CHUNK_COLUMN_REMOVE payload.
    TerrainIngestResult remove_column(
        std::span<const std::uint8_t> payload,
        std::uint64_t world_generation);
    // One R2_PKT_BIOME_COLORS payload. Changed colours re-mesh every meshed
    // section (tints); a changed climate remakes every precipitation tile.
    TerrainIngestResult set_biome_colors(std::span<const std::uint8_t> payload);
    // The precipitation tile of every column of the dimension the store
    // holds, as they stand, for a precipitation map made again
    // (frame/world_rt_precipitation.h).
    TerrainIngestResult precipitation_replay(std::uint64_t dimension_id_hash) const;
    // Meshes columns that waited kNeighbourWait for their neighbours.
    TerrainIngestResult expire_neighbour_waits(TerrainClock::time_point now);
    std::optional<TerrainClock::time_point> next_neighbour_deadline() const;

    // Builds the mesher input for the demand with this key and epoch; false
    // when the section is gone or has a newer demand.
    bool build_mesh_input(std::uint64_t key, std::uint64_t epoch, seam::DecodedSection& out) const;

    TerrainCoverage coverage(std::uint64_t dimension_id_hash, int x, int y, int z) const;
    // Wholly under its column's lowest surface (TerrainSectionDemand::underground).
    bool under_surface(std::uint64_t dimension_id_hash, int x, int y, int z) const;
    bool holds_column(std::uint64_t dimension_id_hash, int x, int z) const;
    void resolve_without_surface(std::uint64_t key, std::uint64_t epoch,
        std::uint64_t world, std::uint64_t resource);
    bool view_without_surface(std::uint64_t world, std::uint64_t resource,
        std::uint64_t dimension_id_hash, int x, int z) const;
    std::size_t dimension_count() const;
    bool holds_dimension(std::uint64_t dimension_id_hash) const;
    TerrainStoreCounts counts() const;
    TerrainViewColumns view_columns(std::uint64_t dimension_id_hash, int center_x, int center_z, int radius) const;
    // The blocks themselves go on a thread of their own: a world change clears from
    // the render thread, and a whole view of sections is many small frees.
    void clear();

private:
    struct Section {
        seam::PalettedContainerData blocks;
        seam::PalettedContainerData biomes;
        std::uint64_t content_hash = 0;
        std::uint64_t biome_hash = 0;
        std::uint64_t mesh_epoch = 0;  // 0: never needed a mesh
        std::uint64_t demand_round = 0;
        TerrainClock::time_point received_at{};
        bool empty = true;             // nonEmptyBlockCount == 0
        std::uint64_t no_surface_resource = 0;
        bool visibility_wait_pending = false;
    };
    struct Column {
        int min_section_y = 0;
        int section_count = 0;
        bool meshed = false;
        bool read_from_region = false;  // no packet has come for it yet
        TerrainClock::time_point arrived{};
        // R2ChunkColumn.motionBlocking and seaLevel, as the last packet of
        // the column gave them.
        std::array<std::int16_t, 256> heights{};
        int sea_level = 63;
        // The lowest of them, the lowest int while one is not known.
        int lowest_height = std::numeric_limits<int>::min();
    };
    struct View {
        bool valid = false;
        int center_x = 0;
        int center_z = 0;
        int radius = 0;
        // Held non-air sections and the subset resolved without geometry.
        std::size_t non_air = 0;
        std::size_t resolved = 0;
        std::uint64_t resolution_resource = 0;
    };
    struct Biomes {
        std::vector<mesh::BiomeColorEntry> entries;
        std::vector<mesh::BiomeClimate> climates;
        int blend_radius = 0;
    };

    std::uint32_t slot_for(std::uint64_t dimension_id_hash);
    std::optional<std::uint32_t> find_slot(std::uint64_t dimension_id_hash) const;
    TerrainIngestResult apply_decoded(
        TerrainColumn column,
        bool read_from_region,
        std::uint64_t world_generation,
        TerrainClock::time_point received_at,
        TerrainClock::time_point now);
    bool update_view(std::uint32_t slot, int center_x, int center_z, int radius, TerrainIngestResult& result);
    void mesh_columns_the_view_released(std::uint32_t slot, TerrainIngestResult& result);
    bool outside_view(std::uint32_t slot, int chunk_x, int chunk_z) const noexcept;
    bool column_ready(std::uint64_t column_key) const;
    void count(std::uint64_t key, const Section& section, bool column_meshed, int sign) noexcept;
    void demand(std::uint64_t key, TerrainIngestResult& result);
    void mesh_column(std::uint64_t column_key, Column& column, TerrainIngestResult& result);
    void remesh_column(std::uint64_t column_key, const Column& column, TerrainIngestResult& result);
    void demand_at(std::uint64_t column_key, int section_y, TerrainIngestResult& result);
    void erase_section(std::uint64_t key, bool column_meshed, TerrainIngestResult& result);
    void erase_column(std::uint64_t column_key, TerrainIngestResult& result);
    void evict_outside_view(std::uint32_t slot, TerrainIngestResult& result);
    void fill_tints(std::uint64_t key, const Section& section, seam::DecodedSection& out) const;
    void precipitation_tile(std::uint64_t column_key, const Column& column, TerrainIngestResult& result) const;

    mutable std::shared_mutex mutex_;
    std::vector<std::uint64_t> dimension_slots_;
    std::vector<View> views_;
    std::unordered_map<std::uint64_t, Section> sections_;
    std::unordered_map<std::uint64_t, Column> columns_;
    std::thread freeing_;  // the last clear's
    std::unordered_set<std::uint64_t> waiting_columns_;
    std::deque<std::pair<TerrainClock::time_point, std::uint64_t>> wait_deadlines_;
    Biomes biomes_;
    std::uint64_t world_generation_ = 0;
    std::uint64_t next_epoch_ = 0;
    std::uint64_t round_ = 0;
    std::uint64_t waiting_section_count_ = 0;
    std::uint64_t settled_empty_count_ = 0;
    std::uint64_t read_columns_confirmed_ = 0;
    std::uint64_t read_columns_corrected_ = 0;
    std::uint64_t read_sections_corrected_ = 0;
};

}  // namespace renderer::scene
