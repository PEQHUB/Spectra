#include "terrain_store.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>

#include "diag/thread_cpu.h"
#include "mesh/section_neighbor_context.h"
#include "r2/r2_packet.h"

namespace renderer::scene {
namespace {

constexpr std::uint32_t kFaceDown = 1u << 0;
constexpr std::uint32_t kFaceUp = 1u << 1;
constexpr std::uint32_t kFaceNorth = 1u << 2;
constexpr std::uint32_t kFaceSouth = 1u << 3;
constexpr std::uint32_t kFaceWest = 1u << 4;
constexpr std::uint32_t kFaceEast = 1u << 5;
constexpr std::uint32_t kAllFaces = 0x3Fu;
constexpr std::uint32_t kBiomesChanged = 1u << 6;

// The eight columns around a column, as (dx, dz): a section's halo reaches
// into their sections (mesh/section_neighbor_context.h).
constexpr std::array<std::array<int, 2>, 8> kAround{{
    {0, -1}, {0, 1}, {-1, 0}, {1, 0}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1},
}};

// The boundary layers of a section that its neighbour at this offset reads
// into its halo. Its cells lie where those layers meet, so they can only
// have changed if every one of the layers changed.
constexpr std::uint32_t faces_toward(const int dx, const int dy, const int dz) noexcept {
    return (dx < 0 ? kFaceWest : dx > 0 ? kFaceEast : 0u)
        | (dy < 0 ? kFaceDown : dy > 0 ? kFaceUp : 0u)
        | (dz < 0 ? kFaceNorth : dz > 0 ? kFaceSouth : 0u);
}

template <typename T>
T read_payload(const std::uint8_t* bytes) noexcept {
    T value{};
    std::memcpy(&value, bytes, sizeof(T));
    return value;
}

std::uint64_t mix(std::uint64_t hash, std::uint64_t value) noexcept {
    // FNV-1a over 64-bit words.
    hash ^= value;
    return hash * 0x100000001b3ULL;
}

// The cells in order; a container of one value hashes as that value however it
// is stored.
std::uint64_t container_hash(const seam::PalettedContainerData& container) noexcept {
    constexpr std::uint64_t kOffset = 0xcbf29ce484222325ULL;
    if (container.bits == 0) {
        return mix(kOffset, container.palette.front());
    }
    const std::uint32_t per_long = 64u / container.bits;
    const std::uint64_t mask = (std::uint64_t{1} << container.bits) - 1u;
    const bool listed = container.bits <= 8;
    const std::uint32_t first = container.get(0);
    std::uint32_t differ = 0;
    std::uint64_t hash = kOffset;
    std::uint32_t left = seam::kChunkSectionEntryCount;
    for (std::uint64_t word : container.data) {
        for (std::uint32_t i = 0; i < per_long && left != 0; ++i, --left) {
            const auto value = static_cast<std::uint32_t>(word & mask);
            const std::uint32_t id = listed ? container.palette[value] : value;
            differ |= id ^ first;
            hash = mix(hash, id);
            word >>= container.bits;
        }
    }
    return differ == 0 ? mix(kOffset, first) : hash;
}

// Entry index of the cell at position `i` (0..255) of the layer that faces
// the given neighbour, in the slice order section_neighbor_context.h reads:
// down/up (z << 4) | x, north/south (y << 4) | x, west/east (y << 4) | z.
std::uint32_t layer_entry(std::uint32_t face, std::uint32_t i) noexcept {
    const std::uint32_t a = i >> 4;
    const std::uint32_t b = i & 15u;
    switch (face) {
    case kFaceDown: return (0u << 8) | (a << 4) | b;
    case kFaceUp: return (15u << 8) | (a << 4) | b;
    case kFaceNorth: return (a << 8) | (0u << 4) | b;
    case kFaceSouth: return (a << 8) | (15u << 4) | b;
    case kFaceWest: return (a << 8) | (b << 4) | 0u;
    default: return (a << 8) | (b << 4) | 15u;  // kFaceEast
    }
}

// Faces of a section whose boundary layer differs between two contents.
std::uint32_t changed_faces(
    const seam::PalettedContainerData& before,
    const seam::PalettedContainerData& after) noexcept {
    std::uint32_t changed = 0;
    for (std::uint32_t face = kFaceDown; face <= kFaceEast; face <<= 1) {
        for (std::uint32_t i = 0; i < 256u; ++i) {
            const std::uint32_t entry = layer_entry(face, i);
            if (before.get(entry) != after.get(entry)) {
                changed |= face;
                break;
            }
        }
    }
    return changed;
}

}  // namespace

void hash_terrain_section(TerrainColumnSection& section) noexcept {
    if (section.ok) {
        section.biome_hash = container_hash(section.data.biomes);
        section.content_hash = mix(container_hash(section.data.blocks), section.biome_hash);
    }
}

void TerrainIngestResult::append(TerrainIngestResult later) {
    if (world_generation == 0) {
        world_generation = later.world_generation;
    }
    if (!later.removed.empty() && !demands.empty()) {
        std::unordered_set<std::uint64_t> gone;
        gone.reserve(later.removed.size());
        for (const TerrainRemovedSection& section : later.removed) {
            gone.insert(section.key);
        }
        std::erase_if(demands, [&gone](const TerrainMeshDemand& demand) {
            return gone.contains(demand.key);
        });
    }
    removed.insert(removed.end(), later.removed.begin(), later.removed.end());
    demands.insert(demands.end(), later.demands.begin(), later.demands.end());
    precipitation.insert(precipitation.end(), later.precipitation.begin(), later.precipitation.end());
    failed_sections += later.failed_sections;
}

std::uint32_t TerrainStore::slot_for(const std::uint64_t dimension_id_hash) {
    if (const std::optional<std::uint32_t> slot = find_slot(dimension_id_hash)) {
        return *slot;
    }
    if (dimension_slots_.size() >= static_cast<std::size_t>(TerrainKey::kSlotCount)) {
        return TerrainKey::kSlotCount;
    }
    dimension_slots_.push_back(dimension_id_hash);
    views_.emplace_back();
    return static_cast<std::uint32_t>(dimension_slots_.size() - 1);
}

std::optional<std::uint32_t> TerrainStore::find_slot(const std::uint64_t dimension_id_hash) const {
    for (std::size_t i = 0; i < dimension_slots_.size(); ++i) {
        if (dimension_slots_[i] == dimension_id_hash) {
            return static_cast<std::uint32_t>(i);
        }
    }
    return std::nullopt;
}

// The server sends a column only while ChunkTrackingView.isWithinDistance
// (centre, viewDistance, x, z, true) holds (Minecraft 26.4 bytecode):
// max(0, |dx| - 2)^2 + max(0, |dz| - 2)^2 < viewDistance^2. Columns outside
// it never arrive, so they count as settled neighbours and are evicted.
bool TerrainStore::outside_view(
    const std::uint32_t slot,
    const int chunk_x,
    const int chunk_z) const noexcept {
    const View& view = views_[slot];
    if (!view.valid) {
        return false;
    }
    const std::int64_t dx = std::max(0, std::abs(chunk_x - view.center_x) - 2);
    const std::int64_t dz = std::max(0, std::abs(chunk_z - view.center_z) - 2);
    const std::int64_t distance = view.radius;
    return dx * dx + dz * dz >= distance * distance;
}

// Vanilla compiles a section once its four horizontal neighbour chunks are
// loaded (SectionRenderDispatcher.RenderSection.hasAllNeighbors). Here the
// diagonal columns wait too, so the halo is complete at the first mesh and
// a later diagonal arrival does not re-mesh the column. A neighbour outside
// the client view counts as settled.
bool TerrainStore::column_ready(const std::uint64_t column_key) const {
    const std::uint32_t slot = TerrainKey::slot_of(column_key);
    const int x = TerrainKey::chunk_x_of(column_key);
    const int z = TerrainKey::chunk_z_of(column_key);
    for (const auto& [dx, dz] : kAround) {
        const int nx = x + dx;
        const int nz = z + dz;
        if (!TerrainKey::chunk_in_range(nx) || !TerrainKey::chunk_in_range(nz)) {
            continue;
        }
        if (columns_.contains(TerrainKey::column(slot, nx, nz)) || outside_view(slot, nx, nz)) {
            continue;
        }
        return false;
    }
    return true;
}

void TerrainStore::count(const std::uint64_t key, const Section& section, const bool column_meshed, const int sign) noexcept {
    const auto delta = static_cast<std::uint64_t>(static_cast<std::int64_t>(sign));
    if (!section.empty) {
        View& view = views_[TerrainKey::slot_of(key)];
        view.non_air += delta;
        if (section.no_surface_resource != 0 && view.resolution_resource == section.no_surface_resource) {
            view.resolved += delta;
        }
    }
    if (!section.empty && !column_meshed) {
        waiting_section_count_ += delta;
    }
    if (section.empty && section.mesh_epoch == 0) {
        settled_empty_count_ += delta;
    }
}

// Issues one mesh demand per section and ingest round. An all-air section
// that never had a mesh needs none.
void TerrainStore::demand(const std::uint64_t key, TerrainIngestResult& result) {
    const auto found = sections_.find(key);
    if (found == sections_.end()) {
        return;
    }
    Section& section = found->second;
    if (section.demand_round == round_ || (section.empty && section.mesh_epoch == 0)) {
        return;
    }
    if (section.no_surface_resource != 0) {
        View& view = views_[TerrainKey::slot_of(key)];
        if (!section.empty && section.no_surface_resource == view.resolution_resource) --view.resolved;
        section.no_surface_resource = 0;
    }
    section.demand_round = round_;
    section.mesh_epoch = ++next_epoch_;
    const std::uint32_t slot = TerrainKey::slot_of(key);
    TerrainMeshDemand demand{};
    demand.key = key;
    demand.dimension_id_hash = dimension_slots_[slot];
    demand.x = TerrainKey::chunk_x_of(key);
    demand.y = TerrainKey::section_y_of(key);
    demand.z = TerrainKey::chunk_z_of(key);
    demand.epoch = section.mesh_epoch;
    demand.content_hash = section.content_hash;
    const View& view = views_[slot];
    if (view.valid) {
        const std::int64_t dx = static_cast<std::int64_t>(demand.x) - view.center_x;
        const std::int64_t dz = static_cast<std::int64_t>(demand.z) - view.center_z;
        demand.view_ring = static_cast<std::uint32_t>(std::min<std::int64_t>(
            std::max(std::llabs(dx), std::llabs(dz)), seam::kTerrainWorkRingRankUnknown - 1));
        demand.view_distance_squared = static_cast<float>(dx * dx + dz * dz);
    }
    const auto column = columns_.find(TerrainKey::column_of(key));
    demand.underground = column != columns_.end()
        && (demand.y + 2) * 16 <= column->second.lowest_height;
    demand.starts_visibility_wait = section.visibility_wait_pending && !section.empty;
    demand.received_at = section.received_at;
    section.visibility_wait_pending = false;
    result.demands.push_back(demand);
}

void TerrainStore::mesh_column(
    const std::uint64_t column_key,
    Column& column,
    TerrainIngestResult& result) {
    for (int i = 0; i < column.section_count; ++i) {
        const auto found = sections_.find(TerrainKey::section(column_key, column.min_section_y + i));
        if (found != sections_.end()) {
            count(found->first, found->second, false, -1);
            count(found->first, found->second, true, +1);
        }
    }
    column.meshed = true;
    waiting_columns_.erase(column_key);
    remesh_column(column_key, column, result);
}

void TerrainStore::remesh_column(
    const std::uint64_t column_key,
    const Column& column,
    TerrainIngestResult& result) {
    for (int i = 0; i < column.section_count; ++i) {
        demand_at(column_key, column.min_section_y + i, result);
    }
}

void TerrainStore::demand_at(
    const std::uint64_t column_key,
    const int section_y,
    TerrainIngestResult& result) {
    if (TerrainKey::section_y_in_range(section_y)) {
        demand(TerrainKey::section(column_key, section_y), result);
    }
}

void TerrainStore::erase_section(
    const std::uint64_t key,
    const bool column_meshed,
    TerrainIngestResult& result) {
    const auto found = sections_.find(key);
    if (found == sections_.end()) {
        return;
    }
    count(found->first, found->second, column_meshed, -1);
    if (found->second.mesh_epoch != 0) {
        result.removed.push_back(TerrainRemovedSection{
            key,
            dimension_slots_[TerrainKey::slot_of(key)],
            TerrainKey::chunk_x_of(key),
            TerrainKey::section_y_of(key),
            TerrainKey::chunk_z_of(key)});
    }
    sections_.erase(found);
}

TerrainIngestResult TerrainStore::apply_column(
    const std::span<const std::uint8_t> payload,
    const std::uint64_t world_generation,
    const TerrainClock::time_point received_at,
    const TerrainClock::time_point now) {
    if (payload.size() < sizeof(R2ChunkColumn)) {
        TerrainIngestResult result{};
        result.world_generation = world_generation;
        result.failed_sections = 1;
        return result;
    }
    TerrainColumn column;
    column.header = read_payload<R2ChunkColumn>(payload.data());
    const R2ChunkColumn& header = column.header;
    const bool full = (header.flags & R2_CHUNK_COLUMN_FULL) != 0;
    // Each section needs at least its R2ChunkSection record.
    const std::uint64_t record_capacity =
        (payload.size() - sizeof(R2ChunkColumn)) / sizeof(R2ChunkSection);
    const std::uint64_t claimed_sections =
        std::min<std::uint64_t>(header.sectionCount, record_capacity);
    // A FULL column lists every section from minSectionY up; block changes
    // list only the changed sections of a column the store holds.
    const std::int64_t full_top =
        static_cast<std::int64_t>(header.minSectionY) + header.sectionCount;
    if (header.sectionCount > record_capacity
        || !TerrainKey::chunk_in_range(header.chunkX) || !TerrainKey::chunk_in_range(header.chunkZ)
        || !TerrainKey::section_y_in_range(header.minSectionY)
        || (full && header.sectionCount > 0 && !TerrainKey::section_y_in_range(full_top - 1))) {
        TerrainIngestResult result{};
        result.world_generation = world_generation;
        result.failed_sections = std::max<std::uint64_t>(1, claimed_sections);
        return result;
    }

    // Decode and hash outside the lock: R2ChunkSection records, each followed by
    // byteLength bytes padded with zeros to a multiple of 4.
    column.sections.reserve(header.sectionCount);
    std::size_t offset = sizeof(R2ChunkColumn);
    for (std::uint32_t i = 0; i < header.sectionCount; ++i) {
        if (payload.size() - offset < sizeof(R2ChunkSection)) {
            column.failed_sections += header.sectionCount - i;
            break;
        }
        const auto record = read_payload<R2ChunkSection>(payload.data() + offset);
        offset += sizeof(R2ChunkSection);
        if (record.byteLength > payload.size() - offset) {
            column.failed_sections += header.sectionCount - i;
            break;
        }
        TerrainColumnSection section{};
        section.y = record.sectionY;
        seam::ChunkSectionDecodeResult decode =
            seam::decode_chunk_section(payload.subspan(offset, record.byteLength));
        section.ok = decode.ok && TerrainKey::section_y_in_range(record.sectionY);
        if (section.ok) {
            section.data = std::move(decode.section);
            hash_terrain_section(section);
        }
        column.sections.push_back(std::move(section));
        const std::size_t padded =
            (static_cast<std::size_t>(record.byteLength) + 3u) & ~std::size_t{3};
        offset = std::min(payload.size(), offset + padded);
    }
    return apply_decoded(std::move(column), false, world_generation, received_at, now);
}

TerrainIngestResult TerrainStore::apply_read_column(
    TerrainColumn column,
    const std::uint64_t world_generation,
    const TerrainClock::time_point received_at,
    const TerrainClock::time_point now) {
    return apply_decoded(std::move(column), true, world_generation, received_at, now);
}

TerrainIngestResult TerrainStore::set_view(
    const std::uint64_t dimension_id_hash,
    const int center_x,
    const int center_z,
    const int radius,
    const std::uint64_t world_generation) {
    TerrainIngestResult result{};
    result.world_generation = world_generation;
    std::unique_lock lock(mutex_);
    ++round_;
    if (world_generation_ != 0 && world_generation != world_generation_) {
        return TerrainIngestResult{};
    }
    world_generation_ = world_generation;
    const std::uint32_t slot = slot_for(dimension_id_hash);
    if (slot < static_cast<std::uint32_t>(TerrainKey::kSlotCount)
        && update_view(slot, center_x, center_z, radius, result)) {
        mesh_columns_the_view_released(slot, result);
    }
    return result;
}

bool TerrainStore::update_view(
    const std::uint32_t slot,
    const int center_x,
    const int center_z,
    const int radius,
    TerrainIngestResult& result) {
    View& view = views_[slot];
    const bool changed =
        !view.valid || view.center_x != center_x || view.center_z != center_z || view.radius != radius;
    view.valid = true;
    view.center_x = center_x;
    view.center_z = center_z;
    view.radius = radius;
    if (changed) {
        evict_outside_view(slot, result);
    }
    return changed;
}

// Neighbours that left the view no longer hold a column back.
void TerrainStore::mesh_columns_the_view_released(const std::uint32_t slot, TerrainIngestResult& result) {
    std::vector<std::uint64_t> ready;
    for (const std::uint64_t waiting : waiting_columns_) {
        if (TerrainKey::slot_of(waiting) == slot && column_ready(waiting)) {
            ready.push_back(waiting);
        }
    }
    for (const std::uint64_t key : ready) {
        mesh_column(key, columns_.at(key), result);
    }
}

TerrainIngestResult TerrainStore::apply_decoded(
    TerrainColumn input,
    const bool read_from_region,
    const std::uint64_t world_generation,
    const TerrainClock::time_point received_at,
    const TerrainClock::time_point now) {
    TerrainIngestResult result{};
    result.world_generation = world_generation;
    result.failed_sections = input.failed_sections;
    const R2ChunkColumn& header = input.header;
    const bool full = (header.flags & R2_CHUNK_COLUMN_FULL) != 0;
    const std::int64_t full_top =
        static_cast<std::int64_t>(header.minSectionY) + header.sectionCount;

    std::unique_lock lock(mutex_);
    ++round_;
    if (world_generation_ != 0 && world_generation != world_generation_) {
        return TerrainIngestResult{};  // a packet from a world the store no longer holds
    }
    world_generation_ = world_generation;
    const std::uint32_t slot = slot_for(header.dimensionIdHash);
    if (slot >= static_cast<std::uint32_t>(TerrainKey::kSlotCount)) {
        result.failed_sections = std::max<std::uint64_t>(1, header.sectionCount);
        return result;
    }
    // A negative radius means Java could not read the view: keep the last one.
    const bool view_changed = header.viewRadius > 0
        && update_view(slot, header.viewCenterX, header.viewCenterZ, header.viewRadius, result);

    const std::uint64_t column_key = TerrainKey::column(slot, header.chunkX, header.chunkZ);
    auto column_found = columns_.find(column_key);
    if (column_found == columns_.end() && !full) {
        return result;  // block changes for a column the store does not hold
    }
    if (read_from_region && (column_found != columns_.end() || outside_view(slot, header.chunkX, header.chunkZ))) {
        return result;
    }
    const bool arrived = column_found == columns_.end();
    if (arrived) {
        column_found = columns_.emplace(column_key, Column{}).first;
        column_found->second.arrived = now;
        column_found->second.read_from_region = read_from_region;
        waiting_columns_.insert(column_key);
        wait_deadlines_.emplace_back(now + kNeighbourWait, column_key);
    }
    Column& column = column_found->second;
    const bool heights_changed =
        std::memcmp(column.heights.data(), header.motionBlocking, sizeof(header.motionBlocking)) != 0;
    std::memcpy(column.heights.data(), header.motionBlocking, sizeof(header.motionBlocking));
    column.sea_level = header.seaLevel;
    if (heights_changed || arrived) {
        const std::int16_t lowest = *std::min_element(column.heights.begin(), column.heights.end());
        const bool known = *std::max_element(column.heights.begin(), column.heights.end())
            != std::numeric_limits<std::int16_t>::max();
        column.lowest_height = known ? lowest : std::numeric_limits<int>::min();
    }

    // Sections whose content changed, with the faces their neighbours share.
    std::vector<std::pair<int, std::uint32_t>> changed;
    if (full) {
        // A FULL column replaces the whole column, including its height.
        for (int i = 0; i < column.section_count; ++i) {
            const int y = column.min_section_y + i;
            if (y < header.minSectionY || y >= full_top) {
                erase_section(TerrainKey::section(column_key, y), column.meshed, result);
                changed.emplace_back(y, kAllFaces);
            }
        }
        column.min_section_y = header.minSectionY;
        column.section_count = static_cast<int>(header.sectionCount);
    }
    const int bottom = column.min_section_y;
    const int top = column.min_section_y + column.section_count;
    std::vector<std::uint8_t> listed(static_cast<std::size_t>(column.section_count), 0);
    for (TerrainColumnSection& section : input.sections) {
        if (!section.ok || section.y < bottom || section.y >= top) {
            // Omitted and counted: an undecodable section leaves no stale
            // content behind.
            ++result.failed_sections;
            if (section.y >= bottom && section.y < top) {
                erase_section(TerrainKey::section(column_key, section.y), column.meshed, result);
                changed.emplace_back(section.y, kAllFaces);
            }
            continue;
        }
        const std::uint64_t key = TerrainKey::section(column_key, section.y);
        listed[static_cast<std::size_t>(section.y - bottom)] = 1;
        const auto existing = sections_.find(key);
        if (existing != sections_.end() && existing->second.content_hash == section.content_hash) {
            continue;  // unchanged content is never re-meshed
        }
        std::uint32_t faces = kAllFaces;
        if (existing != sections_.end()) {
            faces = changed_faces(existing->second.blocks, section.data.blocks);
            if (existing->second.biome_hash != section.biome_hash) {
                faces |= kBiomesChanged;
            }
            count(existing->first, existing->second, column.meshed, -1);
        }
        Section& stored = sections_[key];
        stored.blocks = std::move(section.data.blocks);
        stored.biomes = std::move(section.data.biomes);
        stored.content_hash = section.content_hash;
        stored.biome_hash = section.biome_hash;
        stored.empty = section.data.non_empty_block_count == 0;
        stored.received_at = received_at;
        stored.visibility_wait_pending = true;
        stored.no_surface_resource = 0;
        count(key, stored, column.meshed, +1);
        changed.emplace_back(section.y, faces);
    }
    if (full) {
        // Sections a FULL column does not list are gone.
        for (int y = bottom; y < top; ++y) {
            const std::uint64_t key = TerrainKey::section(column_key, y);
            if (listed[static_cast<std::size_t>(y - bottom)] == 0 && sections_.contains(key)) {
                erase_section(key, column.meshed, result);
                changed.emplace_back(y, kAllFaces);
            }
        }
    }

    if (column.read_from_region && !read_from_region && full) {
        column.read_from_region = false;
        ++(changed.empty() ? read_columns_confirmed_ : read_columns_corrected_);
        read_sections_corrected_ += changed.size();
    }
    // Nothing new, as when the packet of a column read from its region file comes.
    if (arrived || heights_changed || !changed.empty()) {
        precipitation_tile(column_key, column, result);
    }
    if (!column.meshed && column_ready(column_key)) {
        mesh_column(column_key, column, result);
    }
    // A changed section re-meshes once its column is meshed. Every meshed
    // neighbour whose halo reads the layers that changed re-meshes too,
    // even while this column still waits. Biome changes reach the columns
    // around through the tint blend.
    for (const auto& [y, faces] : changed) {
        if (column.meshed) {
            demand_at(column_key, y, result);
            for (const int dy : {-1, 1}) {
                if ((faces & faces_toward(0, dy, 0)) == faces_toward(0, dy, 0)) {
                    demand_at(column_key, y + dy, result);
                }
            }
        }
        const bool tint = (faces & kBiomesChanged) != 0 && biomes_.blend_radius > 0;
        for (const auto& [dx, dz] : kAround) {
            const int nx = header.chunkX + dx;
            const int nz = header.chunkZ + dz;
            if (!TerrainKey::chunk_in_range(nx) || !TerrainKey::chunk_in_range(nz)) {
                continue;
            }
            const std::uint64_t neighbour_column = TerrainKey::column(slot, nx, nz);
            const auto other = columns_.find(neighbour_column);
            if (other == columns_.end() || !other->second.meshed) {
                continue;
            }
            for (int dy = -1; dy <= 1; ++dy) {
                const std::uint32_t toward = faces_toward(dx, dy, dz);
                if ((faces & toward) == toward || (tint && dy == 0)) {
                    demand_at(neighbour_column, y + dy, result);
                }
            }
        }
    }
    if (arrived) {
        // The new column completes or changes its neighbours' boundaries:
        // re-mesh the meshed ones, and mesh those it was the last wait for.
        for (const auto& [dx, dz] : kAround) {
            const int nx = header.chunkX + dx;
            const int nz = header.chunkZ + dz;
            if (!TerrainKey::chunk_in_range(nx) || !TerrainKey::chunk_in_range(nz)) {
                continue;
            }
            const std::uint64_t neighbour_column = TerrainKey::column(slot, nx, nz);
            const auto other = columns_.find(neighbour_column);
            if (other == columns_.end()) {
                continue;
            }
            if (other->second.meshed) {
                remesh_column(neighbour_column, other->second, result);
            } else if (column_ready(neighbour_column)) {
                mesh_column(neighbour_column, other->second, result);
            }
        }
    }
    if (view_changed) {
        mesh_columns_the_view_released(slot, result);
    }
    return result;
}

TerrainIngestResult TerrainStore::remove_column(
    const std::span<const std::uint8_t> payload,
    const std::uint64_t world_generation) {
    TerrainIngestResult result{};
    result.world_generation = world_generation;
    if (payload.size() != sizeof(R2ChunkColumnRemove)) {
        result.failed_sections = 1;
        return result;
    }
    const auto remove = read_payload<R2ChunkColumnRemove>(payload.data());
    std::unique_lock lock(mutex_);
    ++round_;
    if (world_generation_ != 0 && world_generation != world_generation_) {
        return TerrainIngestResult{};
    }
    const std::optional<std::uint32_t> slot = find_slot(remove.dimensionIdHash);
    if (!slot || !TerrainKey::chunk_in_range(remove.chunkX)
        || !TerrainKey::chunk_in_range(remove.chunkZ)) {
        return result;
    }
    erase_column(TerrainKey::column(*slot, remove.chunkX, remove.chunkZ), result);
    return result;
}

void TerrainStore::erase_column(const std::uint64_t column_key, TerrainIngestResult& result) {
    const auto column = columns_.find(column_key);
    if (column == columns_.end()) {
        return;
    }
    for (int i = 0; i < column->second.section_count; ++i) {
        erase_section(
            TerrainKey::section(column_key, column->second.min_section_y + i),
            column->second.meshed,
            result);
    }
    waiting_columns_.erase(column_key);
    columns_.erase(column);
    TerrainPrecipitationTile gone{};
    gone.world_generation = world_generation_;
    gone.dimension_id_hash = dimension_slots_[TerrainKey::slot_of(column_key)];
    gone.chunk_x = TerrainKey::chunk_x_of(column_key);
    gone.chunk_z = TerrainKey::chunk_z_of(column_key);
    gone.removed = true;
    result.precipitation.push_back(gone);
}

// After a long teleport Minecraft drops the chunks outside its new view
// without a forget the host can observe, so a new view square evicts every
// column outside it as if CHUNK_COLUMN_REMOVE had arrived.
void TerrainStore::evict_outside_view(const std::uint32_t slot, TerrainIngestResult& result) {
    std::vector<std::uint64_t> outside;
    for (const auto& [column_key, column] : columns_) {
        (void)column;
        if (TerrainKey::slot_of(column_key) == slot
            && outside_view(slot, TerrainKey::chunk_x_of(column_key), TerrainKey::chunk_z_of(column_key))) {
            outside.push_back(column_key);
        }
    }
    for (const std::uint64_t column_key : outside) {
        erase_column(column_key, result);
    }
}

TerrainIngestResult TerrainStore::set_biome_colors(const std::span<const std::uint8_t> payload) {
    TerrainIngestResult result{};
    if (payload.size() < sizeof(R2BiomeColors)) {
        result.failed_sections = 1;
        return result;
    }
    const auto header = read_payload<R2BiomeColors>(payload.data());
    if (payload.size() != sizeof(R2BiomeColors)
            + static_cast<std::size_t>(header.biomeCount) * sizeof(R2BiomeColor)
        || header.blendRadius > 7) {
        result.failed_sections = 1;
        return result;
    }
    Biomes next{};
    next.blend_radius = static_cast<int>(header.blendRadius);
    next.entries.resize(header.biomeCount);
    for (std::uint32_t i = 0; i < header.biomeCount; ++i) {
        const auto color = read_payload<R2BiomeColor>(
            payload.data() + sizeof(R2BiomeColors) + i * sizeof(R2BiomeColor));
        next.entries[i] = mesh::BiomeColorEntry{
            color.grass & 0xFFFFFFu,
            color.foliage & 0xFFFFFFu,
            color.water & 0xFFFFFFu,
            color.grassModifier};
        next.climates.push_back(mesh::BiomeClimate{
            (color.climate & R2_BIOME_PRECIPITATION) != 0,
            (color.climate & R2_BIOME_FROZEN) != 0,
            color.temperature,
            color.downfall});
    }
    std::unique_lock lock(mutex_);
    ++round_;
    result.world_generation = world_generation_;
    const auto same_entry = [](const mesh::BiomeColorEntry& a, const mesh::BiomeColorEntry& b) {
        return a.grass == b.grass && a.foliage == b.foliage && a.water == b.water
            && a.grass_modifier == b.grass_modifier;
    };
    const auto same_climate = [](const mesh::BiomeClimate& a, const mesh::BiomeClimate& b) {
        return a.precipitation == b.precipitation && a.frozen == b.frozen
            && a.temperature == b.temperature && a.downfall == b.downfall;
    };
    const bool tints = next.blend_radius != biomes_.blend_radius
        || !std::equal(next.entries.begin(), next.entries.end(),
            biomes_.entries.begin(), biomes_.entries.end(), same_entry);
    const bool climates = !std::equal(next.climates.begin(), next.climates.end(),
        biomes_.climates.begin(), biomes_.climates.end(), same_climate);
    if (!tints && !climates) {
        return result;
    }
    biomes_ = std::move(next);
    for (const auto& [column_key, column] : columns_) {
        if (tints && column.meshed) {
            remesh_column(column_key, column, result);
        }
        if (climates) {
            precipitation_tile(column_key, column, result);
        }
    }
    return result;
}

TerrainIngestResult TerrainStore::precipitation_replay(const std::uint64_t dimension_id_hash) const {
    TerrainIngestResult result{};
    std::shared_lock lock(mutex_);
    result.world_generation = world_generation_;
    const std::optional<std::uint32_t> slot = find_slot(dimension_id_hash);
    if (!slot) {
        return result;
    }
    for (const auto& [column_key, column] : columns_) {
        if (TerrainKey::slot_of(column_key) == *slot) {
            precipitation_tile(column_key, column, result);
        }
    }
    return result;
}

TerrainIngestResult TerrainStore::expire_neighbour_waits(const TerrainClock::time_point now) {
    TerrainIngestResult result{};
    {
        std::shared_lock lock(mutex_);
        if (wait_deadlines_.empty() || wait_deadlines_.front().first > now) {
            return result;
        }
    }
    std::unique_lock lock(mutex_);
    ++round_;
    result.world_generation = world_generation_;
    while (!wait_deadlines_.empty() && wait_deadlines_.front().first <= now) {
        const std::uint64_t column_key = wait_deadlines_.front().second;
        wait_deadlines_.pop_front();
        const auto column = columns_.find(column_key);
        if (column == columns_.end() || column->second.meshed
            || column->second.arrived + kNeighbourWait > now) {
            continue;  // removed, already meshed, or re-added since
        }
        mesh_column(column_key, column->second, result);
    }
    return result;
}

std::optional<TerrainClock::time_point> TerrainStore::next_neighbour_deadline() const {
    std::shared_lock lock(mutex_);
    if (wait_deadlines_.empty()) {
        return std::nullopt;
    }
    return wait_deadlines_.front().first;
}

bool TerrainStore::build_mesh_input(
    const std::uint64_t key,
    const std::uint64_t epoch,
    seam::DecodedSection& out) const {
    std::shared_lock lock(mutex_);
    const auto found = sections_.find(key);
    if (found == sections_.end() || found->second.mesh_epoch != epoch) {
        return false;
    }
    const Section& section = found->second;
    const std::uint32_t slot = TerrainKey::slot_of(key);
    const int x = TerrainKey::chunk_x_of(key);
    const int y = TerrainKey::section_y_of(key);
    const int z = TerrainKey::chunk_z_of(key);
    out = seam::DecodedSection{};
    out.key = R2SectionKey{dimension_slots_[slot], x, y, z, 0};
    out.section_generation = epoch;

    // Blocks: palette plus one index per entry. Global-id storage gets a
    // section-local palette.
    out.block_indices.assign(R2_SECTION_BLOCK_COUNT, 0);
    const seam::PalettedContainerData& blocks = section.blocks;
    if (blocks.bits == 0 || blocks.bits <= 8) {
        out.block_palette = blocks.palette;
        if (blocks.bits != 0) {
            // Each long's entries from its low bits up, as PalettedContainerData::get
            // reads them.
            const std::uint32_t per_long = 64u / blocks.bits;
            const std::uint64_t mask = (std::uint64_t{1} << blocks.bits) - 1u;
            std::uint32_t i = 0;
            for (std::size_t cell = 0; i < R2_SECTION_BLOCK_COUNT; ++cell) {
                std::uint64_t word = blocks.data[cell];
                for (std::uint32_t entry = 0; entry < per_long && i < R2_SECTION_BLOCK_COUNT; ++entry, ++i) {
                    out.block_indices[i] = static_cast<std::uint16_t>(word & mask);
                    word >>= blocks.bits;
                }
            }
        }
    } else {
        std::unordered_map<std::uint32_t, std::uint16_t> local;
        for (std::uint32_t i = 0; i < R2_SECTION_BLOCK_COUNT; ++i) {
            const std::uint32_t id = blocks.get(i);
            const auto inserted = local.try_emplace(
                id, static_cast<std::uint16_t>(out.block_palette.size()));
            if (inserted.second) {
                out.block_palette.push_back(id);
            }
            out.block_indices[i] = inserted.first->second;
        }
    }

    // Neighbour faces, in section_neighbor_context.h order. Down and up come
    // from the same column; past its bottom or top there is nothing, and an
    // all-air neighbour culls nothing, so both stay absent (not culled).
    const std::uint64_t column_key = TerrainKey::column_of(key);
    struct FaceSource {
        std::uint64_t key;
        bool valid;
        std::uint32_t neighbour_layer;  // the neighbour's layer facing this section
    };
    const auto horizontal = [&](int dx, int dz) {
        const int nx = x + dx;
        const int nz = z + dz;
        if (!TerrainKey::chunk_in_range(nx) || !TerrainKey::chunk_in_range(nz)) {
            return std::pair<std::uint64_t, bool>{0, false};
        }
        return std::pair<std::uint64_t, bool>{
            TerrainKey::section(TerrainKey::column(slot, nx, nz), y), true};
    };
    const std::array<FaceSource, 6> faces{{
        {TerrainKey::section(column_key, y - 1), TerrainKey::section_y_in_range(y - 1), kFaceUp},
        {TerrainKey::section(column_key, y + 1), TerrainKey::section_y_in_range(y + 1), kFaceDown},
        {horizontal(0, -1).first, horizontal(0, -1).second, kFaceSouth},
        {horizontal(0, 1).first, horizontal(0, 1).second, kFaceNorth},
        {horizontal(-1, 0).first, horizontal(-1, 0).second, kFaceEast},
        {horizontal(1, 0).first, horizontal(1, 0).second, kFaceWest},
    }};
    for (std::size_t face = 0; face < faces.size(); ++face) {
        if (!faces[face].valid) {
            continue;
        }
        const auto neighbour = sections_.find(faces[face].key);
        if (neighbour == sections_.end() || neighbour->second.empty) {
            continue;
        }
        seam::DecodedNeighborCells& slice = out.neighbor_faces[face];
        slice.present = true;
        slice.block_state_ids.resize(R2_SECTION_FACE_AREA);
        for (std::uint32_t i = 0; i < R2_SECTION_FACE_AREA; ++i) {
            slice.block_state_ids[i] =
                neighbour->second.blocks.get(layer_entry(faces[face].neighbour_layer, i));
        }
    }

    // Edge rows and corner cells, in section_neighbor_context.h order: the
    // neighbour's cells nearest this section, along the axis whose offset
    // is 0. Absent and all-air neighbours stay absent, as for the faces.
    const auto fill_halo = [&](const std::array<int, 3>& offset, seam::DecodedNeighborCells& cells) {
        const auto column = horizontal(offset[0], offset[2]);
        if (!column.second || !TerrainKey::section_y_in_range(y + offset[1])) {
            return;
        }
        const auto neighbour = sections_.find(TerrainKey::section(
            TerrainKey::column_of(column.first), y + offset[1]));
        if (neighbour == sections_.end() || neighbour->second.empty) {
            return;
        }
        const auto facing = [](int d, std::uint32_t i) { return d < 0 ? 15u : d > 0 ? 0u : i; };
        const std::uint32_t cell_count =
            offset[0] == 0 || offset[1] == 0 || offset[2] == 0 ? 16u : 1u;
        cells.present = true;
        cells.block_state_ids.resize(cell_count);
        for (std::uint32_t i = 0; i < cell_count; ++i) {
            cells.block_state_ids[i] = neighbour->second.blocks.get(
                (facing(offset[1], i) << 8) | (facing(offset[2], i) << 4) | facing(offset[0], i));
        }
    };
    for (std::size_t edge = 0; edge < out.neighbor_edges.size(); ++edge) {
        fill_halo(mesh::section_edge_offset(static_cast<int>(edge)), out.neighbor_edges[edge]);
    }
    for (std::size_t corner = 0; corner < out.neighbor_corners.size(); ++corner) {
        fill_halo(mesh::section_corner_offset(static_cast<int>(corner)), out.neighbor_corners[corner]);
    }

    fill_tints(key, section, out);
    return true;
}

// ClientLevel.calculateBlockTint (26.4), evaluated at each 4x4x4 cell centre
// (local 4c + 2): with blend radius r the colour is the per-channel integer
// mean of ColorResolver.getColor(biome, x, z) over the (2r+1)^2 block
// columns (x - r..x + r, z - r..z + r) at the centre's y, where the biome is
// the column's own per-block biome (ChunkAccess.getBiome reads
// LevelChunkSection.getBiome; 26.4 stores biomes per block). Resolvers:
// BiomeColors.GRASS_COLOR_RESOLVER = Biome.getGrassColor(x, z),
// FOLIAGE = Biome.getFoliageColor(), WATER = Biome.getWaterColor().
// Vanilla reads PLAINS for columns whose chunk is not loaded
// (ClientLevel.getUncachedBiome); BIOME_COLORS does not name PLAINS, so
// columns the store does not hold are left out of the mean.
// The column's precipitation records (mesh/biome_climate.h): each block
// column's height rain falls to (Level.getHeight(MOTION_BLOCKING)), and what
// falls there by the biome of the first block open above it, as
// Biome.getPrecipitationAt decides with the level's sea level. The air over
// the column takes that biome too. Generation picks each block's biome from
// the 8 quart corners around it, jittered (CachedChunkBiomeResolver), so a
// border can move with height, but only within the 4-block quart cell it
// crosses; and vanilla's WeatherEffectRenderer draws a column's rain by one
// biome too, the one at the camera's height. A column without the height,
// the section or the biome is not known.
void TerrainStore::precipitation_tile(
    const std::uint64_t column_key,
    const Column& column,
    TerrainIngestResult& result) const {
    TerrainPrecipitationTile tile{};
    tile.world_generation = world_generation_;
    tile.dimension_id_hash = dimension_slots_[TerrainKey::slot_of(column_key)];
    tile.chunk_x = TerrainKey::chunk_x_of(column_key);
    tile.chunk_z = TerrainKey::chunk_z_of(column_key);
    const int bottom = column.min_section_y * 16;
    const int top = (column.min_section_y + column.section_count) * 16 - 1;
    const Section* section = nullptr;
    int section_y = std::numeric_limits<int>::min();
    for (int z = 0; z < 16; ++z) {
        for (int x = 0; x < 16; ++x) {
            const std::size_t index = static_cast<std::size_t>(z << 4 | x);
            const int height = column.heights[index];
            if (height == std::numeric_limits<std::int16_t>::max() || top < bottom) {
                continue;
            }
            const int y = std::clamp(height, bottom, top);
            const int wanted = y >= 0 ? y / 16 : -((15 - y) / 16);
            if (wanted != section_y) {
                section_y = wanted;
                const auto found = sections_.find(TerrainKey::section(column_key, section_y));
                section = found == sections_.end() ? nullptr : &found->second;
            }
            if (section == nullptr) {
                continue;
            }
            const std::uint32_t biome =
                section->biomes.get(static_cast<std::uint32_t>(((y & 15) << 8) | (z << 4) | x));
            if (biome >= biomes_.climates.size()) {
                continue;
            }
            const mesh::BiomeClimate& climate = biomes_.climates[biome];
            tile.records[index] = climate.precipitation
                ? mesh::precipitation_record(height,
                      mesh::lowest_snow_y(climate, tile.chunk_x * 16 + x, tile.chunk_z * 16 + z, column.sea_level),
                      mesh::kPrecipitationFalls)
                : mesh::precipitation_record(height, mesh::kSnowNowhere, mesh::kPrecipitationDry);
            if (climate.precipitation) {
                const int snow = static_cast<int>((tile.records[index] >> 12) & 16383u) - 8192;
                tile.snow_low = std::min(tile.snow_low, snow);
                tile.snow_high = std::max(tile.snow_high, snow);
            }
        }
    }
    for (int cell = 0; cell < 16; ++cell) {
        tile.cells[static_cast<std::size_t>(cell)] =
            mesh::precipitation_cover(tile.records.data(), (cell & 3) * 4, (cell >> 2) * 4, 4, 4);
    }
    tile.chunk = mesh::precipitation_cover(tile.records.data(), 0, 0, 16, 16);
    result.precipitation.push_back(tile);
}

void TerrainStore::fill_tints(
    const std::uint64_t key,
    const Section& section,
    seam::DecodedSection& out) const {
    (void)section;
    if (biomes_.entries.empty()) {
        return;
    }
    const std::uint32_t slot = TerrainKey::slot_of(key);
    const int section_x = TerrainKey::chunk_x_of(key);
    const int section_y = TerrainKey::section_y_of(key);
    const int section_z = TerrainKey::chunk_z_of(key);
    const int r = biomes_.blend_radius;

    // The blend window stays within one chunk of this section (r <= 7).
    std::array<std::array<const Section*, 3>, 3> around{};
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dz = -1; dz <= 1; ++dz) {
            const int nx = section_x + dx;
            const int nz = section_z + dz;
            if (!TerrainKey::chunk_in_range(nx) || !TerrainKey::chunk_in_range(nz)) {
                continue;
            }
            const auto found = sections_.find(
                TerrainKey::section(TerrainKey::column(slot, nx, nz), section_y));
            if (found != sections_.end()) {
                around[static_cast<std::size_t>(dx + 1)][static_cast<std::size_t>(dz + 1)] =
                    &found->second;
            }
        }
    }

    struct Sample {
        bool valid = false;
        std::uint32_t grass = 0;
        std::uint32_t foliage = 0;
        std::uint32_t water = 0;
    };
    const int lo = 2 - r;
    const int width = 12 + 2 * r + 1;
    out.biome_tint_colors.assign(R2_SECTION_BIOME_TINT_COLOR_COUNT, 0xFFFFFFu);

    // Every section the windows reach holds one biome, the same, whose grass
    // takes no noise (no swamp): every sample below would be its colours,
    // and so is every window's mean.
    {
        const std::size_t first = lo < 0 ? 0u : 1u;
        const std::size_t last = lo + width - 1 > 15 ? 2u : 1u;
        std::uint32_t only = 0;
        bool seen = false;
        bool one_biome = true;
        for (std::size_t cx = first; cx <= last && one_biome; ++cx) {
            for (std::size_t cz = first; cz <= last && one_biome; ++cz) {
                const Section* source = around[cx][cz];
                if (source == nullptr || source->biomes.bits != 0 || source->biomes.palette.size() != 1) {
                    one_biome = false;
                } else if (!seen) {
                    only = source->biomes.palette.front();
                    seen = true;
                } else {
                    one_biome = source->biomes.palette.front() == only;
                }
            }
        }
        if (one_biome && only < biomes_.entries.size()
            && biomes_.entries[only].grass_modifier != R2_GRASS_MODIFIER_SWAMP) {
            const mesh::BiomeColorEntry& colors = biomes_.entries[only];
            const std::uint32_t grass = mesh::biome_grass_color(colors, section_x * 16, section_z * 16);
            for (std::size_t cell = 0; cell < R2_SECTION_BIOME_COUNT; ++cell) {
                out.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT] = grass;
                out.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT + 1] = colors.foliage;
                out.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT + 2] = colors.water;
            }
            return;
        }
    }
    std::vector<Sample> grid(static_cast<std::size_t>(width * width));
    for (int by = 0; by < 4; ++by) {
        const int local_y = by * 4 + 2;
        // Every sample there and the same colours (inside one biome): each
        // window's mean is that colour, as the sums below would find it.
        bool uniform = true;
        for (int gx = 0; gx < width; ++gx) {
            for (int gz = 0; gz < width; ++gz) {
                const int lx = lo + gx;
                const int lz = lo + gz;
                const int cx = lx < 0 ? 0 : (lx > 15 ? 2 : 1);
                const int cz = lz < 0 ? 0 : (lz > 15 ? 2 : 1);
                Sample& sample = grid[static_cast<std::size_t>(gx * width + gz)];
                sample = Sample{};
                const Section* source = around[static_cast<std::size_t>(cx)][static_cast<std::size_t>(cz)];
                if (source == nullptr) {
                    uniform = false;
                    continue;
                }
                const auto entry = static_cast<std::uint32_t>(
                    (local_y << 8) | ((lz & 15) << 4) | (lx & 15));
                const std::uint32_t biome = source->biomes.get(entry);
                if (biome >= biomes_.entries.size()) {
                    uniform = false;
                    continue;
                }
                const mesh::BiomeColorEntry& colors = biomes_.entries[biome];
                const int block_x = section_x * 16 + lx;
                const int block_z = section_z * 16 + lz;
                sample = Sample{
                    true,
                    mesh::biome_grass_color(colors, block_x, block_z),
                    colors.foliage,
                    colors.water};
                uniform = uniform && sample.grass == grid[0].grass && sample.foliage == grid[0].foliage
                    && sample.water == grid[0].water;
            }
        }
        if (uniform) {
            for (std::size_t cell = static_cast<std::size_t>(by) << 4; cell < static_cast<std::size_t>(by + 1) << 4;
                 ++cell) {
                out.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT] = grid[0].grass;
                out.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT + 1] = grid[0].foliage;
                out.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT + 2] = grid[0].water;
            }
            continue;
        }
        for (int bz = 0; bz < 4; ++bz) {
            for (int bx = 0; bx < 4; ++bx) {
                // Window of the centre (4 * bx + 2, 4 * bz + 2) in grid coordinates.
                const int gx0 = bx * 4 + 2 - r - lo;
                const int gz0 = bz * 4 + 2 - r - lo;
                std::array<std::array<std::uint32_t, 3>, 3> sum{};
                std::uint32_t samples = 0;
                for (int gx = gx0; gx <= gx0 + 2 * r; ++gx) {
                    for (int gz = gz0; gz <= gz0 + 2 * r; ++gz) {
                        const Sample& sample = grid[static_cast<std::size_t>(gx * width + gz)];
                        if (!sample.valid) {
                            continue;
                        }
                        const std::uint32_t colors[3] = {sample.grass, sample.foliage, sample.water};
                        for (std::size_t kind = 0; kind < 3; ++kind) {
                            sum[kind][0] += (colors[kind] >> 16) & 0xFFu;
                            sum[kind][1] += (colors[kind] >> 8) & 0xFFu;
                            sum[kind][2] += colors[kind] & 0xFFu;
                        }
                        ++samples;
                    }
                }
                if (samples == 0) {
                    continue;
                }
                const std::size_t cell = static_cast<std::size_t>((by << 4) | (bz << 2) | bx);
                for (std::size_t kind = 0; kind < 3; ++kind) {
                    out.biome_tint_colors[cell * R2_BIOME_TINT_KIND_COUNT + kind] =
                        ((sum[kind][0] / samples) << 16)
                        | ((sum[kind][1] / samples) << 8)
                        | (sum[kind][2] / samples);
                }
            }
        }
    }
}

TerrainCoverage TerrainStore::coverage(
    const std::uint64_t dimension_id_hash,
    const int x,
    const int y,
    const int z) const {
    std::shared_lock lock(mutex_);
    const std::optional<std::uint32_t> slot = find_slot(dimension_id_hash);
    if (!slot || !TerrainKey::chunk_in_range(x) || !TerrainKey::chunk_in_range(z)
        || !TerrainKey::section_y_in_range(y)) {
        return TerrainCoverage::Unknown;
    }
    const std::uint64_t column_key = TerrainKey::column(*slot, x, z);
    const auto found = sections_.find(TerrainKey::section(column_key, y));
    if (found == sections_.end()) {
        return TerrainCoverage::Unknown;
    }
    if (found->second.mesh_epoch != 0) {
        return TerrainCoverage::Meshed;
    }
    if (found->second.empty) {
        return TerrainCoverage::SettledEmpty;
    }
    return TerrainCoverage::Waiting;
}

bool TerrainStore::under_surface(
    const std::uint64_t dimension_id_hash,
    const int x,
    const int y,
    const int z) const {
    std::shared_lock lock(mutex_);
    const std::optional<std::uint32_t> slot = find_slot(dimension_id_hash);
    if (!slot || !TerrainKey::chunk_in_range(x) || !TerrainKey::chunk_in_range(z)) {
        return false;
    }
    const auto column = columns_.find(TerrainKey::column(*slot, x, z));
    return column != columns_.end() && (y + 2) * 16 <= column->second.lowest_height;
}

void TerrainStore::resolve_without_surface(
    const std::uint64_t key, const std::uint64_t epoch,
    const std::uint64_t world, const std::uint64_t resource) {
    std::unique_lock lock(mutex_);
    if (world_generation_ != world || resource == 0) return;
    const auto found = sections_.find(key);
    if (found == sections_.end() || found->second.mesh_epoch != epoch || found->second.empty) return;
    View& view = views_[TerrainKey::slot_of(key)];
    if (resource < view.resolution_resource) return;
    if (resource != view.resolution_resource) {
        view.resolution_resource = resource;
        view.resolved = 0;
    }
    if (found->second.no_surface_resource != resource) {
        found->second.no_surface_resource = resource;
        ++view.resolved;
    }
}

bool TerrainStore::view_without_surface(
    const std::uint64_t world, const std::uint64_t resource,
    const std::uint64_t dimension_id_hash, const int x, const int z) const {
    std::shared_lock lock(mutex_);
    const auto slot = find_slot(dimension_id_hash);
    if (!slot || world_generation_ != world || !TerrainKey::chunk_in_range(x)
        || !TerrainKey::chunk_in_range(z)) return false;
    const View& view = views_[*slot];
    if (view.non_air != 0 && (view.resolution_resource != resource || view.resolved != view.non_air)) {
        return false;
    }
    // Do not bless an unloaded or partially decoded column. A complete
    // column can be above or below the camera's vertical section.
    const auto key = TerrainKey::column(*slot, x, z);
    const auto column = columns_.find(key);
    if (column == columns_.end() || column->second.section_count == 0) return false;
    for (int i = 0; i < column->second.section_count; ++i) {
        if (!sections_.contains(TerrainKey::section(key, column->second.min_section_y + i))) return false;
    }
    return true;
}

bool TerrainStore::holds_column(const std::uint64_t dimension_id_hash, const int x, const int z) const {
    std::shared_lock lock(mutex_);
    const std::optional<std::uint32_t> slot = find_slot(dimension_id_hash);
    return slot && TerrainKey::chunk_in_range(x) && TerrainKey::chunk_in_range(z)
        && columns_.contains(TerrainKey::column(*slot, x, z));
}

std::size_t TerrainStore::dimension_count() const {
    std::shared_lock lock(mutex_);
    return dimension_slots_.size();
}

bool TerrainStore::holds_dimension(const std::uint64_t dimension_id_hash) const {
    std::shared_lock lock(mutex_);
    return find_slot(dimension_id_hash).has_value();
}

TerrainStoreCounts TerrainStore::counts() const {
    std::shared_lock lock(mutex_);
    return TerrainStoreCounts{
        sections_.size(),
        waiting_section_count_,
        settled_empty_count_,
        read_columns_confirmed_,
        read_columns_corrected_,
        read_sections_corrected_};
}

TerrainViewColumns TerrainStore::view_columns(
    const std::uint64_t dimension_id_hash,
    const int center_x,
    const int center_z,
    const int radius) const {
    TerrainViewColumns columns{};
    std::shared_lock lock(mutex_);
    const std::optional<std::uint32_t> slot = find_slot(dimension_id_hash);
    const std::int64_t radius_squared = static_cast<std::int64_t>(radius) * radius;
    for (int x = center_x - radius - 1; x <= center_x + radius + 1; ++x) {
        for (int z = center_z - radius - 1; z <= center_z + radius + 1; ++z) {
            const std::int64_t dx = std::max(0, std::abs(x - center_x) - 1);
            const std::int64_t dz = std::max(0, std::abs(z - center_z) - 1);
            if (dx * dx + dz * dz >= radius_squared) {
                continue;
            }
            ++columns.expected;
            if (slot && TerrainKey::chunk_in_range(x) && TerrainKey::chunk_in_range(z)
                && columns_.contains(TerrainKey::column(*slot, x, z))) {
                ++columns.held;
            }
        }
    }
    return columns;
}

TerrainStore::~TerrainStore() {
    if (freeing_.joinable()) {
        freeing_.join();
    }
}

void TerrainStore::clear() {
    std::unordered_map<std::uint64_t, Section> sections;
    std::unordered_map<std::uint64_t, Column> columns;
    {
        std::unique_lock lock(mutex_);
        dimension_slots_.clear();
        views_.clear();
        sections.swap(sections_);
        columns.swap(columns_);
        waiting_columns_.clear();
        wait_deadlines_.clear();
        world_generation_ = 0;
        waiting_section_count_ = 0;
        settled_empty_count_ = 0;
        read_columns_confirmed_ = 0;
        read_columns_corrected_ = 0;
        read_sections_corrected_ = 0;
    }
    if (freeing_.joinable()) {
        freeing_.join();
    }
    try {
        freeing_ = std::thread(
            [](std::unordered_map<std::uint64_t, Section> old_sections,
               std::unordered_map<std::uint64_t, Column> old_columns) {},
            std::move(sections),
            std::move(columns));
        diag::name_thread(freeing_, L"r2-terrain-free");
    } catch (...) {
        // Without a thread they go here, as the locals leave.
    }
}

}  // namespace renderer::scene
