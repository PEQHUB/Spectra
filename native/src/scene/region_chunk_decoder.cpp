#include "scene/region_chunk_decoder.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <utility>

namespace renderer::scene {

namespace {

constexpr std::uint8_t kTagEnd = 0;
constexpr std::uint8_t kTagByte = 1;
constexpr std::uint8_t kTagShort = 2;
constexpr std::uint8_t kTagInt = 3;
constexpr std::uint8_t kTagLong = 4;
constexpr std::uint8_t kTagFloat = 5;
constexpr std::uint8_t kTagDouble = 6;
constexpr std::uint8_t kTagByteArray = 7;
constexpr std::uint8_t kTagString = 8;
constexpr std::uint8_t kTagList = 9;
constexpr std::uint8_t kTagCompound = 10;
constexpr std::uint8_t kTagIntArray = 11;
constexpr std::uint8_t kTagLongArray = 12;
constexpr int kMaxDepth = 64;
constexpr std::uint32_t kCells = seam::kChunkSectionEntryCount;

// Big-endian NBT, read in place. Past the end it stays failed and yields zeros, so
// a loop that checks failed() once per round cannot run away on a torn chunk.
class Nbt {
public:
    explicit Nbt(std::span<const std::uint8_t> bytes)
        : at_(bytes.data()), end_(bytes.data() + bytes.size()) {}

    bool failed() const noexcept { return failed_; }
    const std::uint8_t* at() const noexcept { return at_; }
    void fail() noexcept {
        failed_ = true;
        at_ = end_;
    }
    std::uint8_t u8() noexcept {
        if (end_ - at_ < 1) {
            fail();
            return 0;
        }
        return *at_++;
    }
    std::uint32_t u32() noexcept {
        if (end_ - at_ < 4) {
            fail();
            return 0;
        }
        const std::uint32_t value = (std::uint32_t{at_[0]} << 24) | (std::uint32_t{at_[1]} << 16)
            | (std::uint32_t{at_[2]} << 8) | at_[3];
        at_ += 4;
        return value;
    }
    std::int32_t i32() noexcept { return static_cast<std::int32_t>(u32()); }
    std::string_view string() noexcept {
        if (end_ - at_ < 2) {
            fail();
            return {};
        }
        const std::size_t length = (std::size_t{at_[0]} << 8) | at_[1];
        at_ += 2;
        if (static_cast<std::size_t>(end_ - at_) < length) {
            fail();
            return {};
        }
        const std::string_view text(reinterpret_cast<const char*>(at_), length);
        at_ += length;
        return text;
    }
    void skip(std::uint64_t bytes) noexcept {
        if (static_cast<std::uint64_t>(end_ - at_) < bytes) {
            fail();
            return;
        }
        at_ += bytes;
    }
    // A count of elements, each at least element_bytes long: past the bytes left it
    // cannot be true.
    std::int32_t count(std::uint64_t element_bytes) noexcept {
        const std::int32_t value = i32();
        if (value < 0 || static_cast<std::uint64_t>(value) * element_bytes
                > static_cast<std::uint64_t>(end_ - at_)) {
            fail();
            return 0;
        }
        return value;
    }
    void skip_payload(std::uint8_t type, int depth = 0) noexcept {
        if (depth > kMaxDepth) {
            fail();
            return;
        }
        switch (type) {
        case kTagByte: skip(1); break;
        case kTagShort: skip(2); break;
        case kTagInt:
        case kTagFloat: skip(4); break;
        case kTagLong:
        case kTagDouble: skip(8); break;
        case kTagByteArray: skip(static_cast<std::uint64_t>(count(1))); break;
        case kTagString: (void)string(); break;
        case kTagIntArray: skip(static_cast<std::uint64_t>(count(4)) * 4u); break;
        case kTagLongArray: skip(static_cast<std::uint64_t>(count(8)) * 8u); break;
        case kTagList: {
            const std::uint8_t element = u8();
            const std::int32_t elements = count(element == kTagEnd ? 0 : 1);
            if (element == kTagEnd && elements != 0) {
                fail();
                break;
            }
            for (std::int32_t i = 0; i < elements && !failed_; ++i) {
                skip_payload(element, depth + 1);
            }
            break;
        }
        case kTagCompound:
            for (;;) {
                const std::uint8_t tag = u8();
                if (failed_ || tag == kTagEnd) {
                    break;
                }
                (void)string();
                skip_payload(tag, depth + 1);
            }
            break;
        default: fail(); break;
        }
    }

private:
    const std::uint8_t* at_;
    const std::uint8_t* end_;
    bool failed_ = false;
};

// Mth.ceillog2: the bits that tell `count` values apart.
std::uint32_t ceil_log2(std::uint64_t count) noexcept {
    return count <= 1 ? 0u : static_cast<std::uint32_t>(std::bit_width(count - 1));
}

std::uint64_t big_endian_u64(const std::uint8_t* bytes) noexcept {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value = (value << 8) | bytes[i];
    }
    return value;
}

// The long array of a container: where it starts and its length, or none.
struct LongArray {
    const std::uint8_t* bytes = nullptr;
    std::int32_t longs = 0;
};

LongArray read_long_array(Nbt& nbt) noexcept {
    LongArray array;
    array.longs = nbt.count(8);
    array.bytes = nbt.at();
    nbt.skip(static_cast<std::uint64_t>(array.longs) * 8u);
    return array;
}

// SimpleBitStorage(bits, 4096, data): 64 / bits values to a long, lowest first, none
// across a long's end. Fills cells with what the longs hold; false when the array is
// not that storage's size or a value is past the palette.
bool read_cells(
    const LongArray& array,
    const std::uint32_t bits,
    const std::size_t palette_size,
    std::vector<std::uint64_t>& data,
    std::array<std::uint16_t, kCells>& cells) {
    const std::uint32_t per_long = 64u / bits;
    if (array.bytes == nullptr
        || static_cast<std::uint32_t>(array.longs) != (kCells + per_long - 1u) / per_long) {
        return false;
    }
    data.resize(static_cast<std::size_t>(array.longs));
    const std::uint64_t mask = (std::uint64_t{1} << bits) - 1u;
    std::uint32_t cell = 0;
    for (std::int32_t i = 0; i < array.longs; ++i) {
        std::uint64_t word = big_endian_u64(array.bytes + static_cast<std::size_t>(i) * 8u);
        data[static_cast<std::size_t>(i)] = word;
        for (std::uint32_t j = 0; j < per_long && cell < kCells; ++j, ++cell) {
            const std::uint64_t value = word & mask;
            if (value >= palette_size) {
                return false;
            }
            cells[cell] = static_cast<std::uint16_t>(value);
            word >>= bits;
        }
    }
    return true;
}

// A palette too long for the packet's list form: the cells as ids, which is how the
// game keeps them too (Configuration.Global).
void store_ids(
    seam::PalettedContainerData& out,
    const std::array<std::uint16_t, kCells>& cells,
    const std::uint32_t id_bits) {
    const std::uint32_t bits = std::max(9u, id_bits);
    const std::uint32_t per_long = 64u / bits;
    out.data.assign((kCells + per_long - 1u) / per_long, 0);
    for (std::uint32_t cell = 0; cell < kCells; ++cell) {
        out.data[cell / per_long] |=
            std::uint64_t{out.palette[cells[cell]]} << ((cell % per_long) * bits);
    }
    out.bits = static_cast<std::uint8_t>(bits);
    out.palette.clear();
}

// BlockState.CODEC: a block's default state is its name alone, in a compound with an
// empty key where the list holds others too; any other state is {id, properties}, all
// its properties named, as strings.
bool read_block_state(
    Nbt& nbt,
    const RegionChunkTables& tables,
    std::string& key,
    std::uint32_t& id,
    bool& air) {
    std::string_view name;
    std::array<std::pair<std::string_view, std::string_view>, 16> properties;
    std::size_t property_count = 0;
    for (;;) {
        const std::uint8_t tag = nbt.u8();
        if (nbt.failed() || tag == kTagEnd) {
            break;
        }
        const std::string_view field = nbt.string();
        if ((field == "id" || field.empty()) && tag == kTagString) {
            name = nbt.string();
        } else if (field == "properties" && tag == kTagCompound) {
            for (;;) {
                const std::uint8_t value_tag = nbt.u8();
                if (nbt.failed() || value_tag == kTagEnd) {
                    break;
                }
                const std::string_view property = nbt.string();
                if (value_tag != kTagString || property_count == properties.size()) {
                    return false;
                }
                properties[property_count++] = {property, nbt.string()};
            }
        } else {
            nbt.skip_payload(tag);
        }
    }
    if (nbt.failed() || name.empty()) {
        return false;
    }
    if (property_count == 0) {
        return tables.default_state(name, id, air);
    }
    std::sort(properties.begin(), properties.begin() + property_count);
    key.assign(name);
    key.push_back('\0');
    for (std::size_t i = 0; i < property_count; ++i) {
        if (i != 0) {
            key.push_back(',');
        }
        key.append(properties[i].first);
        key.push_back('=');
        key.append(properties[i].second);
    }
    return tables.block_state(key, id, air);
}

// block_states: Strategy.createForBlockStates writes 0 bits for one state, 4 for up
// to 16, then its own width with the palette kept whatever its length.
bool read_block_states(
    Nbt& nbt,
    const RegionChunkTables& tables,
    std::string& key,
    seam::PalettedContainerData& out,
    std::uint16_t& non_empty) {
    std::vector<std::uint8_t> air;
    LongArray array;
    for (;;) {
        const std::uint8_t tag = nbt.u8();
        if (nbt.failed() || tag == kTagEnd) {
            break;
        }
        const std::string_view field = nbt.string();
        if (field == "palette" && tag == kTagList) {
            const std::uint8_t element = nbt.u8();
            if (element != kTagCompound && element != kTagString) {
                return false;
            }
            const std::int32_t entries = nbt.count(1);
            out.palette.reserve(static_cast<std::size_t>(entries));
            air.reserve(static_cast<std::size_t>(entries));
            for (std::int32_t i = 0; i < entries; ++i) {
                std::uint32_t id = 0;
                bool is_air = false;
                if (element == kTagString ? !tables.default_state(nbt.string(), id, is_air)
                                          : !read_block_state(nbt, tables, key, id, is_air)) {
                    return false;
                }
                out.palette.push_back(id);
                air.push_back(is_air ? 1 : 0);
            }
        } else if (field == "data" && tag == kTagLongArray) {
            array = read_long_array(nbt);
        } else {
            nbt.skip_payload(tag);
        }
    }
    if (nbt.failed() || out.palette.empty()) {
        return false;
    }
    const std::uint32_t width = ceil_log2(out.palette.size());
    if (width == 0) {
        out.bits = 0;
        non_empty = air[0] != 0 ? 0 : static_cast<std::uint16_t>(kCells);
        return true;
    }
    const std::uint32_t bits = std::max(4u, width);
    thread_local std::array<std::uint16_t, kCells> cells;
    if (bits > 32u || !read_cells(array, bits, out.palette.size(), out.data, cells)) {
        return false;
    }
    out.bits = static_cast<std::uint8_t>(bits);
    std::uint32_t solid = 0;
    for (const std::uint16_t cell : cells) {
        solid += air[cell] == 0 ? 1u : 0u;
    }
    non_empty = static_cast<std::uint16_t>(solid);
    if (bits > 8u) {
        store_ids(out, cells, tables.block_id_bits());
    }
    return true;
}

// biomes: Strategy.createForBiomes writes exactly the width its palette needs.
bool read_biomes(Nbt& nbt, const RegionChunkTables& tables, seam::PalettedContainerData& out) {
    LongArray array;
    for (;;) {
        const std::uint8_t tag = nbt.u8();
        if (nbt.failed() || tag == kTagEnd) {
            break;
        }
        const std::string_view field = nbt.string();
        if (field == "palette" && tag == kTagList) {
            if (nbt.u8() != kTagString) {
                return false;
            }
            const std::int32_t entries = nbt.count(2);
            out.palette.reserve(static_cast<std::size_t>(entries));
            for (std::int32_t i = 0; i < entries; ++i) {
                std::uint32_t id = 0;
                if (!tables.biome(nbt.string(), id) || nbt.failed()) {
                    return false;
                }
                out.palette.push_back(id);
            }
        } else if (field == "data" && tag == kTagLongArray) {
            array = read_long_array(nbt);
        } else {
            nbt.skip_payload(tag);
        }
    }
    if (nbt.failed() || out.palette.empty()) {
        return false;
    }
    const std::uint32_t bits = ceil_log2(out.palette.size());
    out.bits = static_cast<std::uint8_t>(bits);
    if (bits == 0) {
        return true;
    }
    thread_local std::array<std::uint16_t, kCells> cells;
    if (bits > 32u || !read_cells(array, bits, out.palette.size(), out.data, cells)) {
        return false;
    }
    if (bits > 8u) {
        store_ids(out, cells, tables.biome_id_bits());
    }
    return true;
}

// Heightmap: SimpleBitStorage(ceillog2(height + 1), 256), each value the first free y
// above the world's floor. A chunk without it, or of another height, reads as not known,
// as does one under a ceiling, whose heights are the roof's (ColumnCapture.submitColumn).
void read_heights(
    const LongArray& array,
    const RegionChunkWorld& world,
    std::int16_t (&heights)[256]) {
    const std::uint32_t bits =
        ceil_log2(static_cast<std::uint64_t>(world.section_count) * 16u + 1u);
    const std::uint32_t per_long = bits == 0 ? 0u : 64u / bits;
    if (world.has_ceiling || array.bytes == nullptr || per_long == 0
        || static_cast<std::uint32_t>(array.longs) != (256u + per_long - 1u) / per_long) {
        std::fill(std::begin(heights), std::end(heights), std::numeric_limits<std::int16_t>::max());
        return;
    }
    const std::uint64_t mask = (std::uint64_t{1} << bits) - 1u;
    const int floor_y = world.min_section_y * 16;
    for (std::uint32_t i = 0; i < 256u; ++i) {
        const std::uint64_t word =
            big_endian_u64(array.bytes + static_cast<std::size_t>(i / per_long) * 8u);
        const auto value = static_cast<int>((word >> ((i % per_long) * bits)) & mask);
        heights[i] = static_cast<std::int16_t>(value + floor_y);
    }
}

}  // namespace

RegionChunkTables::RegionChunkTables(
    const seam::DecodedBlockStateRegistry& registry,
    const std::vector<std::string>& biomes,
    const RegionChunkWorld& world)
    : world_(world) {
    block_states_.reserve(registry.entries.size());
    air_.assign(static_cast<std::size_t>(registry.base_state_id) + registry.entries.size(), 0);
    std::string key;
    for (std::size_t i = 0; i < registry.entries.size(); ++i) {
        const seam::BlockStateEntry& entry = registry.entries[i];
        const auto id = static_cast<std::uint32_t>(registry.base_state_id + i);
        key.assign(entry.block_name);
        key.push_back('\0');
        key.append(entry.variant_key);
        block_states_.emplace(key, id);
        if (entry.default_state()) {
            default_states_.emplace(entry.block_name, id);
        }
        air_[id] = entry.is_air() ? 1 : 0;
    }
    biomes_.reserve(biomes.size());
    for (std::size_t id = 0; id < biomes.size(); ++id) {
        biomes_.emplace(biomes[id], static_cast<std::uint32_t>(id));
    }
    block_id_bits_ = ceil_log2(air_.size());
    biome_id_bits_ = ceil_log2(biomes.size());
    (void)biome("minecraft:plains", default_biome_);
}

bool RegionChunkTables::block_state(
    const std::string_view key, std::uint32_t& id, bool& air) const noexcept {
    const auto found = block_states_.find(key);
    if (found == block_states_.end()) {
        return false;
    }
    id = found->second;
    air = air_[found->second] != 0;
    return true;
}

bool RegionChunkTables::default_state(
    const std::string_view block, std::uint32_t& id, bool& air) const noexcept {
    const auto found = default_states_.find(block);
    if (found == default_states_.end()) {
        return false;
    }
    id = found->second;
    air = air_[found->second] != 0;
    return true;
}

bool RegionChunkTables::biome(const std::string_view name, std::uint32_t& id) const noexcept {
    const auto found = biomes_.find(name);
    if (found == biomes_.end()) {
        return false;
    }
    id = found->second;
    return true;
}

RegionChunkOutcome decode_region_chunk(
    const std::span<const std::uint8_t> bytes,
    const RegionChunkTables& tables,
    const int chunk_x,
    const int chunk_z,
    TerrainColumn& out) {
    const RegionChunkWorld& world = tables.world();
    Nbt nbt(bytes);
    if (nbt.u8() != kTagCompound) {
        return RegionChunkOutcome::Unreadable;
    }
    (void)nbt.string();

    // In no fixed order: the sections wait for what says they can be read.
    int data_version = -1;
    int x_pos = std::numeric_limits<int>::min();
    int z_pos = std::numeric_limits<int>::min();
    std::string_view status;
    Nbt sections = nbt;
    bool has_sections = false;
    LongArray heights;
    for (;;) {
        const std::uint8_t tag = nbt.u8();
        if (nbt.failed()) {
            return RegionChunkOutcome::Unreadable;
        }
        if (tag == kTagEnd) {
            break;
        }
        const std::string_view field = nbt.string();
        if (field == "sections" && tag == kTagList) {
            sections = nbt;
            has_sections = true;
            nbt.skip_payload(tag);
        } else if (field == "DataVersion" && tag == kTagInt) {
            data_version = nbt.i32();
        } else if (field == "xPos" && tag == kTagInt) {
            x_pos = nbt.i32();
        } else if (field == "zPos" && tag == kTagInt) {
            z_pos = nbt.i32();
        } else if (field == "status" && tag == kTagString) {
            status = nbt.string();
        } else if (field == "Heightmaps" && tag == kTagCompound) {
            for (;;) {
                const std::uint8_t map_tag = nbt.u8();
                if (nbt.failed() || map_tag == kTagEnd) {
                    break;
                }
                const std::string_view map = nbt.string();
                if (map == "MOTION_BLOCKING" && map_tag == kTagLongArray) {
                    heights = read_long_array(nbt);
                } else {
                    nbt.skip_payload(map_tag);
                }
            }
        } else {
            nbt.skip_payload(tag);
        }
    }
    if (nbt.failed() || !has_sections || data_version < 0 || data_version > world.data_version
        || x_pos != chunk_x || z_pos != chunk_z) {
        return RegionChunkOutcome::Unreadable;
    }
    if (status != "minecraft:full") {
        return RegionChunkOutcome::NotFull;
    }

    out = TerrainColumn{};
    out.sections.resize(static_cast<std::size_t>(world.section_count));
    for (int i = 0; i < world.section_count; ++i) {
        out.sections[static_cast<std::size_t>(i)].y = world.min_section_y + i;
    }
    std::vector<std::uint8_t> listed(out.sections.size(), 0);
    thread_local std::string key;
    const std::uint8_t element = sections.u8();
    const std::int32_t section_tags = sections.count(element == kTagCompound ? 1 : 0);
    if (element != kTagCompound && section_tags != 0) {
        return RegionChunkOutcome::Unreadable;
    }
    for (std::int32_t i = 0; i < section_tags; ++i) {
        int y = std::numeric_limits<int>::min();
        bool has_blocks = false;
        bool has_biomes = false;
        TerrainColumnSection section;
        for (;;) {
            const std::uint8_t tag = sections.u8();
            if (sections.failed()) {
                return RegionChunkOutcome::Unreadable;
            }
            if (tag == kTagEnd) {
                break;
            }
            const std::string_view field = sections.string();
            if (field == "Y" && tag == kTagByte) {
                y = static_cast<std::int8_t>(sections.u8());
            } else if (field == "block_states" && tag == kTagCompound) {
                has_blocks = true;
                if (!read_block_states(
                        sections, tables, key, section.data.blocks, section.data.non_empty_block_count)) {
                    return RegionChunkOutcome::Unreadable;
                }
            } else if (field == "biomes" && tag == kTagCompound) {
                has_biomes = true;
                if (!read_biomes(sections, tables, section.data.biomes)) {
                    return RegionChunkOutcome::Unreadable;
                }
            } else {
                sections.skip_payload(tag);
            }
        }
        // The light of the sections just outside the world's height.
        const int index = y == std::numeric_limits<int>::min() ? -1 : y - world.min_section_y;
        if (index < 0 || index >= world.section_count) {
            continue;
        }
        // The game writes both for every section it keeps: a format before that.
        if (!has_blocks) {
            return RegionChunkOutcome::Unreadable;
        }
        if (!has_biomes) {
            section.data.biomes.palette.assign(1, tables.default_biome());
        }
        section.y = y;
        section.ok = true;
        out.sections[static_cast<std::size_t>(index)] = std::move(section);
        listed[static_cast<std::size_t>(index)] = 1;
    }
    if (sections.failed()) {
        return RegionChunkOutcome::Unreadable;
    }
    std::uint32_t air_id = 0;
    bool air = false;
    if (!tables.default_state("minecraft:air", air_id, air)) {
        return RegionChunkOutcome::Unreadable;
    }
    for (std::size_t i = 0; i < out.sections.size(); ++i) {
        TerrainColumnSection& section = out.sections[i];
        if (listed[i] == 0) {
            // ProtoChunk.replaceMissingSections: all air, the default biome.
            section.data.blocks.palette.assign(1, air_id);
            section.data.biomes.palette.assign(1, tables.default_biome());
            section.ok = true;
        }
        hash_terrain_section(section);
    }

    R2ChunkColumn& header = out.header;
    header.dimensionIdHash = world.dimension_id_hash;
    header.chunkX = chunk_x;
    header.chunkZ = chunk_z;
    header.minSectionY = world.min_section_y;
    header.viewCenterX = 0;
    header.viewCenterZ = 0;
    header.viewRadius = -1;
    header.sectionCount = static_cast<std::uint32_t>(world.section_count);
    header.flags = R2_CHUNK_COLUMN_FULL;
    header.seaLevel = world.sea_level;
    read_heights(heights, world, header.motionBlocking);
    return RegionChunkOutcome::Decoded;
}

}  // namespace renderer::scene
