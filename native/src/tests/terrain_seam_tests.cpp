#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mesh/biome_climate.h"
#include "mesh/biome_tint_blend.h"
#include "r2/r2_packet.h"
#include "scene/region_chunk_decoder.h"
#include "scene/terrain_store.h"
#include "scene_async/region_column_reader.h"
#include "seam/block_state_registry_decoder.h"
#include "seam/chunk_section_decoder.h"
#include "test_support.h"

namespace {

using renderer::tests::require;
using renderer::tests::require_equal;

// Writes what Minecraft 26.4's LevelChunkSection.write writes (big-endian).
struct SectionWriter {
    std::vector<std::uint8_t> bytes;

    void u8(std::uint32_t value) { bytes.push_back(static_cast<std::uint8_t>(value)); }
    void u16(std::uint32_t value) {
        u8(value >> 8);
        u8(value);
    }
    void u64(std::uint64_t value) {
        for (int shift = 56; shift >= 0; shift -= 8) {
            u8(static_cast<std::uint32_t>(value >> shift));
        }
    }
    void varint(std::uint32_t value) {
        while (value >= 0x80u) {
            u8((value & 0x7Fu) | 0x80u);
            value >>= 7;
        }
        u8(value);
    }
    // bits 0: palette[0]; 1..8: values are palette indices; above 8: ids.
    void container(int bits, const std::vector<std::uint32_t>& palette,
        const std::vector<std::uint32_t>& values) {
        u8(static_cast<std::uint32_t>(bits));
        if (bits == 0) {
            varint(palette[0]);
            return;
        }
        if (bits <= 8) {
            varint(static_cast<std::uint32_t>(palette.size()));
            for (const std::uint32_t id : palette) {
                varint(id);
            }
        }
        const int per_long = 64 / bits;
        std::vector<std::uint64_t> data(static_cast<std::size_t>((4096 + per_long - 1) / per_long), 0);
        for (int i = 0; i < 4096; ++i) {
            data[static_cast<std::size_t>(i / per_long)] |=
                static_cast<std::uint64_t>(values[static_cast<std::size_t>(i)]) << ((i % per_long) * bits);
        }
        for (const std::uint64_t word : data) {
            u64(word);
        }
    }
};

int entry(int x, int y, int z) { return (y << 8) | (z << 4) | x; }

// A section of one block state everywhere (0 is air) in one biome.
std::vector<std::uint8_t> uniform_section(std::uint32_t block, std::uint32_t biome) {
    SectionWriter writer;
    writer.u16(block == 0 ? 0 : 4096);
    writer.u16(0);
    writer.container(0, {block}, {});
    writer.container(0, {biome}, {});
    return writer.bytes;
}

// Stone (1) everywhere; with `open_east`, air (0) in the inside of the
// x == 15 layer, so only the east face changes.
std::vector<std::uint8_t> stone_section(bool open_east, std::uint32_t biome) {
    std::vector<std::uint32_t> values(4096, 1);
    if (open_east) {
        for (int y = 1; y < 15; ++y) {
            for (int z = 1; z < 15; ++z) {
                values[static_cast<std::size_t>(entry(15, y, z))] = 0;
            }
        }
    }
    SectionWriter writer;
    writer.u16(open_east ? 4096 - 196 : 4096);
    writer.u16(0);
    writer.container(4, {0, 1}, values);
    writer.container(0, {biome}, {});
    return writer.bytes;
}

struct ColumnSection {
    int y = 0;
    std::vector<std::uint8_t> bytes;
};

// One R2_PKT_CHUNK_COLUMN payload: R2ChunkColumn, then R2ChunkSection
// records each followed by its bytes padded to a multiple of 4.
std::vector<std::uint8_t> column_payload(int x, int z, bool full, int view_x, int view_z,
    int view_radius, const std::vector<ColumnSection>& sections) {
    R2ChunkColumn header{};
    header.dimensionIdHash = 0xD1;
    header.chunkX = x;
    header.chunkZ = z;
    header.minSectionY = -4;
    header.viewCenterX = view_x;
    header.viewCenterZ = view_z;
    header.viewRadius = view_radius;
    header.sectionCount = static_cast<std::uint32_t>(sections.size());
    header.flags = full ? R2_CHUNK_COLUMN_FULL : 0u;
    std::vector<std::uint8_t> payload(sizeof(header));
    std::memcpy(payload.data(), &header, sizeof(header));
    for (const ColumnSection& section : sections) {
        const R2ChunkSection record{section.y, static_cast<std::uint32_t>(section.bytes.size())};
        const std::size_t at = payload.size();
        payload.resize(at + sizeof(record));
        std::memcpy(payload.data() + at, &record, sizeof(record));
        payload.insert(payload.end(), section.bytes.begin(), section.bytes.end());
        payload.resize((payload.size() + 3u) & ~std::size_t{3});
    }
    return payload;
}

// A FULL column of four sections (Y -4..-1): stone at Y -4, air above.
std::vector<std::uint8_t> full_column(int x, int z, int view_x, int view_z, int view_radius,
    std::uint32_t biome = 0) {
    return column_payload(x, z, true, view_x, view_z, view_radius, {
        {-4, stone_section(false, biome)},
        {-3, uniform_section(0, biome)},
        {-2, uniform_section(0, biome)},
        {-1, uniform_section(0, biome)}});
}

bool demanded(const renderer::scene::TerrainIngestResult& result, int x, int y, int z) {
    return std::any_of(result.demands.begin(), result.demands.end(), [&](const auto& demand) {
        return demand.x == x && demand.y == y && demand.z == z;
    });
}

bool removed(const renderer::scene::TerrainIngestResult& result, int x, int y, int z) {
    return std::any_of(result.removed.begin(), result.removed.end(), [&](const auto& section) {
        return section.x == x && section.y == y && section.z == z;
    });
}

void test_empty_terrain_at_the_camera() {
    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    const auto empty = [&] { return store.view_without_surface(1, 7, 0xD1, 121, 43); };
    require(!empty(), "an unreceived column cannot start a sky frame");
    store.apply_column(full_column(121, 43, 121, 43, 32), 1, now, now);
    require(!empty(), "air above terrain still waits for its first mesh");
    store.expire_neighbour_waits(now + std::chrono::seconds(2));
    store.apply_column(column_payload(121, 43, false, 121, 43, 32, {{-4, uniform_section(0, 0)}}),
        1, now, now);
    require(empty(), "removing the last terrain allows sky frames even after meshing");
    require(!store.view_without_surface(2, 7, 0xD1, 121, 43) && !store.view_without_surface(1, 7, 0xD2, 121, 43),
        "air belongs to one world and dimension");
    store.apply_column(full_column(121, 43, 121, 43, 32), 1, now, now);
    require(!empty(), "returning terrain ends the empty view");
    store.apply_column(column_payload(121, 43, false, 121, 43, 32, {{-4, uniform_section(0, 0)}}),
        1, now, now);
    store.apply_column(full_column(122, 43, 121, 43, 32), 1, now, now);
    require(!empty(), "air under the camera must not hide adjacent pending geometry");
    const auto work = store.expire_neighbour_waits(now + std::chrono::seconds(3));
    for (const auto& d : work.demands) {
        store.resolve_without_surface(d.key, d.epoch, 1, 7);
    }
    require(empty(), "resolved invisible sections need no terrain instances");
    require(!store.view_without_surface(1, 8, 0xD1, 121, 43), "a resource reload needs a new resolution");
}

void test_level_chunk_section_decoding() {
    using renderer::seam::decode_chunk_section;
    // Linear palette with 5 bits: 12 entries per long, the top 4 bits of
    // every long unused, entries never spanning two longs.
    std::vector<std::uint32_t> values(4096, 0);
    values[static_cast<std::size_t>(entry(3, 0, 0))] = 17;
    values[11] = 30;
    values[12] = 31;
    values[static_cast<std::size_t>(entry(15, 15, 15))] = 5;
    std::vector<std::uint32_t> palette(32);
    for (std::uint32_t i = 0; i < 32; ++i) {
        palette[i] = 1000 + i * 3;
    }
    std::vector<std::uint32_t> biomes(4096, 1);
    biomes[static_cast<std::size_t>(entry(0, 9, 4))] = 2;
    SectionWriter writer;
    writer.u16(4000);
    writer.u16(7);
    writer.container(5, palette, values);
    writer.container(2, {40, 41, 300}, biomes);
    auto decoded = decode_chunk_section(writer.bytes);
    require(decoded.ok, "linear palettes decode");
    require_equal(decoded.section.non_empty_block_count, 4000, "nonEmptyBlockCount");
    require_equal(decoded.section.fluid_count, 7, "fluidCount");
    require_equal(static_cast<int>(decoded.section.blocks.data.size()), 342, "ceil(4096 / 12) longs");
    require_equal(static_cast<int>(decoded.section.blocks.get(static_cast<std::uint32_t>(entry(3, 0, 0)))), 1051,
        "entry index is (y << 8) | (z << 4) | x");
    require_equal(static_cast<int>(decoded.section.blocks.get(11)), 1090, "last entry of the first long");
    require_equal(static_cast<int>(decoded.section.blocks.get(12)), 1093, "first entry of the second long");
    require_equal(static_cast<int>(decoded.section.blocks.get(4095)), 1015, "last entry");
    require_equal(static_cast<int>(decoded.section.biomes.get(static_cast<std::uint32_t>(entry(0, 9, 4)))), 300,
        "biomes are per block");
    require_equal(static_cast<int>(decoded.section.biomes.get(0)), 41, "biome palette lookup");

    // Global ids (bits above 8): no palette, ids in the longs.
    std::vector<std::uint32_t> ids(4096, 29871);
    ids[100] = 2;
    SectionWriter global;
    global.u16(4096);
    global.u16(0);
    global.container(15, {}, ids);
    global.container(0, {7}, {});
    decoded = decode_chunk_section(global.bytes);
    require(decoded.ok && decoded.section.blocks.palette.empty(), "global ids decode");
    require_equal(static_cast<int>(decoded.section.blocks.get(100)), 2, "global id");
    require_equal(static_cast<int>(decoded.section.blocks.get(4095)), 29871, "global id at the end");
    require_equal(static_cast<int>(decoded.section.biomes.get(1234)), 7, "single-value biome");

    // Malformed sections never decode.
    std::vector<std::uint8_t> truncated = writer.bytes;
    truncated.pop_back();
    require(!decode_chunk_section(truncated).ok, "truncated long array");
    std::vector<std::uint8_t> trailing = writer.bytes;
    trailing.push_back(0);
    require(!decode_chunk_section(trailing).ok, "trailing bytes");
    SectionWriter out_of_range;
    out_of_range.u16(4096);
    out_of_range.u16(0);
    std::vector<std::uint32_t> bad(4096, 0);
    bad[77] = 3;
    out_of_range.container(4, {1, 2, 3}, bad);
    out_of_range.container(0, {0}, {});
    require(!decode_chunk_section(out_of_range.bytes).ok, "palette index beyond the palette");
    const std::vector<std::uint8_t> overlong{0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0, 0};
    require(!decode_chunk_section(overlong).ok, "varint longer than 5 bytes");
}

void test_biome_info_noise_matches_minecraft() {
    // Biome.BIOME_INFO_NOISE.get(x * 0.0225, z * 0.0225) from the real 26.4
    // classes.
    struct Reference {
        int x;
        int z;
        float value;
    };
    const Reference references[] = {
        {0, 0, 0.0f}, {1, 0, 0.09803943f}, {0, 1, 0.0f}, {17, -5, 0.043982934f},
        {-100, 250, 0.07138351f}, {1234, -5678, 0.17188638f}, {-31, 48, 0.15188901f},
        {568, 48, -0.44408163f}, {568, 348, 0.045395423f}, {4000, 4000, -0.27138656f},
        {-7777, 12345, 0.052983053f}, {29999, -29999, -0.09764258f}};
    for (const Reference& reference : references) {
        const float value = renderer::mesh::biome_info_noise().get(
            static_cast<double>(reference.x) * 0.0225,
            static_cast<double>(reference.z) * 0.0225);
        require(value == reference.value, "BIOME_INFO_NOISE matches Minecraft to float precision");
    }
    // SWAMP: noise < -0.1 picks 0x4C763C, otherwise 0x6A7039.
    const renderer::mesh::BiomeColorEntry swamp{0x123456, 0, 0, R2_GRASS_MODIFIER_SWAMP};
    require(renderer::mesh::biome_grass_color(swamp, 568, 48) == 0x4C763Cu, "swamp below -0.1");
    require(renderer::mesh::biome_grass_color(swamp, 568, 348) == 0x6A7039u, "swamp above -0.1");
}

// The climate's noises from the real 26.4 classes:
// Biome.TEMPERATURE_NOISE.get(x / 8f, z / 8f) and
// Biome.FROZEN_TEMPERATURE_NOISE.get(x * 0.05, z * 0.05).
void test_climate_noises_match_minecraft() {
    struct Reference {
        int x;
        int z;
        float temperature;
        float frozen;
    };
    const Reference references[] = {
        {0, 0, 0.0f, 0.0f}, {1, 0, -0.481653f, 0.062305003f}, {0, 1, -0.48165146f, 0.030746587f},
        {17, -5, 0.62785536f, 0.477952f}, {-100, 250, 0.6450727f, 0.20067933f},
        {1234, -5678, 0.37734666f, 0.4309021f}, {-31, 48, -0.55225366f, -0.3919443f},
        {568, 48, 0.38597673f, 0.15703002f}, {568, 348, -0.0037999565f, 0.090920426f},
        {4000, 4000, -0.12789407f, 0.46382257f}, {-7777, 12345, -0.8446072f, 0.08102367f},
        {29999, -29999, -3.418603E-4f, -0.032091994f}};
    for (const Reference& reference : references) {
        const float temperature = renderer::mesh::temperature_noise().get(
            static_cast<double>(static_cast<float>(reference.x) / 8.0f),
            static_cast<double>(static_cast<float>(reference.z) / 8.0f));
        require(temperature == reference.temperature, "TEMPERATURE_NOISE matches Minecraft to float precision");
        const float frozen = renderer::mesh::frozen_temperature_noise(
            static_cast<double>(reference.x) * 0.05, static_cast<double>(reference.z) * 0.05);
        require(frozen == reference.frozen, "FROZEN_TEMPERATURE_NOISE matches Minecraft to float precision");
    }
}

// The lowest y that snows, from the real 26.4 Biome.getPrecipitationAt asked
// at every y with sea level 63, for biomes of vanilla's temperatures and
// modifiers (plains 0.8, taiga 0.25, snowy 0.0, frozen ocean 0.0 and deep
// frozen ocean 0.5 FROZEN, stony peaks 1.0).
void test_snow_line_matches_minecraft() {
    using renderer::mesh::kSnowEverywhere;
    const int points[12][2] = {{0, 0}, {1, 0}, {0, 1}, {17, -5}, {-100, 250}, {1234, -5678}, {-31, 48},
        {568, 48}, {568, 348}, {4000, 4000}, {-7777, 12345}, {29999, -29999}};
    struct Biome {
        renderer::mesh::BiomeClimate climate;
        int lowest[12];
    };
    const Biome biomes[] = {
        {{true, false, 0.8f, 0.4f}, {601, 604, 604, 595, 595, 597, 605, 597, 601, 602, 607, 601}},
        {{true, false, 0.25f, 0.8f}, {161, 164, 164, 155, 155, 157, 165, 157, 161, 162, 167, 161}},
        {{true, false, 0.0f, 0.5f}, {kSnowEverywhere, kSnowEverywhere, kSnowEverywhere, kSnowEverywhere,
            kSnowEverywhere, kSnowEverywhere, kSnowEverywhere, kSnowEverywhere, kSnowEverywhere,
            kSnowEverywhere, kSnowEverywhere, kSnowEverywhere}},
        {{true, true, 0.0f, 0.5f}, {121, kSnowEverywhere, 124, kSnowEverywhere, kSnowEverywhere,
            kSnowEverywhere, 125, kSnowEverywhere, 121, kSnowEverywhere, 127, 121}},
        {{true, true, 0.5f, 0.5f}, {121, 364, 124, 355, 355, 357, 125, 357, 121, 362, 127, 121}},
        {{true, false, 1.0f, 0.3f}, {760, 764, 764, 755, 755, 757, 765, 757, 761, 762, 767, 761}}};
    for (const Biome& biome : biomes) {
        for (int i = 0; i < 12; ++i) {
            require_equal(renderer::mesh::lowest_snow_y(biome.climate, points[i][0], points[i][1], 63),
                biome.lowest[i], "the snow line matches Biome.getPrecipitationAt");
        }
    }
}

std::vector<std::uint8_t> biome_colors_payload(std::uint32_t radius,
    const std::vector<R2BiomeColor>& colors) {
    R2BiomeColors header{static_cast<std::uint32_t>(colors.size()), radius};
    std::vector<std::uint8_t> payload(sizeof(header) + colors.size() * sizeof(R2BiomeColor));
    std::memcpy(payload.data(), &header, sizeof(header));
    std::memcpy(payload.data() + sizeof(header), colors.data(), colors.size() * sizeof(R2BiomeColor));
    return payload;
}

void test_tint_blend_averages_block_columns() {
    // ClientLevel.calculateBlockTint: per-channel integer mean over the
    // (2r+1)^2 columns at the cell centre's y.
    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    store.set_biome_colors(biome_colors_payload(2, {
        R2BiomeColor{0x102030, 0x405060, 0, 0x708090, R2_GRASS_MODIFIER_NONE, 0},
        R2BiomeColor{0xF0E0D0, 0xC0B0A0, 0, 0x908070, R2_GRASS_MODIFIER_NONE, 0}}));
    store.apply_column(full_column(0, 0, 0, 0, 1, 0), 1, now, now);
    store.apply_column(full_column(1, 0, 0, 0, 1, 1), 1, now, now);
    const auto meshed = store.expire_neighbour_waits(now + std::chrono::seconds(2));
    const auto section = std::find_if(meshed.demands.begin(), meshed.demands.end(),
        [](const auto& demand) { return demand.x == 0 && demand.y == -4 && demand.z == 0; });
    require(section != meshed.demands.end(), "the waiting section meshes after the fallback");
    renderer::seam::DecodedSection input;
    require(store.build_mesh_input(section->key, section->epoch, input), "mesh input builds");
    require(input.has_biome_tint_colors(), "tints are present");
    // Cell (bx 3, bz 0): window x 12..16, z 0..4; the x == 16 column (5 of
    // 25 samples) lies in chunk (1, 0) with biome 1.
    const auto mean = [](std::uint32_t a, std::uint32_t b) {
        std::uint32_t result = 0;
        for (int shift = 16; shift >= 0; shift -= 8) {
            const std::uint32_t channel = (20 * ((a >> shift) & 0xFFu) + 5 * ((b >> shift) & 0xFFu)) / 25;
            result |= channel << shift;
        }
        return result;
    };
    require(input.biome_tint_color(3, 0, 0, R2_BIOME_TINT_GRASS) == mean(0x102030, 0xF0E0D0), "grass mean");
    require(input.biome_tint_color(3, 2, 0, R2_BIOME_TINT_FOLIAGE) == mean(0x405060, 0xC0B0A0), "foliage mean");
    require(input.biome_tint_color(3, 1, 3, R2_BIOME_TINT_WATER) == mean(0x708090, 0x908070), "water mean");
    require(input.biome_tint_color(0, 0, 0, R2_BIOME_TINT_GRASS) == 0x102030u, "a window inside one biome");
    // Columns the store does not hold (z == 16) are left out of the mean.
    require(input.biome_tint_color(0, 0, 3, R2_BIOME_TINT_WATER) == 0x708090u, "absent columns are left out");

    // A changed table re-meshes every meshed section, in the store's world.
    const auto recolored = store.set_biome_colors(biome_colors_payload(2, {
        R2BiomeColor{0x102030, 0x405060, 0, 0x708090, R2_GRASS_MODIFIER_NONE, 0},
        R2BiomeColor{0xF0E0D1, 0xC0B0A0, 0, 0x908070, R2_GRASS_MODIFIER_NONE, 0}}));
    require(recolored.demands.size() == 2 && recolored.world_generation == 1,
        "new tint colours re-mesh the meshed sections");
}

// A column's heights and sea level, as Java sends them with it.
void set_heights(std::vector<std::uint8_t>& payload, std::int16_t height, std::int32_t sea_level) {
    R2ChunkColumn header{};
    std::memcpy(&header, payload.data(), sizeof(header));
    std::fill(std::begin(header.motionBlocking), std::end(header.motionBlocking), height);
    header.seaLevel = sea_level;
    std::memcpy(payload.data(), &header, sizeof(header));
}

// Each block column's precipitation is its biome's at its height, made as
// the column arrives and gone when it leaves; a column without its height
// is not known.
void test_column_precipitation_follows_its_biome() {
    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    // Biome 0 rains (a taiga's 0.25), biome 1 lets nothing fall (a savanna's).
    store.set_biome_colors(biome_colors_payload(0, {
        R2BiomeColor{0, 0, 0, 0, R2_GRASS_MODIFIER_NONE, R2_BIOME_PRECIPITATION, 0.25f, 0.8f},
        R2BiomeColor{0, 0, 0, 0, R2_GRASS_MODIFIER_NONE, 0, 2.0f, 0.0f}}));
    auto wet = full_column(0, 0, 0, 0, 2, 0);
    set_heights(wet, -60, 63);
    const auto loaded = store.apply_column(wet, 1, now, now);
    require(loaded.precipitation.size() == 1 && !loaded.precipitation[0].removed
            && loaded.precipitation[0].chunk_x == 0 && loaded.precipitation[0].world_generation == 1,
        "an arriving column makes its tile");
    const std::uint32_t record = loaded.precipitation[0].records[0];
    require(record >> 26 == renderer::mesh::kPrecipitationFalls && (record & 4095u) == 2048u - 60u
            && static_cast<int>((record >> 12) & 16383u) - 8192 == 161,
        "a taiga column rains from its height, and snows from y 161 at (0, 0)");
    auto dry = full_column(1, 0, 0, 0, 2, 1);
    set_heights(dry, -60, 63);
    const auto dried = store.apply_column(dry, 1, now, now);
    require(dried.precipitation.size() == 1 && dried.precipitation[0].records[5] >> 26 == renderer::mesh::kPrecipitationDry,
        "a savanna column lets nothing fall");
    auto unknown = full_column(0, 1, 0, 0, 2, 0);
    set_heights(unknown, std::numeric_limits<std::int16_t>::max(), 63);
    const auto blind = store.apply_column(unknown, 1, now, now);
    require(blind.precipitation.size() == 1 && blind.precipitation[0].records[7] == 0u,
        "a column without its height is not known");
    std::vector<std::uint8_t> remove_payload(sizeof(R2ChunkColumnRemove));
    const R2ChunkColumnRemove remove_record{0xD1, 1, 0};
    std::memcpy(remove_payload.data(), &remove_record, sizeof(remove_record));
    const auto gone = store.remove_column(remove_payload, 1);
    require(gone.precipitation.size() == 1 && gone.precipitation[0].removed && gone.precipitation[0].chunk_x == 1,
        "a leaving column takes its tile");
}

void test_neighbour_rule_meshes_once_neighbours_settle() {
    using renderer::scene::TerrainCoverage;
    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    // View: server distance 1 around (-1, 0). The server sends a column only
    // while max(0,|dx|-2)^2 + max(0,|dz|-2)^2 < 1, so x >= 2 never arrives.
    auto result = store.apply_column(full_column(0, 0, -1, 0, 1), 1, now, now);
    require(result.demands.empty(), "a column waits for its eight neighbours");
    require(store.coverage(0xD1, 0, -4, 0) == TerrainCoverage::Waiting, "waiting is pending coverage");
    require(store.coverage(0xD1, 0, -3, 0) == TerrainCoverage::SettledEmpty, "all air needs no mesh");
    require(store.coverage(0xD1, 5, -4, 0) == TerrainCoverage::Unknown, "no record is unknown");
    for (const auto& [x, z] : std::vector<std::pair<int, int>>{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}}) {
        result.append(store.apply_column(full_column(x, z, -1, 0, 1), 1, now, now));
    }
    // (1, 0) has (2, z) outside the view and waits only for (0..1, +-1).
    require(demanded(result, 1, -4, 0), "a neighbour outside the view counts as settled");
    require(!demanded(result, 0, -4, 0), "seven of eight neighbours are not enough");
    result = store.apply_column(full_column(-1, -1, -1, 0, 1), 1, now, now);
    require(demanded(result, 0, -4, 0) && result.demands.size() == 1,
        "the last diagonal meshes the column, all air sections stay settled");

    // The fallback meshes whatever still waits after kNeighbourWait.
    result = store.expire_neighbour_waits(
        now + renderer::scene::TerrainStore::kNeighbourWait - std::chrono::milliseconds(1));
    require(result.demands.empty(), "no fallback before the wait ends");
    result = store.expire_neighbour_waits(now + renderer::scene::TerrainStore::kNeighbourWait);
    require(demanded(result, -1, -4, 0) && demanded(result, 0, -4, 1), "fallback meshes the waiting columns");

    // A block change re-meshes the section and the neighbour across the
    // face that changed (east), not the others.
    result = store.apply_column(column_payload(0, 0, false, -1, 0, 1, {{-4, stone_section(true, 0)}}), 1, now, now);
    require(demanded(result, 0, -4, 0) && demanded(result, 1, -4, 0) && result.demands.size() == 2,
        "only the changed face's neighbour re-meshes");
    result = store.apply_column(column_payload(0, 0, false, -1, 0, 1, {{-4, stone_section(true, 0)}}), 1, now, now);
    require(result.demands.empty(), "unchanged content is never re-meshed");

    // Mesh input: faces come from the neighbours' facing layers; the open
    // east layer of (0, 0) is what (1, 0) sees to its west.
    result = store.apply_column(column_payload(1, 0, false, -1, 0, 1, {{-4, stone_section(false, 0)}}), 1, now, now);
    require(result.demands.empty(), "unchanged neighbour content");
    const auto east = store.apply_column(
        column_payload(1, 0, false, -1, 0, 1, {{-4, stone_section(true, 0)}}), 1, now, now);
    const auto neighbour = std::find_if(east.demands.begin(), east.demands.end(),
        [](const auto& demand) { return demand.x == 1 && demand.y == -4 && demand.z == 0; });
    require(neighbour != east.demands.end(), "content change demands a mesh");
    renderer::seam::DecodedSection input;
    require(store.build_mesh_input(neighbour->key, neighbour->epoch, input), "mesh input builds");
    require(input.neighbor_faces[4].present && input.neighbor_faces[4].block_state_ids[(3 << 4) | 5] == 0,
        "west face is the open east layer of the column to the west");
    require(input.neighbor_faces[2].present && input.neighbor_faces[2].block_state_ids[0] == 1,
        "north face is stone");
    require(!input.neighbor_faces[0].present && !input.neighbor_faces[1].present,
        "nothing below the column, all air above");
    require(input.neighbor_edges[4].block_state_ids.at(7) == 1 && !input.neighbor_corners[4].present,
        "the diagonal column's edge row is stone, the air corner above is absent");
    require(!store.build_mesh_input(neighbour->key, neighbour->epoch - 1, input), "an old epoch is stale");

    // Removal and view eviction withdraw meshed sections.
    std::vector<std::uint8_t> remove_payload(sizeof(R2ChunkColumnRemove));
    const R2ChunkColumnRemove remove_record{0xD1, -1, 0};
    std::memcpy(remove_payload.data(), &remove_record, sizeof(remove_record));
    result = store.remove_column(remove_payload, 1);
    require(removed(result, -1, -4, 0) && store.coverage(0xD1, -1, -4, 0) == TerrainCoverage::Unknown,
        "a removed column drops its sections");
    result = store.apply_column(full_column(10, 10, 10, 10, 1), 1, now, now);
    require(removed(result, 0, -4, 0) && removed(result, 1, -4, 1)
        && store.coverage(0xD1, 0, -4, 0) == TerrainCoverage::Unknown,
        "columns outside a new view square are evicted");
    require(store.apply_column(full_column(10, 11, 10, 10, 1), 2, now, now).demands.empty()
        && store.coverage(0xD1, 10, -4, 11) == TerrainCoverage::Unknown,
        "packets of another world are dropped");
}

// One ingest pass commits everything its packets changed: removals first,
// then demands. Appending results in packet order must keep that equal to
// committing each packet in turn.
void test_one_commit_keeps_removes_and_loads_of_a_column_in_order() {
    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    const auto later = [now](int seconds) { return now + std::chrono::seconds(seconds); };
    std::vector<std::uint8_t> remove_payload(sizeof(R2ChunkColumnRemove));
    const R2ChunkColumnRemove remove_record{0xD1, 0, 0};
    std::memcpy(remove_payload.data(), &remove_record, sizeof(remove_record));
    store.apply_column(full_column(0, 0, 0, 0, 1), 1, now, now);
    require(demanded(store.expire_neighbour_waits(later(2)), 0, -4, 0), "the column meshes");

    // Remove, then load again: the old section is withdrawn and the new one
    // meshes.
    renderer::scene::TerrainIngestResult pass = store.remove_column(remove_payload, 1);
    pass.append(store.apply_column(full_column(0, 0, 0, 0, 1), 1, later(2), later(2)));
    pass.append(store.expire_neighbour_waits(later(4)));
    require(removed(pass, 0, -4, 0) && demanded(pass, 0, -4, 0),
        "a load after a removal keeps both");

    // Change, then remove: nothing meshes for the removed column.
    pass = store.apply_column(
        column_payload(0, 0, false, 0, 0, 1, {{-4, stone_section(true, 0)}}), 1, later(4), later(4));
    require(demanded(pass, 0, -4, 0), "the change demands a mesh");
    pass.append(store.remove_column(remove_payload, 1));
    require(!demanded(pass, 0, -4, 0) && removed(pass, 0, -4, 0),
        "a removal after a change leaves only the removal");
}

// Writes a chunk as SerializableChunkData.write saves it (big-endian NBT).
struct NbtWriter {
    std::vector<std::uint8_t> bytes;

    void u8(std::uint32_t value) { bytes.push_back(static_cast<std::uint8_t>(value)); }
    void i32(std::int32_t value) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            u8((static_cast<std::uint32_t>(value) >> shift) & 0xFFu);
        }
    }
    void text(const std::string& value) {
        u8(static_cast<std::uint32_t>(value.size()) >> 8);
        u8(static_cast<std::uint32_t>(value.size()) & 0xFFu);
        bytes.insert(bytes.end(), value.begin(), value.end());
    }
    void tag(std::uint32_t type, const std::string& name) {
        u8(type);
        text(name);
    }
    void longs(const std::string& name, const std::vector<std::uint64_t>& values) {
        tag(12, name);
        i32(static_cast<std::int32_t>(values.size()));
        for (const std::uint64_t value : values) {
            for (int shift = 56; shift >= 0; shift -= 8) {
                u8(static_cast<std::uint32_t>((value >> shift) & 0xFFu));
            }
        }
    }
    void end() { u8(0); }
};

std::vector<std::uint64_t> packed(int bits, const std::vector<std::uint32_t>& values) {
    const int per_long = 64 / bits;
    std::vector<std::uint64_t> data(static_cast<std::size_t>((static_cast<int>(values.size()) + per_long - 1) / per_long), 0);
    for (int i = 0; i < static_cast<int>(values.size()); ++i) {
        data[static_cast<std::size_t>(i / per_long)] |=
            static_cast<std::uint64_t>(values[static_cast<std::size_t>(i)]) << ((i % per_long) * bits);
    }
    return data;
}

struct SavedSection {
    int y = 0;
    std::vector<std::string> blocks;  // the palette: "name", its default state, or "name|k=v|k=v" unsorted
    std::vector<std::uint32_t> cells;
    int bits = 0;
    std::string biome = "minecraft:plains";
};

// The chunk's fields in the order the game has been seen to save them: the sections
// before DataVersion and status, each block's properties in no order.
std::vector<std::uint8_t> saved_chunk(int x, int z, const std::vector<SavedSection>& sections,
    const std::string& status = "minecraft:full", int data_version = 100) {
    NbtWriter nbt;
    nbt.tag(10, "");
    nbt.tag(3, "zPos");
    nbt.i32(z);
    nbt.tag(9, "block_entities");
    nbt.u8(0);
    nbt.i32(0);
    nbt.tag(3, "xPos");
    nbt.i32(x);
    nbt.tag(10, "Heightmaps");
    std::vector<std::uint32_t> heights(256, 20);  // 4 sections: 7 bits, the first free y is -64 + 20
    heights[(3u << 4) | 2u] = 33;
    nbt.longs("MOTION_BLOCKING", packed(7, heights));
    nbt.end();
    nbt.tag(9, "sections");
    nbt.u8(10);
    nbt.i32(static_cast<std::int32_t>(sections.size()));
    for (const SavedSection& section : sections) {
        nbt.tag(1, "Y");
        nbt.u8(static_cast<std::uint32_t>(section.y) & 0xFFu);
        if (!section.blocks.empty()) {
            nbt.tag(10, "block_states");
            if (section.bits != 0) {
                nbt.longs("data", packed(section.bits, section.cells));
            }
            // BlockState.CODEC: a default state by its name, wrapped where the list
            // holds other states too; those by {properties, id}, in no order.
            const bool any_state = std::any_of(section.blocks.begin(), section.blocks.end(),
                [](const std::string& block) { return block.find('|') != std::string::npos; });
            nbt.tag(9, "palette");
            nbt.u8(any_state ? 10 : 8);
            nbt.i32(static_cast<std::int32_t>(section.blocks.size()));
            for (const std::string& block : section.blocks) {
                if (!any_state) {
                    nbt.text(block);
                    continue;
                }
                std::vector<std::string> parts;
                std::size_t from = 0;
                for (std::size_t bar = block.find('|'); bar != std::string::npos; bar = block.find('|', from)) {
                    parts.push_back(block.substr(from, bar - from));
                    from = bar + 1;
                }
                parts.push_back(block.substr(from));
                if (parts.size() == 1) {
                    nbt.tag(8, "");
                    nbt.text(parts[0]);
                    nbt.end();
                    continue;
                }
                nbt.tag(10, "properties");
                for (std::size_t i = 1; i < parts.size(); ++i) {
                    const std::size_t equals = parts[i].find('=');
                    nbt.tag(8, parts[i].substr(0, equals));
                    nbt.text(parts[i].substr(equals + 1));
                }
                nbt.end();
                nbt.tag(8, "id");
                nbt.text(parts[0]);
                nbt.end();
            }
            nbt.end();
            nbt.tag(10, "biomes");
            nbt.tag(9, "palette");
            nbt.u8(8);
            nbt.i32(1);
            nbt.text(section.biome);
            nbt.end();
        }
        nbt.tag(7, "SkyLight");
        nbt.i32(1);
        nbt.u8(0);
        nbt.end();
    }
    nbt.tag(3, "DataVersion");
    nbt.i32(data_version);
    nbt.tag(8, "status");
    nbt.text(status);
    nbt.end();
    return nbt.bytes;
}

// Ids 0 air, 1 stone, 2 and 3 a log, then enough to overflow a section's list palette.
renderer::seam::DecodedBlockStateRegistry test_block_states() {
    renderer::seam::DecodedBlockStateRegistry registry;
    const auto add = [&](const std::string& name, const std::string& variant, std::uint32_t flags) {
        renderer::seam::BlockStateEntry entry;
        entry.block_name = name;
        entry.variant_key = variant;
        entry.flags = flags;
        registry.entries.push_back(entry);
    };
    add("minecraft:air", "", R2_BLOCKSTATE_FLAG_AIR | R2_BLOCKSTATE_FLAG_DEFAULT_STATE);
    add("minecraft:stone", "", R2_BLOCKSTATE_FLAG_DEFAULT_STATE);
    add("minecraft:log", "axis=x,waterlogged=false", 0);
    add("minecraft:log", "axis=y,waterlogged=false", R2_BLOCKSTATE_FLAG_DEFAULT_STATE);
    for (int i = 0; i < 300; ++i) {
        add("test:block" + std::to_string(i), "", R2_BLOCKSTATE_FLAG_DEFAULT_STATE);
    }
    return registry;
}

renderer::scene::RegionChunkTables test_tables(
    const renderer::seam::DecodedBlockStateRegistry& registry, const bool has_ceiling = false) {
    renderer::scene::RegionChunkWorld world;
    world.dimension_id_hash = 0xD1;
    world.min_section_y = -4;
    world.section_count = 4;
    world.data_version = 100;
    world.has_ceiling = has_ceiling;
    return renderer::scene::RegionChunkTables(
        registry, {"minecraft:plains", "minecraft:forest"}, world);
}

// A palette in its own order, another storage width and past 256 entries: a saved
// section reads as the same cells a packet gives, so the packet changes nothing, and
// a packet that does differ is the one that stands.
void test_a_saved_chunk_reads_as_the_servers_column() {
    const auto registry = test_block_states();
    const auto tables = test_tables(registry);
    using renderer::scene::RegionChunkOutcome;
    std::vector<std::uint32_t> mixed_saved(4096, 1);  // index 1 in the saved palette: stone
    mixed_saved[static_cast<std::size_t>(entry(1, 2, 3))] = 0;
    mixed_saved[static_cast<std::size_t>(entry(15, 15, 15))] = 2;
    std::vector<std::string> long_palette;
    std::vector<std::uint32_t> long_cells(4096, 0);
    std::vector<std::uint32_t> long_ids(4096, 0);
    for (std::uint32_t i = 0; i < 300; ++i) {
        long_palette.push_back("test:block" + std::to_string(i));
    }
    for (std::uint32_t i = 0; i < 4096; ++i) {
        long_cells[i] = i % 300;
        long_ids[i] = 4 + i % 300;
    }
    const std::vector<std::uint8_t> saved = saved_chunk(3, -2, {
        {-5, {}, {}, 0, ""},  // the light below the world
        {-4, {"minecraft:log|waterlogged=false|axis=x", "minecraft:stone", "minecraft:air"}, mixed_saved, 4, "minecraft:forest"},
        {-3, long_palette, long_cells, 9, "minecraft:plains"},
        {-2, {"minecraft:log"}, {}, 0, "minecraft:plains"},
        {-1, {"minecraft:air"}, {}, 0, "minecraft:plains"}});
    renderer::scene::TerrainColumn column;
    require(renderer::scene::decode_region_chunk(saved, tables, 3, -2, column) == RegionChunkOutcome::Decoded,
        "a saved chunk reads");
    require_equal(static_cast<int>(column.sections.size()), 4, "the world's sections and no others");
    require_equal(static_cast<int>(column.sections[0].data.blocks.get(static_cast<std::uint32_t>(entry(1, 2, 3)))), 2,
        "a block's properties in any order");
    require_equal(static_cast<int>(column.sections[2].data.blocks.get(0)), 3, "a block's name alone is its default state");
    require_equal(static_cast<int>(column.sections[0].data.non_empty_block_count), 4095, "air is not counted");
    require_equal(static_cast<int>(column.sections[1].data.blocks.get(4095)), 4 + 4095 % 300, "a long palette");
    require_equal(static_cast<int>(column.sections[0].data.biomes.get(0)), 1, "biomes by the client's ids");
    require(column.sections[3].data.non_empty_block_count == 0, "an all-air section is empty");
    require_equal(static_cast<int>(column.header.motionBlocking[(3 << 4) | 2]), -16 * 4 + 33, "heights above the floor");

    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    (void)store.set_view(0xD1, 3, -2, 4, 1);
    (void)store.apply_read_column(std::move(column), 1, now, now);
    SectionWriter mixed;
    mixed.u16(4095);
    mixed.u16(0);
    mixed.container(4, {1, 0, 2}, [&] {
        std::vector<std::uint32_t> indices(4096, 0);
        indices[static_cast<std::size_t>(entry(1, 2, 3))] = 2;
        indices[static_cast<std::size_t>(entry(15, 15, 15))] = 1;
        return indices;
    }());
    mixed.container(0, {1}, {});
    SectionWriter global;
    global.u16(4096);
    global.u16(0);
    global.container(15, {}, long_ids);
    global.container(0, {0}, {});
    const auto packet = [&](std::uint32_t top_biome) {
        return column_payload(3, -2, true, 3, -2, 4, {
            {-4, mixed.bytes},
            {-3, global.bytes},
            {-2, uniform_section(3, 0)},
            {-1, uniform_section(0, top_biome)}});
    };
    auto result = store.apply_column(packet(0), 1, now, now);
    require(result.demands.empty() && result.removed.empty(), "the server's packet of the same cells changes nothing");
    require(store.counts().read_columns_confirmed == 1 && store.counts().read_columns_corrected == 0,
        "the packet found the column as read");

    // Read again, the server's copy held: nothing changes; the store is still at
    // the packet's content.
    renderer::scene::TerrainColumn stale;
    require(renderer::scene::decode_region_chunk(saved_chunk(3, -2, {}), tables, 3, -2, stale) == RegionChunkOutcome::Decoded,
        "a chunk that lists no section reads as air");
    result = store.apply_read_column(std::move(stale), 1, now, now);
    require(result.demands.empty() && result.removed.empty(), "a read column never replaces a held one");
    result = store.apply_column(packet(1), 1, now, now);
    require(store.coverage(0xD1, 3, -1, -2) != renderer::scene::TerrainCoverage::Unknown, "the packet stands");
    require(store.counts().read_columns_corrected == 0, "only the first packet checks a read column");
}

// Whatever this cannot be sure of goes to the server, which upgrades what it reads.
void test_a_chunk_it_cannot_read_is_left_to_the_server() {
    const auto registry = test_block_states();
    const auto tables = test_tables(registry);
    using renderer::scene::RegionChunkOutcome;
    const SavedSection air{-4, {"minecraft:air"}, {}, 0, "minecraft:plains"};
    const auto outcome = [&](const std::vector<std::uint8_t>& bytes, int x = 0, int z = 0) {
        renderer::scene::TerrainColumn column;
        return renderer::scene::decode_region_chunk(bytes, tables, x, z, column);
    };
    require(outcome(saved_chunk(0, 0, {air})) == RegionChunkOutcome::Decoded, "readable");
    require(outcome(saved_chunk(0, 0, {air}, "minecraft:features")) == RegionChunkOutcome::NotFull,
        "a chunk still being generated");
    require(outcome(saved_chunk(0, 0, {air}, "minecraft:full", 101)) == RegionChunkOutcome::Unreadable,
        "a chunk of a newer game");
    require(outcome(saved_chunk(1, 0, {air})) == RegionChunkOutcome::Unreadable, "a chunk at another place");
    SavedSection unknown = air;
    unknown.blocks = {"minecraft:gone"};
    require(outcome(saved_chunk(0, 0, {unknown})) == RegionChunkOutcome::Unreadable, "a block the game does not have");
    SavedSection older;
    older.y = -4;
    require(outcome(saved_chunk(0, 0, {older})) == RegionChunkOutcome::Unreadable, "a section of an older format");
    SavedSection short_data = air;
    short_data.blocks = {"minecraft:air", "minecraft:stone"};
    short_data.bits = 4;
    short_data.cells.assign(64, 1);
    require(outcome(saved_chunk(0, 0, {short_data})) == RegionChunkOutcome::Unreadable, "a storage of the wrong size");
    SavedSection past_palette = short_data;
    past_palette.cells.assign(4096, 0);
    past_palette.cells[9] = 2;
    require(outcome(saved_chunk(0, 0, {past_palette})) == RegionChunkOutcome::Unreadable, "a cell past the palette");
    std::vector<std::uint8_t> torn = saved_chunk(0, 0, {air});
    torn.resize(torn.size() / 2);
    require(outcome(torn) == RegionChunkOutcome::Unreadable, "a torn chunk");
}

// Heights all 0: y -32 up is within a section of the column's lowest surface.
void test_what_lies_under_the_lowest_surface_is_underground() {
    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    (void)store.apply_column(column_payload(0, 0, true, 0, 0, 1, {
        {-4, stone_section(false, 0)},
        {-3, stone_section(false, 0)},
        {-2, stone_section(false, 0)},
        {-1, stone_section(false, 0)}}), 1, now, now);
    const auto result = store.expire_neighbour_waits(now + renderer::scene::TerrainStore::kNeighbourWait);
    const auto underground = [&](int y) {
        const auto found = std::find_if(result.demands.begin(), result.demands.end(),
            [y](const auto& demand) { return demand.y == y; });
        require(found != result.demands.end(), "the section is demanded");
        return found->underground;
    };
    require(underground(-4) && underground(-2), "a section or more under the surface");
    require(!underground(-1), "the section that reaches the surface's own");
    require(store.under_surface(0xD1, 0, -4, 0) && !store.under_surface(0xD1, 0, -1, 0),
        "the coverage query says the same");
}

// Under a ceiling the heights are the roof's: nothing is out of sight for lying below them.
void test_under_a_ceiling_nothing_is_underground() {
    const auto registry = test_block_states();
    const auto tables = test_tables(registry, true);
    renderer::scene::TerrainColumn column;
    require(renderer::scene::decode_region_chunk(
                saved_chunk(3, -2, {{-4, {"minecraft:stone"}, {}, 0, "minecraft:plains"}}), tables, 3, -2, column)
            == renderer::scene::RegionChunkOutcome::Decoded,
        "a saved chunk under a ceiling reads");
    require(std::all_of(std::begin(column.header.motionBlocking), std::end(column.header.motionBlocking),
                [](const std::int16_t height) { return height == std::numeric_limits<std::int16_t>::max(); }),
        "its heights read as not known");
    renderer::scene::TerrainStore store;
    const auto now = renderer::scene::TerrainClock::now();
    (void)store.set_view(0xD1, 3, -2, 1, 1);
    (void)store.apply_read_column(std::move(column), 1, now, now);
    require(!store.under_surface(0xD1, 3, -4, -2), "so no section lies under the surface");
}

// A region file on disk: the sectors its header names, the reads nearest the view's
// centre, the view before any column, and what is not there left alone.
void test_the_reader_reads_a_region_file() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("radser2-region-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    const auto deflated_stored = [](const std::vector<std::uint8_t>& raw) {
        // zlib: a header, one stored block, a checksum nothing reads.
        std::vector<std::uint8_t> out{0x78, 0x01, 0x01};
        const auto length = static_cast<std::uint32_t>(raw.size());
        out.push_back(static_cast<std::uint8_t>(length));
        out.push_back(static_cast<std::uint8_t>(length >> 8));
        out.push_back(static_cast<std::uint8_t>(~length));
        out.push_back(static_cast<std::uint8_t>(~length >> 8));
        out.insert(out.end(), raw.begin(), raw.end());
        out.insert(out.end(), 4, 0);
        return out;
    };
    std::vector<std::uint8_t> region(8192, 0);
    const auto put = [&](int x, int z, std::uint8_t kind, const std::vector<std::uint8_t>& payload) {
        const std::size_t sector = region.size() / 4096;
        const auto length = static_cast<std::uint32_t>(payload.size() + 1);
        const std::size_t sectors = (length + 4 + 4095) / 4096;
        const std::size_t index = static_cast<std::size_t>((x & 31) + (z & 31) * 32) * 4;
        region[index] = static_cast<std::uint8_t>(sector >> 16);
        region[index + 1] = static_cast<std::uint8_t>(sector >> 8);
        region[index + 2] = static_cast<std::uint8_t>(sector);
        region[index + 3] = static_cast<std::uint8_t>(sectors);
        std::size_t at = region.size();
        region.resize(at + sectors * 4096, 0);
        region[at++] = static_cast<std::uint8_t>(length >> 24);
        region[at++] = static_cast<std::uint8_t>(length >> 16);
        region[at++] = static_cast<std::uint8_t>(length >> 8);
        region[at++] = static_cast<std::uint8_t>(length);
        region[at++] = kind;
        std::copy(payload.begin(), payload.end(), region.begin() + static_cast<std::ptrdiff_t>(at));
    };
    const SavedSection air{-4, {"minecraft:air"}, {}, 0, "minecraft:plains"};
    put(0, 0, 2, deflated_stored(saved_chunk(0, 0, {air})));
    put(1, 0, 2, deflated_stored(saved_chunk(1, 0, {air}, "minecraft:features")));
    put(0, 1, 4, {1, 2, 3});  // LZ4, which this leaves to the server
    {
        std::ofstream file(dir / "r.0.0.mca", std::ios::binary);
        file.write(reinterpret_cast<const char*>(region.data()), static_cast<std::streamsize>(region.size()));
    }

    std::mutex mutex;
    std::vector<int> columns;
    int view_at_column = 0;
    int views = 0;
    renderer::scene_async::RegionColumnReader reader({
        [&](renderer::scene::TerrainColumn column, std::uint64_t) {
            const std::lock_guard lock(mutex);
            columns.push_back(column.header.chunkX);
            view_at_column = views;
        },
        [&](std::uint64_t, int, int, int, std::uint64_t) {
            const std::lock_guard lock(mutex);
            ++views;
        },
        {}});
    renderer::scene_async::RegionColumnReader::World world;
    world.region_dir = dir;
    world.chunks.dimension_id_hash = 0xD1;
    world.chunks.min_section_y = -4;
    world.chunks.section_count = 4;
    world.chunks.data_version = 100;
    world.world_generation = 1;
    world.registry = std::make_shared<renderer::seam::DecodedBlockStateRegistry>(test_block_states());
    world.biomes = {"minecraft:plains"};
    reader.begin(world);
    reader.view(0, 0, 1);
    const auto drained = [&] { return reader.counts().pending == 0; };
    for (int i = 0; i < 5000 && !drained(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto counts = reader.counts();
    require(drained(), "the reader finishes");
    require(counts.read == 1 && columns.size() == 1 && columns[0] == 0, "the one column it can read");
    require(view_at_column == 1, "the view reaches the store before its columns");
    require_equal(static_cast<int>(counts.not_full), 1, "still being generated");
    require_equal(static_cast<int>(counts.unreadable), 1, "another compression");
    // max(0, |dx| - 2)^2 + max(0, |dz| - 2)^2 < 1: 25 columns, three on disk.
    require_equal(static_cast<int>(counts.absent), 22, "not on disk");

    // Those it has read are not read again; those that left the view are.
    reader.view(10, 0, 1);
    reader.view(0, 0, 1);
    for (int i = 0; i < 5000 && !drained(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(reader.counts().read == 2, "a column back in view is read again");
    reader.end();
    reader.view(0, 0, 1);
    require(reader.counts().pending == 0, "an ended run asks for nothing");
    reader.stop();
    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    try {
        test_level_chunk_section_decoding();
        test_empty_terrain_at_the_camera();
        test_biome_info_noise_matches_minecraft();
        test_climate_noises_match_minecraft();
        test_snow_line_matches_minecraft();
        test_column_precipitation_follows_its_biome();
        test_tint_blend_averages_block_columns();
        test_neighbour_rule_meshes_once_neighbours_settle();
        test_one_commit_keeps_removes_and_loads_of_a_column_in_order();
        test_what_lies_under_the_lowest_surface_is_underground();
        test_under_a_ceiling_nothing_is_underground();
        test_a_saved_chunk_reads_as_the_servers_column();
        test_a_chunk_it_cannot_read_is_left_to_the_server();
        test_the_reader_reads_a_region_file();
    } catch (const std::exception& error) {
        std::cerr << "terrain_seam_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "terrain_seam_tests passed\n";
    return 0;
}
