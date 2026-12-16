#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "scene/terrain_store.h"
#include "seam/block_state_registry_decoder.h"

// A chunk as the server saved it (SerializableChunkData.write, Minecraft 26.4),
// turned into the column a chunk packet would give the terrain store. Palettes
// name their blocks and biomes, so each name has to mean something to the running
// game: a chunk with a name it does not know, or in a shape this does not expect,
// is left to the server, whose copy goes through the game's own upgrades.
namespace renderer::scene {

struct RegionChunkWorld {
    std::uint64_t dimension_id_hash = 0;
    int min_section_y = 0;
    int section_count = 0;
    int sea_level = 63;
    int data_version = 0;  // SharedConstants: a newer chunk is not for this game
    bool has_ceiling = false;  // DimensionType.hasCeiling
};

class RegionChunkTables {
public:
    // biomes: the client's biome names, by registry id.
    RegionChunkTables(
        const seam::DecodedBlockStateRegistry& registry,
        const std::vector<std::string>& biomes,
        const RegionChunkWorld& world);

    const RegionChunkWorld& world() const noexcept { return world_; }
    // Sought by "block name\0sorted k=v,..."; false for what the game does not have.
    bool block_state(std::string_view key, std::uint32_t& id, bool& air) const noexcept;
    // The state a block's name alone stands for.
    bool default_state(std::string_view block, std::uint32_t& id, bool& air) const noexcept;
    bool biome(std::string_view name, std::uint32_t& id) const noexcept;
    std::uint32_t block_id_bits() const noexcept { return block_id_bits_; }
    std::uint32_t biome_id_bits() const noexcept { return biome_id_bits_; }
    // The biome of a section saved without any, as the game defaults it.
    std::uint32_t default_biome() const noexcept { return default_biome_; }

private:
    struct NameHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view name) const noexcept {
            return std::hash<std::string_view>{}(name);
        }
    };
    using Names = std::unordered_map<std::string, std::uint32_t, NameHash, std::equal_to<>>;

    RegionChunkWorld world_;
    Names block_states_;
    Names default_states_;
    Names biomes_;
    std::vector<std::uint8_t> air_;  // by block state id
    std::uint32_t block_id_bits_ = 0;
    std::uint32_t biome_id_bits_ = 0;
    std::uint32_t default_biome_ = 0;
};

enum class RegionChunkOutcome : std::uint8_t {
    Decoded,
    NotFull,     // the server has not finished generating it
    Unreadable,  // left to the server
};

// nbt: the chunk's inflated bytes. On Decoded, out is a full column with its hashes.
RegionChunkOutcome decode_region_chunk(
    std::span<const std::uint8_t> nbt,
    const RegionChunkTables& tables,
    int chunk_x,
    int chunk_z,
    TerrainColumn& out);

}  // namespace renderer::scene
