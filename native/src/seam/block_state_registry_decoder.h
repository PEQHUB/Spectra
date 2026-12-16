#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "r2/r2_packet.h"

// Decoder for R2_PKT_BLOCK_STATE_REGISTRY (the cold-path block-state id space).
// Turns the binary registry packet into an id -> (block name, variant key) table
// native uses to resolve blockstates/<block>.json itself. Fail-closed: any
// size/bounds/format violation returns ok=false with a reject reason and never
// produces a half-built registry.

namespace renderer::seam {

struct BlockStateEntry {
    std::string block_name;   // resource id, e.g. "minecraft:oak_log"
    std::string variant_key;  // canonical sorted "name=value,..." of all properties; "" if none
    std::uint32_t flags = 0;  // R2_BLOCKSTATE_*
    std::uint32_t fluid_facts = 0; // Exact engine FluidState, R2_FLUID_*

    bool invisible() const { return (flags & R2_BLOCKSTATE_FLAG_INVISIBLE) != 0; }
    bool has_block_entity() const { return (flags & R2_BLOCKSTATE_FLAG_BLOCK_ENTITY) != 0; }
    bool has_fluid() const { return (flags & R2_BLOCKSTATE_FLAG_FLUID) != 0; }
    bool is_air() const { return (flags & R2_BLOCKSTATE_FLAG_AIR) != 0; }
    // Minecraft getLightEmission(), 0..15.
    int light_emission() const {
        return static_cast<int>((flags & R2_BLOCKSTATE_LIGHT_EMISSION_MASK) >> R2_BLOCKSTATE_LIGHT_EMISSION_SHIFT);
    }
    // Block.shouldRenderFace facts: hides no neighbour face; the faces (bit
    // per CubeFace) it skips against its own block.
    bool not_occluding() const { return (flags & R2_BLOCKSTATE_FLAG_NOT_OCCLUDING) != 0; }
    std::uint8_t skip_own_faces() const {
        return static_cast<std::uint8_t>((flags & R2_BLOCKSTATE_SKIP_OWN_MASK) >> R2_BLOCKSTATE_SKIP_OWN_SHIFT);
    }
    // BlockState.isSolid(): out of a fluid corner's average height.
    bool solid() const { return (flags & R2_BLOCKSTATE_FLAG_SOLID) != 0; }
    // BlockState.canOcclude(): its faces are opaque.
    bool can_occlude() const { return (flags & R2_BLOCKSTATE_FLAG_CAN_OCCLUDE) != 0; }
    bool default_state() const { return (flags & R2_BLOCKSTATE_FLAG_DEFAULT_STATE) != 0; }
};

struct DecodedBlockStateRegistry {
    std::uint64_t registry_generation = 0;
    std::uint32_t base_state_id = 0;
    std::vector<BlockStateEntry> entries;     // indexed by (block_state_id - base_state_id)

    // Returns nullptr when block_state_id is outside [base, base + entries.size()).
    const BlockStateEntry* lookup(std::uint32_t block_state_id) const;
    bool is_air(std::uint32_t block_state_id) const;
};

struct BlockStateRegistryDecodeResult {
    bool ok = false;
    R2RejectReason reason = R2_REJECT_NONE;
    std::string error;
    DecodedBlockStateRegistry registry;
};

// payload points at the bytes AFTER the 64-byte R2PacketHeader; R2BlobRef.offset is
// measured from there. (Header magic/abi/schemaHash are validated upstream.)
BlockStateRegistryDecodeResult decode_block_state_registry(const std::uint8_t* payload,
                                                           std::size_t payload_size);

}  // namespace renderer::seam
