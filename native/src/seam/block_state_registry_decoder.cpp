#include "block_state_registry_decoder.h"
#include "block_state_fluid_facts.h"

#include <cstring>

namespace renderer::seam {
namespace {

// Sanity ceiling on the state count: large enough for any realistic modpack, small
// enough that a corrupt count can't request an absurd allocation. The blob bounds
// check below is the real guard; this just stops integer-overflow-class nonsense.
constexpr std::uint32_t kMaxStateCount = 1u << 24;  // 16,777,216

BlockStateRegistryDecodeResult fail(R2RejectReason reason, std::string error) {
    BlockStateRegistryDecodeResult r;
    r.ok = false;
    r.reason = reason;
    r.error = std::move(error);
    return r;
}

// nameOffset/nameLength slice into the string blob (offsets are blob-relative).
bool slice_in_blob(std::uint32_t offset, std::uint32_t length, std::uint32_t blob_bytes) {
    return static_cast<std::uint64_t>(offset) + length <= blob_bytes;
}

}  // namespace

const BlockStateEntry* DecodedBlockStateRegistry::lookup(std::uint32_t block_state_id) const {
    if (block_state_id < base_state_id) {
        return nullptr;
    }
    const std::uint32_t index = block_state_id - base_state_id;
    if (index >= entries.size()) {
        return nullptr;
    }
    return &entries[index];
}

bool DecodedBlockStateRegistry::is_air(std::uint32_t block_state_id) const {
    const BlockStateEntry* e = lookup(block_state_id);
    return e != nullptr && e->is_air();
}

BlockStateRegistryDecodeResult decode_block_state_registry(const std::uint8_t* payload,
                                                           std::size_t payload_size) {
    if (payload == nullptr || payload_size < sizeof(R2BlockStateRegistry)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "payload smaller than R2BlockStateRegistry");
    }

    R2BlockStateRegistry meta{};
    std::memcpy(&meta, payload, sizeof(meta));  // little-endian host (x86)

    if (meta.stateCount == 0 || meta.stateCount > kMaxStateCount) {
        return fail(R2_REJECT_BAD_INDEX_BOUNDS, "stateCount out of range");
    }
    if (meta.entryTable.count != meta.stateCount) {
        return fail(R2_REJECT_SCHEMA_MISMATCH, "entryTable.count != stateCount");
    }
    if (meta.entryTable.stride != sizeof(R2BlockStateEntry)) {
        return fail(R2_REJECT_SCHEMA_MISMATCH, "entryTable.stride != sizeof(R2BlockStateEntry)");
    }
    // baseStateId + stateCount must not wrap the 32-bit id space.
    if (static_cast<std::uint64_t>(meta.baseStateId) + meta.stateCount > 0xFFFFFFFFull) {
        return fail(R2_REJECT_BAD_INDEX_BOUNDS, "baseStateId + stateCount overflows id space");
    }

    const std::uint64_t entry_bytes =
        static_cast<std::uint64_t>(meta.stateCount) * sizeof(R2BlockStateEntry);
    if (static_cast<std::uint64_t>(meta.entryTable.offset) + entry_bytes > payload_size) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, "entryTable out of payload bounds");
    }
    if (static_cast<std::uint64_t>(meta.stringBlob.offset) + meta.stringBlob.count > payload_size) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, "stringBlob out of payload bounds");
    }

    DecodedBlockStateRegistry registry;
    registry.registry_generation = meta.registryGeneration;
    registry.base_state_id = meta.baseStateId;
    registry.entries.resize(meta.stateCount);

    const std::uint8_t* string_base = payload + meta.stringBlob.offset;
    const std::uint32_t string_bytes = meta.stringBlob.count;

    for (std::uint32_t i = 0; i < meta.stateCount; ++i) {
        R2BlockStateEntry raw{};
        std::memcpy(&raw,
                    payload + meta.entryTable.offset + static_cast<std::uint64_t>(i) * sizeof(raw),
                    sizeof(raw));

        if (!slice_in_blob(raw.blockNameOffset, raw.blockNameLength, string_bytes) ||
            !slice_in_blob(raw.variantKeyOffset, raw.variantKeyLength, string_bytes)) {
            return fail(R2_REJECT_BAD_BLOB_BOUNDS, "entry string slice out of blob bounds");
        }

        if (raw.blockNameLength == 0 || (raw.flags & ~R2_BLOCKSTATE_FLAG_KNOWN_MASK) != 0) {
            return fail(R2_REJECT_SCHEMA_MISMATCH, "block-state identity or render flags invalid");
        }
        if (!valid_block_state_fluid_facts(raw.flags, raw.fluidFacts)) {
            return fail(R2_REJECT_SCHEMA_MISMATCH, "invalid exact engine fluid facts");
        }
        BlockStateEntry& out = registry.entries[i];
        out.block_name.assign(reinterpret_cast<const char*>(string_base + raw.blockNameOffset),
                              raw.blockNameLength);
        out.variant_key.assign(reinterpret_cast<const char*>(string_base + raw.variantKeyOffset),
                               raw.variantKeyLength);
        out.flags = raw.flags;
        out.fluid_facts = raw.fluidFacts;
    }

    BlockStateRegistryDecodeResult result;
    result.ok = true;
    result.reason = R2_REJECT_NONE;
    result.registry = std::move(registry);
    return result;
}

}  // namespace renderer::seam
