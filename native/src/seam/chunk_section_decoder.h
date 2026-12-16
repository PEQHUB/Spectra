#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Decoder for one section of R2_PKT_CHUNK_COLUMN: the bytes Minecraft 26.4's
// LevelChunkSection.write produces (layout in r2/r2_packet.h). Fail-closed:
// any malformed byte returns ok=false and never a partial section.

namespace renderer::seam {

inline constexpr std::uint32_t kChunkSectionEntryCount = 4096;

// One PalettedContainer as PalettedContainer$Data.write encodes it: the
// storage bit count, the palette (absent above 8 bits, where the long array
// holds global ids) and the SimpleBitStorage longs.
struct PalettedContainerData {
    std::uint8_t bits = 0;
    std::vector<std::uint32_t> palette;
    std::vector<std::uint64_t> data;

    // Id at entry index (y << 8) | (z << 4) | x. The decoder guarantees every
    // list-palette index is in range.
    std::uint32_t get(std::uint32_t index) const noexcept {
        if (bits == 0) {
            return palette.front();
        }
        // index / (64 / bits), each list width's divisor a constant: no
        // division instruction for the widths sections use.
        std::uint32_t per_long = 0;
        std::uint32_t cell = 0;
        switch (bits) {
        case 1: per_long = 64u; cell = index / 64u; break;
        case 2: per_long = 32u; cell = index / 32u; break;
        case 3: per_long = 21u; cell = index / 21u; break;
        case 4: per_long = 16u; cell = index / 16u; break;
        case 5: per_long = 12u; cell = index / 12u; break;
        case 6: per_long = 10u; cell = index / 10u; break;
        case 7: per_long = 9u; cell = index / 9u; break;
        case 8: per_long = 8u; cell = index / 8u; break;
        default: per_long = 64u / bits; cell = index / per_long; break;
        }
        const std::uint32_t shift = (index - cell * per_long) * bits;
        const std::uint64_t mask = (std::uint64_t{1} << bits) - 1u;
        const auto value = static_cast<std::uint32_t>((data[cell] >> shift) & mask);
        return bits <= 8 ? palette[value] : value;
    }
};

struct ChunkSectionData {
    std::uint16_t non_empty_block_count = 0;
    std::uint16_t fluid_count = 0;
    PalettedContainerData blocks;
    PalettedContainerData biomes;
};

struct ChunkSectionDecodeResult {
    bool ok = false;
    const char* error = "";
    ChunkSectionData section;
};

// `bytes` is exactly one section's LevelChunkSection.write output.
ChunkSectionDecodeResult decode_chunk_section(std::span<const std::uint8_t> bytes);

}  // namespace renderer::seam
