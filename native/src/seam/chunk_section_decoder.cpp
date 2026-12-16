#include "chunk_section_decoder.h"

#include <utility>

namespace renderer::seam {
namespace {

// Big-endian reader over one section's bytes (FriendlyByteBuf is a Netty
// ByteBuf: writeShort/writeLong are big-endian).
class SectionReader {
public:
    explicit SectionReader(std::span<const std::uint8_t> bytes) noexcept : bytes_(bytes) {}

    bool u8(std::uint8_t& value) noexcept {
        if (remaining() < 1) {
            return false;
        }
        value = bytes_[offset_++];
        return true;
    }

    bool u16(std::uint16_t& value) noexcept {
        if (remaining() < 2) {
            return false;
        }
        value = static_cast<std::uint16_t>((bytes_[offset_] << 8) | bytes_[offset_ + 1]);
        offset_ += 2;
        return true;
    }

    bool u64(std::uint64_t& value) noexcept {
        if (remaining() < 8) {
            return false;
        }
        value = 0;
        for (int i = 0; i < 8; ++i) {
            value = (value << 8) | bytes_[offset_ + static_cast<std::size_t>(i)];
        }
        offset_ += 8;
        return true;
    }

    // net.minecraft.network.VarInt.read: 7 bits per byte, least significant
    // group first, at most 5 bytes. Registry ids are never negative.
    bool varint(std::uint32_t& value) noexcept {
        std::uint32_t result = 0;
        for (int index = 0; index < 5; ++index) {
            std::uint8_t byte = 0;
            if (!u8(byte)) {
                return false;
            }
            result |= static_cast<std::uint32_t>(byte & 0x7Fu) << (7 * index);
            if ((byte & 0x80u) == 0) {
                if (result > 0x7FFFFFFFu) {
                    return false;
                }
                value = result;
                return true;
            }
        }
        return false;
    }

    std::size_t remaining() const noexcept { return bytes_.size() - offset_; }

private:
    std::span<const std::uint8_t> bytes_;
    std::size_t offset_ = 0;
};

// PalettedContainer$Data.write (26.4): writeByte(storage.getBits()), then
// Palette.write (SingleValuePalette: one varint id; LinearPalette and
// HashMapPalette: varint size then size varint ids; GlobalPalette: nothing),
// then writeFixedSizeLongArray(storage.getRaw()) with no length prefix.
// SimpleBitStorage(bits, 4096): valuesPerLong = 64 / bits, long count
// ceil(4096 / valuesPerLong), entry i at long i / valuesPerLong, shift
// (i % valuesPerLong) * bits; ZeroBitStorage has no longs. The storage bits
// are what Strategy.getConfigurationForBitCount maps a palette to, and the
// writer emits exactly those bits, so the wire bits size the long array.
const char* read_container(SectionReader& reader, PalettedContainerData& out) {
    if (!reader.u8(out.bits)) {
        return "container bits missing";
    }
    if (out.bits > 32) {
        return "container bits above 32";
    }
    if (out.bits == 0) {
        std::uint32_t value = 0;
        if (!reader.varint(value)) {
            return "single-value palette id malformed";
        }
        out.palette.assign(1, value);
        return "";
    }
    if (out.bits <= 8) {
        std::uint32_t size = 0;
        if (!reader.varint(size)) {
            return "palette size malformed";
        }
        if (size == 0 || size > (1u << out.bits)) {
            return "palette size does not fit its bits";
        }
        out.palette.resize(size);
        for (std::uint32_t& id : out.palette) {
            if (!reader.varint(id)) {
                return "palette id malformed";
            }
        }
    }
    const std::uint32_t per_long = 64u / out.bits;
    const std::size_t long_count = (kChunkSectionEntryCount + per_long - 1) / per_long;
    if (reader.remaining() < long_count * 8u) {
        return "long array truncated";
    }
    out.data.resize(long_count);
    for (std::uint64_t& word : out.data) {
        (void)reader.u64(word);
    }
    if (out.bits <= 8) {
        const std::uint64_t mask = (std::uint64_t{1} << out.bits) - 1u;
        const auto palette_size = static_cast<std::uint64_t>(out.palette.size());
        for (std::uint32_t index = 0; index < kChunkSectionEntryCount; ++index) {
            const std::uint32_t cell = index / per_long;
            const std::uint32_t shift = (index - cell * per_long) * out.bits;
            if (((out.data[cell] >> shift) & mask) >= palette_size) {
                return "palette index out of range";
            }
        }
    }
    return "";
}

}  // namespace

// LevelChunkSection.write (26.4): writeShort(nonEmptyBlockCount),
// writeShort(fluidCount), states.write, biomes.write. Both containers hold
// 4096 entries (Strategy.createForBlockStates and createForBiomes use 4 bits
// per axis; getIndex is (y << 8) | (z << 4) | x).
ChunkSectionDecodeResult decode_chunk_section(std::span<const std::uint8_t> bytes) {
    ChunkSectionDecodeResult result;
    SectionReader reader(bytes);
    if (!reader.u16(result.section.non_empty_block_count)
        || !reader.u16(result.section.fluid_count)) {
        result.error = "section counts truncated";
        return result;
    }
    if (const char* error = read_container(reader, result.section.blocks); error[0] != '\0') {
        result.error = error;
        return result;
    }
    if (const char* error = read_container(reader, result.section.biomes); error[0] != '\0') {
        result.error = error;
        return result;
    }
    if (reader.remaining() != 0) {
        result.error = "trailing bytes after the biome container";
        return result;
    }
    result.ok = true;
    return result;
}

}  // namespace renderer::seam
