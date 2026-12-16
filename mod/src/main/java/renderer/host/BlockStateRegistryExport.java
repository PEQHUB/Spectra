package renderer.host;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;

/**
 * Host-observer encoder for the block-state registry packet
 * (R2_PKT_BLOCK_STATE_REGISTRY). Minecraft-free: the capture hook enumerates the
 * block-state id space into plain {@link Entry} records and calls this, which lays
 * out the 56-byte metadata + 24-byte entry table + UTF-8 string blob byte-exact to
 * {@code r2_packet.h}. Resource-pack sources are carried by
 * {@link ResourceSourceManifestExport}; the registry never transports roots.
 *
 * <p>Entry i maps block-state id {@code baseStateId + i}. String offsets are relative
 * to the start of the string blob. Strings are deduplicated because block names
 * repeat across a block's states.
 */
public final class BlockStateRegistryExport {
    private BlockStateRegistryExport() {}

    /** One block-state -> render identity. flags carry R2Abi.BLOCKSTATE_FLAG_*. */
    public record Entry(String blockName, String variantKey, int flags, int fluidFacts) {
        public Entry(String blockName, String variantKey, int flags) { this(blockName, variantKey, flags, 0); }
    }

    public static ByteBuffer encode(
        long registryGeneration,
        long sequenceId,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        int baseStateId,
        Entry[] entries) {

        if (entries == null || entries.length == 0) {
            throw new IllegalArgumentException("block-state registry requires at least one entry");
        }

        // Build the deduplicated UTF-8 string blob and per-string (offset,length) slices.
        ByteArrayOutputStream blob = new ByteArrayOutputStream();
        Map<String, int[]> slices = new HashMap<>();
        for (Entry entry : entries) {
            if (entry == null) {
                throw new IllegalArgumentException("null block-state entry");
            }
            if (entry.blockName() == null || entry.blockName().isEmpty()
                || entry.variantKey() == null
                || (entry.flags() & ~R2Abi.BLOCKSTATE_FLAG_KNOWN_MASK) != 0
                || !BlockStateFluidFacts.valid(entry.flags(), entry.fluidFacts())) {
                throw new IllegalArgumentException("invalid block-state identity or flags");
            }
            intern(blob, slices, entry.blockName());
            intern(blob, slices, entry.variantKey());
        }
        byte[] stringBytes = blob.toByteArray();

        int entryTableOffset = R2Abi.BLOCK_STATE_REGISTRY_BYTES;
        int entryBytes = Math.multiplyExact(entries.length, R2Abi.BLOCK_STATE_ENTRY_BYTES);
        int stringBlobOffset = Math.addExact(entryTableOffset, entryBytes);
        int payloadBytes = Math.addExact(stringBlobOffset, stringBytes.length);

        ByteBuffer buffer = R2PacketWriter.allocatePacket(payloadBytes);
        R2PacketWriter.writeHeader(
            buffer,
            R2Abi.SCHEMA_HASH_BLOCK_STATE_REGISTRY,
            sequenceId,
            frameId,
            worldGeneration,
            resourceGeneration,
            R2Abi.PKT_BLOCK_STATE_REGISTRY,
            payloadBytes);

        int base = R2Abi.PACKET_HEADER_BYTES;
        buffer.putLong(base, registryGeneration);
        R2PacketWriter.writeBlobRef(buffer, base + 8, entryTableOffset, entries.length, R2Abi.BLOCK_STATE_ENTRY_BYTES, 0);
        R2PacketWriter.writeBlobRef(buffer, base + 24, stringBlobOffset, stringBytes.length, 1, 0);
        buffer.putInt(base + 40, baseStateId);
        buffer.putInt(base + 44, entries.length);
        buffer.putInt(base + 48, 0);  // flags
        buffer.putInt(base + 52, 0);  // pad

        for (int i = 0; i < entries.length; i++) {
            Entry entry = entries[i];
            int[] name = slices.get(entry.blockName());
            int[] variant = slices.get(entry.variantKey());
            int at = base + entryTableOffset + (i * R2Abi.BLOCK_STATE_ENTRY_BYTES);
            buffer.putInt(at, name[0]);
            buffer.putInt(at + 4, name[1]);
            buffer.putInt(at + 8, variant[0]);
            buffer.putInt(at + 12, variant[1]);
            buffer.putInt(at + 16, entry.flags());
            buffer.putInt(at + 20, entry.fluidFacts());
        }

        buffer.position(base + stringBlobOffset);
        buffer.put(stringBytes);

        R2PacketWriter.finish(buffer);
        return buffer;
    }

    private static void intern(ByteArrayOutputStream blob, Map<String, int[]> slices, String value) {
        if (slices.containsKey(value)) {
            return;
        }
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        int offset = blob.size();
        blob.writeBytes(bytes);
        slices.put(value, new int[] {offset, bytes.length});
    }
}
