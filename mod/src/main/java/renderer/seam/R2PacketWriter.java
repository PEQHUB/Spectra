package renderer.seam;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Direct-buffer writer for the fixed Native Renderer binary packet contract.
 *
 * <p>Offsets are absolute and little-endian to mirror {@code r2_packet.h}.
 * This class does not submit JNI work; it only produces buffers that are safe to
 * hand to the narrow native seam.
 */
public final class R2PacketWriter {
    private R2PacketWriter() {}

    public static ByteBuffer allocatePacket(int payloadBytes) {
        if (payloadBytes < 0) {
            throw new IllegalArgumentException("payloadBytes must be non-negative");
        }
        ByteBuffer buffer = ByteBuffer.allocateDirect(R2Abi.PACKET_HEADER_BYTES + payloadBytes);
        buffer.order(ByteOrder.LITTLE_ENDIAN);
        return buffer;
    }

    public static void writeHeader(
        ByteBuffer buffer,
        long schemaHash64,
        long sequenceId,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        int packetType,
        int payloadBytes) {

        requireCapacity(buffer, R2Abi.PACKET_HEADER_BYTES + payloadBytes);
        buffer.putLong(0, schemaHash64);
        buffer.putLong(8, sequenceId);
        buffer.putLong(16, frameId);
        buffer.putLong(24, worldGeneration);
        buffer.putLong(32, resourceGeneration);
        buffer.putInt(40, R2Abi.PACKET_MAGIC);
        buffer.putInt(44, 0);
        buffer.putInt(48, payloadBytes);
        buffer.putInt(52, 0);
        buffer.putShort(56, (short) R2Abi.ABI_MAJOR);
        buffer.putShort(58, (short) R2Abi.ABI_MINOR);
        buffer.putShort(60, (short) packetType);
        buffer.putShort(62, (short) R2Abi.PACKET_HEADER_BYTES);
    }

    public static void writeBlobRef(
        ByteBuffer buffer,
        int offset,
        int blobOffset,
        int count,
        int stride,
        int formatHash32) {

        requireCapacity(buffer, offset + R2Abi.BLOB_REF_BYTES);
        buffer.putInt(offset, blobOffset);
        buffer.putInt(offset + 4, count);
        buffer.putInt(offset + 8, stride);
        buffer.putInt(offset + 12, formatHash32);
    }

    public static void finish(ByteBuffer buffer) {
        buffer.position(0);
        buffer.limit(buffer.capacity());
    }

    private static void requireCapacity(ByteBuffer buffer, int requiredBytes) {
        if (buffer == null) {
            throw new IllegalArgumentException("buffer is null");
        }
        if (!buffer.isDirect()) {
            throw new IllegalArgumentException("Native Renderer packets must use direct ByteBuffer");
        }
        if (buffer.order() != ByteOrder.LITTLE_ENDIAN) {
            throw new IllegalArgumentException("Native Renderer packets must be little-endian");
        }
        if (requiredBytes < 0 || buffer.capacity() < requiredBytes) {
            throw new IllegalArgumentException("packet buffer too small");
        }
    }
}
