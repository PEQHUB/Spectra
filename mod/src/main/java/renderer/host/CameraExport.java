package renderer.host;

import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;
import java.nio.ByteBuffer;

/**
 * Host-observer encoder for one render-frame camera snapshot.
 */
public final class CameraExport {
    private CameraExport() {}

    public static ByteBuffer allocateFrameSnapshotBuffer() {
        return R2PacketWriter.allocatePacket(R2Abi.FRAME_SNAPSHOT_BYTES);
    }

    public static ByteBuffer encodeFrameSnapshot(
        long sequenceId,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        long dimensionIdHash,
        double cameraX,
        double cameraY,
        double cameraZ,
        float[] viewMatrix,
        float[] projMatrix,
        float fovDegrees,
        float aspectRatio,
        float jitterX,
        float jitterY,
        int viewportWidth,
        int viewportHeight,
        boolean reversedDepth) {

        return encodeFrameSnapshot(
            allocateFrameSnapshotBuffer(),
            sequenceId,
            frameId,
            worldGeneration,
            resourceGeneration,
            dimensionIdHash,
            cameraX,
            cameraY,
            cameraZ,
            viewMatrix,
            projMatrix,
            fovDegrees,
            aspectRatio,
            jitterX,
            jitterY,
            viewportWidth,
            viewportHeight,
            reversedDepth);
    }

    // Null, and nothing written, when the camera cannot be sent: a zero
    // viewport, a non-finite field of view or aspect, or a matrix short of 16
    // floats. The caller skips the frame.
    public static ByteBuffer encodeFrameSnapshot(
        ByteBuffer buffer,
        long sequenceId,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        long dimensionIdHash,
        double cameraX,
        double cameraY,
        double cameraZ,
        float[] viewMatrix,
        float[] projMatrix,
        float fovDegrees,
        float aspectRatio,
        float jitterX,
        float jitterY,
        int viewportWidth,
        int viewportHeight,
        boolean reversedDepth) {

        if (viewportWidth <= 0
            || viewportHeight <= 0
            || !Float.isFinite(fovDegrees)
            || fovDegrees <= 0.0f
            || !Float.isFinite(aspectRatio)
            || aspectRatio <= 0.0f
            || viewMatrix == null || viewMatrix.length < 16
            || projMatrix == null || projMatrix.length < 16) {
            return null;
        }

        R2PacketWriter.writeHeader(
            buffer,
            R2Abi.SCHEMA_HASH_FRAME_SNAPSHOT,
            sequenceId,
            frameId,
            worldGeneration,
            resourceGeneration,
            R2Abi.PKT_FRAME_SNAPSHOT,
            R2Abi.FRAME_SNAPSHOT_BYTES);

        int base = R2Abi.PACKET_HEADER_BYTES;
        buffer.putLong(base, frameId);
        buffer.putLong(base + 8, worldGeneration);
        buffer.putLong(base + 16, resourceGeneration);
        buffer.putLong(base + 24, dimensionIdHash);
        buffer.putDouble(base + 32, cameraX);
        buffer.putDouble(base + 40, cameraY);
        buffer.putDouble(base + 48, cameraZ);
        writeFloatArray(buffer, base + 56, viewMatrix, 16);
        writeFloatArray(buffer, base + 120, projMatrix, 16);
        buffer.putFloat(base + 184, fovDegrees);
        buffer.putFloat(base + 188, aspectRatio);
        buffer.putFloat(base + 192, jitterX);
        buffer.putFloat(base + 196, jitterY);
        buffer.putInt(base + 200, viewportWidth);
        buffer.putInt(base + 204, viewportHeight);
        buffer.putInt(base + 208, reversedDepth ? 1 : 0);
        buffer.putInt(base + 212, 0);
        R2PacketWriter.finish(buffer);
        return buffer;
    }

    private static void writeFloatArray(ByteBuffer buffer, int offset, float[] values, int count) {
        for (int i = 0; i < count; i++) {
            buffer.putFloat(offset + (i * Float.BYTES), values[i]);
        }
    }
}
