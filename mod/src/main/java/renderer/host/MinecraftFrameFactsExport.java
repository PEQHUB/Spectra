package renderer.host;

import java.nio.ByteBuffer;
import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;

/**
 * Host-observer encoder for non-camera Minecraft frame facts.
 */
public final class MinecraftFrameFactsExport {
    private MinecraftFrameFactsExport() {}

    public static ByteBuffer allocateMinecraftFrameFactsBuffer() {
        return R2PacketWriter.allocatePacket(R2Abi.MINECRAFT_FRAME_FACTS_BYTES);
    }

    public static ByteBuffer encodeMinecraftFrameFacts(
        ByteBuffer buffer,
        long sequenceId,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        long dimensionIdHash,
        long gameTime,
        long dayTime,
        long contentReasonHash,
        float rainLevel,
        float thunderLevel,
        float partialTick,
        float dimensionAmbientLight,
        float skySunAngle,
        float skyMoonAngle,
        float skyStarAngle,
        float skyRainBrightness,
        float skyStarBrightness,
        float skyEndFlashIntensity,
        float skyEndFlashXAngle,
        float skyEndFlashYAngle,
        float fogColorR,
        float fogColorG,
        float fogColorB,
        float fogColorA,
        float fogEnvironmentalStart,
        float fogEnvironmentalEnd,
        float fogRenderDistanceStart,
        float fogRenderDistanceEnd,
        float fogSkyEnd,
        float fogCloudEnd,
        int contentMode,
        int weatherMode,
        int providedFactsMask,
        int missingRequiredFactsMask,
        int dimensionFlags,
        int skybox,
        int fogType,
        int moonPhase,
        int skyColor,
        int sunriseAndSunsetColor,
        int skyFlags,
        int playerVisualEffectsMask,
        int uiCompositionFlags,
        int frameFlags,
        long textureTicks,
        int cameraWaterColor,
        int cameraSkyLight,
        float ambientR,
        float ambientG,
        float ambientB) {

        R2PacketWriter.writeHeader(
            buffer,
            R2Abi.SCHEMA_HASH_MINECRAFT_FRAME_FACTS,
            sequenceId,
            frameId,
            worldGeneration,
            resourceGeneration,
            R2Abi.PKT_MINECRAFT_FRAME_FACTS,
            R2Abi.MINECRAFT_FRAME_FACTS_BYTES);

        int base = R2Abi.PACKET_HEADER_BYTES;
        buffer.putLong(base, frameId);
        buffer.putLong(base + 8, worldGeneration);
        buffer.putLong(base + 16, resourceGeneration);
        buffer.putLong(base + 24, dimensionIdHash);
        buffer.putLong(base + 32, gameTime);
        buffer.putLong(base + 40, dayTime);
        buffer.putLong(base + 48, contentReasonHash);
        buffer.putFloat(base + 56, rainLevel);
        buffer.putFloat(base + 60, thunderLevel);
        buffer.putFloat(base + 64, partialTick);
        buffer.putFloat(base + 68, dimensionAmbientLight);
        buffer.putFloat(base + 72, skySunAngle);
        buffer.putFloat(base + 76, skyMoonAngle);
        buffer.putFloat(base + 80, skyStarAngle);
        buffer.putFloat(base + 84, skyRainBrightness);
        buffer.putFloat(base + 88, skyStarBrightness);
        buffer.putFloat(base + 92, skyEndFlashIntensity);
        buffer.putFloat(base + 96, skyEndFlashXAngle);
        buffer.putFloat(base + 100, skyEndFlashYAngle);
        buffer.putFloat(base + 104, fogColorR);
        buffer.putFloat(base + 108, fogColorG);
        buffer.putFloat(base + 112, fogColorB);
        buffer.putFloat(base + 116, fogColorA);
        buffer.putFloat(base + 120, fogEnvironmentalStart);
        buffer.putFloat(base + 124, fogEnvironmentalEnd);
        buffer.putFloat(base + 128, fogRenderDistanceStart);
        buffer.putFloat(base + 132, fogRenderDistanceEnd);
        buffer.putFloat(base + 136, fogSkyEnd);
        buffer.putFloat(base + 140, fogCloudEnd);
        buffer.putInt(base + 144, contentMode);
        buffer.putInt(base + 148, weatherMode);
        buffer.putInt(base + 152, providedFactsMask);
        buffer.putInt(base + 156, missingRequiredFactsMask);
        buffer.putInt(base + 160, dimensionFlags);
        buffer.putInt(base + 164, skybox);
        buffer.putInt(base + 168, fogType);
        buffer.putInt(base + 172, moonPhase);
        buffer.putInt(base + 176, skyColor);
        buffer.putInt(base + 180, sunriseAndSunsetColor);
        buffer.putInt(base + 184, skyFlags);
        buffer.putInt(base + 188, playerVisualEffectsMask);
        buffer.putInt(base + 192, uiCompositionFlags);
        buffer.putInt(base + 196, frameFlags);
        buffer.putLong(base + 200, textureTicks);
        buffer.putInt(base + 208, cameraWaterColor);
        buffer.putInt(base + 212, cameraSkyLight);
        buffer.putFloat(base + 216, ambientR);
        buffer.putFloat(base + 220, ambientG);
        buffer.putFloat(base + 224, ambientB);
        buffer.putInt(base + 228, 0);
        R2PacketWriter.finish(buffer);
        return buffer;
    }
}
