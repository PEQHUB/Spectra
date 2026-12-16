package renderer.client.weather;

import java.nio.ByteBuffer;
import java.util.Arrays;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LightningBolt;
import net.minecraft.world.phys.Vec3;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;
import renderer.mixin.LightningBoltAccessor;
import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;

/**
 * The camera frame's weather, sent to native once per rendered frame on the
 * render thread before beginFrame (R2_PKT_WEATHER_FRAME): the lightning bolts
 * striking near the camera. Where rain and snow fall comes with the terrain
 * (ColumnCapture). The packet is stamped with the FRAME_SNAPSHOT that camera
 * was sent with, so native draws it in that frame only. Nothing here throws:
 * a frame whose capture fails, or whose level is not the stamped world, sends
 * no packet.
 */
public final class WeatherFrameExport {
    private static final int MAX_BOLTS = R2Abi.WEATHER_MAX_BOLTS;
    private static final int FRAME = R2Abi.PACKET_HEADER_BYTES;
    private static final int BOLTS = FRAME + 8;
    private static final double BOLT_RANGE = 512.0;

    private static ByteBuffer packet;

    // The nearest bolts while they are chosen.
    private static final LightningBolt[] nearest = new LightningBolt[MAX_BOLTS];
    private static final double[] nearestDistance = new double[MAX_BOLTS];

    // The FRAME_SNAPSHOT this frame's camera went with; frame 0 for none.
    private static long frameId;
    private static long worldGeneration;
    private static long resourceGeneration;
    private static double cameraX;
    private static double cameraY;
    private static double cameraZ;
    private static long sequence;
    private static boolean failureLogged;

    private WeatherFrameExport() {
    }

    public static void clearStamp() {
        frameId = 0L;
    }

    public static void stamp(long frame, long world, long resource, Vec3 camera) {
        frameId = frame;
        worldGeneration = world;
        resourceGeneration = resource;
        cameraX = camera.x;
        cameraY = camera.y;
        cameraZ = camera.z;
    }

    public static void submit() {
        long frame = frameId;
        frameId = 0L;
        if (frame == 0L) {
            return;
        }
        try {
            ClientLevel level = Minecraft.getInstance().level;
            if (level == null || RendererClient.worldSessionId(level) != worldGeneration) {
                return;
            }
            if (packet == null) {
                packet = R2PacketWriter.allocatePacket(R2Abi.WEATHER_FRAME_BYTES);
            }
            packet.putInt(FRAME, bolts(level));
            packet.putInt(FRAME + 4, 0);
            R2PacketWriter.writeHeader(packet, R2Abi.SCHEMA_HASH_WEATHER_FRAME, ++sequence, frame,
                worldGeneration, resourceGeneration, R2Abi.PKT_WEATHER_FRAME, R2Abi.WEATHER_FRAME_BYTES);
            RendererNative.submitWeatherFramePacket(packet, FRAME + R2Abi.WEATHER_FRAME_BYTES);
        } catch (Throwable failure) {
            if (!failureLogged) {
                failureLogged = true;
                RendererClient.LOGGER.error(
                    "Weather frame capture failed; such frames draw no lightning", failure);
            }
        }
    }

    // The bolts within BOLT_RANGE of the camera, the nearest MAX_BOLTS
    // written nearest first; returns how many were written.
    private static int bolts(ClientLevel level) {
        int count = 0;
        try {
            for (Entity entity : level.entitiesForRendering()) {
                if (!(entity instanceof LightningBolt bolt)) {
                    continue;
                }
                double distance = bolt.distanceToSqr(cameraX, cameraY, cameraZ);
                if (distance > BOLT_RANGE * BOLT_RANGE
                    || count == MAX_BOLTS && distance >= nearestDistance[MAX_BOLTS - 1]) {
                    continue;
                }
                int i = count < MAX_BOLTS ? count++ : MAX_BOLTS - 1;
                for (; i > 0 && nearestDistance[i - 1] > distance; i--) {
                    nearest[i] = nearest[i - 1];
                    nearestDistance[i] = nearestDistance[i - 1];
                }
                nearest[i] = bolt;
                nearestDistance[i] = distance;
            }
            for (int i = 0; i < MAX_BOLTS; i++) {
                int at = BOLTS + i * R2Abi.WEATHER_BOLT_BYTES;
                LightningBolt bolt = nearest[i];
                if (bolt == null) {
                    packet.putLong(at, 0L);
                    packet.putLong(at + 8, 0L);
                    packet.putLong(at + 16, 0L);
                    packet.putLong(at + 24, 0L);
                    continue;
                }
                packet.putFloat(at, (float) bolt.getX());
                packet.putFloat(at + 4, (float) bolt.getY());
                packet.putFloat(at + 8, (float) bolt.getZ());
                packet.putInt(at + 12, (int) bolt.seed);
                // The bolt flashes on the ticks that leave its life at 0 or
                // more; Hide Lightning Flashes keeps it from flashing.
                packet.putFloat(at + 16, ((LightningBoltAccessor) bolt).renderer$life() >= 0 ? 1.0f : 0.0f);
                packet.putInt(at + 20, (int) (bolt.seed >>> 32));
                packet.putFloat(at + 24, Minecraft.getInstance().options.hideLightningFlash().get() ? 1.0f : 0.0f);
                packet.putInt(at + 28, 0);
            }
            return count;
        } finally {
            // Hold no entity past the frame.
            Arrays.fill(nearest, null);
        }
    }
}
