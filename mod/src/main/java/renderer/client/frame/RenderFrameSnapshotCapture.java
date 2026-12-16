package renderer.client.frame;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import com.mojang.blaze3d.vertex.PoseStack;
import java.util.concurrent.atomic.AtomicLong;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import renderer.host.CameraExport;
import renderer.mixin.GameRendererBobMixin;

public final class RenderFrameSnapshotCapture {
    private static final long FNV64_OFFSET = 0xcbf29ce484222325L;
    private static final long FNV64_PRIME = 0x100000001b3L;
    private static final AtomicLong PACKET_GENERATION = new AtomicLong();
    private static final ThreadLocal<ByteBuffer> PACKET_BUFFER =
        ThreadLocal.withInitial(CameraExport::allocateFrameSnapshotBuffer);

    private RenderFrameSnapshotCapture() {
    }

    // Null when this frame has no camera to send (a window of 0x0 included);
    // the caller skips the frame and counts it.
    public static Capture encode(
        Minecraft client,
        GameRenderer gameRenderer,
        Camera camera,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        String dimensionName,
        int fallbackViewportWidth,
        int fallbackViewportHeight) {

        if (client == null || gameRenderer == null || camera == null) {
            return null;
        }
        var gameRenderState = gameRenderer.gameRenderState();
        if (gameRenderState == null || gameRenderState.levelRenderState == null) {
            return null;
        }
        net.minecraft.client.renderer.state.level.CameraRenderState cameraState =
            gameRenderState.levelRenderState.cameraRenderState;
        if (cameraState == null || !cameraState.initialized) {
            return null;
        }
        Matrix4f projectionMatrix = cameraState.projectionMatrix;
        if (cameraState.viewRotationMatrix == null || projectionMatrix == null) {
            return null;
        }

        // The view vanilla draws the level in, which what is drawn over the trace
        // is: GameRenderer.renderLevel puts this in its projection, between the
        // projection and the view. Rigid, so it is a camera: the rotation here
        // and an origin moved by the view space translation.
        PoseStack bob = new PoseStack();
        ((GameRendererBobMixin) gameRenderer).renderer$bobHurt(cameraState, bob);
        if (gameRenderState.optionsRenderState.bobView) {
            ((GameRendererBobMixin) gameRenderer).renderer$bobView(cameraState, bob);
        }
        Matrix4f viewMatrix = new Matrix4f(bob.last().pose()).mul(cameraState.viewRotationMatrix);
        Vector3f eye = viewMatrix.invertAffine(new Matrix4f()).getTranslation(new Vector3f());
        viewMatrix.setTranslation(0.0f, 0.0f, 0.0f);

        Viewport viewport = viewport(client, fallbackViewportWidth, fallbackViewportHeight);
        Vec3 position = camera.position();
        if (viewport == null || position == null) {
            return null;
        }
        float fovDegrees = renderFrameFov(camera, projectionMatrix);
        if (!Float.isFinite(fovDegrees) || fovDegrees <= 0.0f) {
            return null;
        }
        float aspectRatio = (float) viewport.width / (float) viewport.height;
        long sequenceId = PACKET_GENERATION.incrementAndGet();
        ByteBuffer packet = CameraExport.encodeFrameSnapshot(
            PACKET_BUFFER.get(),
            sequenceId,
            frameId,
            worldGeneration,
            resourceGeneration,
            fnv64String(FNV64_OFFSET, dimensionName),
            position.x + eye.x,
            position.y + eye.y,
            position.z + eye.z,
            matrixArray(viewMatrix),
            matrixArray(projectionMatrix),
            fovDegrees,
            aspectRatio,
            0.0f,
            0.0f,
            viewport.width,
            viewport.height,
            false);
        return packet == null ? null : new Capture(packet, position, fovDegrees, aspectRatio);
    }

    private static Viewport viewport(Minecraft client, int fallbackWidth, int fallbackHeight) {
        int width = fallbackWidth;
        int height = fallbackHeight;
        if (width <= 0 || height <= 0) {
            com.mojang.blaze3d.platform.Window window = client.getWindow();
            if (window != null) {
                width = window.getWidth();
                height = window.getHeight();
            }
        }
        if (width <= 0 || height <= 0) {
            return null;
        }
        return new Viewport(width, height);
    }

    private static float renderFrameFov(Camera camera, Matrix4f projectionMatrix) {
        float fovDegrees = camera.getFov();
        if (Float.isFinite(fovDegrees) && fovDegrees > 0.0f) {
            return clampFov(fovDegrees);
        }
        float projectionScaleY = Math.abs(projectionMatrix.m11());
        if (Float.isFinite(projectionScaleY) && projectionScaleY > 0.0f) {
            float derivedFov = (float) Math.toDegrees(2.0 * Math.atan(1.0 / (double) projectionScaleY));
            if (Float.isFinite(derivedFov) && derivedFov > 0.0f) {
                return clampFov(derivedFov);
            }
        }
        return Float.NaN;
    }

    // Vanilla's projection takes the FOV option (up to 110) times the FOV
    // modifier (Camera: clamped to 0.1-1.5), so up to 165 degrees; 170 leaves
    // room, as the frame constants take it.
    private static float clampFov(float fovDegrees) {
        return Math.max(1.0f, Math.min(170.0f, fovDegrees));
    }

    private static float[] matrixArray(Matrix4f matrix) {
        float[] values = new float[16];
        matrix.get(values);
        return values;
    }

    private static long fnv64String(long hash, String value) {
        byte[] bytes = value == null ? new byte[0] : value.getBytes(StandardCharsets.UTF_8);
        for (byte b : bytes) {
            hash ^= b & 0xFF;
            hash *= FNV64_PRIME;
        }
        return hash;
    }

    public static final class Capture {
        public final ByteBuffer packet;
        public final Vec3 position;
        public final float fovDegrees;
        public final float aspectRatio;

        private Capture(ByteBuffer packet, Vec3 position, float fovDegrees, float aspectRatio) {
            this.packet = packet;
            this.position = position;
            this.fovDegrees = fovDegrees;
            this.aspectRatio = aspectRatio;
        }
    }

    private static final class Viewport {
        final int width;
        final int height;

        Viewport(int width, int height) {
            this.width = width;
            this.height = height;
        }
    }
}
