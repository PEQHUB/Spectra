package renderer.client.entity;

import java.util.List;
import java.util.Map;
import java.util.SortedSet;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientChunkCache;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderDispatcher;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderer;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.client.renderer.feature.ModelFeatureRenderer;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.util.profiling.Profiler;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.BlockDestructionProgress;
import net.minecraft.util.profiling.ProfilerFiller;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import com.mojang.blaze3d.vertex.PoseStack;
import org.joml.Matrix4f;
import renderer.client.RendererClient;
import renderer.client.cem.CemModels;
import renderer.client.nativebridge.RendererNative;
import renderer.seam.R2Abi;

/**
 * The camera frame's entities and block entities, sent to native once per rendered frame on the
 * render thread before beginFrame (R2_PKT_ENTITY_FRAME). Vanilla extracts
 * them (LevelExtractorEntityFrameMixin); each one is submitted through
 * Minecraft's EntityRenderDispatcher into an EntityFrameCollector, on the
 * render thread or a worker (EntityFrameLanes), and merged into the packet
 * nearest first, so its caps leave out the farthest. The packet is stamped with the FRAME_SNAPSHOT that camera
 * was sent with, so native traces it in that frame only. Nothing here
 * throws: an entity that does is left out and counted, and a frame whose
 * capture fails sends no packet.
 */
public final class EntityFrameExport {
    // Extraction by range alone: every entity and particle passes the view
    // frustum.
    public static final Frustum UNBOUNDED_FRUSTUM = new Frustum(new Matrix4f(), new Matrix4f()) {
        @Override
        public boolean isVisible(AABB box) {
            return true;
        }

        @Override
        public boolean pointInFrustum(double x, double y, double z) {
            return true;
        }
    };

    private static EntityFramePacket packet;
    private static EntityFrameLanes lanes;

    // Counted while vanilla extracts the frame's entities.
    private static int extractedVisible;
    private static int outOfRange;
    private static int declined;

    // The FRAME_SNAPSHOT this frame's camera went with; frame 0 for none.
    private static long frameId;
    private static long worldGeneration;
    private static long resourceGeneration;
    private static double cameraX;
    private static double cameraY;
    private static double cameraZ;
    private static long sequence;
    private static boolean failureLogged;
    // The farthest any block entity renderer draws: a beacon's beam.
    private static final int BLOCK_ENTITY_CHUNKS = 16;
    private static final PoseStack CRUMBLING_POSE = new PoseStack();

    private EntityFrameExport() {
    }

    // Vanilla's extraction but for where it finds them: every block entity in reach of its
    // renderer, by range alone, as entities are.
    public static void extractBlockEntities(
        ClientLevel level,
        BlockEntityRenderDispatcher dispatcher,
        Camera camera,
        float partialTick,
        LevelRenderState out) {
        Vec3 at = camera.position();
        // Vanilla's extractVisibleBlockEntities already added global block
        // entities (beacons, structure blocks, test blocks) before this runs.
        int existing = out.blockEntityRenderStates.size();
        int centerX = (int) Math.floor(at.x) >> 4;
        int centerZ = (int) Math.floor(at.z) >> 4;
        ClientChunkCache chunks = level.getChunkSource();
        for (int x = centerX - BLOCK_ENTITY_CHUNKS; x <= centerX + BLOCK_ENTITY_CHUNKS; x++) {
            for (int z = centerZ - BLOCK_ENTITY_CHUNKS; z <= centerZ + BLOCK_ENTITY_CHUNKS; z++) {
                LevelChunk chunk = chunks.getChunk(x, z, ChunkStatus.FULL, false);
                if (chunk == null) {
                    continue;
                }
                Map<BlockPos, BlockEntity> inChunk = chunk.getBlockEntities();
                if (inChunk.isEmpty()) {
                    continue;
                }
                for (BlockEntity entity : inChunk.values()) {
                    BlockPos pos = entity.getBlockPos();
                    boolean alreadyExtracted = false;
                    for (int i = 0; i < existing; i++) {
                        if (pos.equals(out.blockEntityRenderStates.get(i).blockPos)) {
                            alreadyExtracted = true;
                            break;
                        }
                    }
                    if (alreadyExtracted) {
                        continue;
                    }
                    BlockEntityRenderer<BlockEntity, BlockEntityRenderState> renderer = dispatcher.getRenderer(entity);
                    if (renderer == null) {
                        continue;
                    }
                    BlockEntityRenderState state = dispatcher.tryExtractRenderState(
                        entity, partialTick, crumbling(level, pos, at), renderer.shouldRenderOffScreen());
                    if (state != null) {
                        out.blockEntityRenderStates.add(state);
                    }
                }
            }
        }
    }

    private static ModelFeatureRenderer.CrumblingOverlay crumbling(ClientLevel level, BlockPos pos, Vec3 camera) {
        SortedSet<BlockDestructionProgress> progresses = level.destructionProgress().get(pos.asLong());
        if (progresses == null || progresses.isEmpty()) {
            return null;
        }
        CRUMBLING_POSE.pushPose();
        CRUMBLING_POSE.translate(pos.getX() - camera.x, pos.getY() - camera.y, pos.getZ() - camera.z);
        ModelFeatureRenderer.CrumblingOverlay overlay =
            new ModelFeatureRenderer.CrumblingOverlay(progresses.last().getProgress(), CRUMBLING_POSE.last());
        CRUMBLING_POSE.popPose();
        return overlay;
    }

    public static boolean hasVanillaSubmits() {
        return lanes != null && lanes.hasVanillaSubmits();
    }

    public static List<SubmitNodeStorage> takeOutlineSubmits() {
        return lanes == null ? List.of() : lanes.takeOutlineSubmits();
    }

    // What the lanes left for vanilla to draw, once.
    public static List<SubmitNodeStorage> takeVanillaSubmits() {
        return lanes == null ? List.of() : lanes.takeVanillaSubmits();
    }

    public static void beginExtraction() {
        extractedVisible = 0;
        outOfRange = 0;
        declined = 0;
    }

    public static void countExtraction(boolean visible, boolean inRange) {
        if (visible) {
            extractedVisible++;
        } else if (inRange) {
            declined++;
        } else {
            outOfRange++;
        }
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

    public static void submit(
        LevelRenderState level,
        CameraRenderState camera,
        EntityRenderDispatcher dispatcher) {
        long frame = frameId;
        frameId = 0L;
        if (frame == 0L) {
            return;
        }
        try {
            // Made again next frame unless both were made.
            if (lanes == null) {
                packet = new EntityFramePacket();
                lanes = new EntityFrameLanes();
            }
            lanes.wake();
            // Section-aligned, so the instance translation is exact in float.
            int originX = (int) Math.floor(cameraX / 16.0) * 16;
            int originY = (int) Math.floor(cameraY / 16.0) * 16;
            int originZ = (int) Math.floor(cameraZ / 16.0) * 16;
            packet.begin(resourceGeneration, originX, originY, originZ);
            CemModels.beginFrame();
            List<EntityRenderState> states = level.entityRenderStates;
            packet.omit(R2Abi.ENTITY_OMIT_DISTANCE, outOfRange);
            packet.omit(R2Abi.ENTITY_OMIT_DECLINED, declined);
            // Visible entities vanilla left out of extraction: the camera's own.
            packet.omit(R2Abi.ENTITY_OMIT_CAMERA, Math.max(0, extractedVisible - states.size()));
            lanes.plan(states, dispatcher, camera);
            lanes.run(states, camera, dispatcher, originX, originY, originZ);
            // The merge, the packet's layout and native's ingest, in their own
            // section.
            ProfilerFiller profiler = Profiler.get();
            profiler.push("radser2EntityPacket");
            int rejected;
            try {
                if (!lanes.merge(packet, states.size())) {
                    packet.refused();
                    EntityFrameHands.packetSettled(false);
                    return;
                }
                // The camera's hands before the block entities, so the frame's
                // quad cap leaves them in.
                lanes.drawHands(packet, level, camera, originX, originY, originZ);
                lanes.drawBlockEntities(
                    packet,
                    level.blockEntityRenderStates,
                    Minecraft.getInstance().levelRenderer.blockEntityRenderDispatcher(),
                    camera,
                    originX,
                    originY,
                    originZ);
                int bytes = packet.finish(++sequence, frame, worldGeneration, resourceGeneration);
                rejected = RendererNative.submitEntityFramePacket(packet.buffer(), bytes);
            } finally {
                profiler.pop();
            }
            if (rejected == R2Abi.REJECT_NONE) {
                packet.accepted();
            } else {
                packet.refused();
            }
            EntityFrameHands.packetSettled(rejected == R2Abi.REJECT_NONE);
        } catch (Throwable failure) {
            EntityFrameHands.packetSettled(false);
            if (packet != null) {
                packet.refused();
            }
            if (!failureLogged) {
                failureLogged = true;
                RendererClient.LOGGER.error("Entity frame capture failed; such frames trace no entities", failure);
            }
        }
    }
}
