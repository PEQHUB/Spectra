package renderer.client.entity;

import com.mojang.blaze3d.vertex.PoseStack;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.client.renderer.state.level.PlayerRenderState;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import renderer.client.particle.ParticleEmission;
import renderer.mixin.GameRendererBobMixin;
import renderer.seam.R2Abi;

/**
 * The camera's first-person hands in the entity frame (r2_packet.h,
 * R2_ENTITY_RECORD_VIEW_MODEL), as NVIDIA's RTX Remix port of Minecraft puts
 * them in its path tracer (RemixFirstPersonPass): vanilla's own draw of them,
 * FirstPersonHandsAndItemsRenderer.submitHandsWithItems with every animation
 * it gives them, into lane 0, a record for each hand it draws
 * (FirstPersonHandsAndItemsRendererViewModelMixin starts it).
 *
 * <p>Vanilla draws the hands over the level with a 70 degree projection of
 * their own, posed by the bob and tilt B the level's view also holds: a
 * corner v shows at P_hand · B · H · v. The trace's camera is B · V at the
 * camera's position p (RenderFrameSnapshotCapture), so the corner posed at
 * p + V⁻¹ · B⁻¹ · S · B · H · v shows at P_world · S · B · H · v, where vanilla
 * draws it once S scales x and y by tan(fov / 2) / tan(hand fov / 2). S also
 * scales the whole hand to a tenth about the eye, which leaves where it shows
 * and puts it closer than any wall: the player's eye is 0.3 blocks from the
 * nearest one at least, and the hand's farthest corner now 0.12.
 *
 * <p>A hand that holds a glowing block's item glows at the block's level, and
 * its record's position is where its light stands: the centre of its quads
 * at their full size, short of the first block between it and the eye. A map
 * in either hand leaves the hands to vanilla, as the map's face would lie
 * across the trace's near plane.
 */
public final class EntityFrameHands {
    // The hand's size in the trace against vanilla's.
    static final float SCALE = 0.1f;
    // Ids of their own, which no entity has, so each hand moves from its own
    // quads of the last frame (R2_ENTITY_RECORD_ID).
    private static final int MAIN_HAND_ID = 0x7FFFFFFE;
    private static final int OFF_HAND_ID = 0x7FFFFFFD;
    // How far short of a block the light stands (blocks).
    private static final double WALL_GAP = 0.05;

    // The capture under way: the lane it draws into and the hand records it
    // began, with each one's hand, level and group.
    private static EntityFrameLane drawing;
    private static int firstRecord;
    private static int hands;
    private static boolean open;
    private static final boolean[] offHand = new boolean[2];
    private static final int[] levels = new int[2];
    private static final int[] groups = new int[2];
    // Whether the packet native took this frame holds the hands
    // (EntityFrameExport.submit), so vanilla's hand pass is left out once
    // (GameRendererItemInHandMixin).
    private static boolean merged;
    private static boolean traced;

    private EntityFrameHands() {
    }

    // Lane 0, after the frame's entities: the hands vanilla would draw,
    // merged into the packet. Gated as GameRenderer.renderItemInHand is.
    static void draw(
        EntityFrameLane lane,
        EntityFramePacket packet,
        LevelRenderState level,
        CameraRenderState camera,
        int originX,
        int originY,
        int originZ) {
        merged = false;
        Minecraft client = Minecraft.getInstance();
        GameRenderer renderer = client.gameRenderer;
        var state = renderer.gameRenderState();
        PlayerRenderState player = level.playerRenderState;
        if (camera.isPanoramicMode || player == null || !player.hasPlayer || player.firstPersonHandsAndItems == null
            || state == null || !state.optionsRenderState.cameraType.isFirstPerson()
            || camera.entityRenderState.isSleeping || state.guiRenderState.isHudHidden
            || client.gameMode == null || client.gameMode.getPlayerMode() == GameType.SPECTATOR
            || client.player == null || client.level == null
            || client.player.getMainHandItem().is(Items.FILLED_MAP) || client.player.getOffhandItem().is(Items.FILLED_MAP)) {
            return;
        }
        // B, as the exported camera holds it, and the trace's eye it moves.
        PoseStack bobStack = new PoseStack();
        ((GameRendererBobMixin) renderer).renderer$bobHurt(camera, bobStack);
        if (state.optionsRenderState.bobView) {
            ((GameRendererBobMixin) renderer).renderer$bobView(camera, bobStack);
        }
        Matrix4f bob = new Matrix4f(bobStack.last().pose());
        Vector3f eyeOffset = new Matrix4f(bob).mul(camera.viewRotationMatrix).invertAffine().getTranslation(new Vector3f());
        // The trace's field of view, as the exported camera's.
        double fov = Math.max(1.0, Math.min(140.0, renderer.mainCamera().getFov()));
        float k = (float) (Math.tan(Math.toRadians(fov) * 0.5) / Math.tan(Math.toRadians(camera.hudFov) * 0.5));
        Matrix4f pose = new Matrix4f()
            .translation((float) (camera.pos.x - originX), (float) (camera.pos.y - originY), (float) (camera.pos.z - originZ))
            .mul(new Matrix4f(camera.viewRotationMatrix).invert())
            .mul(new Matrix4f(bob).invert())
            .scale(k * SCALE, k * SCALE, SCALE)
            .mul(bob);

        PoseStack stack = lane.pose;
        drawing = lane;
        firstRecord = lane.recordCount;
        hands = 0;
        open = false;
        lane.collector.handCapture = true;
        lane.collector.handVanillaFallback = false;
        stack.pushPose();
        stack.mulPose(pose);
        try {
            renderer.firstPersonHandsAndItemsRenderer.submitHandsWithItems(
                camera.cameraEntityPartialTicks, stack, lane.collector, player, player.firstPersonHandsAndItems);
            closeHand(EntityFrameLane.DRAWN);
            stack.popPose();
        } catch (Throwable thrown) {
            closeHand(EntityFrameLane.THREW);
            while (!stack.isEmpty()) {
                stack.popPose();
            }
            stack.setIdentity();
        } finally {
            drawing = null;
            lane.collector.handCapture = false;
            lane.collector.heldEmission = 0;
        }
        // Any hand that could not be traced (downloaded player skin, held
        // translucent block) leaves both hands to vanilla's hand pass so
        // neither VanillaOverPass nor vanilla draws them twice.
        if (lane.collector.handVanillaFallback) {
            lane.collector.discardHandVanillaSubmits();
            while (lane.recordCount > firstRecord) {
                lane.dropLast();
            }
            return;
        }

        double eyeX = camera.pos.x + eyeOffset.x;
        double eyeY = camera.pos.y + eyeOffset.y;
        double eyeZ = camera.pos.z + eyeOffset.z;
        double[] centre = new double[3];
        for (int h = 0; h < hands; h++) {
            int record = firstRecord + h;
            double x = eyeX;
            double y = eyeY;
            double z = eyeZ;
            if (lane.outcome(record) == EntityFrameLane.DRAWN && lane.centre(record, centre)) {
                // The centre at full size, short of the first block on the way.
                Vec3 from = new Vec3(eyeX, eyeY, eyeZ);
                Vec3 to = new Vec3(eyeX + (centre[0] + originX - eyeX) / SCALE, eyeY + (centre[1] + originY - eyeY) / SCALE,
                    eyeZ + (centre[2] + originZ - eyeZ) / SCALE);
                BlockHitResult hit = client.level.clip(
                    new ClipContext(from, to, ClipContext.Block.VISUAL, ClipContext.Fluid.NONE, client.player));
                if (hit.getType() == HitResult.Type.BLOCK) {
                    Vec3 way = to.subtract(from);
                    double length = way.length();
                    double reach = Math.max(0.0, hit.getLocation().distanceTo(from) - WALL_GAP);
                    to = length > 0.0 ? from.add(way.scale(reach / length)) : from;
                }
                x = to.x;
                y = to.y;
                z = to.z;
            }
            int flags = R2Abi.ENTITY_RECORD_ID | R2Abi.ENTITY_RECORD_VIEW_MODEL
                | (offHand[h] ? R2Abi.ENTITY_RECORD_OFF_HAND : 0)
                | levels[h] << R2Abi.ENTITY_RECORD_LEVEL_SHIFT | groups[h] << R2Abi.ENTITY_RECORD_GROUP_SHIFT
                | (inWater(client, x, y, z) ? R2Abi.ENTITY_RECORD_LIGHT_IN_WATER : 0);
            boolean taken = packet.mergeHand(lane, record, offHand[h] ? OFF_HAND_ID : MAIN_HAND_ID, flags, x, y, z);
            if (!taken && record == lane.recordCount - 1) {
                lane.dropLast();
            }
            merged |= taken && lane.quads(record) > 0;
        }
    }

    // Whether a light stands in water, under the water's surface in its block
    // (FluidState.getHeight), where the trace's water is: its light then
    // reaches the air through the surface (R2_ENTITY_RECORD_LIGHT_IN_WATER).
    private static boolean inWater(Minecraft client, double x, double y, double z) {
        BlockPos pos = BlockPos.containing(x, y, z);
        FluidState fluid = client.level.getFluidState(pos);
        return fluid.is(FluidTags.WATER) && y < pos.getY() + fluid.getHeight(client.level, pos);
    }

    // FirstPersonHandsAndItemsRendererViewModelMixin, before vanilla draws a
    // hand: while the hands are captured, the hand before it ends its record
    // and this hand begins its own, its item glowing at its block's level.
    public static void beforeHand(InteractionHand hand, ItemStack item) {
        EntityFrameLane lane = drawing;
        if (lane == null) {
            return;
        }
        closeHand(EntityFrameLane.DRAWN);
        if (hands == offHand.length) {
            return;
        }
        int level = 0;
        int group = 0;
        if (item != null && item.getItem() instanceof BlockItem blockItem) {
            Block block = blockItem.getBlock();
            level = Math.clamp(block.defaultBlockState().getLightEmission(), 0, 15);
            group = level > 0 ? ParticleEmission.blockGroup(block) : 0;
        }
        offHand[hands] = hand == InteractionHand.OFF_HAND;
        levels[hands] = level;
        groups[hands] = group;
        lane.beginHand();
        lane.collector.heldEmission = level;
        open = true;
    }

    private static void closeHand(int outcome) {
        if (!open) {
            return;
        }
        drawing.endHand(outcome);
        drawing.collector.heldEmission = 0;
        open = false;
        hands++;
    }

    // EntityFrameExport.submit: native took the frame's packet, or refused it.
    static void packetSettled(boolean accepted) {
        traced = accepted && merged;
        merged = false;
    }

    static boolean isTraced() {
        return traced;
    }

    // GameRendererItemInHandMixin, once a frame: whether this frame's hands
    // are traced, so vanilla does not draw them over the trace.
    public static boolean takeTraced() {
        boolean was = traced;
        traced = false;
        return was;
    }
}
