package renderer.client.capture.section;

import java.nio.ByteBuffer;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.LeavesBlock;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.shapes.Shapes;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;
import renderer.host.BlockStateRegistryExport;
import renderer.seam.R2Abi;

/**
 * Emits the block-state registry packet (R2_PKT_BLOCK_STATE_REGISTRY) that tells
 * native its block-state id space. The selected resource-pack stack is sent by
 * R2_PKT_SOURCE_MANIFEST first, so this registry never transports roots.
 */
public final class BlockStateRegistryCapture {
    private static volatile boolean sent = false;
    private static volatile Throwable terminalSubmitFailure;

    private BlockStateRegistryCapture() {}

    public static synchronized void markDirty() {
        sent = false;
    }

    public static void ensureSent() {
        if (sent || terminalSubmitFailure != null) {
            return;
        }
        boolean manifestReady = ResourceSourceManifestCapture.ensureSent();
        if (manifestReady) {
            trySend();
        }
    }

    private static synchronized void trySend() {
        if (sent) {
            return;
        }
        try {
            final int count = Block.BLOCK_STATE_REGISTRY.size();
            if (count <= 0) {
                return;
            }
            BlockStateRegistryExport.Entry[] entries = new BlockStateRegistryExport.Entry[count];
            for (BlockState state : Block.BLOCK_STATE_REGISTRY) {
                int id = Block.getId(state);
                if (id < 0 || id >= count) {
                    throw new IllegalStateException("block-state id outside registry: " + id);
                }
                Identifier key = BuiltInRegistries.BLOCK.getKey(state.getBlock());
                int flags = state.isAir() ? R2Abi.BLOCKSTATE_FLAG_AIR : 0;
                if (state.getRenderShape() == RenderShape.INVISIBLE) flags |= R2Abi.BLOCKSTATE_FLAG_INVISIBLE;
                if (state.hasBlockEntity()) flags |= R2Abi.BLOCKSTATE_FLAG_BLOCK_ENTITY;
                // An omitted fluid (FluidStateFactsCapture) leaves its state dry.
                int fluid = FluidStateFactsCapture.capture(state);
                if (fluid != 0) flags |= R2Abi.BLOCKSTATE_FLAG_FLUID;
                flags |= Math.clamp(state.getLightEmission(), 0, 15) << R2Abi.BLOCKSTATE_LIGHT_EMISSION_SHIFT;
                flags |= cullingFacts(state);
                if (state.isSolid()) flags |= R2Abi.BLOCKSTATE_FLAG_SOLID;
                if (state.canOcclude()) flags |= R2Abi.BLOCKSTATE_FLAG_CAN_OCCLUDE;
                if (state == state.getBlock().defaultBlockState()) flags |= R2Abi.BLOCKSTATE_FLAG_DEFAULT_STATE;
                if (entries[id] != null) throw new IllegalStateException("duplicate block-state id: " + id);
                entries[id] = new BlockStateRegistryExport.Entry(key.toString(), variantKey(state), flags, fluid);
            }
            for (int i = 0; i < count; i++) {
                if (entries[i] == null) {
                    throw new IllegalStateException("missing block-state id: " + i);
                }
            }
            ByteBuffer packet = BlockStateRegistryExport.encode(
                1L, 0L, 0L, 0L, ResourceSourceManifestCapture.currentGeneration(), 0, entries);
            try {
                RendererNative.submitTerrainPacket(packet);
            } catch (Throwable error) {
                terminalSubmitFailure = error;
                RendererClient.recordFatalNativeAsyncFailure("native-block-state-registry-submit-failed", error);
                return;
            }
            sent = true;
        } catch (Throwable t) {
            terminalSubmitFailure = t;
            RendererClient.recordFatalNativeAsyncFailure("block-state-registry-capture-failed", t);
        }
    }

    /**
     * The facts Block.shouldRenderFace (26.4) culls by: a neighbour hides a
     * face when its getFaceOcclusionShape on that side is Shapes.block(), and
     * a state skips a face against a neighbour when skipRendering says so.
     * Leaves skip only when the cutoutLeaves option is off, but the trace
     * always cuts leaves out (the any-hit alpha test), so they skip nothing.
     */
    private static int cullingFacts(BlockState state) {
        int flags = 0;
        boolean leaves = state.getBlock() instanceof LeavesBlock;
        for (Direction direction : DIRECTIONS) {
            if (state.getFaceOcclusionShape(direction) != Shapes.block()) {
                flags |= R2Abi.BLOCKSTATE_FLAG_NOT_OCCLUDING;
            }
            if (!leaves && state.skipRendering(state, direction)) {
                flags |= 1 << (R2Abi.BLOCKSTATE_SKIP_OWN_SHIFT + direction.ordinal());
            }
        }
        return flags;
    }

    private static final Direction[] DIRECTIONS = Direction.values();

    /** "Block{ns:path}[k=v,...]" -> "k=v,..."; "" when the block has no properties. */
    private static String variantKey(BlockState state) {
        String text = state.toString();
        int open = text.indexOf('[');
        if (open < 0) {
            return "";
        }
        int close = text.lastIndexOf(']');
        if (close <= open) {
            return "";
        }
        return text.substring(open + 1, close);
    }

}
