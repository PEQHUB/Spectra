package renderer.client;

import it.unimi.dsi.fastutil.longs.Long2ObjectLinkedOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.state.level.TransientBlockRenderState;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import renderer.client.capture.terrain.ColumnCapture;
import renderer.client.nativebridge.RendererNative;

/**
 * The blocks the server shows for a moment (ClientboundAddTransientBlockPacket: a falling block's landing),
 * which vanilla draws until a compile of their section that started after them has run
 * (LevelRenderer.removeTransientBlocksInSection). Under the trace they go as their section's first packet
 * sent after them shows in a traced frame; their time to live stays vanilla's.
 */
public final class TransientBlocks {
    private TransientBlocks() {}

    /** Each traced frame, before the frame's features: drains native's visible sections. Never throws. */
    public static void retire(Long2ObjectLinkedOpenHashMap<TransientBlockRenderState> blocks, ClientLevel level) {
        long[] visible;
        try {
            visible = RendererNative.drainVisibleSections();
        } catch (Throwable failure) {
            return;
        }
        if (visible == null || visible.length < 6 || blocks.isEmpty() || level == null) {
            return;
        }
        // Native's steady clock to System.nanoTime's (Util.getNanos), whose the blocks' times are.
        long offset = System.nanoTime() - visible[0];
        long dimension = ColumnCapture.dimensionHash(RendererClient.dimensionName(level));
        for (int i = 1; i + 4 < visible.length && !blocks.isEmpty(); i += 5) {
            if (visible[i] != dimension) {
                continue;
            }
            long received = visible[i + 4] + offset;
            ObjectIterator<Long2ObjectMap.Entry<TransientBlockRenderState>> iterator =
                blocks.long2ObjectEntrySet().fastIterator();
            while (iterator.hasNext()) {
                Long2ObjectMap.Entry<TransientBlockRenderState> entry = iterator.next();
                long pos = entry.getLongKey();
                if (entry.getValue().createTimeNs <= received
                    && SectionPos.blockToSectionCoord(BlockPos.getX(pos)) == visible[i + 1]
                    && SectionPos.blockToSectionCoord(BlockPos.getY(pos)) == visible[i + 2]
                    && SectionPos.blockToSectionCoord(BlockPos.getZ(pos)) == visible[i + 3]) {
                    iterator.remove();
                }
            }
        }
    }
}
