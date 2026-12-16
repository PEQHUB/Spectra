package renderer.mixin;

import com.mojang.logging.LogUtils;
import java.util.concurrent.ThreadLocalRandom;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.lighting.ChunkSkyLightSources;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.light.SkyLightSourceScan;

// A chunk's sky light sources come from SkyLightSourceScan, which finds what
// vanilla's per-column walk finds with one edge test per run of a block
// instead of one per block. Where the scan cannot read the sections, the
// vanilla walk runs. One column of each chunk, at random, is walked as vanilla
// walks it too: should a vanilla change part them, the scan stops for good and
// vanilla's walk lights every chunk, instead of the two lighting differently.
@Mixin(ChunkSkyLightSources.class)
public abstract class ChunkSkyLightSourcesFillMixin {
    @Unique private static volatile boolean renderer$parted;

    @Shadow @Final private int minY;

    @Shadow
    private void set(int index, int value) {
        throw new AssertionError();
    }

    @Shadow
    private static int index(int x, int z) {
        throw new AssertionError();
    }

    @Shadow
    private int findLowestSourceY(ChunkAccess chunk, int topSectionIndex, int x, int z) {
        throw new AssertionError();
    }

    @Inject(method = "fillFrom", at = @At("HEAD"), cancellable = true)
    private void renderer$fillFrom(ChunkAccess chunk, CallbackInfo ci) {
        if (renderer$parted) {
            return;
        }
        final int highest = chunk.getHighestFilledSectionIndex();
        if (highest == -1) {
            return;
        }
        final int[] lowest = new int[256];
        if (!SkyLightSourceScan.scan(chunk, highest, minY, lowest)) {
            return;
        }
        final int column = ThreadLocalRandom.current().nextInt(256);
        final int checkX = column & 15;
        final int checkZ = column >>> 4;
        if (Math.max(findLowestSourceY(chunk, highest, checkX, checkZ), minY) != Math.max(lowest[column], minY)) {
            renderer$parted = true;
            LogUtils.getLogger().warn(
                "RADSER2_SKY_LIGHT_SCAN parts from vanilla's walk in chunk {} column {},{}; vanilla's walk from now on",
                chunk.getPos(), checkX, checkZ);
            return;
        }
        for (int z = 0; z < 16; ++z) {
            for (int x = 0; x < 16; ++x) {
                set(index(x, z), Math.max(lowest[x + 16 * z], minY));
            }
        }
        ci.cancel();
    }
}
