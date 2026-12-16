package renderer.mixin;

import com.llamalad7.mixinextras.injector.ModifyExpressionValue;
import net.minecraft.server.level.ThrottlingChunkTaskDispatcher;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import renderer.client.lifecycle.WorldLoader;

// DistanceManager.releaseTickets holds each position until its entity-ticking
// future completes. Four at a time starves the terrain workers on new ground.
// The fixed-seed RD32 create run reached play in 19.58 s at 128 positions
// versus 27.58 s at four. This is admission to the existing worker pool,
// confined to a new world's frozen first view. On thaw vanilla's limit
// applies again and outstanding work drains before more is admitted.
@Mixin(ThrottlingChunkTaskDispatcher.class)
public abstract class ThrottlingChunkTaskDispatcherMixin {
    @ModifyExpressionValue(method = "popTasks", at = @At(value = "FIELD",
        target = "Lnet/minecraft/server/level/ThrottlingChunkTaskDispatcher;maxChunksInExecution:I"), require = 0)
    private int renderer$firstViewConcurrency(int limit) {
        return limit == 4 && WorldLoader.generatingFirstView((ThrottlingChunkTaskDispatcher) (Object) this)
            ? 128 : limit;
    }
}
