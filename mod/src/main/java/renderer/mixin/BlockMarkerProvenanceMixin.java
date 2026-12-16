package renderer.mixin;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.particle.BlockMarker;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.particle.ParticleProvenance;

// A block marker (barrier, light) draws its block's particle sprite but does
// not keep the block; it glows as the block does.
@Mixin(BlockMarker.class)
public abstract class BlockMarkerProvenanceMixin {
    @Inject(
        method = "<init>(Lnet/minecraft/client/multiplayer/ClientLevel;DDDLnet/minecraft/world/level/block/state/BlockState;)V",
        at = @At("RETURN"))
    private void renderer$keepBlockState(
        ClientLevel level,
        double x,
        double y,
        double z,
        BlockState state,
        CallbackInfo ci) {
        ((ParticleProvenance) (Object) this).renderer$setBlockState(state);
    }
}
