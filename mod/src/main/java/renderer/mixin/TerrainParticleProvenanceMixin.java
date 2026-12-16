package renderer.mixin;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.particle.TerrainParticle;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.particle.ParticleProvenance;

// Break, crack, dust pillar and crumbling debris draw a quarter of their
// block's particle sprite but do not keep the block; it glows as the block
// does. The other constructor delegates to this one.
@Mixin(TerrainParticle.class)
public abstract class TerrainParticleProvenanceMixin {
    @Inject(
        method = "<init>(Lnet/minecraft/client/multiplayer/ClientLevel;DDDDDDLnet/minecraft/world/level/block/state/BlockState;Lnet/minecraft/core/BlockPos;)V",
        at = @At("RETURN"))
    private void renderer$keepBlockState(
        ClientLevel level,
        double x,
        double y,
        double z,
        double xd,
        double yd,
        double zd,
        BlockState state,
        BlockPos pos,
        CallbackInfo ci) {
        ((ParticleProvenance) (Object) this).renderer$setBlockState(state);
    }
}
