package renderer.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.particles.ParticleOptions;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.capture.terrain.ColumnCapture;
import renderer.client.particle.ParticleFrameExport;

@Mixin(ClientLevel.class)
public abstract class ClientLevelBlockChangeObserverMixin {
    // Keep the game's particle and sounds. Mark only a splash spawned by
    // vanilla weather, so a command or a mod using RAIN still draws its quad.
    @WrapOperation(method = "tickWeatherEffects", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/multiplayer/ClientLevel;addParticle(Lnet/minecraft/core/particles/ParticleOptions;DDDDDD)V"))
    private void renderer$weatherParticle(ClientLevel level, ParticleOptions options, double x, double y, double z,
            double dx, double dy, double dz, Operation<Void> original) {
        boolean previous = ParticleFrameExport.weatherImpact;
        ParticleFrameExport.weatherImpact = options.getType() == ParticleTypes.RAIN;
        try {
            original.call(level, options, x, y, z, dx, dy, dz);
        } finally {
            ParticleFrameExport.weatherImpact = previous;
        }
    }

    @Inject(method = "setBlocksDirty", at = @At("HEAD"))
    private void renderer$recordBlockChanged(
        BlockPos pos,
        BlockState oldState,
        BlockState newState,
        CallbackInfo ci) {
        ColumnCapture.blockChanged((ClientLevel) (Object) this, pos);
    }
}
