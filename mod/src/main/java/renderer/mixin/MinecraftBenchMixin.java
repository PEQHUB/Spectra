package renderer.mixin;

import com.llamalad7.mixinextras.injector.ModifyReturnValue;
import net.minecraft.client.Minecraft;
import net.minecraft.util.profiling.ProfilerFiller;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.bench.Bench;

// Dev-only bench hooks. Outside a bench run both leave Minecraft unchanged.
@Mixin(Minecraft.class)
public abstract class MinecraftBenchMixin {
    // Adds the bench's frame-phase timer to the profiler Minecraft builds for
    // every render-thread frame.
    @ModifyReturnValue(
        method = "constructProfiler(ZLnet/minecraft/util/profiling/SingleTickProfiler;)Lnet/minecraft/util/profiling/ProfilerFiller;",
        at = @At("RETURN"))
    private ProfilerFiller renderer$benchPhases(ProfilerFiller filler) {
        return Bench.profiler(filler);
    }

    // Poses the player for this frame just before GameRenderer.update sets up
    // the camera.
    @Inject(
        method = "renderFrame(Z)V",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/renderer/GameRenderer;update(Lnet/minecraft/client/DeltaTracker;)V"))
    private void renderer$benchPose(CallbackInfo ci) {
        Bench.poseCamera();
    }
}
