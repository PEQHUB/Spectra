package renderer.mixin;

import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;

// The top of Minecraft's loop: runTick reads the game clock for the frame
// (DeltaTracker.advanceGameTime) before packets and ticks.
@Mixin(Minecraft.class)
public abstract class MinecraftFrameStartMixin {
    @Inject(method = "runTick(Z)V", at = @At("HEAD"))
    private void renderer$frameStart(CallbackInfo ci) {
        RendererClient.frameStart();
    }
}
