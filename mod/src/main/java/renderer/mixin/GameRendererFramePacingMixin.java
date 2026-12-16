package renderer.mixin;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.presentation.FramePacing;

// The simulation ends and rendering begins: the ticks and the extraction are
// done, and the trace and Minecraft's draws are recorded from here. At the
// end, whether frames may be generated from this frame.
@Mixin(GameRenderer.class)
public abstract class GameRendererFramePacingMixin {
    @Inject(method = "render", at = @At("HEAD"))
    private void renderer$renderStart(CallbackInfo ci) {
        FramePacing.renderStart();
    }

    @Inject(method = "render", at = @At("RETURN"))
    private void renderer$renderEnd(CallbackInfo ci) {
        FramePacing.renderEnd(Minecraft.getInstance());
    }
}
