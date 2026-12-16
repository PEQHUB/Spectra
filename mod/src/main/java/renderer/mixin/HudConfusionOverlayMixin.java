package renderer.mixin;

import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.Hud;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.presentation.FramePacing;

// The nausea overlay (RenderPipelines.GUI_NAUSEA_OVERLAY) adds to colour and
// alpha over the whole frame, which DLSS Frame Generation's UI alpha cannot
// separate from the world: no frame is generated while it draws.
@Mixin(Hud.class)
public abstract class HudConfusionOverlayMixin {
    @Inject(method = "extractConfusionOverlay", at = @At("HEAD"))
    private void renderer$confusionOverlay(GuiGraphicsExtractor graphics, float strength, CallbackInfo ci) {
        FramePacing.confusionOverlayExtracted();
    }
}
