package renderer.mixin;

import renderer.client.RendererClient;
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(GameRenderer.class)
public abstract class GameRendererCameraExportMixin {
    @Inject(method = "render", at = @At("HEAD"))
    private void renderer$exportRenderFrameCamera(CallbackInfo ci) {
        if (RendererClient.observer != null) RendererClient.observer.holdBob((GameRenderer) (Object) this);
        RendererClient.exportRenderFrameCamera((GameRenderer) (Object) this);
    }
}
