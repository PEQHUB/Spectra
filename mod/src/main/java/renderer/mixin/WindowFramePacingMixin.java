package renderer.mixin;

import com.mojang.blaze3d.platform.Window;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.presentation.FramePacing;

// A fullscreen toggle waits one frame while DLSS Frame Generation is on, so
// Streamline's pacer is not presenting when the window changes. Minecraft
// tries the toggle again every frame until its state matches the request.
@Mixin(Window.class)
public abstract class WindowFramePacingMixin {
    @Shadow private boolean fullscreenRequested;
    @Shadow private boolean fullscreen;

    @Inject(method = "updateFullscreenIfChanged", at = @At("HEAD"), cancellable = true)
    private void renderer$deferFullscreen(CallbackInfo ci) {
        if (fullscreenRequested != fullscreen && FramePacing.deferWindowChange()) ci.cancel();
    }
}
