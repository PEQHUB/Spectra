package renderer.mixin;

import com.mojang.blaze3d.platform.InputConstants;
import net.minecraft.client.MouseHandler;
import net.minecraft.client.input.MouseButtonInfo;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.spectra.Spectra;

// While the flashlight key is held, the wheel and the left and right buttons
// adjust the beam instead of reaching the game.
@Mixin(MouseHandler.class)
public abstract class MouseHandlerFlashlightMixin {
    @Inject(method = "onScroll", at = @At("HEAD"), cancellable = true)
    private void renderer$flashlightScroll(long handle, double horizontal, double vertical, CallbackInfo callback) {
        if (Spectra.handleScroll(vertical)) callback.cancel();
    }

    @Inject(method = "onButton", at = @At("HEAD"), cancellable = true)
    private void renderer$flashlightButton(long handle, MouseButtonInfo info, int action, CallbackInfo callback) {
        if (action == InputConstants.PRESS && info != null && Spectra.handleMouseButton(info.button())) callback.cancel();
    }
}
