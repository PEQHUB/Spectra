package renderer.mixin;

import com.mojang.blaze3d.platform.InputConstants;
import net.minecraft.client.MouseHandler;
import net.minecraft.client.input.MouseButtonInfo;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.presentation.FramePacing;

// A left click marks its frame for the Reflex Flash Indicator.
@Mixin(MouseHandler.class)
public abstract class MouseHandlerReflexFlashMixin {
    @Inject(method = "onButton", at = @At("HEAD"))
    private void renderer$flash(long window, MouseButtonInfo info, int action, CallbackInfo ci) {
        if (action == InputConstants.PRESS && info != null && info.button() == InputConstants.MOUSE_BUTTON_LEFT) FramePacing.leftClick();
    }
}
