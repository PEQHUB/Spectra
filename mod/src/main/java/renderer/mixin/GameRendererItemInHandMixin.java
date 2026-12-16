package renderer.mixin;

import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.entity.EntityFrameHands;

// The frame traces the camera's hands (EntityFrameHands): vanilla's own hand
// pass, which would draw them flat over the trace, is left out.
@Mixin(GameRenderer.class)
public abstract class GameRendererItemInHandMixin {
    @Inject(method = "renderItemInHand", at = @At("HEAD"), cancellable = true)
    private void renderer$tracedHands(CallbackInfo ci) {
        if (EntityFrameHands.takeTraced()) {
            ci.cancel();
        }
    }
}
