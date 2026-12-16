package renderer.mixin;

import com.mojang.blaze3d.platform.FramerateLimitTracker;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.lifecycle.WorldLoader;

// While the world loader only loads, its screen is a menu and held to a menu's frame
// rate: nothing it does waits on frames. Uncapped it ran over 1000 a second and loaded no
// faster (3.4-3.9 s against 3.3-3.5 s), for 10% more CPU and twice the GPU power.
@Mixin(FramerateLimitTracker.class)
public abstract class FramerateLimitTrackerWorldLoaderMixin {
    @Inject(method = "getThrottleReason", at = @At("RETURN"), cancellable = true)
    private void renderer$loaderIsAMenu(
        CallbackInfoReturnable<FramerateLimitTracker.FramerateThrottleReason> cir) {
        if (cir.getReturnValue() == FramerateLimitTracker.FramerateThrottleReason.NONE && !WorldLoader.tracing()) {
            cir.setReturnValue(FramerateLimitTracker.FramerateThrottleReason.OUT_OF_LEVEL_MENU);
        }
    }
}
