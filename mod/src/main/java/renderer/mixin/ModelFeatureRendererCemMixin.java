package renderer.mixin;

import net.minecraft.client.renderer.feature.ModelFeatureRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.cem.CemModels;

// Vanilla's ModelFeatureRenderer draws glowing outlines, enchantment glints
// and VanillaOverPass fallback layers by calling model.setupAnim(state);
// apply CEM animations right after so those layers match the traced pose.
@Mixin(ModelFeatureRenderer.class)
public abstract class ModelFeatureRendererCemMixin {
    @Inject(
        method = "prepareModel",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/model/Model;setupAnim(Ljava/lang/Object;)V",
            shift = At.Shift.AFTER))
    private <S> void renderer$animateCemModel(ModelFeatureRenderer.Submit<S> submit, CallbackInfo ci) {
        CemModels.animateOnRenderThread(submit.model(), submit.state());
    }
}
