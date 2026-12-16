package renderer.mixin;

import net.minecraft.client.model.geom.EntityModelSet;
import net.minecraft.client.model.geom.ModelLayerLocation;
import net.minecraft.client.model.geom.ModelPart;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.cem.CemModels;

// Every entity model layer, as it is baked, takes the custom model a
// resource pack gives it (OptiFine's .jem).
@Mixin(EntityModelSet.class)
public abstract class EntityModelSetCemMixin {
    @Inject(method = "bakeLayer", at = @At("RETURN"), cancellable = true)
    private void renderer$customEntityModel(ModelLayerLocation layer, CallbackInfoReturnable<ModelPart> cir) {
        cir.setReturnValue(CemModels.bake(layer, cir.getReturnValue()));
    }
}
