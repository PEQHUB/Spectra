package renderer.mixin;

import net.minecraft.client.renderer.entity.EntityRenderer;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.world.entity.Entity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.cem.CemEntityHolder;

// A render state keeps the entity it was extracted from, whose state custom
// entity model animations read (renderer.client.cem.CemContext).
@Mixin(EntityRenderer.class)
public abstract class EntityRendererCemMixin {
    @Inject(
        method = "createRenderState(Lnet/minecraft/world/entity/Entity;F)Lnet/minecraft/client/renderer/entity/state/EntityRenderState;",
        at = @At("RETURN"))
    private void renderer$holdEntity(Entity entity, float partialTick, CallbackInfoReturnable<EntityRenderState> cir) {
        ((CemEntityHolder) cir.getReturnValue()).renderer$holdCemEntity(entity, partialTick);
    }
}
