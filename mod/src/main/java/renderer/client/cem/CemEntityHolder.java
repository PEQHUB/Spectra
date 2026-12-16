package renderer.client.cem;

import net.minecraft.world.entity.Entity;

/**
 * The entity an EntityRenderState was extracted from, and the partial tick
 * it was extracted at, for the animations of custom entity models
 * (renderer.mixin.EntityRenderStateCemMixin).
 */
public interface CemEntityHolder {
    Entity renderer$cemEntity();

    float renderer$cemPartialTick();

    void renderer$holdCemEntity(Entity entity, float partialTick);
}
