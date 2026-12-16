package renderer.mixin;

import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.world.entity.Entity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import renderer.client.cem.CemEntityHolder;

@Mixin(EntityRenderState.class)
public abstract class EntityRenderStateCemMixin implements CemEntityHolder {
    @Unique
    private Entity renderer$cemEntity;
    @Unique
    private float renderer$cemPartialTick;

    @Override
    public Entity renderer$cemEntity() {
        return renderer$cemEntity;
    }

    @Override
    public float renderer$cemPartialTick() {
        return renderer$cemPartialTick;
    }

    @Override
    public void renderer$holdCemEntity(Entity entity, float partialTick) {
        renderer$cemEntity = entity;
        renderer$cemPartialTick = partialTick;
    }
}
