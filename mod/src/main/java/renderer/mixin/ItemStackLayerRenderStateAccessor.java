package renderer.mixin;

import net.minecraft.client.renderer.item.ItemStackRenderState;
import net.minecraft.client.renderer.special.SpecialModelRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

// An item layer's special renderer (a shield's, a trident's, a head's), whose
// model every entity holding the item shares.
@Mixin(ItemStackRenderState.LayerRenderState.class)
public interface ItemStackLayerRenderStateAccessor {
    @Accessor("specialRenderer")
    SpecialModelRenderer<Object> renderer$specialRenderer();
}
