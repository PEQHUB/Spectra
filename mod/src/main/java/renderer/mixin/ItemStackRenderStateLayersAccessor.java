package renderer.mixin;

import net.minecraft.client.renderer.item.ItemStackRenderState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

// An item's layers, which EntityFrameLanes reads for a special renderer.
@Mixin(ItemStackRenderState.class)
public interface ItemStackRenderStateLayersAccessor {
    @Accessor("layers")
    ItemStackRenderState.LayerRenderState[] renderer$layers();

    @Accessor("activeLayerCount")
    int renderer$activeLayerCount();
}
