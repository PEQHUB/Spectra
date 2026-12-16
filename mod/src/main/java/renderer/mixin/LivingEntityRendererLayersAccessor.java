package renderer.mixin;

import java.util.List;
import net.minecraft.client.renderer.entity.LivingEntityRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

// A renderer's layers, which decide whether its entities may be drawn off
// the render thread (renderer.client.entity.EntityFrameLanes).
@Mixin(LivingEntityRenderer.class)
public interface LivingEntityRendererLayersAccessor {
    @Accessor("layers")
    List<?> renderer$layers();
}
