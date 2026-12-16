package renderer.mixin;

import java.util.Map;
import net.minecraft.client.renderer.rendertype.RenderSetup;
import net.minecraft.client.renderer.rendertype.TextureTransform;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(RenderSetup.class)
public interface RenderSetupStateAccessor {
    // Sampler name to RenderSetup.TextureBinding, a package-private record
    // (TextureBindingAccessor).
    @Accessor("textures")
    Map<String, Object> renderer$textures();

    @Accessor("textureTransform")
    TextureTransform renderer$textureTransform();
}
