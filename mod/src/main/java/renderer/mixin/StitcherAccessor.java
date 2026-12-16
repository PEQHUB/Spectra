package renderer.mixin;

import net.minecraft.client.renderer.texture.Stitcher;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(Stitcher.class)
public interface StitcherAccessor {
    // Set before any sprite is registered, so every holder and offset agrees.
    @Mutable
    @Accessor("padding")
    void renderer$setPadding(int padding);
}
