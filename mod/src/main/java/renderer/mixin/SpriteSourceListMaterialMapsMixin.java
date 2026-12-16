package renderer.mixin;

import com.llamalad7.mixinextras.sugar.Local;
import java.util.List;
import java.util.Map;
import net.minecraft.client.renderer.texture.atlas.SpriteSource;
import net.minecraft.client.renderer.texture.atlas.SpriteSourceList;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.ResourceManager;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.VanillaAtlases;

// Once an atlas's sources have listed its sprites: the packs' material maps
// go (renderer.client.VanillaAtlases).
@Mixin(SpriteSourceList.class)
public abstract class SpriteSourceListMaterialMapsMixin {
    @Inject(method = "list", at = @At(value = "INVOKE",
        target = "Lcom/google/common/collect/ImmutableList;builder()Lcom/google/common/collect/ImmutableList$Builder;"))
    private void renderer$dropMaterialMaps(ResourceManager resources,
                                           CallbackInfoReturnable<List<SpriteSource.Loader>> cir,
                                           @Local Map<Identifier, ?> sprites, @Local SpriteSource.Output output) {
        output.removeAll(VanillaAtlases.materialMaps(resources, sprites.keySet()));
    }
}
