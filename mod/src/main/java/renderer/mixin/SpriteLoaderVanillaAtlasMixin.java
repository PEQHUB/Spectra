package renderer.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import java.util.Set;
import net.minecraft.client.renderer.texture.SpriteLoader;
import net.minecraft.client.renderer.texture.Stitcher;
import net.minecraft.client.renderer.texture.atlas.SpriteResourceLoader;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.metadata.MetadataSectionType;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import renderer.client.VanillaAtlases;

// The block and item atlases, while Spectra draws the world: sprites capped as
// they load, stitched with no padding between them (renderer.client.VanillaAtlases).
@Mixin(SpriteLoader.class)
public abstract class SpriteLoaderVanillaAtlasMixin {
    @Shadow @Final private Identifier location;

    @WrapOperation(method = "loadAndStitch", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/renderer/texture/atlas/SpriteResourceLoader;create(Ljava/util/Set;)Lnet/minecraft/client/renderer/texture/atlas/SpriteResourceLoader;"))
    private SpriteResourceLoader renderer$capSprites(Set<MetadataSectionType<?>> types,
                                                     Operation<SpriteResourceLoader> original) {
        SpriteResourceLoader vanilla = original.call(types);
        return VanillaAtlases.capped(location) ? VanillaAtlases.capping(vanilla, types) : vanilla;
    }

    @WrapOperation(method = "stitch", at = @At(value = "NEW",
        target = "net/minecraft/client/renderer/texture/Stitcher"))
    private Stitcher<?> renderer$noPadding(int maxWidth, int maxHeight, int mipLevel, int anisotropyBit,
                                           Operation<Stitcher<?>> original) {
        Stitcher<?> stitcher = original.call(maxWidth, maxHeight, mipLevel, anisotropyBit);
        if (VanillaAtlases.capped(location)) {
            ((StitcherAccessor) stitcher).renderer$setPadding(0);
        }
        return stitcher;
    }
}
