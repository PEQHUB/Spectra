package renderer.mixin;

import net.minecraft.client.renderer.texture.SpriteLoader;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.resources.Identifier;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.frame.TextureTicks;

// Counts the block atlas's animation steps (renderer.client.frame.TextureTicks).
@Mixin(TextureAtlas.class)
public abstract class TextureAtlasTicksMixin {
    @Shadow
    public abstract Identifier location();

    // A new atlas starts every animation at its first frame.
    @Inject(method = "upload", at = @At("TAIL"))
    private void renderer$restartTicks(SpriteLoader.Preparations preparations, CallbackInfo ci) {
        if (TextureAtlas.LOCATION_BLOCKS.equals(location())) {
            TextureTicks.restart();
        }
    }

    // TAIL is the return after the animations stepped; the early return of
    // an atlas without a texture steps nothing.
    @Inject(method = "cycleAnimationFrames", at = @At("TAIL"))
    private void renderer$advanceTicks(CallbackInfo ci) {
        if (TextureAtlas.LOCATION_BLOCKS.equals(location())) {
            TextureTicks.advance();
        }
    }
}
