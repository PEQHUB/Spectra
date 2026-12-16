package renderer.mixin;

import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.extract.LevelExtractor;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.RendererClient;

// Vanilla takes a world's icon once its own sections are compiled and drawn,
// none of which are while the trace draws the world: then the icon waits for
// the traced world, whole, instead (RendererClient.tracedWorldWhole).
@Mixin(GameRenderer.class)
public abstract class GameRendererWorldIconMixin {
    @Redirect(method = "takeAutoScreenshot", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/renderer/extract/LevelExtractor;countRenderedSections()I"))
    private int renderer$renderedSections(LevelExtractor extractor) {
        if (!RendererClient.hostCompositeActive()) {
            return extractor.countRenderedSections();
        }
        return RendererClient.tracedWorldWhole() ? Integer.MAX_VALUE : 0;
    }

    @Redirect(method = "takeAutoScreenshot", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/renderer/LevelRenderer;hasRenderedAllSections()Z"))
    private boolean renderer$allSectionsRendered(LevelRenderer renderer) {
        return RendererClient.hostCompositeActive() ? RendererClient.tracedWorldWhole() : renderer.hasRenderedAllSections();
    }
}
