package renderer.mixin;

import net.minecraft.client.renderer.ShaderManager;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;

@Mixin(ShaderManager.class)
public abstract class ShaderManagerHdrMixin {
    // The reload's pipelines have finished; the new PipelineCache is installed.
    // Preload post effects here, before menu blur or spectator drawing can ask
    // PipelineCache for a previously unseen pipeline.
    @Inject(method = "apply(Lcom/mojang/blaze3d/pipeline/PipelineBuilder;Lnet/minecraft/client/renderer/ShaderManager$PendingResults;)V",
        at = @At("RETURN"))
    private void renderer$prepareOutput(CallbackInfo callback) {
        RendererClient.finishOutputReload((ShaderManager) (Object) this);
    }
}
