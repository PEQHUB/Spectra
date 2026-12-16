package renderer.mixin;

import com.mojang.blaze3d.pipeline.PipelineCache;
import java.util.stream.Stream;
import net.minecraft.client.renderer.ShaderManager;
import net.minecraft.client.renderer.pipeline.RenderPipelines;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.RendererClient;
import renderer.client.presentation.HdrLayouts;

@Mixin(RenderPipelines.class)
public abstract class RenderPipelinesHdrMixin {
    // ShaderManager.reload collects these into one list, which it compiles off
    // the render thread; while HDR is asked for they include each pipeline for
    // its layout's FP16 twin too, so drawing on the HDR main target never
    // compiles one.
    @Inject(method = "staticPipelinesToPrecompile()Ljava/util/stream/Stream;", at = @At("RETURN"), cancellable = true)
    private static void renderer$staticTwins(CallbackInfoReturnable<Stream<PipelineCache.Key>> callback) {
        if (RendererClient.prepareHdr()) {
            callback.setReturnValue(HdrLayouts.withTwins(callback.getReturnValue().toList()).stream());
        }
    }

    @Inject(method = "dynamicPipelinesToPrecompile(Lnet/minecraft/client/renderer/ShaderManager$PipelineCompilationContext;)Ljava/util/stream/Stream;",
        at = @At("RETURN"), cancellable = true)
    private static void renderer$dynamicTwins(ShaderManager.PipelineCompilationContext context,
            CallbackInfoReturnable<Stream<PipelineCache.Key>> callback) {
        if (RendererClient.prepareHdr()) {
            callback.setReturnValue(HdrLayouts.withTwins(callback.getReturnValue().toList()).stream());
        }
    }
}
