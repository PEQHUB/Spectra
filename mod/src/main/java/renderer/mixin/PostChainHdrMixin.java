package renderer.mixin;

import com.mojang.blaze3d.framegraph.FrameGraphBuilder;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.resource.RenderTargetDescriptor;
import com.mojang.renderpearl.api.GpuFormat;
import java.util.Map;
import java.util.Set;
import net.minecraft.client.renderer.PostChain;
import net.minecraft.resources.Identifier;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(PostChain.class)
public abstract class PostChainHdrMixin {
    @Shadow @Final private Set<Identifier> externalTargets;
    @Shadow @Final private Map<Identifier, RenderTarget> persistentTargets;

    @Redirect(method = "addToFrame(Lcom/mojang/blaze3d/framegraph/FrameGraphBuilder;IILnet/minecraft/client/renderer/PostChain$TargetBundle;)V",
        at = @At(value = "FIELD", target = "Lcom/mojang/renderpearl/api/GpuFormat;RGBA8_UNORM:Lcom/mojang/renderpearl/api/GpuFormat;"))
    private GpuFormat renderer$followMain(FrameGraphBuilder graph, int width, int height, PostChain.TargetBundle targets) {
        if (!externalTargets.contains(PostChain.MAIN_TARGET_ID)) return GpuFormat.RGBA8_UNORM;
        var main = targets.get(PostChain.MAIN_TARGET_ID);
        // Main is imported before addToFrame, so its external resource is available.
        if (main == null || main.get().getColorTexture() == null) return GpuFormat.RGBA8_UNORM;
        return main.get().getColorTexture().getFormat();
    }

    // Vanilla checks only width/height; a persistent SDR target must not clip a
    // newly FP16 chain (nor remain FP16 after falling back on resource reload).
    @Inject(method = "getOrCreatePersistentTarget(Lnet/minecraft/resources/Identifier;Lcom/mojang/blaze3d/resource/RenderTargetDescriptor;)Lcom/mojang/blaze3d/pipeline/RenderTarget;",
        at = @At("HEAD"))
    private void renderer$discardWrongFormat(Identifier id, RenderTargetDescriptor descriptor,
            CallbackInfoReturnable<RenderTarget> callback) {
        RenderTarget old = persistentTargets.get(id);
        if (old != null && old.getColorTexture() != null && descriptor.color() != null
                && old.getColorTexture().getFormat() != descriptor.color().format()) {
            persistentTargets.remove(id);
            old.destroyBuffers();
        }
    }
}
