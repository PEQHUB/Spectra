package renderer.mixin;

import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.api.pipeline.RenderPassLayout;
import java.util.List;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.presentation.HdrLayouts;

@Mixin(RenderPassDescriptor.Builder.class)
public abstract class RenderPassDescriptorBuilderHdrMixin {
    @Shadow @Final @Mutable private RenderPassLayout layout;
    @Shadow @Final private List<RenderPassDescriptor.Attachment> attachments;

    // Every pass, CommandEncoder's defaults included, adds its attachments
    // through here, and this checks each against the layout: a view on the HDR
    // main target moves the pass to its layout's FP16 twin first (HdrLayouts).
    @Inject(method = "withAttachment(Lcom/mojang/renderpearl/api/commands/RenderPassDescriptor$Attachment;)V",
        at = @At("HEAD"))
    private void renderer$followHdr(RenderPassDescriptor.Attachment attachment, CallbackInfo callback) {
        layout = HdrLayouts.follow(layout, attachments.size(), attachment.textureView().texture().getFormat());
    }
}
