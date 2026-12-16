package renderer.client.presentation;

import com.mojang.blaze3d.pipeline.PipelineCache;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.pipeline.RenderPassLayout;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

// The FP16 twins of Minecraft's render pass layouts (26.4).
// A layout names its attachments' formats, and RenderPassDescriptor.Builder
// rejects a view of another format as it is added;
// every pass Minecraft opens on the main target names an RGBA8_UNORM layout
// (RenderPassLayouts.COLOR_ONLY, COLOR_DEPTH, OIT), which the HDR main target's
// RGBA16_FLOAT colour does not match. A twin has the same subpasses over the
// same attachments, RGBA16_FLOAT where its layout has RGBA8_UNORM.
// PipelineCache, keyed by pipeline and subpass, compiles a pipeline for a
// twin's subpass as for any other, and the precompiled sets get the twins of
// their keys while HDR is asked for.
public final class HdrLayouts {
    private static final Map<RenderPassLayout, RenderPassLayout> TWINS = new IdentityHashMap<>();

    private HdrLayouts() {
    }

    public static synchronized RenderPassLayout twin(RenderPassLayout layout) {
        return TWINS.computeIfAbsent(layout, HdrLayouts::build);
    }

    private static GpuFormat twinFormat(GpuFormat format) {
        return format == GpuFormat.RGBA8_UNORM ? GpuFormat.RGBA16_FLOAT : format;
    }

    // Each subpass's slots as the layout holds them: attachment indices, an
    // unused slot ATTACHMENT_UNUSED.
    private static RenderPassLayout build(RenderPassLayout layout) {
        var builder = RenderPassLayout.builder(layout.name() + " (FP16)");
        var attachments = new ArrayList<RenderPassLayout.Builder.Attachment>();
        for (GpuFormat format : layout.attachmentFormats()) {
            attachments.add(builder.withAttachment(twinFormat(format)));
        }
        for (RenderPassLayout.Subpass subpass : layout.subpasses()) {
            var twin = builder.withSubpass(subpass.name());
            var inputs = subpass.inputAttachments();
            for (int slot = 0; slot < inputs.size(); ++slot) {
                if (inputs.getByte(slot) != RenderPassLayout.ATTACHMENT_UNUSED) {
                    twin.withInputAttachment(attachments.get(inputs.getByte(slot)), slot);
                }
            }
            var colours = subpass.colorAttachments();
            for (int slot = 0; slot < colours.size(); ++slot) {
                if (colours.getByte(slot) != RenderPassLayout.ATTACHMENT_UNUSED) {
                    twin.withColorAttachment(attachments.get(colours.getByte(slot)), slot);
                }
            }
            if (subpass.depthStencilAttachment() != RenderPassLayout.ATTACHMENT_UNUSED) {
                twin.withDepthAttachment(attachments.get(subpass.depthStencilAttachment()));
            }
        }
        return builder.build();
    }

    // The layout a pass goes on once its next attachment is known: the twin
    // where the view has the twin's format and not the layout's own. Any other
    // view leaves the layout as it is, for Minecraft's check to report.
    public static RenderPassLayout follow(RenderPassLayout layout, int attachment, GpuFormat view) {
        List<GpuFormat> formats = layout.attachmentFormats();
        if (attachment >= formats.size() || view == formats.get(attachment) || view != twinFormat(formats.get(attachment))) {
            return layout;
        }
        return twin(layout);
    }

    // The keys and, for each whose layout has RGBA8_UNORM attachments, the
    // same pipeline for its twin's subpass.
    public static List<PipelineCache.Key> withTwins(List<PipelineCache.Key> keys) {
        var all = new ArrayList<PipelineCache.Key>(keys);
        for (PipelineCache.Key key : keys) {
            RenderPassLayout layout = key.subpass().renderPassLayout();
            if (layout.attachmentFormats().contains(GpuFormat.RGBA8_UNORM)) {
                all.add(new PipelineCache.Key(key.pipeline(), twin(layout).subpass(key.subpass().index())));
            }
        }
        return all;
    }
}
