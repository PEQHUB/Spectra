package renderer.client.entity;

import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.renderpearl.api.pipeline.BlendFunction;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.CompareOp;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.PrimitiveTopology;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import net.minecraft.client.renderer.BindGroupLayouts;
import net.minecraft.client.renderer.pipeline.RenderPipelines;
import net.minecraft.client.renderer.rendertype.LayeringTransform;
import net.minecraft.client.renderer.rendertype.RenderSetup;
import net.minecraft.client.renderer.rendertype.RenderType;
import net.minecraft.resources.Identifier;
import renderer.mixin.RenderSetupStateAccessor;
import renderer.mixin.RenderTypeStateAccessor;
import renderer.mixin.TextureBindingAccessor;

/**
 * Vanilla's enchantment glint without the surface it lies on, which the trace draws: its term alone,
 * added to the traced image with vanilla's texture and scroll, where the surface's own texture is not
 * cut out and the trace shows nothing nearer (radser2:core/glint_over). So it is as crisp as vanilla's
 * and moves as vanilla's does, which traced into the frame Ray Reconstruction would smear.
 */
final class GlintOver {
    // The surface is the trace's, whose depth holds it at the render's resolution, jittered: the term
    // stands before it by what a pixel's slope can differ, and the layering's fraction of its distance.
    private static final DepthStencilState IN_TRACE_DEPTH =
        new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, false, 4.0F, 10.0F);
    private static final RenderPipeline PIPELINE = RenderPipeline.builder(RenderPipelines.GLOBALS_SNIPPET, RenderPipelines.GLINT_SNIPPET)
        .withLocation(Identifier.fromNamespaceAndPath("radser2", "pipeline/glint_over"))
        .withBindGroupLayout(BindGroupLayouts.PROJECTION)
        .withBindGroupLayout(BindGroupLayouts.DYNAMIC_TRANSFORMS)
        .withBindGroupLayout(BindGroupLayouts.FOG)
        .withVertexShader("core/entity")
        .withFragmentShader(Identifier.fromNamespaceAndPath("radser2", "core/glint_over"))
        .withBindGroupLayout(BindGroupLayouts.SAMPLER0)
        .withVertexBinding(0, DefaultVertexFormat.ENTITY)
        .withPrimitiveTopology(PrimitiveTopology.QUADS)
        .withShaderDefine("ALPHA_CUTOUT", 0.1F)
        .withShaderDefine("NO_CARDINAL_LIGHTING")
        .withShaderDefine("NO_OVERLAY")
        .withShaderDefine("EMISSIVE")
        .withColorTargetState(new ColorTargetState(BlendFunction.ADDITIVE))
        .withDepthStencilState(IN_TRACE_DEPTH)
        .build();
    private static final Map<RenderType, RenderType> TYPES = new ConcurrentHashMap<>();

    private GlintOver() {}

    /** The term of a draw with a glint, or of a glint draw of its own (a shield's pattern, an armour's trim). */
    static RenderType of(RenderType draw) {
        return TYPES.computeIfAbsent(draw, GlintOver::make);
    }

    private static RenderType make(RenderType draw) {
        RenderSetupStateAccessor setup =
            (RenderSetupStateAccessor) (Object) ((RenderTypeStateAccessor) (Object) draw).renderer$state();
        Object surface = setup.renderer$textures().get("Sampler0");
        Object glint = setup.renderer$textures().get("GlintSampler");
        Identifier surfaceTexture = ((TextureBindingAccessor) surface).renderer$location();
        return RenderTypeStateAccessor.renderer$create("radser2_glint_over", RenderSetup.nonOitBuilder(PIPELINE)
            .withTexture("Sampler0", surfaceTexture)
            .withTexture("GlintSampler", glint == null ? surfaceTexture : ((TextureBindingAccessor) glint).renderer$location())
            .setTextureTransform(setup.renderer$textureTransform())
            .setLayeringTransform(LayeringTransform.VIEW_OFFSET_Z_LAYERING)
            .createRenderSetup());
    }
}
