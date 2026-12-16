package renderer.mixin;

import com.mojang.blaze3d.framegraph.FrameGraphBuilder;
import com.mojang.blaze3d.framegraph.FramePass;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.Lighting;
import com.mojang.blaze3d.resource.GraphicsResourceAllocator;
import com.mojang.blaze3d.resource.RenderTargetDescriptor;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import it.unimi.dsi.fastutil.longs.Long2ObjectLinkedOpenHashMap;
import java.util.List;
import java.util.Optional;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.LevelTargetBundle;
import net.minecraft.client.renderer.PostChain;
import net.minecraft.client.renderer.RenderPassLayouts;
import net.minecraft.client.renderer.ShaderManager;
import net.minecraft.client.renderer.SkyRenderer;
import net.minecraft.client.renderer.SubmitNodeCollector;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import net.minecraft.client.renderer.WorldBorderRenderer;
import net.minecraft.client.renderer.gizmos.DrawableGizmoPrimitives;
import net.minecraft.client.renderer.state.level.ParticleGroupRenderState;
import net.minecraft.client.renderer.state.level.QuadParticleRenderState;
import net.minecraft.client.renderer.state.level.TransientBlockRenderState;
import net.minecraft.client.renderer.state.OptionsRenderState;
import net.minecraft.gizmos.SimpleGizmoCollector;
import net.minecraft.resources.Identifier;
import net.minecraft.util.Util;
import org.joml.Vector4f;
import net.minecraft.core.SectionPos;
import net.minecraft.client.renderer.texture.TextureManager;
import net.minecraft.client.resources.model.sprite.AtlasManager;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import org.objectweb.asm.Opcodes;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;
import renderer.client.TransientBlocks;
import renderer.client.VanillaWorldFeatures;
import renderer.client.lifecycle.WorldLoader;

// Host composite (GOAL.md): the path tracer replaces vanilla world
// rendering. The traced image is composited into Minecraft's main target and
// vanilla still draws the hand, GUI and screens on top and presents.
@Mixin(LevelRenderer.class)
public abstract class LevelRendererHostCompositeMixin implements VanillaWorldFeatures {
    @Shadow @Final private GameRenderer gameRenderer;
    @Shadow @Final private LevelRenderState levelRenderState;
    @Shadow @Final private TextureManager textureManager;
    @Shadow @Final private AtlasManager atlasManager;
    @Shadow private SkyRenderer skyRenderer;
    @Shadow @Final private Long2ObjectLinkedOpenHashMap<TransientBlockRenderState> transientBlocks;
    @Shadow @Final private SimpleGizmoCollector renderThreadGizmos;
    @Shadow @Final private WorldBorderRenderer worldBorderRenderer;
    @Shadow @Final private OptionsRenderState optionsRenderState;
    @Shadow @Final private static Identifier ENTITY_OUTLINE_POST_CHAIN_ID;
    @Shadow private boolean currentFrameRendersEntityOutline;
    @Shadow @Final private RenderTarget entityOutlineTarget;
    @Shadow @Final private LevelTargetBundle targets;
    @Shadow @Final private ShaderManager shaderManager;
    @Unique private DrawableGizmoPrimitives renderer$gizmos = new DrawableGizmoPrimitives();
    @Unique private DrawableGizmoPrimitives renderer$gizmosOnTop = new DrawableGizmoPrimitives();

    @Shadow private void submitBlockDestroyAnimation(PoseStack pose, SubmitNodeCollector to, LevelRenderState level) {}

    @Shadow private void submitTransientBlocks(PoseStack pose, SubmitNodeCollector to, LevelRenderState level) {}

    @Shadow private void submitBlockOutline(PoseStack pose, SubmitNodeCollector to, LevelRenderState level) {}

    @Shadow private void executeAlwaysOnTop(FeatureRenderDispatcher.PreparedFrame frame, RenderTarget main, boolean consistentDepthRequired) {}

    // The camera's section when the border was last prepared.
    @Unique private long renderer$borderSection = Long.MIN_VALUE;
    // This frame's render arguments, for the always-on-top pass.
    @Unique private boolean renderer$consistentDepth;
    @Unique private GraphicsResourceAllocator renderer$allocator;

    // At the head of the world render, its first statement: vanilla's world pass is not
    // run, its features are (VanillaOverPass).
    @Inject(
        method = "render(Lcom/mojang/blaze3d/resource/GraphicsResourceAllocator;ZLnet/minecraft/client/renderer/state/level/CameraRenderState;Lcom/mojang/renderpearl/api/buffers/GpuBufferSlice;Z)V",
        at = @At(value = "FIELD", target = "Lcom/mojang/blaze3d/systems/RenderSystem;isRenderingLevel:Z", opcode = Opcodes.PUTSTATIC, ordinal = 0),
        cancellable = true)
    private void renderer$compositeTracedWorld(
        GraphicsResourceAllocator resourceAllocator,
        boolean renderOutline,
        CameraRenderState cameraState,
        GpuBufferSlice fogBuffer,
        boolean consistentDepthRequired,
        CallbackInfo ci) {
        if (!RendererClient.hostCompositeActive()) {
            // Vanilla draws the world; a load the trace held lets go.
            WorldLoader.release(Minecraft.getInstance());
            return;
        }
        // Vanilla creates the sky renderer inside this pass; the frame facts
        // read sky state through it, so keep it alive the same way.
        if (this.levelRenderState.shouldResetSkyRenderer || this.skyRenderer == null) {
            if (this.skyRenderer != null) {
                this.skyRenderer.close();
            }
            this.skyRenderer = new SkyRenderer(this.textureManager, this.atlasManager);
        }
        // State vanilla's world pass sets, for its weather and for the hand and
        // GUI after it; text submitted while it is set sorts as the world's.
        RenderSystem.isRenderingLevel = true;
        RenderSystem.setShaderFog(fogBuffer);
        this.gameRenderer.lighting().setupFor(Lighting.Entry.LEVEL);
        this.renderer$consistentDepth = consistentDepthRequired;
        this.renderer$allocator = resourceAllocator;
        try {
            Runnable sectionsCallback = this.levelRenderState.playerCompiledSectionCallback;
            WorldLoader.hostFrame(Minecraft.getInstance(), sectionsCallback != null);
            if (WorldLoader.tracing()) {
                RendererClient.renderHostWorld(
                    this.gameRenderer.mainRenderTarget(),
                    this.levelRenderState,
                    cameraState,
                    ((LevelRenderer) (Object) this).entityRenderDispatcher(),
                    renderOutline,
                    resourceAllocator);
            } else {
                RendererClient.holdHostWorld(this.gameRenderer.mainRenderTarget());
            }
            // Vanilla section compilation is skipped, so release the level loading
            // screen here, once the world loader lets go of it; native residency
            // streams the world independently.
            if (sectionsCallback != null && WorldLoader.playerSectionReady(Minecraft.getInstance())) {
                sectionsCallback.run();
            }
        } finally {
            this.renderer$allocator = null;
            RenderSystem.isRenderingLevel = false;
        }
        ci.cancel();
    }

    // LevelRenderer.finalizeGizmoCollection, drained as its world pass would have.
    @Override
    public boolean renderer$prepareFeatures(LevelRenderState level, boolean renderOutline) {
        TransientBlocks.retire(this.transientBlocks, Minecraft.getInstance().level);
        this.renderer$gizmos = new DrawableGizmoPrimitives();
        this.renderer$gizmosOnTop = new DrawableGizmoPrimitives();
        long now = Util.getMillis();
        for (SimpleGizmoCollector.GizmoInstance instance : this.renderThreadGizmos.drainGizmos()) {
            instance.gizmo().emit(
                instance.isAlwaysOnTop() ? this.renderer$gizmosOnTop : this.renderer$gizmos, instance.getAlphaMultiplier(now));
        }
        return !this.renderer$gizmos.isEmpty()
            || !this.renderer$gizmosOnTop.isEmpty()
            || !level.blockBreakingRenderStates.isEmpty()
            || !this.transientBlocks.isEmpty()
            || (renderOutline && level.blockOutlineRenderState != null)
            || level.worldBorderRenderState.alpha > 0.0
            || renderer$otherParticles(level);
    }

    @Unique
    private static boolean renderer$otherParticles(LevelRenderState level) {
        for (ParticleGroupRenderState group : level.particlesRenderState.particles) {
            if (!(group instanceof QuadParticleRenderState)) {
                return true;
            }
        }
        return false;
    }

    // As submitFeatures, but for what the trace draws: entities, block entities and
    // particle quads.
    @Override
    public void renderer$submitFeatures(PoseStack pose, SubmitNodeCollector to, LevelRenderState level, boolean renderOutline) {
        submitBlockDestroyAnimation(pose, to, level);
        submitTransientBlocks(pose, to, level);
        for (ParticleGroupRenderState group : level.particlesRenderState.particles) {
            if (!(group instanceof QuadParticleRenderState)) {
                group.submit(to, level.cameraRenderState);
            }
        }
        if (renderOutline) {
            submitBlockOutline(pose, to, level);
        }
        this.renderer$gizmos.submit(to, level.cameraRenderState, false);
        this.renderer$gizmosOnTop.submit(to, level.cameraRenderState, true);
    }

    // LevelRenderer.executeAlwaysOnTop, in its own pass after the rest, with its depth
    // cleared as vanilla's is: the gizmos that show through the world.
    @Override
    public void renderer$drawAlwaysOnTop(FeatureRenderDispatcher.PreparedFrame frame, RenderTarget main) {
        if (this.renderer$gizmosOnTop.isEmpty()) {
            return;
        }
        if (!this.renderer$consistentDepth || this.renderer$allocator == null) {
            executeAlwaysOnTop(frame, main, false);
            return;
        }
        // The depth vanilla's render keeps consistent: drawn into a depth of their
        // own, which vanilla's pass then integrates into the main one.
        FrameGraphBuilder graph = new FrameGraphBuilder();
        this.targets.main = graph.importExternal("main", main);
        this.targets.alwaysOnTopDepth = graph.createInternal("always_on_top_depth",
            new RenderTargetDescriptor(main.width, main.height, null, RenderTargetDescriptor.TextureProperties.DEFAULT_DEPTH));
        FramePass pass = graph.addPass("always_on_top");
        this.targets.main = pass.readsAndWrites(this.targets.main);
        this.targets.alwaysOnTopDepth = pass.readsAndWrites(this.targets.alwaysOnTopDepth);
        pass.executes(() -> executeAlwaysOnTop(frame, main, true));
        try {
            graph.execute(this.renderer$allocator);
        } finally {
            this.targets.clear();
        }
    }

    // A frame that draws none of the world's features: its gizmos go as vanilla's
    // would, and no outline from an earlier frame is shown with it.
    @Override
    public void renderer$dropFeatures() {
        this.renderThreadGizmos.drainGizmos();
        this.renderer$gizmos = new DrawableGizmoPrimitives();
        this.renderer$gizmosOnTop = new DrawableGizmoPrimitives();
        this.currentFrameRendersEntityOutline = false;
    }

    @Override
    public void renderer$prepareBorder(LevelRenderState level, CameraRenderState camera) {
        // LevelRenderer.repositionCamera, which the cancelled render skips: the
        // border's mesh, clipped to the render distance around the camera, is
        // rebuilt when the camera enters another section.
        long section = SectionPos.of(camera.pos).asLong();
        if (section != this.renderer$borderSection) {
            this.renderer$borderSection = section;
            this.worldBorderRenderer.invalidate();
        }
        this.worldBorderRenderer.prepare(
            level.worldBorderRenderState, camera.pos, this.optionsRenderState.renderDistance * 16, camera.depthFar);
    }

    @Override
    public void renderer$renderBorder(LevelRenderState level, CameraRenderState camera, RenderPass pass) {
        this.worldBorderRenderer.render(
            level.worldBorderRenderState, pass, camera.pos, this.optionsRenderState.renderDistance * 16, null);
    }

    @Override
    public void renderer$drawOutlines(List<SubmitNodeStorage> storages, boolean shown, GraphicsResourceAllocator allocator) {
        this.currentFrameRendersEntityOutline = false;
        boolean drawn = false;
        for (SubmitNodeStorage storage : storages) {
            try (FeatureRenderDispatcher.PreparedFrame frame = this.gameRenderer.featureRenderDispatcher().prepareFrame(storage)) {
                if (shown && frame.hasAnyOutline()) {
                    try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(
                        () -> "Outline", RenderPassLayouts.COLOR_ONLY, this.entityOutlineTarget.getColorTextureView(),
                        drawn ? Optional.empty() : Optional.of(new Vector4f(0.0f, 0.0f, 0.0f, 0.0f)))) {
                        RenderSystem.bindDefaultUniforms(pass);
                        frame.executeOutline(pass);
                    }
                    drawn = true;
                }
            }
        }
        PostChain chain = drawn ? this.shaderManager.getPostChain(ENTITY_OUTLINE_POST_CHAIN_ID, LevelTargetBundle.OUTLINE_TARGETS) : null;
        if (chain == null) {
            return;
        }
        RenderTarget main = this.gameRenderer.mainRenderTarget();
        FrameGraphBuilder graph = new FrameGraphBuilder();
        this.targets.main = graph.importExternal("main", main);
        this.targets.entityOutline = graph.importExternal("entity_outline", this.entityOutlineTarget);
        chain.addToFrame(graph, main.width, main.height, this.targets);
        graph.execute(allocator);
        this.targets.clear();
        this.currentFrameRendersEntityOutline = true;
    }
}
