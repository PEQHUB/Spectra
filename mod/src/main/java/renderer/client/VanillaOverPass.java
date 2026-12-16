package renderer.client;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.resource.GraphicsResourceAllocator;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import java.util.List;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.RenderPassLayouts;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import org.joml.Matrix4f;
import org.joml.Matrix4fStack;
import renderer.client.entity.EntityFrameExport;

/**
 * What vanilla draws that is no surface to trace, drawn by vanilla's own renderers into the main
 * target as its world pass would, in the depth of what the trace shows (native composite,
 * shaders/weather_depth.hlsl): name tags and text, leads, flames, the breaking overlay, the selection
 * outline, debug gizmos, the world border, beams and portals, and what entities draw with a texture
 * the trace has no file for. Rain, snow and lightning are Spectra's own
 * (native shaders/world_rt_weather.glsl and frame/world_rt_lightning.h).
 */
public final class VanillaOverPass {
    private static final SubmitNodeStorage WORLD = new SubmitNodeStorage();
    private static final PoseStack POSE = new PoseStack();
    private static long frames;
    private static long skipped;
    private static boolean failureLogged;

    private VanillaOverPass() {}

    /** Whether the frame has anything to draw over the trace; asked before its trace is recorded. */
    public static boolean wanted(LevelRenderState level, boolean renderOutline) {
        boolean features = ((VanillaWorldFeatures) Minecraft.getInstance().levelRenderer).renderer$prepareFeatures(level, renderOutline);
        return features || EntityFrameExport.hasVanillaSubmits();
    }

    /** Minecraft's depth at a distance d along the view is a + b / d, for the camera's projection. */
    public static float depthA(CameraRenderState camera) {
        return -new Matrix4f(camera.projectionMatrix).m22();
    }

    public static float depthB(CameraRenderState camera) {
        return new Matrix4f(camera.projectionMatrix).m32();
    }

    /** A frame that shows no world (held, or its output mode unusable): none of this is in it. Never throws. */
    public static void drop() {
        try {
            ((VanillaWorldFeatures) Minecraft.getInstance().levelRenderer).renderer$dropFeatures();
        } catch (Throwable failure) {
            logFailure(failure);
        }
        discardSubmits();
    }

    /** A frame the composite gave no depth: all this is left out of it and counted. */
    public static void skip() {
        skipped++;
        discardSubmits();
    }

    private static void discardSubmits() {
        Minecraft client = Minecraft.getInstance();
        for (SubmitNodeStorage storage : EntityFrameExport.takeVanillaSubmits()) {
            try (FeatureRenderDispatcher.PreparedFrame dropped = client.gameRenderer.featureRenderDispatcher().prepareFrame(storage)) {
                // Prepared to be emptied.
            } catch (Throwable failure) {
                logFailure(failure);
            }
        }
    }

    /** Never throws: LevelRenderer.render calls it. A failure leaves the frame without these. */
    public static void render(RenderTarget target, LevelRenderState level, CameraRenderState camera,
                              boolean renderOutline) {
        Matrix4fStack view = RenderSystem.getModelViewStack();
        view.pushMatrix();
        view.mul(camera.viewRotationMatrix);
        try {
            Minecraft client = Minecraft.getInstance();
            FeatureRenderDispatcher dispatcher = client.gameRenderer.featureRenderDispatcher();
            VanillaWorldFeatures features = (VanillaWorldFeatures) client.levelRenderer;
            features.renderer$prepareBorder(level, camera);
            RenderSystem.resizeAllAutoStorageIndexBuffers();
            List<SubmitNodeStorage> lanes = EntityFrameExport.takeVanillaSubmits();
            for (SubmitNodeStorage storage : lanes) {
                try (FeatureRenderDispatcher.PreparedFrame frame = dispatcher.prepareFrame(storage);
                     RenderPass pass = open(target)) {
                    RenderSystem.bindDefaultUniforms(pass);
                    FeatureRenderDispatcher.renderAllFeatures(pass, frame);
                }
            }
            features.renderer$submitFeatures(POSE, WORLD, level, renderOutline);
            try (FeatureRenderDispatcher.PreparedFrame frame = dispatcher.prepareFrame(WORLD)) {
                // FeatureRenderDispatcher.renderAllFeatures but the always-on-top
                // phase, which vanilla draws in a pass of its own, last.
                try (RenderPass pass = open(target)) {
                    RenderSystem.bindDefaultUniforms(pass);
                    frame.executeSolid(pass);
                    frame.executeTranslucent(pass);
                    frame.executeTranslucentAfterTerrain(pass);
                    frame.executeSeeThrough(pass);
                    features.renderer$renderBorder(level, camera, pass);
                }
                features.renderer$drawAlwaysOnTop(frame, target);
            }
            frames++;
        } catch (Throwable failure) {
            skipped++;
            logFailure(failure);
        } finally {
            view.popMatrix();
        }
    }

    /** What glows: no depth, as outlines show through what stands before them. Never throws. */
    public static void renderOutlines(LevelRenderState level, CameraRenderState camera, GraphicsResourceAllocator allocator) {
        Matrix4fStack view = RenderSystem.getModelViewStack();
        view.pushMatrix();
        view.mul(camera.viewRotationMatrix);
        try {
            ((VanillaWorldFeatures) Minecraft.getInstance().levelRenderer).renderer$drawOutlines(
                EntityFrameExport.takeOutlineSubmits(), level.shouldShowEntityOutlines, allocator);
        } catch (Throwable failure) {
            logFailure(failure);
        } finally {
            view.popMatrix();
        }
    }

    private static RenderPass open(RenderTarget target) {
        return RenderSystem.getDevice().createCommandEncoder().createRenderPass(
            () -> "Spectra vanilla over the trace", RenderPassLayouts.COLOR_DEPTH, target.getColorTextureView(),
            new GpuTextureView[] {target.getDepthTextureView()});
    }

    private static void logFailure(Throwable failure) {
        if (!failureLogged) {
            failureLogged = true;
            RendererClient.LOGGER.error("Vanilla's own draws could not be made over the trace; such frames show none", failure);
        }
    }
}
