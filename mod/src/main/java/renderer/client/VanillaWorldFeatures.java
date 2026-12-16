package renderer.client;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.resource.GraphicsResourceAllocator;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.renderpearl.api.commands.RenderPass;
import java.util.List;
import net.minecraft.client.renderer.SubmitNodeCollector;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;

// LevelRenderer's own world features, which its world pass would have submitted
// and drawn (LevelRendererHostCompositeMixin), for renderer.client.VanillaOverPass.
public interface VanillaWorldFeatures {
    // Collects the frame's gizmos; true if there is anything to draw.
    boolean renderer$prepareFeatures(LevelRenderState level, boolean renderOutline);

    void renderer$submitFeatures(PoseStack pose, SubmitNodeCollector to, LevelRenderState level, boolean renderOutline);

    // The gizmos that show through the world, after the rest, as vanilla's own pass.
    void renderer$drawAlwaysOnTop(FeatureRenderDispatcher.PreparedFrame frame, RenderTarget main);

    // A frame without the world's features: its gizmos and outline go.
    void renderer$dropFeatures();

    void renderer$prepareBorder(LevelRenderState level, CameraRenderState camera);

    void renderer$renderBorder(LevelRenderState level, CameraRenderState camera, RenderPass pass);

    // What glows, through vanilla's outline target and chain, for blitEntityOutline.
    void renderer$drawOutlines(List<SubmitNodeStorage> storages, boolean shown, GraphicsResourceAllocator allocator);
}
