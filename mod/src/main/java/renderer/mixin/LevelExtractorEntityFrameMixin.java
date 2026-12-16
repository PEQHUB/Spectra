package renderer.mixin;

import net.minecraft.client.Camera;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.client.renderer.extract.LevelExtractor;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.Entity;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;
import renderer.client.entity.EntityFrameExport;

// While the path tracer draws the world, vanilla still extracts the entities
// it traces, but by range alone: an entity behind the camera casts shadows and
// shows in reflections, and vanilla's own section visibility is not computed.
@Mixin(LevelExtractor.class)
public abstract class LevelExtractorEntityFrameMixin {
    @Shadow private ClientLevel level;
    @Shadow @Final private LevelRenderer levelRenderer;

    // Vanilla finds them through its compiled sections, of which there are none.
    @Inject(method = "extractVisibleBlockEntities", at = @At("TAIL"))
    private void renderer$extractBlockEntitiesInRange(
        Camera camera, float partialTick, LevelRenderState levelRenderState, CallbackInfo ci) {
        if (RendererClient.hostCompositeActive()) {
            EntityFrameExport.extractBlockEntities(
                this.level, this.levelRenderer.blockEntityRenderDispatcher(), camera, partialTick, levelRenderState);
        }
    }

    @Inject(method = "extractVisibleEntities", at = @At("HEAD"))
    private void renderer$beginEntityExtraction(CallbackInfo ci) {
        EntityFrameExport.beginExtraction();
    }

    @Redirect(
        method = "extractVisibleEntities",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/renderer/extract/LevelExtractor;isEntityVisible(Lnet/minecraft/world/entity/Entity;Lnet/minecraft/client/renderer/culling/Frustum;DDDFJ)Z"))
    private boolean renderer$extractEntitiesInRange(
        LevelExtractor extractor,
        Entity entity,
        Frustum frustum,
        double cameraX,
        double cameraY,
        double cameraZ,
        float partialTick,
        long fadeMillis) {
        if (!RendererClient.hostCompositeActive()) {
            return extractor.isEntityVisible(entity, frustum, cameraX, cameraY, cameraZ, partialTick, fadeMillis);
        }
        boolean visible = extractor.isEntityVisible(
            entity, EntityFrameExport.UNBOUNDED_FRUSTUM, cameraX, cameraY, cameraZ, partialTick, fadeMillis);
        EntityFrameExport.countExtraction(visible, visible || entity.shouldRender(cameraX, cameraY, cameraZ));
        return visible;
    }

    @Redirect(
        method = "isEntityVisible",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/renderer/LevelRenderer;isSectionCompiledAndVisible(Lnet/minecraft/core/BlockPos;J)Z"))
    private boolean renderer$sectionsAreTraced(LevelRenderer renderer, BlockPos pos, long fadeMillis) {
        return RendererClient.hostCompositeActive() || renderer.isSectionCompiledAndVisible(pos, fadeMillis);
    }
}
