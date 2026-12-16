package renderer.mixin;

import net.minecraft.client.multiplayer.LevelLoadTracker;
import net.minecraft.server.level.progress.LevelLoadListener;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.lifecycle.LoadTimeline;
import renderer.client.lifecycle.WorldLoader;

// The level is not ready while the world loader holds its screen, whatever
// vanilla's own wait says: past its 30 seconds a new world may still be generating.
// The server's stages and the client's level mark the load's timeline.
@Mixin(LevelLoadTracker.class)
public abstract class LevelLoadTrackerWorldLoaderMixin {
    @Inject(method = "startClientLoad", at = @At("HEAD"))
    private void renderer$newLevel(CallbackInfo ci) {
        WorldLoader.playerPositionKnown(false);
        LoadTimeline.mark(LoadTimeline.Step.LOGIN);
    }

    @Inject(method = "loadingPacketsReceived", at = @At("HEAD"))
    private void renderer$positionCame(CallbackInfo ci) {
        WorldLoader.playerPositionKnown(true);
        LoadTimeline.mark(LoadTimeline.Step.POSITION);
    }

    @Inject(method = "start", at = @At("HEAD"))
    private void renderer$serverStageBegun(LevelLoadListener.Stage stage, int totalChunks, CallbackInfo ci) {
        LoadTimeline.serverStage(stage, false);
    }

    @Inject(method = "finish", at = @At("HEAD"))
    private void renderer$serverStageDone(LevelLoadListener.Stage stage, CallbackInfo ci) {
        LoadTimeline.serverStage(stage, true);
    }

    @Inject(method = "isLevelReady", at = @At("HEAD"), cancellable = true)
    private void renderer$heldByTheLoader(CallbackInfoReturnable<Boolean> ready) {
        if (WorldLoader.holding()) {
            ready.setReturnValue(false);
        }
    }
}
