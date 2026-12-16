package renderer.mixin;

import net.minecraft.client.gui.screens.worldselection.WorldOpenFlows;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.lifecycle.LoadTimeline;

// The player's Play, from the world list or a quick play: where a load's timeline starts.
@Mixin(WorldOpenFlows.class)
public abstract class WorldOpenFlowsLoadTimelineMixin {
    @Inject(method = "openWorld", at = @At("HEAD"))
    private void renderer$opened(String levelId, Runnable onCancel, CallbackInfo ci) {
        LoadTimeline.open();
    }
}
