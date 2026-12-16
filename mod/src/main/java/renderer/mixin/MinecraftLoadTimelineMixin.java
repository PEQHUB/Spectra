package renderer.mixin;

import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.lifecycle.LoadTimeline;

// The load's timeline: the world's data loaded, then the server ticking and the client
// connecting to it.
@Mixin(Minecraft.class)
public abstract class MinecraftLoadTimelineMixin {
    @Inject(method = "doWorldLoad", at = @At("HEAD"))
    private void renderer$stemLoaded(CallbackInfo ci) {
        LoadTimeline.mark(LoadTimeline.Step.STEM);
    }

    @Inject(method = "doWorldLoad", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/server/network/ServerConnectionListener;startMemoryChannel()Ljava/net/SocketAddress;"))
    private void renderer$serverReady(CallbackInfo ci) {
        LoadTimeline.mark(LoadTimeline.Step.READY);
    }
}
