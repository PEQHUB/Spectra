package renderer.mixin;

import com.mojang.blaze3d.platform.SDLEventHandler;
import com.mojang.blaze3d.systems.RenderSystem;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.FramerateLimiter;
import net.minecraft.client.Minecraft;
import net.minecraft.util.profiling.Profiler;
import net.minecraft.util.profiling.ProfilerFiller;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;
import renderer.client.presentation.FrameClock;
import renderer.client.presentation.FramePacing;

// Minecraft's frame as one loop, for the lowest latency at an even pace:
// - it opens at the top of the loop, before Minecraft pumps its messages;
// - its packets and the ticks due by its input run while the GPU still draws
//   the previous frame (DeltaTrackerNanosMixin);
// - then it waits its turn (the just-in-time pacer's sleep with Reflex's
//   low latency, else the frame-latency wait), which absorbs whatever the
//   ticks took;
// - and polls input again, so the mouse turns the camera by everything that
//   moved until then, and the frame's game time is that instant. The mouse
//   and the frame's rendering follow directly.
// Reflex's limiter replaces Minecraft's when it runs. Without Spectra's
// renderer (RendererClient.rendererRuns) the frame is vanilla's: one poll,
// vanilla's clock and its limiter.
@Mixin(Minecraft.class)
public abstract class MinecraftFramePacingMixin {
    @Shadow @Final private SDLEventHandler sdlEventHandler;
    @Shadow @Final private DeltaTracker.Timer deltaTracker;

    @Inject(method = "run", at = @At(value = "INVOKE",
        target = "Lcom/mojang/blaze3d/systems/RenderSystem;pollEvents(Lcom/mojang/blaze3d/platform/SDLEventHandler;)V"))
    private void renderer$openFrame(CallbackInfo ci) {
        FramePacing.openFrame();
    }

    // runTick's "Render" section, after the packets and the ticks.
    @Inject(method = "runTick(Z)V", at = @At(value = "INVOKE",
        target = "Lcom/mojang/blaze3d/platform/Window;setErrorSection(Ljava/lang/String;)V", ordinal = 1))
    private void renderer$beginFrame(boolean advanceGameTime, CallbackInfo ci) {
        ProfilerFiller profiler = Profiler.get();
        profiler.push("radser2Pacing");
        FramePacing.beginFrame((Minecraft) (Object) this, (FrameClock) deltaTracker);
        if (RendererClient.rendererRuns()) {
            profiler.popPush("radser2Input");
            RenderSystem.pollEvents(sdlEventHandler);
            FramePacing.inputPolled();
            ((FrameClock) deltaTracker).renderer$inputSampled();
        }
        profiler.pop();
    }

    @Redirect(method = "renderFrame", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/FramerateLimiter;limitDisplayFPS(I)V"))
    private void renderer$limitFrames(int fps) {
        if (!FramePacing.reflexLimits()) FramerateLimiter.limitDisplayFPS(fps);
    }
}
