package renderer.mixin;

import it.unimi.dsi.fastutil.floats.FloatUnaryOperator;
import net.minecraft.client.DeltaTracker;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.RendererClient;
import renderer.client.presentation.FrameClock;

// Minecraft advances game time each frame by whole milliseconds
// (Util.getMillis): at ~180 fps a frame is 5 or 6 ms, so entities and the
// camera's interpolation moved up to 20% further on one frame than the next.
// The frame's step now comes from System.nanoTime(); the tick count, the
// residual and lastMs for the paused path are as vanilla's.
//
// A frame's game time is the instant it polls its input, after its packets,
// its ticks and its pacing wait (MinecraftFramePacingMixin), so what it
// shows moves with the display. advanceGameTime runs at the top of the loop
// and reads the clock that much ahead, by the lead recent frames had, so the
// ticks due by the input run before the wait instead of between the input
// and the rendering. Once the input is polled the clock is set to that
// instant; a lead misjudged across a tick's edge leaves the partial tick just
// outside [0, 1], and the frame shows that edge.
//
// Without Spectra's renderer (RendererClient.rendererRuns) the clock is
// vanilla's, in whole milliseconds from the lastMs kept here.
@Mixin(DeltaTracker.Timer.class)
public abstract class DeltaTrackerNanosMixin implements FrameClock {
    // A frame's lead counts up to this: a stall is not a lead to plan by.
    @Unique private static final long renderer$MAX_LEAD_NANOS = 20_000_000L;
    @Shadow private float deltaTicks;
    @Shadow private float deltaTickResidual;
    @Shadow private long lastMs;
    @Shadow @Final private float msPerTick;
    @Shadow @Final private FloatUnaryOperator targetMsptProvider;
    @Unique private long renderer$lastNanos;
    // When this frame's advanceGameTime read the clock; 0 once it polled input.
    @Unique private long renderer$advancedNanos;
    // From advanceGameTime to the input, averaged over the last frames.
    @Unique private long renderer$leadNanos;
    // From one frame's input to the next, averaged over the last frames.
    @Unique private long renderer$periodNanos;
    @Unique private long renderer$inputNanos;
    @Unique private int renderer$ticks;
    // The tick length the frame's advance divided by, which its correction
    // keeps: a tick-rate packet between the two must not mix them.
    @Unique private float renderer$msPerTick;

    @Inject(method = "advanceGameTime(J)I", at = @At("HEAD"), cancellable = true)
    private void renderer$advanceByNanos(long timeMillis, CallbackInfoReturnable<Integer> callback) {
        if (!RendererClient.rendererRuns()) {
            return;
        }
        long now = System.nanoTime();
        long frameNanos = Math.max(now + renderer$leadNanos, renderer$lastNanos);
        float elapsedMillis = renderer$lastNanos == 0L
            ? (float) (timeMillis - lastMs)
            : (frameNanos - renderer$lastNanos) / 1_000_000.0f;
        renderer$lastNanos = frameNanos;
        renderer$advancedNanos = now;
        renderer$msPerTick = targetMsptProvider.apply(msPerTick);
        deltaTicks = elapsedMillis / renderer$msPerTick;
        lastMs = timeMillis;
        deltaTickResidual += deltaTicks;
        int ticks = (int) deltaTickResidual;
        deltaTickResidual -= ticks;
        renderer$ticks = ticks;
        callback.setReturnValue(ticks);
    }

    @Override
    public void renderer$inputSampled() {
        renderer$ticks = 0;
        if (renderer$advancedNanos == 0L) return;
        long now = System.nanoTime();
        long lead = Math.clamp(now - renderer$advancedNanos, 0L, renderer$MAX_LEAD_NANOS);
        renderer$leadNanos += (lead - renderer$leadNanos) / 8;
        renderer$advancedNanos = 0L;
        float correction = (now - renderer$lastNanos) / 1_000_000.0f / renderer$msPerTick;
        renderer$lastNanos = now;
        deltaTicks += correction;
        deltaTickResidual += correction;
        if (renderer$inputNanos != 0L) {
            long period = Math.clamp(now - renderer$inputNanos, 0L, renderer$MAX_LEAD_NANOS * 2);
            renderer$periodNanos += (period - renderer$periodNanos) / 8;
        }
        renderer$inputNanos = now;
    }

    @Override
    public int renderer$ticksThisFrame() {
        return renderer$ticks;
    }

    // A tick is due by the next frame's input when the residual, now read
    // at this frame's input, reaches 1 within a frame and a millisecond.
    @Override
    public int renderer$ticksNextFrame() {
        float ahead = (renderer$periodNanos + 1_000_000L) / 1_000_000.0f / targetMsptProvider.apply(msPerTick);
        return Math.max(0, (int) (deltaTickResidual + ahead));
    }

    @Inject(method = "getGameTimeDeltaPartialTick(Z)F", at = @At("RETURN"), cancellable = true)
    private void renderer$clampPartialTick(boolean ignoreFrozen, CallbackInfoReturnable<Float> callback) {
        float partial = callback.getReturnValueF();
        if (partial < 0.0f || partial > 1.0f) callback.setReturnValue(Math.clamp(partial, 0.0f, 1.0f));
    }
}
