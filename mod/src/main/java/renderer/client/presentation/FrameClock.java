package renderer.client.presentation;

// Minecraft's game clock (DeltaTrackerNanosMixin: DeltaTracker.Timer is one),
// as the frame loop drives it (MinecraftFramePacingMixin).
public interface FrameClock {
    // The frame has polled its input: its game time is now.
    void renderer$inputSampled();

    // The ticks this frame ran before its wait.
    int renderer$ticksThisFrame();

    // The ticks the next frame will run before its wait, judged from the
    // frame's game time and the frames' pace.
    int renderer$ticksNextFrame();
}
