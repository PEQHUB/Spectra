package renderer.client.presentation;

import net.minecraft.client.Minecraft;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;
import renderer.client.spectra.SpectraSettings;

// NVIDIA Reflex and PC Latency markers around Minecraft's frame
// (native/src/present/streamline.h), on the render thread:
// - the frame opens at the top of Minecraft's loop, before it pumps its
//   messages (Minecraft.run);
// - it begins after its packets and ticks, before Minecraft polls input
//   again (MinecraftFramePacingMixin): the just-in-time pacer's sleep (with
//   Reflex's low latency) or the frame-latency wait, and the Reflex sleep,
//   run there, and Minecraft's frame limit goes through Reflex;
// - its rendering begins when GameRenderer.render starts, after the
//   extraction, which ends the simulation;
// - the DXGI presenter marks the end of submission and the present itself.
// Without Streamline every call is a no-op and Minecraft's limiter applies.
public final class FramePacing {
    private static boolean reflexLimits;
    // The nausea overlay was extracted this frame (Hud.extractConfusionOverlay).
    private static boolean confusionOverlay;

    private FramePacing() { }

    public static void openFrame() {
        if (!RendererClient.rendererRuns()) return;
        try {
            RendererNative.dxgiOpenFrame();
        } catch (Throwable ignored) { }
    }

    public static void beginFrame(Minecraft minecraft, FrameClock clock) {
        if (!RendererClient.rendererRuns()) {
            // Minecraft's own limiter again, also once Spectra stops.
            reflexLimits = false;
            return;
        }
        try {
            // Reflex keeps to Max Framerate in place of Minecraft's own
            // limiter: it starts a capped frame late instead of making it wait
            // once drawn.
            int limit = minecraft.getFramerateLimitTracker().getFramerateLimit();
            reflexLimits = RendererNative.dxgiBeginFrame(limit, clock.renderer$ticksThisFrame(),
                clock.renderer$ticksNextFrame());
        } catch (Throwable failure) {
            reflexLimits = false;
        }
    }

    public static void inputPolled() {
        try {
            RendererNative.dxgiInputPolled();
        } catch (Throwable ignored) { }
    }

    // Minecraft's own limiter sleeps only when Reflex does not limit frames.
    public static boolean reflexLimits() { return reflexLimits; }

    public static void renderStart() {
        if (!RendererClient.rendererRuns()) return;
        try {
            RendererNative.dxgiMark(RendererNative.MARKER_RENDER_SUBMIT_START);
        } catch (Throwable ignored) { }
    }

    public static void confusionOverlayExtracted() { confusionOverlay = true; }

    // Frames are generated only from frames that show the world with no
    // screen open (Streamline ProgrammingGuideDLSS_G.md §6.4), and with no
    // effect that rewrites the whole frame after the composite: an applied
    // post effect (a spectated mob's shader, a pack's end_of_frame chain,
    // which vanilla requests every frame but does not define) or the nausea
    // overlay, which adds to colour and alpha alike. After rendering, when
    // the frame's post effects are prepared.
    public static void renderEnd(Minecraft minecraft) {
        boolean confusion = confusionOverlay;
        confusionOverlay = false;
        if (!RendererClient.rendererRuns()) return;
        try {
            boolean gameplay = minecraft.level != null && minecraft.gui.screen() == null
                && minecraft.gui.overlay() == null && !minecraft.isPaused() && !confusion
                && minecraft.gameRenderer.getAppliedPostEffects().isEmpty();
            RendererNative.dxgiSetGameplay(gameplay);
        } catch (Throwable ignored) { }
    }

    // The Reflex Flash Indicator's trigger, on the frame that handles the
    // click (Streamline ProgrammingGuideReflex.md §8.0).
    public static void leftClick() {
        if (!RendererClient.rendererRuns()) return;
        try {
            RendererNative.dxgiMark(RendererNative.MARKER_TRIGGER_FLASH);
        } catch (Throwable ignored) { }
    }

    // DLSS Frame Generation is turned off for a present before Minecraft
    // changes its window (Streamline ProgrammingGuideDLSS_G.md §12.0); true
    // when the change must wait a frame.
    public static boolean deferWindowChange() {
        if (!RendererClient.rendererRuns()) return false;
        try {
            return RendererNative.dxgiDeferWindowChange();
        } catch (Throwable failure) {
            return false;
        }
    }
}
