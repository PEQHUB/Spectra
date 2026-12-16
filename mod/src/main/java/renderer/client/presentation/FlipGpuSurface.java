package renderer.client.presentation;

import com.mojang.logging.LogUtils;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.commands.GpuFence;
import com.mojang.renderpearl.api.device.GpuSurface;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.api.CommandEncoderBackend;
import com.mojang.renderpearl.backend.api.GpuSurfaceBackend;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import java.util.Collection;
import java.util.Locale;
import org.lwjgl.sdl.SDLProperties;
import org.lwjgl.sdl.SDLVideo;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.slf4j.Logger;
import renderer.client.nativebridge.RendererNative;
import renderer.client.RendererClient;
import renderer.client.spectra.SpectraSettings;

// DXGI flip-model presentation (GOAL.md "Host composite", C7). Wraps
// Minecraft's window surface so frames present through the renderer's own
// DXGI swapchain (native/src/present/dxgi_presenter.h). Minecraft's final
// fullscreen pass writes the presenter's shared ring instead of a VkSwapchainKHR image.
// The vanilla surface is kept only as the fallback: a DXGI failure is counted
// and logged once after shutdown drains, and vanilla presents from then on.
// -Dradser2.present=vanilla|dxgi (default dxgi) selects the path for A/B runs.
public final class FlipGpuSurface implements GpuSurfaceBackend {
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final long VK_PIPELINE_STAGE_2_ALL_COMMANDS = 0x00010000L;
    private static final long STATS_INTERVAL_NANOS = 1_000_000_000L;
    private static long fallbacks;
    private static double[] outputInfo = {0, 0, 0, 1, -1};
    public static double[] outputInfo() { return outputInfo; }
    public static boolean hdrAvailable() { return fallbacks == 0 && !NativeHostGraphicsBackendPolicy.Startup.VANILLA_PRESENT; }

    // Only settings edits call this; the frame path keeps its existing snapshot.
    public static void refreshOutputInfo() {
        try {
            double[] info = RendererNative.dxgiOutputInfo();
            if (info != null && info.length == 5) outputInfo = info;
        } catch (Throwable failure) { RendererClient.outputSkippedDraws++; }
    }

    private final VulkanDevice device;
    private final GpuSurfaceBackend vanilla;
    private final long hwnd;
    // DXGI owns the window: no VkSwapchainKHR exists.
    private boolean dxgi;
    private boolean fellBack;
    private boolean stopFailureLogged;
    private boolean outputReady;
    // A configure deferred while frame generation still ran (configure).
    private boolean configurePending;
    private boolean requestedHdr;
    private GpuFence failedDrawFence;
    private GpuSurface.Configuration lastConfig;
    private long lastStatsNanos;

    private FlipGpuSurface(VulkanDevice device, GpuSurfaceBackend vanilla, long hwnd) {
        this.device = device;
        this.vanilla = vanilla;
        this.hwnd = hwnd;
    }

    public static GpuSurfaceBackend wrap(VulkanDevice device, GpuSurfaceBackend vanilla, long sdlWindow) {
        if (NativeHostGraphicsBackendPolicy.Startup.VANILLA_PRESENT) {
            RendererClient.failHdr("HDR requires DXGI presentation");
            LOGGER.info("PRESENT path=vanilla (radser2.present)");
            return vanilla;
        }
        if (!RendererClient.rendererRuns()) {
            RendererClient.failHdr("Spectra is off");
            LOGGER.info("PRESENT path=vanilla (Spectra is off)");
            return vanilla;
        }
        long hwnd = SDLProperties.SDL_GetPointerProperty(
            SDLVideo.SDL_GetWindowProperties(sdlWindow), SDLVideo.SDL_PROP_WINDOW_WIN32_HWND_POINTER, 0L);
        return new FlipGpuSurface(device, vanilla, hwnd);
    }

    @Override
    public void configure(GpuSurface.Configuration config) {
        lastConfig = config;
        // Streamline ProgrammingGuideDLSS_G.md §12.0: while DLSS Frame
        // Generation ran at the last present, the change waits a frame, which
        // presents with it off; isSuboptimal brings the change back.
        if (dxgi && outputReady && FramePacing.deferWindowChange()) {
            configurePending = true;
            return;
        }
        configurePending = false;
        outputReady = false;
        if (config.width() <= 0 || config.height() <= 0) return;
        try {
            if (!fellBack) {
                if (!dxgi) {
                    if (hwnd == 0L || !RendererNative.dxgiStart(hwnd, device.graphicsQueue().queueFamilyIndex(),
                            config.width(), config.height(), presentMode(config.presentMode()))) {
                        fallBack("start", hwnd == 0L ? "window-hwnd-missing" : RendererNative.dxgiReport());
                    } else {
                        dxgi = true;
                        lastStatsNanos = System.nanoTime();
                        LOGGER.info("PRESENT_START {}", RendererNative.dxgiReport());
                    }
                }
                if (dxgi && !RendererNative.dxgiFailed()) {
                    if (reconfigureOutput(config)) return;
                    if (!RendererNative.dxgiFailed()) return; // main allocation retry; no mismatched frame
                    fallBack("configure", RendererNative.dxgiReport());
                }
                if (!fellBack) return; // retain the HWND until the owned queues drain
            }
            if (RendererClient.applyOutputMode(false, 1.0f)) {
                vanilla.configure(config);
                outputReady = true;
            }
        } catch (Throwable failure) {
            RendererClient.failHdr("Output reconfiguration: " + failure);
            RendererClient.outputSkippedDraws++;
        }
    }

    // Single mode transaction, including settings changes.
    // Native drains/reimports/sets colour space; then main and the composite
    // switch before Minecraft records any frame commands. Both source format
    // and outputReady gate presentation, including a failed main allocation.
    private boolean reconfigureOutput(GpuSurface.Configuration config) {
        boolean wanted = RendererClient.hdrCompositionReady();
        if (!RendererNative.dxgiConfigure(config.width(), config.height(), presentMode(config.presentMode()), wanted,
                SpectraSettings.hdrPeakNits())) {
            RendererClient.failHdr("DXGI output configuration: " + RendererNative.dxgiReport());
            return false;
        }
        double[] info = RendererNative.dxgiOutputInfo();
        if (info == null || info.length != 5) {
            RendererClient.failHdr("DXGI output information unavailable");
            return false;
        }
        boolean hdr = info[0] == 1;
        if (wanted && !hdr) RendererClient.failHdr(RendererNative.dxgiReport());
        if (!RendererClient.applyOutputMode(hdr, (float) info[3])) {
            RendererClient.failHdr("Main/composite output switch unavailable");
            if (!RendererNative.dxgiConfigure(config.width(), config.height(), presentMode(config.presentMode()), false, 0)) return false;
            info = RendererNative.dxgiOutputInfo();
            if (info == null || !RendererClient.applyOutputMode(false, 1.0f)) return false;
        }
        outputInfo = info;
        requestedHdr = RendererClient.hdrCompositionReady();
        outputReady = true;
        return true;
    }

    // The DXGI swapchain is fully released before vanilla creates its
    // VkSwapchainKHR on the same window.
    private void fallBack(String phase, String reason) {
        if (!stopDxgi(0)) {
            dxgi = true;  // also covers a partially started presenter
            if (!stopFailureLogged) {
                stopFailureLogged = true;
                LOGGER.warn("PRESENT_STOP_FAILED phase={} reason={}", phase, reason);
            }
            return;
        }
        dxgi = false;
        outputReady = false;
        RendererClient.failHdr(reason);
        outputInfo = new double[] {0, 0, outputInfo[2], 1, -1};
        fellBack = true;
        fallbacks++;
        LOGGER.warn("PRESENT_FALLBACK phase={} count={} reason={}", phase, fallbacks, reason);
    }

    private boolean stopDxgi(long timeoutNanos) {
        try {
            if (failedDrawFence != null) {
                // Minecraft signals this at the end of its submit even if
                // allocating our signalSemaphore operation failed.
                if (!failedDrawFence.awaitCompletion(timeoutNanos)) return false;
                RendererNative.dxgiCancelDraw(false);
                failedDrawFence.close();
                failedDrawFence = null;
            }
            return RendererNative.dxgiStop();
        } catch (Throwable failure) {
            return false; // retain resources if the host submit cannot be drained
        }
    }

    @Override
    public boolean isSuboptimal() {
        try {
            return configurePending || !outputReady || (dxgi
                ? requestedHdr != RendererClient.hdrCompositionReady() || RendererNative.dxgiNeedsConfigure()
                : vanilla.isSuboptimal());
        } catch (Throwable failure) {
            outputReady = false;
            RendererClient.outputSkippedDraws++;
            return true;
        }
    }

    @Override
    public void acquireNextTexture() {
        try {
            // Spectra stopped for the session: vanilla presents its own frames
            // again, as after a failure of the swapchain.
            boolean stopped = !RendererClient.rendererRuns();
            if (dxgi && (stopped || RendererNative.dxgiFailed())) {
                fallBack(stopped ? "stopped" : "runtime", stopped ? "Spectra stopped" : RendererNative.dxgiReport());
                if (dxgi) return;
                configure(lastConfig);
            }
            if (!outputReady) return;
            if (dxgi) {
                // A frame of Minecraft's loop was paced before it polled
                // input (FramePacing.beginFrame); one rendered outside the
                // loop, as while a world loads, waits here.
                RendererNative.dxgiWaitFrameLatency();
                return;
            }
            vanilla.acquireNextTexture();
        } catch (Throwable failure) {
            outputReady = false;
            RendererClient.outputSkippedDraws++;
        }
    }

    @Override
    public void blitFromTexture(CommandEncoderBackend encoder, GpuTextureView textureView) {
        if (!outputReady) return;
        boolean enqueued = false;
        GpuFence completion = null;
        try {
            GpuTextureView source = FrozenFrame.source(textureView);
            if (!dxgi) {
                vanilla.blitFromTexture(encoder, source);
                return;
            }
            if (!(source instanceof VulkanGpuTextureView view)) return;
            VulkanCommandEncoder vulkan = (VulkanCommandEncoder) encoder;
            VkCommandBuffer commands = vulkan.allocateAndBeginTransientCommandBuffer();
            long[] sync = RendererNative.dxgiRecordPresent(commands.address(), view.vkImageView(),
                source.getWidth(0), source.getHeight(0),
                source.texture().getFormat() == GpuFormat.RGBA16_FLOAT);
            int ended = VK12.vkEndCommandBuffer(commands);
            if (sync == null) return; // present counts the skip
            if (ended != VK12.VK_SUCCESS) {
                RendererNative.dxgiCancelDraw(false);
                return;
            }
            if (RendererClient.observer != null) RendererClient.observer.capturePresentedFrame();
            HdrScreenshot.capturePresentedFrame();
            // Allocate before enqueueing: the failure path must already have
            // a fence for Minecraft's current submission, independent of vkDone.
            completion = vulkan.createFence();
            vulkan.waitSemaphore(sync[0], sync[1], VK_PIPELINE_STAGE_2_ALL_COMMANDS);
            vulkan.execute(commands);
            enqueued = true;
            vulkan.signalSemaphore(sync[2], sync[3], VK_PIPELINE_STAGE_2_ALL_COMMANDS);
            completion.close();
        } catch (Throwable failure) {
            if (enqueued) failedDrawFence = completion;
            else if (completion != null) completion.close();
            if (dxgi) RendererNative.dxgiCancelDraw(enqueued);
            outputReady = false;
            RendererClient.outputSkippedDraws++;
        }
    }

    @Override
    public void present() {
        try {
            if (!dxgi) {
                if (outputReady) vanilla.present();
                else RendererClient.outputSkippedDraws++;
                return;
            }
            long number = RendererNative.dxgiPresent();
            if (RendererClient.observer != null) {
                RendererClient.observer.presented(number);
                RendererClient.observer.finishPresentedCapture();
            }
            HdrScreenshot.finishPresentedCapture();
            long now = System.nanoTime();
            if (now - lastStatsNanos >= STATS_INTERVAL_NANOS) {
                lastStatsNanos = now;
                logStats(RendererNative.dxgiDrainStats());
            }
        } catch (Throwable failure) {
            outputReady = false;
            RendererClient.outputSkippedDraws++;
        }
    }

    // Minecraft pads borderless fullscreen only for a surface that is not DXGI.
    @Override
    public boolean isDXGI() {
        return !fellBack || vanilla.isDXGI();
    }

    @Override
    public Collection<GpuSurface.PresentMode> supportedPresentModes() {
        return vanilla.supportedPresentModes();
    }

    @Override
    public void close() {
        if (dxgi && stopDxgi(2_000_000_000L)) {
            dxgi = false;
        }
        vanilla.close();
    }

    private static int presentMode(GpuSurface.PresentMode mode) {
        return switch (mode) {
            case IMMEDIATE -> RendererNative.DXGI_PRESENT_IMMEDIATE;
            case MAILBOX -> RendererNative.DXGI_PRESENT_MAILBOX;
            case FIFO, FIFO_RELAXED -> RendererNative.DXGI_PRESENT_FIFO;
        };
    }

    // Every drained present stat since startup, for the bench's pacing totals.
    private static final long[] TOTALS = new long[RendererNative.PRESENT_STAT_COUNT];

    // A copy of the running totals; maxima are the largest of any second.
    public static synchronized long[] totals() { return TOTALS.clone(); }

    private static synchronized void accumulate(long[] stats) {
        for (int i = 0; i < TOTALS.length; i++) {
            boolean maximum = i == RendererNative.PRESENT_STAT_SLEEP_NANOS_MAX
                || i == RendererNative.PRESENT_STAT_COPY_NANOS_MAX || i == RendererNative.PRESENT_STAT_LATENCY_WAIT_NANOS_MAX
                || i == RendererNative.PRESENT_STAT_PACER_SLEEP_NANOS_MAX
                || i == RendererNative.PRESENT_STAT_FRAME_GENERATION_NANOS_MAX;
            boolean last = i == RendererNative.PRESENT_STAT_MODE || i == RendererNative.PRESENT_STAT_TEARING
                || i == RendererNative.PRESENT_STAT_FRAME_GENERATION_STATUS;
            TOTALS[i] = last ? stats[i] : maximum ? Math.max(TOTALS[i], stats[i]) : TOTALS[i] + stats[i];
        }
    }

    private static void logStats(long[] stats) {
        if (stats == null || stats.length < RendererNative.PRESENT_STAT_COUNT) {
            return;
        }
        accumulate(stats);
        long samples = stats[RendererNative.PRESENT_STAT_COPY_SAMPLES];
        double meanMicros = samples == 0
            ? 0.0
            : stats[RendererNative.PRESENT_STAT_COPY_NANOS_SUM] / 1000.0 / samples;
        long waits = stats[RendererNative.PRESENT_STAT_LATENCY_WAITS];
        double waitMeanMicros = waits == 0
            ? 0.0
            : stats[RendererNative.PRESENT_STAT_LATENCY_WAIT_NANOS_SUM] / 1000.0 / waits;
        LOGGER.info(
            "PRESENT mode={} presents={} skips={} copyUsMean={} copyUsMax={} tearing={}"
                + " waitUsMean={} waitUsMax={} waitTimeouts={} occluded={}",
            compositionMode(stats[RendererNative.PRESENT_STAT_MODE]),
            stats[RendererNative.PRESENT_STAT_PRESENTS],
            stats[RendererNative.PRESENT_STAT_SKIPS],
            String.format(Locale.ROOT, "%.1f", meanMicros),
            String.format(Locale.ROOT, "%.1f", stats[RendererNative.PRESENT_STAT_COPY_NANOS_MAX] / 1000.0),
            stats[RendererNative.PRESENT_STAT_TEARING],
            String.format(Locale.ROOT, "%.1f", waitMeanMicros),
            String.format(Locale.ROOT, "%.1f", stats[RendererNative.PRESENT_STAT_LATENCY_WAIT_NANOS_MAX] / 1000.0),
            stats[RendererNative.PRESENT_STAT_LATENCY_TIMEOUTS],
            stats[RendererNative.PRESENT_STAT_OCCLUDED]);
        long frames = stats[RendererNative.PRESENT_STAT_FRAMES];
        if (frames == 0) return;
        // Streamline: shown per rendered frame (FG §13.0), frame generation's
        // GPU time per rendered frame, the Reflex sleep, and the driver's
        // simulation-start-to-GPU-end latency.
        long samples2 = stats[RendererNative.PRESENT_STAT_LATENCY_SAMPLES];
        long generations = stats[RendererNative.PRESENT_STAT_FRAME_GENERATION_SAMPLES];
        LOGGER.info(
            "PACING frames={} shown={} generated={} fgGpuUsMean={} fgGpuUsMax={} sleepUsMean={} sleepUsMax={}"
                + " latencyUsMean={} gpuRenderUsMean={} latencySamples={} pings={} flashes={} slFailures={} fgStatus=0x{}",
            frames,
            stats[RendererNative.PRESENT_STAT_SHOWN],
            stats[RendererNative.PRESENT_STAT_GENERATED],
            generations == 0 ? "n/a" : String.format(Locale.ROOT, "%.1f",
                stats[RendererNative.PRESENT_STAT_FRAME_GENERATION_NANOS_SUM] / 1000.0 / generations),
            generations == 0 ? "n/a" : String.format(Locale.ROOT, "%.1f",
                stats[RendererNative.PRESENT_STAT_FRAME_GENERATION_NANOS_MAX] / 1000.0),
            String.format(Locale.ROOT, "%.1f", stats[RendererNative.PRESENT_STAT_SLEEP_NANOS_SUM] / 1000.0 / frames),
            String.format(Locale.ROOT, "%.1f", stats[RendererNative.PRESENT_STAT_SLEEP_NANOS_MAX] / 1000.0),
            samples2 == 0 ? "n/a" : String.format(Locale.ROOT, "%.1f",
                (double) stats[RendererNative.PRESENT_STAT_LATENCY_MICROS_SUM] / samples2),
            samples2 == 0 ? "n/a" : String.format(Locale.ROOT, "%.1f",
                (double) stats[RendererNative.PRESENT_STAT_GPU_RENDER_MICROS_SUM] / samples2),
            samples2,
            stats[RendererNative.PRESENT_STAT_PINGS],
            stats[RendererNative.PRESENT_STAT_FLASHES],
            stats[RendererNative.PRESENT_STAT_STREAMLINE_FAILURES],
            Long.toHexString(stats[RendererNative.PRESENT_STAT_FRAME_GENERATION_STATUS]));
    }

    // DXGI_FRAME_PRESENTATION_MODE (dxgi1_3.h). Microsoft documents it for
    // media swapchains only: COMPOSED = DWM composition, OVERLAY = a hardware
    // overlay plane, NONE = "no presentation is specified". It does not name
    // independent flip; RTSS or PresentMon remain the reference.
    private static String compositionMode(long mode) {
        return switch ((int) mode) {
            case 0 -> "composed";
            case 1 -> "overlay";
            case 2 -> "none";
            case 3 -> "composition-failure";
            default -> "unavailable";
        };
    }
}
