package renderer.client;

import com.mojang.logging.LogUtils;
import renderer.client.capture.section.BlockStateRegistryCapture;
import renderer.client.capture.section.ResourceSourceManifestCapture;
import renderer.client.capture.terrain.ColumnCapture;
import renderer.client.diag.RenderFrameExportStatus;
import renderer.client.entity.EntityFrameExport;
import renderer.client.nativebridge.RendererNative;
import renderer.client.particle.ParticleFrameExport;
import renderer.client.presentation.NativeFrameDisposition;
import renderer.client.presentation.FlipGpuSurface;
import renderer.client.spectra.Spectra;
import renderer.client.spectra.SpectraSettings;
import renderer.client.status.CaptureStatusJson;
import renderer.client.status.LifecycleStatusJson;
import renderer.client.status.SceneStatusJson;
import renderer.client.frame.MinecraftFrameFactsCapture;
import renderer.client.frame.RenderFrameSnapshotCapture;
import renderer.client.lifecycle.ClientChunkLifecycleBridge;
import renderer.client.lifecycle.RegionRead;
import renderer.client.lifecycle.WorldLoader;
import renderer.client.weather.WeatherFrameExport;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.lang.ref.WeakReference;
import java.util.WeakHashMap;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.Window;
import com.mojang.blaze3d.resource.GraphicsResourceAllocator;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.frontend.FrontendCommandEncoder;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientLifecycleEvents;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.resource.v1.ResourceLoader;
import net.fabricmc.fabric.api.resource.v1.reloader.SimpleReloadListener;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.multiplayer.ClientPacketListener;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.PostChain;
import net.minecraft.client.renderer.ShaderManager;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.client.gui.components.toasts.SystemToast;
import net.minecraft.client.gui.screens.LoadingOverlay;
import net.minecraft.network.chat.Component;
import net.minecraft.network.protocol.game.GameProtocols;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.PackType;
import net.minecraft.server.packs.resources.PreparableReloadListener;
import net.minecraft.server.packs.resources.ResourceManager;
import net.minecraft.util.profiling.Profiler;
import net.minecraft.util.profiling.ProfilerFiller;
import net.minecraft.world.phys.Vec3;
import org.joml.Vector4f;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.slf4j.Logger;
import renderer.client.cem.CemModels;
import renderer.client.entity.RandomEntityTextures;
import renderer.client.presentation.NativeHostGraphicsBackendPolicy.Startup;
import renderer.client.setup.Support;

public final class RendererClient implements ClientModInitializer {

    public static final String MOD_ID = "native_renderer";
    public static final Logger LOGGER = LogUtils.getLogger();
    private static final Object WORLD_SESSION_LOCK = new Object();
    private static final WeakHashMap<ClientLevel, Long> worldSessionIds = new WeakHashMap<>();
    private static WeakReference<ClientPacketListener> sessionConnection = new WeakReference<>(null);
    private static long sessionConnectionId;
    private enum NativePresentationState {
        BOOTSTRAP,
        NATIVE_RENDERER_PRESENT,
        NATIVE_RENDERER_BLOCKED
    }

    private enum FrameContentMode {
        WORLD,
        SCREEN,
        LOADING_OVERLAY,
        DIAGNOSTIC
    }

    private static volatile long vanillaWorldSuppressionCount;
    private static volatile long vanillaWorldLastSuppressedMillis;
    private static volatile boolean nativeLoaded;
    // The shared device took the renderer's features (SharedVulkanDeviceMixin),
    // before Minecraft's first resource reload.
    private static volatile boolean sharedDeviceReady;
    private static boolean atlasesRebuilt;
    private static volatile boolean rendererReady;
    private static volatile boolean hdrFailed;
    private static volatile String hdrFailureReason = "";
    private static volatile boolean hdrShadersPrepared;
    private static volatile boolean hdrReloadPending;
    private static boolean hdrOutputActive;
    private static boolean outputModeValid;
    public static long outputSkippedDraws;

    public interface OutputTarget {
        boolean renderer$setHdr(boolean hdr);
    }

    // HDR is Spectra's output: with its renderer stopped or never started,
    // vanilla compiles and draws SDR alone.
    public static boolean prepareHdr() {
        return !Startup.VANILLA_PRESENT && rendererRuns() && SpectraSettings.hdrRequested();
    }

    public static boolean hdrOutputActive() { return hdrOutputActive; }
    public static String hdrFailureReason() { return hdrFailureReason; }
    public static boolean hdrReloadPending() { return hdrReloadPending; }

    // Only an explicit HDR selection or supplying a missing peak retries a
    // failure. Reload completion, resize and the frame path never clear it.
    public static synchronized void retryHdr() {
        if (!prepareHdr() || !FlipGpuSurface.hdrAvailable() || hdrReloadPending) return;
        hdrFailureReason = "";
        hdrFailed = false;
        if (hdrShadersPrepared) return; // retained until the next vanilla reload
        hdrReloadPending = true;
        try {
            // 26.4-snapshot-2 javap: public reloadResourcePacks() delegates to
            // the normal MANUAL reload/LoadingOverlay path and queues if busy.
            Minecraft.getInstance().reloadResourcePacks();
        } catch (Throwable failure) {
            hdrReloadPending = false;
            failHdr("Cannot reload resources for HDR: " + failure);
        }
    }

    public static void failOutputReload(Throwable failure) {
        if (hdrReloadPending || prepareHdr()) {
            hdrReloadPending = false;
            hdrShadersPrepared = false;
            failHdr("HDR resource reload failed: " + failure);
        }
    }

    public static synchronized void failHdr(String reason) {
        if (hdrFailed) return;
        hdrFailureReason = reason == null ? "HDR output unavailable" : reason;
        hdrFailed = true;
        try { LOGGER.warn("HDR composition unavailable; using SDR: {}", hdrFailureReason); }
        catch (Throwable ignored) { }
    }

    public static void finishOutputReload(ShaderManager shaders) {
        // ShaderManager.apply has replaced/closed the old PipelineCache, with
        // the FP16 twins of its pipelines only if this reload asked for HDR
        // (RenderPipelinesHdrMixin): an SDR reload invalidates the old ready flag.
        hdrShadersPrepared = false;
        hdrReloadPending = false;
        if (prepareHdr()) {
            boolean prepared = true;
            try {
                var main = java.util.Set.of(PostChain.MAIN_TARGET_ID);
                for (Identifier id : shaders.getAvailablePostEffects().toList()) {
                    if (shaders.isPostEffectValid(id, main) && shaders.getPostChain(id, main) == null) {
                        failHdr("Post effect preparation: " + id);
                        prepared = false;
                    }
                }
            } catch (Throwable failure) {
                failHdr("Post effect preparation: " + failure);
                prepared = false;
            } finally {
                hdrShadersPrepared = prepared && !hdrFailed;
            }
        }
    }

    public static boolean hdrCompositionReady() {
        return rendererReady && prepareHdr() && !hdrFailed && hdrShadersPrepared;
    }

    // Only FlipGpuSurface's drained reconfiguration boundary calls this.
    // Minecraft reconfigures before renderFrame records any commands.
    public static boolean applyOutputMode(boolean hdr, float peak) {
        if (!rendererReady) return !hdr;
        if (hdr && !hdrCompositionReady()) return false;
        // If allocation/selection fails halfway through and SDR rollback also
        // fails, neither tracing nor compositing may use that partial state.
        outputModeValid = false;
        try {
            var target = Minecraft.getInstance().gameRenderer.mainRenderTarget();
            GpuFormat format = hdr ? GpuFormat.RGBA16_FLOAT : GpuFormat.RGBA8_UNORM;
            boolean mainReady = target.getColorTexture() != null && target.getColorTexture().getFormat() == format;
            if (!mainReady && target instanceof OutputTarget output) mainReady = output.renderer$setHdr(hdr);
            if (mainReady) {
                if (RendererNative.setHostOutputHdr(hdr, peak) && SpectraSettings.sendOutput(hdr, peak)) {
                    hdrOutputActive = hdr;
                    outputModeValid = true;
                    return true;
                }
                failHdr("Native composite pipeline unavailable");
            }
        } catch (Throwable failure) {
            failHdr("Main target switch: " + failure);
        }
        outputSkippedDraws++;
        return false;
    }
    private static final long VK_PIPELINE_STAGE_2_ALL_COMMANDS = 0x00010000L;
    private static final Vector4f HOST_EMPTY_COLOR = new Vector4f(0.0f, 0.0f, 0.0f, 1.0f);
    private static int hostTargetWidth;
    private static int hostTargetHeight;
    private static volatile long hostCompositeCount;
    private static volatile long hostCompositeEmptyCount;
    private static volatile long hostCompositeSkippedCount;
    private static volatile boolean nativePresentArmed;
    private static volatile String nativePresentDisarmedReason = "minecraft-window-present-hook-not-observed";
    private static volatile NativePresentationState nativePresentationState = NativePresentationState.BOOTSTRAP;
    private static volatile FrameContentMode frameContentMode = FrameContentMode.DIAGNOSTIC;
    private static volatile String frameContentReason = "bootstrap";
    private static volatile String lastLoggedFrameContentSignature = "";
    private static volatile boolean nativePresentDisarmLogged;
    private static volatile boolean presentLogged;
    private static volatile boolean frameErrorLogged;
    private static volatile long nativeFrameWorldPendingCount;
    private static volatile long nativeFrameGpuBackpressureCount;
    private static volatile long nativeFrameWsiTransientCount;
    private static volatile long nativeFrameFailedCount;
    private static volatile long nativeFrameBlockedCount;
    private static volatile int lastNativeFrameDisposition = NativeFrameDisposition.FATAL;
    private static volatile String lastNativeFrameDispositionPhase = "none";
    private static volatile int lastLoggedNativeFrameDisposition = NativeFrameDisposition.FATAL;
    private static volatile String lastLoggedNativeFrameDispositionPhase = "none";
    private static volatile boolean lastInGame;
    private static boolean worldlessFrameFailureLogged;
    private static boolean playProtocolWarmed;
    // A session native began for a world as it opened (RegionRead.open), before
    // its connection, which takes it on (worldSessionId).
    private static volatile long openedSessionId;
    private static volatile boolean nativeHookErrorLogged;
    private static volatile boolean nativeRequiredHookFailed;
    private static volatile boolean worldStateObserved;
    private static volatile boolean sceneAvailable;
    private static volatile long activeWorldSessionId;
    private static long nextWorldSessionId;
    private static ClientLevel lastWorldLevel;
    private static volatile int lastWindowWidth = -1;
    private static volatile int lastWindowHeight = -1;
    private static volatile int worldTransitions;
    private static volatile long lifecycleUpdatedMillis;
    private static volatile long resizeEvents;
    private static volatile long sceneFrameIndex;
    private static volatile boolean nativeFrameSubmissionValid;
    private static volatile FrameContentMode nativeFrameSubmittedContentMode = FrameContentMode.DIAGNOSTIC;
    private static final RenderFrameExportStatus renderFrameExportStatus = new RenderFrameExportStatus();
    private static volatile long sceneUpdatedMillis;
    private static volatile long sceneWorldGameTime;
    private static volatile long sceneWorldDayTime;
    private static volatile double cameraX;
    private static volatile double cameraY;
    private static volatile double cameraZ;
    private static volatile float cameraYaw;
    private static volatile float cameraPitch;
    private static volatile float cameraRoll;
    private static volatile float cameraAspectRatio;
    private static volatile String lifecyclePhase = "not-initialized";
    private static volatile String worldState = "unknown";
    private static volatile String lastWorldDimension = "";
    private static volatile String lastLifecycleEvent = "none";
    private static volatile String lastLifecycleError = "";
    private static volatile String sceneDimension = "";
    private static volatile String sceneWeather = "unknown";
    private static volatile String lastSceneError = "";
    private static Path runtimeDir;

    @Override
    public void onInitializeClient() {
        // Told before Minecraft started (setup.Support); no mixin applied.
        if (Support.unsupported() != null) return;
        LOGGER.info("NATIVE_RENDERER_MOD_INIT");
        markLifecycle("mod-init", "initializing", null);
        Minecraft client = Minecraft.getInstance();
        Path gameDir = client.gameDirectory.toPath();
        runtimeDir = gameDir.resolve("renderer");

        // Without its folder or its DLL Spectra stays off and Minecraft runs as
        // vanilla: nothing is registered and nativeLoaded stays false.
        Path dllPath;
        try {
            Files.createDirectories(runtimeDir.resolve("logs"));
            dllPath = RendererNative.load(runtimeDir);
        } catch (IOException | RuntimeException | LinkageError e) {
            markLifecycle("native-load-failed", "native-load-failed", e);
            LOGGER.error("Spectra could not set up {}; Minecraft runs as vanilla", runtimeDir, e);
            return;
        }
        nativeLoaded = true;
        LOGGER.info("NATIVE_LOAD_OK path={}", dllPath.toAbsolutePath());
        markLifecycle("native-loaded", "native-loaded", null);

        RendererNative.initPaths(gameDir.toAbsolutePath().toString(), runtimeDir.toAbsolutePath().toString());
        RendererNative.bindForwardedPacks();
        markLifecycle("native-paths-ready", "native-paths-ready", null);
        // Before the DXGI presenter starts, so its first swapchain is made with
        // frame generation as set, and its first kernels run as Spectra Boost
        // is set.
        SpectraSettings.sendPacing();
        SpectraSettings.sendBoost();
        registerResourceReloadBridge();
        ClientChunkLifecycleBridge.register();
        RegionRead.register();
        Spectra.register();

        ClientLifecycleEvents.CLIENT_STARTED.register(startedClient -> {
            markLifecycle("client-started", "client-started", null);
            try {
                initRendererForWindow(startedClient.getWindow());
                BlockStateRegistryCapture.ensureSent();
            } catch (Throwable t) {
                // The game goes on as vanilla: without the renderer up,
                // hostCompositeActive is false and Minecraft draws its world.
                markLifecycle("renderer-init-failed", "renderer-init-failed", t);
                LOGGER.error("Native Renderer native one-window renderer init failed; vanilla draws the world", t);
            }
        });

        ClientLifecycleEvents.CLIENT_STOPPING.register(stoppingClient -> {
            markLifecycle("client-stopping", "client-stopping", null);
            shutdownNative();
            markLifecycle("native-shutdown-complete", "native-shutdown-complete", null);
        });

        // Each in its own profiler section, which the bench times.
        ClientTickEvents.END_CLIENT_TICK.register(tickClient -> {
            ProfilerFiller profiler = Profiler.get();
            profiler.push("radser2Observe");
            try {
                rebuildAtlasesForVanilla(tickClient);
                observeWindow(tickClient);
                observeWorld(tickClient);
                observeScene(tickClient);
                profiler.popPush("radser2Columns");
                ColumnCapture.tick(tickClient);
            } catch (Throwable t) {
                stopForSession("client-tick-failed", t);
            } finally {
                profiler.pop();
            }
        });
    }

    private static void registerResourceReloadBridge() {
        // Custom entity models and random entity textures are read while the
        // reload prepares, before any listener applies: entity renderers bake
        // their layers in theirs.
        ResourceLoader.get(PackType.CLIENT_RESOURCES).registerReloadListener(
            Identifier.fromNamespaceAndPath(MOD_ID, "custom-entity-models"),
            new SimpleReloadListener<ResourceManager>() {
                @Override
                protected ResourceManager prepare(PreparableReloadListener.SharedState sharedState) {
                    CemModels.load(sharedState.resourceManager());
                    RandomEntityTextures.load(sharedState.resourceManager());
                    return sharedState.resourceManager();
                }

                @Override
                protected void apply(ResourceManager manager, PreparableReloadListener.SharedState sharedState) {
                }
            });
        ResourceLoader.get(PackType.CLIENT_RESOURCES).registerReloadListener(
            Identifier.fromNamespaceAndPath(MOD_ID, "resource-source-manifest"),
            new SimpleReloadListener<ResourceManager>() {
                @Override
                protected ResourceManager prepare(PreparableReloadListener.SharedState sharedState) {
                    return sharedState.resourceManager();
                }

                @Override
                protected void apply(ResourceManager manager, PreparableReloadListener.SharedState sharedState) {
                    try {
                        if (!rendererRuns()) {
                            return;
                        }
                        if (ResourceSourceManifestCapture.forceRefreshAndSend()) {
                            BlockStateRegistryCapture.markDirty();
                            BlockStateRegistryCapture.ensureSent();
                        }
                    } catch (Throwable t) {
                        LOGGER.warn("Native Renderer resource manifest reload bridge failed", t);
                    }
                }
            });
    }

    public static void initRendererForWindow(Window window) {
        initRendererForHost(window.getWidth(), window.getHeight(), "client-started");
    }

    private static void initRendererForHost(int width, int height, String source) {
        if (!nativeLoaded) {
            throw new IllegalStateException("Native Renderer native library was not loaded before renderer init");
        }
        if (nativeRequiredHookFailed) {
            throw new IllegalStateException(
                "Native Renderer required lifecycle hook failed before renderer init: "
                    + nativePresentDisarmedReason);
        }
        if (rendererReady) {
            recordWindowSize(width, height, "native-surface-observed");
            return;
        }

        // Host composite (GOAL.md): Minecraft keeps its window,
        // swapchain and present; native traces at the main target size.
        RenderTarget mainTarget = Minecraft.getInstance().gameRenderer.mainRenderTarget();
        try {
            hostTargetWidth = mainTarget.width;
            hostTargetHeight = mainTarget.height;
            // The saved settings first: the renderer builds its ray tracing
            // pipeline as it starts, with the radiance cache's features they
            // set, which the defaults' build would otherwise rebuild for in
            // the first world frame, freezing it as long again.
            SpectraSettings.sendRenderer();
            RendererNative.initRendererHost(hostTargetWidth, hostTargetHeight);
            if (!SpectraSettings.sendOutput(false, 1)) {
                rendererReady = false;
                nativePresentationState = NativePresentationState.NATIVE_RENDERER_BLOCKED;
                nativePresentArmed = false;
                nativePresentDisarmedReason = "native-init-output-controls-unavailable";
                failHdr("Output controls unavailable");
                outputSkippedDraws++;
                return;
            }
        } catch (Throwable t) {
            nativePresentationState = NativePresentationState.NATIVE_RENDERER_BLOCKED;
            nativePresentArmed = false;
            nativePresentDisarmedReason = "native-init-failed:" + errorMessage(t);
            if (t instanceof RuntimeException runtimeException) {
                throw runtimeException;
            }
            if (t instanceof Error error) {
                throw error;
            }
            throw new RuntimeException("Native Renderer native init failed", t);
        }
        if (nativeRequiredHookFailed) {
            throw new IllegalStateException(
                "Native Renderer required lifecycle hook failed during renderer init: "
                    + nativePresentDisarmedReason);
        }
        rendererReady = true;
        outputModeValid = true;
        nativePresentationState = NativePresentationState.NATIVE_RENDERER_PRESENT;
        nativePresentArmed = true;
        nativePresentDisarmedReason = "";
        recordWindowSize(width, height, "window-size-observed");
        markLifecycle("renderer-ready", "renderer-ready", null);
        LOGGER.info("ONE_WINDOW_VULKAN_INIT_OK {}", RendererNative.safeStatusJson());
        LOGGER.info(
            "NATIVE_RENDERER_NATIVE_PRESENT_STATE state={} source={} detail=Host composite; Minecraft presents. target={}x{}",
            nativePresentationState,
            source,
            hostTargetWidth,
            hostTargetHeight);
    }

    // Vanilla's own renderer draws the world in a bench run that asks for it: the
    // reference for what the trace and VanillaOverPass show.
    private static final boolean VANILLA_REFERENCE = Support.developmentBench() && Boolean.getBoolean("radser2.vanillaReference");

    // Installed by the development client. The production jar has no recorder.
    public interface FrameObserver {
        void loopStart();
        void presented(long number);
        void recordFrame(long beginNanos, long presentNanos, int disposition, long serial);
        void holdBob(GameRenderer renderer);
        void capturePresentedFrame();
        void finishPresentedCapture();
    }
    public static FrameObserver observer;

    public static boolean vanillaReference() {
        return VANILLA_REFERENCE;
    }

    public static void sharedDeviceReady() {
        sharedDeviceReady = true;
    }

    // Whether Spectra's renderer runs, as far as is known yet: its DLL loaded
    // and its device made, until it stops for the session. Known before
    // Minecraft makes its window surface and first reloads its resources,
    // which hostCompositeActive is not: the renderer starts at CLIENT_STARTED.
    // Spectra's presentation and pacing hold only while it runs; the vanilla
    // reference (radser2.vanillaReference) keeps them, so its runs measure as
    // the trace's do.
    public static boolean rendererRuns() {
        return nativeLoaded && sharedDeviceReady
            && nativePresentationState != NativePresentationState.NATIVE_RENDERER_BLOCKED;
    }

    // Whether Spectra draws the world: its renderer runs, and not as the
    // vanilla reference. Vanilla's block and item atlases are built for the
    // trace only while it does (VanillaAtlases).
    public static boolean drawsWorld() {
        return rendererRuns() && !VANILLA_REFERENCE;
    }

    // Vanilla now draws the world from atlases built for the trace (Spectra
    // stopped, or its renderer never started): once, Minecraft reloads its
    // resources, and they are built as vanilla builds them.
    private static void rebuildAtlasesForVanilla(Minecraft client) {
        if (!atlasesRebuilt && VanillaAtlases.builtForTrace() && !drawsWorld()) {
            atlasesRebuilt = true;
            LOGGER.info("NATIVE_RENDERER_ATLASES_REBUILT reason=vanilla-draws-the-world");
            client.reloadResourcePacks();
        }
    }

    // A renderer that is not up, or whose device native has blocked (a FATAL
    // frame, a failed required hook), leaves the world to vanilla.
    public static boolean hostCompositeActive() {
        return rendererReady && !VANILLA_REFERENCE
            && nativePresentationState != NativePresentationState.NATIVE_RENDERER_BLOCKED;
    }

    // Called in place of vanilla world rendering: send the frame's entities,
    // particles and weather, trace this frame, then composite the latest
    // traced image into the main target, each in its own profiler section,
    // which the bench times.
    public static void renderHostWorld(
        RenderTarget target,
        LevelRenderState level,
        CameraRenderState camera,
        EntityRenderDispatcher entities,
        boolean renderOutline,
        GraphicsResourceAllocator allocator) {
        tracedThisFrame = false;
        boolean submitted = false;
        boolean failed = false;
        if (!outputModeValid) {
            // No traced image can be shown in this output mode: the frame is
            // skipped and counted, black and without the world's features, as a
            // held one.
            outputSkippedDraws++;
            clearHostTarget(target);
            VanillaOverPass.drop();
            return;
        }
        try {
            Minecraft client = Minecraft.getInstance();
            if (client != null) {
                observeWorld(client);
            }
            if (target.width != hostTargetWidth || target.height != hostTargetHeight) {
                hostTargetWidth = target.width;
                hostTargetHeight = target.height;
                RendererNative.resize(hostTargetWidth, hostTargetHeight);
            }
            ProfilerFiller profiler = Profiler.get();
            profiler.push("radser2Entities");
            try {
                EntityFrameExport.submit(level, camera, entities);
                profiler.popPush("radser2Particles");
                ParticleFrameExport.submit();
                profiler.popPush("radser2Weather");
                WeatherFrameExport.submit();
                boolean over = VanillaOverPass.wanted(level, renderOutline);
                RendererNative.setHostWeatherWanted(over);
                profiler.popPush("radser2Trace");
                submitted = renderNativeFrame();
                failed = !submitted && lastNativeFrameDisposition == NativeFrameDisposition.FAILED;
                profiler.popPush("radser2Composite");
                if (!compositeHostFrame(target, over ? camera : null, level, renderOutline) && over) {
                    VanillaOverPass.skip();
                }
                VanillaOverPass.renderOutlines(level, camera, allocator);
                // The composite may reuse a previous image after a skipped
                // submit. Neither that nor an empty target warms the world.
                failed |= submitted && !tracedThisFrame;
                tracedThisFrame &= submitted;
                WorldLoader.frameRendered(submitted, tracedThisFrame);
            } finally {
                profiler.pop();
            }
        } catch (Throwable t) {
            failed = true;
            tracedThisFrame = false;
            skipHostComposite("render", t);
            clearHostTarget(target);
            VanillaOverPass.drop();
        } finally {
            observeTraceProgress(failed);
        }
    }

    private static long stalledSince;
    private static long errorsSince;
    private static int consecutiveErrors;
    private static long nextStallWarning;

    // Count only fresh, composited world frames. Resize/backpressure and
    // normal loader holds can recover. Repeated record failures cannot
    // indefinitely leave an interactive HUD over a stopped world.
    private static void observeTraceProgress(boolean failed) {
        if (tracedThisFrame || !hostCompositeActive()) {
            if (nextStallWarning != 0L && tracedThisFrame) {
                LOGGER.info("Spectra world rendering resumed after {} ms", (System.nanoTime() - stalledSince) / 1_000_000L);
            }
            consecutiveErrors = 0;
            stalledSince = errorsSince = nextStallWarning = 0L;
            return;
        }
        long now = System.nanoTime();
        if (stalledSince == 0L) stalledSince = now;
        if (!failed) {
            errorsSince = 0L;
            consecutiveErrors = 0;
        } else if (++consecutiveErrors == 1) {
            errorsSince = now;
        }
        long elapsed = now - stalledSince;
        if (elapsed >= 500_000_000L && now >= nextStallWarning) {
            LOGGER.warn("No fresh Spectra world frame for {} ms, phase={} disposition={} loading={}",
                elapsed / 1_000_000L, lastNativeFrameDispositionPhase,
                NativeFrameDisposition.name(lastNativeFrameDisposition), WorldLoader.holding());
            nextStallWarning = now + 5_000_000_000L;
        }
        if (consecutiveErrors >= 8 && now - errorsSince >= 1_000_000_000L) {
            stopForSession("persistent-render-failure", new IllegalStateException(
                consecutiveErrors + " failed frames, last stage " + lastNativeFrameDispositionPhase
                    + ", disposition " + NativeFrameDisposition.name(lastNativeFrameDisposition)));
        }
    }

    // Called before the loader decides whether it can start tracing,
    // including on the first frame of each new level. True while compiling.
    public static boolean prepareLoadingFrame(Minecraft client) {
        observeWorld(client);
        return RendererNative.worldLoadingFrame();
    }

    // The loading screen covers an empty target until tracing can begin.
    public static void holdHostWorld(RenderTarget target) {
        tracedThisFrame = false;
        clearHostTarget(target);
        VanillaOverPass.drop();
    }

    // The world area of a frame that shows none of it: black. Never throws.
    private static void clearHostTarget(RenderTarget target) {
        try {
            GpuTexture color = target.getColorTexture();
            GpuTexture depth = target.getDepthTexture();
            if (color != null && depth != null) {
                RenderSystem.getDevice().createCommandEncoder().clearColorAndDepthTextures(color, HOST_EMPTY_COLOR, depth, 0.0);
            }
        } catch (Throwable t) {
            skipHostComposite("cleared", t);
        }
    }

    // Never throws: LevelRenderer.render calls it. A composite that cannot be
    // recorded is skipped and counted. With a camera (the frame's weather needs
    // it), the traced depth goes into the main depth texture as well: true if it
    // did.
    private static boolean compositeHostFrame(RenderTarget target, CameraRenderState weatherCamera,
                                              LevelRenderState level, boolean renderOutline) {
        try {
            GpuTexture color = target.getColorTexture();
            GpuTexture depth = target.getDepthTexture();
            if (color == null || depth == null) {
                return false;
            }
            CommandEncoder encoder = RenderSystem.getDevice().createCommandEncoder();
            // Checked before anything is recorded. Once recordHostComposite
            // returns, native has taken the next composite_done value, and its
            // ring keeps the traced image until a submit signals it; past this
            // check the encoder's wait, execute and signal cannot refuse.
            if (!(encoder instanceof FrontendCommandEncoder frontend)
                || frontend.isInRenderPass()
                || !(frontend.backend() instanceof VulkanCommandEncoder vulkan)
                || !(color instanceof VulkanGpuTexture image)
                || !(target.getColorTextureView() instanceof VulkanGpuTextureView view)) {
                skipHostComposite("render pass open or not a Vulkan target", null);
                return false;
            }
            boolean depthWanted = weatherCamera != null && depth.getFormat() == GpuFormat.D32_FLOAT
                && depth instanceof VulkanGpuTexture && target.getDepthTextureView() instanceof VulkanGpuTextureView;
            VkCommandBuffer commands = null;
            VkCommandBuffer outlinedWorld = null;
            long[] sync = null;
            if (nativeCompositeFrameReady()) {
                // The selection and breaking effects move with their blocks. Capture them
                // before the hand and crosshair, so generated frames move them too.
                boolean blockOverlay = (renderOutline && level.blockOutlineRenderState != null)
                    || !level.blockBreakingRenderStates.isEmpty();
                if (depthWanted && blockOverlay && SpectraSettings.FRAME_GENERATION.value() != 0) {
                    outlinedWorld = vulkan.allocateAndBeginTransientCommandBuffer();
                }
                commands = vulkan.allocateAndBeginTransientCommandBuffer();
                sync = RendererNative.recordHostComposite(
                    commands.address(), outlinedWorld == null ? 0 : outlinedWorld.address(),
                    image.vkImage(), view.vkImageView(), target.width, target.height,
                    depthWanted ? ((VulkanGpuTexture) depth).vkImage() : 0L,
                    depthWanted ? ((VulkanGpuTextureView) target.getDepthTextureView()).vkImageView() : 0L,
                    depthWanted ? VanillaOverPass.depthA(weatherCamera) : 0.0f,
                    depthWanted ? VanillaOverPass.depthB(weatherCamera) : 0.0f);
                int ended = VK12.vkEndCommandBuffer(commands);
                int outlined = outlinedWorld == null ? VK12.VK_SUCCESS : VK12.vkEndCommandBuffer(outlinedWorld);
                if (ended != VK12.VK_SUCCESS || outlined != VK12.VK_SUCCESS) {
                    RendererNative.dxgiDiscardFrameSource();
                    if (sync != null) vulkan.signalSemaphore(sync[2], sync[3], VK_PIPELINE_STAGE_2_ALL_COMMANDS);
                    skipHostComposite("command buffer end", null);
                    clearHostTarget(target);
                    return false;
                }
            }
            if (sync == null) {
                // Nothing traced yet, or presentation is blocked: the world area
                // stays black, never vanilla and never a stale traced image.
                hostCompositeEmptyCount++;
                encoder.clearColorAndDepthTextures(color, HOST_EMPTY_COLOR, depth, 0.0);
                return false;
            }
            vulkan.waitSemaphore(sync[0], sync[1], VK_PIPELINE_STAGE_2_ALL_COMMANDS);
            vulkan.execute(commands);
            hostCompositeCount++;
            tracedThisFrame = true;
            try {
                if (sync[4] != 0) {
                    Profiler.get().popPush("radser2VanillaOver");
                    VanillaOverPass.render(target, level, weatherCamera, renderOutline);
                    if (outlinedWorld != null) vulkan.execute(outlinedWorld);
                    return true;
                }
            } finally {
                // The same timeline protects both the trace and the HUD-less target.
                vulkan.signalSemaphore(sync[2], sync[3], VK_PIPELINE_STAGE_2_ALL_COMMANDS);
            }
            // Reversed-Z: the hand pass expects a cleared main depth.
            encoder.clearDepthTexture(depth, 0.0);
        } catch (Throwable t) {
            tracedThisFrame = false;
            try { RendererNative.dxgiDiscardFrameSource(); } catch (LinkageError ignored) { }
            skipHostComposite("failed", t);
        }
        return false;
    }

    // Whether this frame's main target holds a traced image of the world.
    private static boolean tracedThisFrame;

    // The traced world as vanilla's hasRenderedAllSections finds its own: this
    // frame shows it, the world loader holds nothing, and native has no section
    // left to mesh or build. Render thread; never throws.
    public static boolean tracedWorldWhole() {
        if (!tracedThisFrame || WorldLoader.holding()) {
            return false;
        }
        try {
            long[] counters = RendererNative.runtimeCounters();
            return counters != null && counters.length >= RendererNative.COUNTER_COUNT
                && counters[RendererNative.COUNTER_SECTIONS_QUEUED_NOW]
                    + counters[RendererNative.COUNTER_SECTIONS_MESHING_NOW]
                    + counters[RendererNative.COUNTER_SECTIONS_AWAITING_BUILD_NOW]
                    + counters[RendererNative.COUNTER_SECTIONS_BUILDING_NOW] == 0;
        } catch (Throwable failure) {
            return false;
        }
    }

    private static void skipHostComposite(String reason, Throwable failure) {
        hostCompositeSkippedCount++;
        if (Long.bitCount(hostCompositeSkippedCount) == 1) {
            LOGGER.warn("RADSER2_HOST_COMPOSITE_SKIPPED skips={} reason={}", hostCompositeSkippedCount, reason, failure);
        }
    }

    public static long hostCompositeSkippedCount() {
        return hostCompositeSkippedCount;
    }

    // Render thread, at the top of Minecraft's loop, before it reads the game
    // clock for the frame (MinecraftFrameStartMixin).
    public static void frameStart() {
        if (observer != null) observer.loopStart();
        RegionRead.timeline(Minecraft.getInstance());
        // Without a world, nothing else runs native's frame upkeep: the title
        // screen's frames make the path tracer and apply the pack list ahead of a
        // load, and a world opening streams its scene in before it connects.
        if (rendererReady && rendererRuns() && Minecraft.getInstance().level == null) {
            try {
                RendererNative.worldLoadingFrame();
            } catch (Throwable t) {
                if (!worldlessFrameFailureLogged) {
                    worldlessFrameFailureLogged = true;
                    LOGGER.warn("RADSER2_WORLDLESS_FRAME failed", t);
                }
            }
        }
        warmPlayProtocol();
    }

    // The play protocol's packet codecs, made once on a daemon thread when the title
    // screen first shows. Otherwise a load's client makes them (GameProtocols' static
    // initializer, ~0.2 s in the 12-04 profile) between the spawn's chunks and the
    // login, which waits for them. Then the classes a load loads (preloadClasses).
    private static void warmPlayProtocol() {
        Minecraft client = Minecraft.getInstance();
        if (playProtocolWarmed || client.level != null || !client.isGameLoadFinished()) {
            return;
        }
        playProtocolWarmed = true;
        try {
            Thread warm = new Thread(() -> {
                try {
                    Class.forName(GameProtocols.class.getName(), true, GameProtocols.class.getClassLoader());
                } catch (Throwable ignored) {
                    // The load's client makes them, as before.
                }
                preloadClasses();
            }, "radser2-protocol-warm");
            warm.setDaemon(true);
            warm.start();
        } catch (Throwable ignored) {
        }
    }

    // The classes a world's load loads (renderer/load-classes.txt, made by
    // tools/load-classes.java), loaded here and not initialized, instead of on the
    // load's server and render threads: each new subclass or implementor makes the
    // JVM throw away compiled code that assumed there was none, which stopped every
    // thread for 80-280 ms in each 12-04 load. The JDK's classes the game's loader
    // passes on to its parent. A name the game no longer has is skipped.
    private static void preloadClasses() {
        long started = System.nanoTime();
        int loaded = 0;
        int missing = 0;
        ClassLoader loader = RendererClient.class.getClassLoader();
        try (InputStream list = RendererClient.class.getResourceAsStream("/renderer/load-classes.txt")) {
            if (list == null) {
                return;
            }
            BufferedReader names = new BufferedReader(new InputStreamReader(list, StandardCharsets.UTF_8));
            for (String name = names.readLine(); name != null; name = names.readLine()) {
                if (name.isBlank()) {
                    continue;
                }
                try {
                    Class.forName(name.strip(), false, loader);
                    loaded++;
                } catch (ClassNotFoundException | LinkageError | RuntimeException skipped) {
                    missing++;
                }
            }
        } catch (IOException | RuntimeException failed) {
            LOGGER.warn("RADSER2_CLASS_PRELOAD failed", failed);
        }
        LOGGER.info("RADSER2_CLASS_PRELOAD loaded={} missing={} millis={}", loaded, missing,
            (System.nanoTime() - started) / 1_000_000L);
    }

    // Never throws: a frame that is not traced is skipped and counted.
    private static boolean renderNativeFrame() {
        if (!rendererReady || nativePresentationState == NativePresentationState.BOOTSTRAP) {
            return false;
        }
        if (nativePresentationState != NativePresentationState.NATIVE_RENDERER_PRESENT || !nativePresentArmed) {
            // The world area stays black (compositeHostFrame).
            nativeFrameBlockedCount++;
            if (!nativePresentDisarmLogged) {
                nativePresentDisarmLogged = true;
                LOGGER.error(
                    "NATIVE_RENDERER_NATIVE_PRESENT_BLOCKED state={} reason={}",
                    nativePresentationState,
                    nativePresentDisarmedReason);
            }
            return false;
        }
        try {
            long beginStart = System.nanoTime();
            int beginDisposition = RendererNative.beginFrame();
            long beginNanos = System.nanoTime() - beginStart;
            long frameSerial = RendererNative.frameSerial();
            if (!NativeFrameDisposition.isRecorded(beginDisposition)) {
                if (observer != null) observer.recordFrame(beginNanos, -1L, beginDisposition, frameSerial);
                handleNativeFrameNotPresented("begin", beginDisposition);
                return false;
            }
            long presentStart = System.nanoTime();
            int presentDisposition = RendererNative.present();
            if (observer != null) observer.recordFrame(beginNanos, System.nanoTime() - presentStart, presentDisposition, frameSerial);
            if (!NativeFrameDisposition.isSubmitted(presentDisposition)) {
                handleNativeFrameNotPresented("present", presentDisposition);
                return false;
            }
            lastNativeFrameDisposition = presentDisposition;
            lastNativeFrameDispositionPhase = "present";
            if (!presentLogged) {
                presentLogged = true;
                LOGGER.info("PRESENT_OK first traced frame submitted for the host composite.");
            }
            return true;
        } catch (Throwable t) {
            // Skipped and counted; the next frame tries again.
            nativeFrameFailedCount++;
            lastNativeFrameDisposition = NativeFrameDisposition.FAILED;
            lastNativeFrameDispositionPhase = "java";
            if (!frameErrorLogged) {
                frameErrorLogged = true;
                LOGGER.error("Native Renderer native frame failed", t);
            }
            return false;
        }
    }

    // From the next frame Minecraft draws the world itself (hostCompositeActive);
    // the player is told why the picture changed.
    private static void tellRendererStopped() {
        Minecraft client = Minecraft.getInstance();
        if (client == null) return;
        SystemToast.add(client.gui.toastManager(), new SystemToast.SystemToastId(20_000L),
            Component.literal("Spectra stopped for this session"),
            Component.literal("Minecraft is drawing the world itself. renderer/logs/engine.log says why."));
    }

    private static void handleNativeFrameNotPresented(String phase, int disposition) {
        switch (disposition) {
            case NativeFrameDisposition.WORLD_PENDING -> nativeFrameWorldPendingCount++;
            case NativeFrameDisposition.GPU_BACKPRESSURE -> nativeFrameGpuBackpressureCount++;
            case NativeFrameDisposition.WSI_TRANSIENT -> nativeFrameWsiTransientCount++;
            case NativeFrameDisposition.FATAL -> {
                // Native blocked its device: no later frame can present.
                nativeFrameBlockedCount++;
                nativePresentationState = NativePresentationState.NATIVE_RENDERER_BLOCKED;
                nativePresentArmed = false;
                nativePresentDisarmLogged = false;
                nativePresentDisarmedReason = "native-" + phase + "-fatal";
                markLifecycle("native-frame-blocked", "native-frame-blocked", null);
                tellRendererStopped();
            }
            default -> nativeFrameFailedCount++;
        }
        if (lastLoggedNativeFrameDisposition != disposition
            || !lastLoggedNativeFrameDispositionPhase.equals(phase)) {
            LOGGER.warn(
                "NATIVE_RENDERER_FRAME_NOT_PRESENTED phase={} disposition={}",
                phase,
                NativeFrameDisposition.name(disposition));
            lastLoggedNativeFrameDisposition = disposition;
            lastLoggedNativeFrameDispositionPhase = phase;
        }
        lastNativeFrameDisposition = disposition;
        lastNativeFrameDispositionPhase = phase;
    }

    public static void shutdownNative() {
        if (!nativeLoaded) {
            return;
        }
        try {
            markLifecycle("native-shutdown-requested", "native-shutdown-requested", null);
            RendererNative.shutdown();
        } catch (Throwable t) {
            markLifecycle("native-shutdown-failed", "native-shutdown-failed", t);
            LOGGER.warn("Native Renderer native shutdown failed", t);
        } finally {
            rendererReady = false;
        }
    }

    private static boolean vanillaSuppressionReady() {
        return false;
    }

    private static boolean nativeCompositeFrameReady() {
        return nativePresentationState == NativePresentationState.NATIVE_RENDERER_PRESENT && nativePresentArmed;
    }

    public static String lifecycleStatusJson() {
        Minecraft client = Minecraft.getInstance();
        boolean inGame = client.level != null;
        return LifecycleStatusJson.status(new LifecycleStatusJson.Input(
            lifecyclePhase,
            nativeLoaded,
            rendererReady,
            nativePresentationState.name(),
            frameContentMode.name(),
            frameContentReason,
            nativePresentArmed,
            nativePresentDisarmedReason,
            nativeFrameWorldPendingCount,
            nativeFrameGpuBackpressureCount,
            nativeFrameWsiTransientCount,
            nativeFrameFailedCount,
            nativeFrameBlockedCount,
            NativeFrameDisposition.name(lastNativeFrameDisposition),
            lastNativeFrameDispositionPhase,
            inGame,
            worldState,
            lastWorldDimension,
            worldTransitions,
            lastWindowWidth,
            lastWindowHeight,
            resizeEvents,
            lastLifecycleEvent,
            lastLifecycleError,
            lifecycleUpdatedMillis,
            runtimeDir == null ? "" : runtimeDir.toString(),
            renderFrameExportStatus.statusObject()));
    }

    public static String sceneStatusJson() {
        return SceneStatusJson.status(new SceneStatusJson.Input(
            sceneAvailable,
            sceneFrameIndex,
            sceneUpdatedMillis,
            lastSceneError,
            cameraX,
            cameraY,
            cameraZ,
            cameraYaw,
            cameraPitch,
            cameraRoll,
            cameraAspectRatio,
            sceneDimension,
            sceneWorldDayTime,
            sceneWorldGameTime,
            sceneWeather));
    }

    public static void recordFatalNativeAsyncFailure(String event, Throwable error) {
        recordNativeHookFailure(event, error);
    }

    // What a Spectra handler throws (a tick, a chunk event) stays out of
    // vanilla, where it would crash the game or drop the connection: Spectra
    // stops for the session, Minecraft draws the world from the next frame,
    // and the player is told once.
    public static void stopForSession(String event, Throwable error) {
        boolean wasActive = hostCompositeActive();
        RegionRead.release();
        recordNativeHookFailure(event, error);
        if (wasActive) {
            tellRendererStopped();
        }
    }

    public static String sceneStateStatusJson() {
        return RendererNative.safeStatusJson();
    }

    public static String captureStatusJson() {
        boolean vanillaWorldSuppressed = vanillaSuppressionReady();
        return CaptureStatusJson.captureStatus(
            CaptureStatusJson.disabledMaterialSidecarStatus(),
            new CaptureStatusJson.VanillaSuppressionStatus(
                vanillaWorldSuppressed,
                nativeCompositeFrameReady(),
                vanillaWorldSuppressionCount,
                vanillaWorldLastSuppressedMillis));
    }

    private static void observeWindow(Minecraft client) {
        Window window = client.getWindow();
        int width = window.getWidth();
        int height = window.getHeight();
        if (width == lastWindowWidth && height == lastWindowHeight) {
            return;
        }

        boolean firstObservation = lastWindowWidth < 0 || lastWindowHeight < 0;
        recordWindowSize(width, height, firstObservation ? "window-size-observed" : "window-resized");
    }

    private static void recordWindowSize(int width, int height, String event) {
        lastWindowWidth = width;
        lastWindowHeight = height;
        resizeEvents++;
        markLifecycle(event, lifecyclePhase, null);
    }

    // One session to a connection, whatever its dimensions: native keeps what it holds
    // of one across a trip to another, and the same world comes back the same.
    public static long worldSessionId(ClientLevel level) {
        if (level == null) {
            return 0L;
        }
        synchronized (WORLD_SESSION_LOCK) {
            Long existing = worldSessionIds.get(level);
            if (existing != null) {
                return existing.longValue();
            }
            ClientPacketListener connection = Minecraft.getInstance().getConnection();
            if (connection == null || connection != sessionConnection.get()) {
                long opened = openedSessionId;
                openedSessionId = 0L;
                if (opened != 0L && opened == nextWorldSessionId && RegionRead.opened(level)) {
                    // The world's own server: what native read as it opened is this level's.
                    sessionConnectionId = opened;
                } else {
                    if (nextWorldSessionId < Long.MAX_VALUE) {
                        nextWorldSessionId++;
                    }
                    sessionConnectionId = Math.max(1L, nextWorldSessionId);
                }
                sessionConnection = new WeakReference<>(connection);
            }
            worldSessionIds.put(level, sessionConnectionId);
            return sessionConnectionId;
        }
    }

    public static boolean nativeLoaded() {
        return nativeLoaded;
    }

    // Render thread, as a world's server is made (RegionRead.open): a new
    // session, native in the world from here, its builds flat out where the
    // world loader will hold its screen. 0 without a renderer.
    public static long openWorldSession(String dimension) {
        if (!hostCompositeActive()) {
            return 0L;
        }
        long id;
        synchronized (WORLD_SESSION_LOCK) {
            if (nextWorldSessionId < Long.MAX_VALUE) {
                nextWorldSessionId++;
            }
            id = Math.max(1L, nextWorldSessionId);
            openedSessionId = id;
        }
        notifyNativeWorldState(true, dimension, "opening", id);
        if (SpectraSettings.WHOLE_WORLD_LOAD.on()) {
            RendererNative.setWorldLoading(true);
        }
        return id;
    }

    // Render thread: a world opened (openWorldSession) that will not connect, or
    // whose read could not begin; native leaves it as it leaves a world.
    public static void endOpenedWorldSession() {
        synchronized (WORLD_SESSION_LOCK) {
            if (openedSessionId == 0L) {
                return;
            }
            openedSessionId = 0L;
        }
        try {
            RendererNative.setWorldLoading(false);
        } catch (Throwable ignored) { }
        notifyNativeWorldState(false, "", "out-of-world", 0L);
    }

    // What gates capture: once Spectra stopped for the session, nothing more of
    // the world is encoded or sent.
    public static boolean nativeWorldSessionObserved(ClientLevel level) {
        if (level == null || !worldStateObserved || !lastInGame || level != lastWorldLevel
            || nativePresentationState == NativePresentationState.NATIVE_RENDERER_BLOCKED) {
            return false;
        }
        return activeWorldSessionId == worldSessionId(level);
    }

    public static String dimensionName(ClientLevel level) {
        if (level == null) {
            return "";
        }
        try {
            return level.dimension().toString();
        } catch (Throwable t) {
            return "unknown";
        }
    }

    private static void observeWorld(Minecraft client) {
        ClientLevel level = client.level;
        boolean inGame = level != null;
        if (!inGame && openedSessionId != 0L && client.getSingleplayerServer() == null) {
            // The world opened failed to load, or was left before it connected.
            RegionRead.abandon();
            endOpenedWorldSession();
        }
        String dimension = inGame ? dimensionName(level) : "";
        long sessionId = inGame ? worldSessionId(level) : 0L;
        if (worldStateObserved
            && inGame == lastInGame
            && dimension.equals(lastWorldDimension)
            && level == lastWorldLevel
            && sessionId == activeWorldSessionId) {
            return;
        }

        boolean firstObservation = !worldStateObserved;
        boolean inGameChanged = inGame != lastInGame;
        boolean levelChanged = level != lastWorldLevel;
        worldStateObserved = true;
        lastInGame = inGame;
        lastWorldLevel = level;
        consecutiveErrors = 0;
        stalledSince = errorsSince = nextStallWarning = 0L;
        if (!inGame && inGameChanged) RegionRead.release();
        lastWorldDimension = dimension;
        activeWorldSessionId = sessionId;
        worldTransitions = (int) Math.min(Integer.MAX_VALUE, sessionId);
        worldState = inGame ? "in-world" : "out-of-world";

        String event = firstObservation
            ? "world-state-observed"
            : (inGameChanged ? (inGame ? "world-entered" : "world-exited")
                : (levelChanged ? "world-session-changed" : "world-dimension-changed"));
        notifyNativeWorldState(inGame, dimension, worldState, sessionId);
        if (!inGame) {
            // A world left mid-load leaves no hold behind for the menus and the next.
            WorldLoader.release(client);
        }
        if (inGame) {
            long replayStart = System.nanoTime();
            ColumnCapture.sendBiomeColors(level);
            int columns = ClientChunkLifecycleBridge.replayLoadedTerrain(level);
            LOGGER.info(
                "NATIVE_RENDERER_TERRAIN_REPLAY columns={} micros={}",
                columns,
                (System.nanoTime() - replayStart) / 1_000L);
        }
        markLifecycle(event, lifecyclePhase, null);
    }

    private static void observeScene(Minecraft client) {
        try {
            updateFrameContentMode(client);
            if (client.level == null || client.player == null) {
                sceneAvailable = false;
                sceneDimension = "";
                sceneWeather = "none";
                sceneUpdatedMillis = System.currentTimeMillis();
                return;
            }

            cameraX = client.player.getX();
            cameraY = client.player.getY();
            cameraZ = client.player.getZ();
            cameraYaw = client.player.getYRot();
            cameraPitch = client.player.getXRot();
            cameraRoll = 0.0f;
            cameraAspectRatio = lastWindowHeight > 0 ? (float) lastWindowWidth / (float) lastWindowHeight : 0.0f;
            sceneDimension = currentDimensionName(client);
            sceneWorldGameTime = client.level.getLevelData().getGameTime();
            sceneWorldDayTime = client.level.getOverworldClockTime();
            sceneWeather = currentWeatherName(client);
            sceneAvailable = true;
            lastSceneError = "";
            sceneUpdatedMillis = System.currentTimeMillis();
            if (sceneFrameIndex < Long.MAX_VALUE) {
                sceneFrameIndex++;
            }
        } catch (Throwable t) {
            sceneAvailable = false;
            lastSceneError = errorMessage(t);
            sceneUpdatedMillis = System.currentTimeMillis();
        }
    }

    public static void exportRenderFrameCamera(GameRenderer gameRenderer) {
        if (!rendererRuns()) {
            return;
        }
        renderFrameExportStatus.recordAttempt();
        // A frame without a camera packet sends no entities, particles or
        // weather.
        EntityFrameExport.clearStamp();
        ParticleFrameExport.clearStamp();
        WeatherFrameExport.clearStamp();
        try {
            Minecraft client = Minecraft.getInstance();
            if (client == null) {
                invalidateNativeRenderFrameIfNeeded("render-frame-client-unavailable");
                renderFrameExportStatus.recordSkippedNoWorld();
                return;
            }
            updateFrameContentMode(client);
            if (frameContentMode == FrameContentMode.DIAGNOSTIC
                && client.level == null
                && client.gui.screen() == null
                && rendererReady) {
                // Minecraft removes the world-selection screen for a short
                // handoff before installing ClientLevel. Do not let that
                // transient gap invalidate the last complete UI packet and
                // leave native with an empty DIAGNOSTIC frame.
                frameContentMode = FrameContentMode.LOADING_OVERLAY;
                frameContentReason = "client-transition";
            }
            boolean worldAvailable = client.level != null && client.player != null;
            if (!worldAvailable
                && (frameContentMode == FrameContentMode.SCREEN
                    || frameContentMode == FrameContentMode.LOADING_OVERLAY)) {
                if (nativeFrameSubmissionValid
                    && nativeFrameSubmittedContentMode != frameContentMode) {
                    invalidateNativeRenderFrameIfNeeded("render-frame-content-mode-changed");
                }
                long frameId = renderFrameExportStatus.allocateFrameId();
                submitMinecraftFrameFacts(client, null, null, frameId);
                nativeFrameSubmissionValid = true;
                nativeFrameSubmittedContentMode = frameContentMode;
                renderFrameExportStatus.recordScreenFactsSubmitted(frameId);
                return;
            }
            if (!worldAvailable || gameRenderer == null) {
                invalidateNativeRenderFrameIfNeeded("render-frame-world-unavailable");
                renderFrameExportStatus.recordSkippedNoWorld();
                return;
            }
            Camera camera = gameRenderer.mainCamera();
            if (camera == null) {
                frameContentMode = FrameContentMode.LOADING_OVERLAY;
                frameContentReason = "camera-loading";
                long frameId = renderFrameExportStatus.allocateFrameId();
                submitMinecraftFrameFacts(client, null, gameRenderer, frameId);
                nativeFrameSubmissionValid = true;
                nativeFrameSubmittedContentMode = FrameContentMode.LOADING_OVERLAY;
                renderFrameExportStatus.recordScreenFactsSubmitted(frameId);
                renderFrameExportStatus.recordSkippedNoCamera();
                return;
            }
            long frameId = renderFrameExportStatus.allocateFrameId();
            long resourceGeneration = ResourceSourceManifestCapture.currentGeneration();
            RenderFrameSnapshotCapture.Capture frameSnapshot = RenderFrameSnapshotCapture.encode(
                client,
                gameRenderer,
                camera,
                frameId,
                activeWorldSessionId,
                resourceGeneration,
                currentDimensionName(client),
                lastWindowWidth,
                lastWindowHeight);
            if (frameSnapshot == null) {
                frameContentMode = FrameContentMode.LOADING_OVERLAY;
                frameContentReason = "render-frame-loading";
                submitMinecraftFrameFacts(client, null, gameRenderer, frameId);
                nativeFrameSubmissionValid = true;
                nativeFrameSubmittedContentMode = FrameContentMode.LOADING_OVERLAY;
                renderFrameExportStatus.recordScreenFactsSubmitted(frameId);
                renderFrameExportStatus.recordSkippedSnapshotUnavailable();
                return;
            }
            Vec3 position = frameSnapshot.position;
            cameraX = position.x;
            cameraY = position.y;
            cameraZ = position.z;
            cameraYaw = camera.yRot();
            cameraPitch = camera.xRot();
            cameraRoll = 0.0f;
            cameraAspectRatio = frameSnapshot.aspectRatio;
            RendererNative.submitFrameSnapshot(frameSnapshot.packet);
            EntityFrameExport.stamp(frameId, activeWorldSessionId, resourceGeneration, position);
            ParticleFrameExport.stamp(frameId, activeWorldSessionId, resourceGeneration);
            WeatherFrameExport.stamp(frameId, activeWorldSessionId, resourceGeneration, position);
            nativeFrameSubmissionValid = true;
            renderFrameExportStatus.recordCameraPacketSubmitted(frameId);
            submitMinecraftFrameFacts(client, camera, gameRenderer, frameId);
            nativeFrameSubmittedContentMode = FrameContentMode.WORLD;
            renderFrameExportStatus.recordCompleteFrame(frameId);
        } catch (Throwable t) {
            // The frame is skipped and counted; the next one exports again.
            // Native throws here only when validate_packet refuses a packet
            // (a stale world or resource generation, a malformed field); a
            // lost device reaches Java as a FATAL beginFrame or present. Only
            // a LinkageError blocks: a missing JNI entry point or a class that
            // failed to load fails every later frame the same way.
            EntityFrameExport.clearStamp();
            ParticleFrameExport.clearStamp();
            WeatherFrameExport.clearStamp();
            invalidateNativeRenderFrameAfterFailure();
            long failures = renderFrameExportStatus.recordFailure(t);
            if (t instanceof LinkageError) {
                recordNativeHookFailure("native-render-frame-camera-failed", t);
            } else if (Long.bitCount(failures) == 1) {
                LOGGER.warn("RADSER2_RENDER_FRAME_EXPORT_FAILED failures={}; frame skipped", failures, t);
            }
        }
    }

    private static void submitMinecraftFrameFacts(
        Minecraft client,
        Camera camera,
        GameRenderer gameRenderer,
        long frameId) {
        ByteBuffer minecraftFrameFacts = MinecraftFrameFactsCapture.encode(
                client,
                camera,
                gameRenderer,
                frameId,
                activeWorldSessionId,
                ResourceSourceManifestCapture.currentGeneration(),
                frameContentMode.name(),
                frameContentReason);
        RendererNative.submitMinecraftFrameFacts(minecraftFrameFacts);
        renderFrameExportStatus.recordFactsPacketSubmitted(frameId);
    }

    private static void invalidateNativeRenderFrameIfNeeded(String reason) {
        if (!nativeFrameSubmissionValid) {
            return;
        }
        RendererNative.invalidateRenderFrame(reason);
        nativeFrameSubmissionValid = false;
        nativeFrameSubmittedContentMode = FrameContentMode.DIAGNOSTIC;
        renderFrameExportStatus.recordNativeInvalidation(reason);
    }

    private static void invalidateNativeRenderFrameAfterFailure() {
        try {
            invalidateNativeRenderFrameIfNeeded("render-frame-export-failed");
        } catch (Throwable invalidationFailure) {
            LOGGER.error("Native Renderer render-frame invalidation failed after an export failure", invalidationFailure);
        }
    }

    private static void updateFrameContentMode(Minecraft client) {
        Object overlay = client.gui.overlay();
        if (client.level != null && client.player != null) {
            frameContentMode = FrameContentMode.WORLD;
            frameContentReason = currentDimensionName(client);
        } else if (overlay instanceof LoadingOverlay loadingOverlay) {
            frameContentMode = FrameContentMode.LOADING_OVERLAY;
            frameContentReason = loadingOverlay.getClass().getSimpleName();
        } else if (client.gui.screen() != null) {
            frameContentMode = FrameContentMode.SCREEN;
            frameContentReason = client.gui.screen().getClass().getSimpleName();
        } else if (client.level != null && client.player != null) {
            frameContentMode = FrameContentMode.WORLD;
            frameContentReason = currentDimensionName(client);
        } else if (client.level != null) {
            // The integrated world becomes visible before the client player and
            // camera are installed. Keep the native presentation lane alive with
            // a real loading packet during that short transition; DIAGNOSTIC has
            // no frame payload and is intentionally fail-closed.
            frameContentMode = FrameContentMode.LOADING_OVERLAY;
            frameContentReason = "world-loading";
        } else if (rendererReady) {
            frameContentMode = FrameContentMode.LOADING_OVERLAY;
            frameContentReason = "client-transition";
        } else {
            frameContentMode = FrameContentMode.DIAGNOSTIC;
            frameContentReason = "no-world-or-screen";
        }
        String screenClass = client.gui.screen() == null ? "none" : client.gui.screen().getClass().getName();
        String overlayClass = overlay == null ? "none" : overlay.getClass().getName();
        String signature = frameContentMode.name()
            + "|reason=" + frameContentReason
            + "|level=" + (client.level != null)
            + "|player=" + (client.player != null)
            + "|screen=" + screenClass
            + "|overlay=" + overlayClass;
        if (!signature.equals(lastLoggedFrameContentSignature)) {
            lastLoggedFrameContentSignature = signature;
            LOGGER.info("NATIVE_RENDERER_FRAME_CONTENT {}", signature);
        }
    }

    private static void notifyNativeWorldState(boolean inWorld, String dimension, String state, long worldSessionId) {
        if (!nativeLoaded) {
            return;
        }
        try {
            RendererNative.notifyWorldState(inWorld, dimension, state, worldSessionId);
            nativeFrameSubmissionValid = false;
            nativeFrameSubmittedContentMode = FrameContentMode.DIAGNOSTIC;
        } catch (Throwable t) {
            recordNativeHookFailure("native-world-state-failed", t);
        }
    }

    private static void recordNativeHookFailure(String event, Throwable error) {
        markLifecycle(event, lifecyclePhase, error);
        nativeRequiredHookFailed = true;
        nativePresentationState = NativePresentationState.NATIVE_RENDERER_BLOCKED;
        nativePresentArmed = false;
        nativePresentDisarmLogged = false;
        nativePresentDisarmedReason = event + ":" + errorMessage(error);
        if (!nativeHookErrorLogged) {
            nativeHookErrorLogged = true;
            LOGGER.error("Native Renderer required native lifecycle hook failed; presentation blocked", error);
        }
    }

    private static String currentDimensionName(Minecraft client) {
        try {
            return client.level.dimension().toString();
        } catch (Throwable t) {
            return "unknown";
        }
    }

    private static String currentWeatherName(Minecraft client) {
        try {
            if (client.level.isThundering()) {
                return "thunder";
            }
            if (client.level.isRaining()) {
                return "rain";
            }
            return "clear";
        } catch (Throwable t) {
            return "unknown";
        }
    }

    private static void markLifecycle(String event, String phase, Throwable error) {
        lifecyclePhase = phase;
        lastLifecycleEvent = event;
        lifecycleUpdatedMillis = System.currentTimeMillis();
        lastLifecycleError = error == null ? "" : errorMessage(error);
        LOGGER.info("NATIVE_RENDERER_LIFECYCLE event={} phase={}", event, phase);
    }

    private static String errorMessage(Throwable error) {
        String message = error.getMessage();
        if (message == null || message.isBlank()) {
            return error.getClass().getSimpleName();
        }
        return message;
    }

}
