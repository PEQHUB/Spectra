package renderer.client.nativebridge;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

public final class RendererNative {
    private static final String LIBRARY = "renderer_runtime.dll";
    private static Path loaded;

    private RendererNative() {
    }

    // Extracts the renderer DLL from the jar into runtimeDir and loads it, once
    // a process: before Minecraft starts, the setup (renderer.client.setup.
    // RuntimeFiles) loads it to ask what is missing, and the client
    // initializer then finds it loaded.
    public static synchronized Path load(Path runtimeDir) throws IOException {
        if (loaded != null) return loaded;
        Path target = runtimeDir.resolve(LIBRARY);
        try (InputStream stream = RendererNative.class.getResourceAsStream("/" + LIBRARY)) {
            if (stream == null) throw new IOException("Missing native resource: " + LIBRARY);
            Files.createDirectories(runtimeDir);
            Files.copy(stream, target, StandardCopyOption.REPLACE_EXISTING);
        }
        System.load(target.toAbsolutePath().toString());
        loaded = target;
        return target;
    }

    public static native void initPaths(String gameDir, String runtimeDir);
    // Lets native worker threads read the packs it cannot open itself
    // through renderer.client.capture.section.ForwardedPacks.
    public static native void bindForwardedPacks();

    // Shared VkDevice: Minecraft's renderpearl backend creates its instance and
    // device through these instead of vkCreateInstance/vkCreateDevice. Arguments
    // are LWJGL struct/buffer addresses; the result is a VkResult.
    public static native int createSharedInstance(long createInfo, long allocator, long instanceOut);

    public static native int createSharedDevice(
        long physicalDevice, long createInfo, long allocator, long deviceOut);

    public static native String sharedDeviceError();

    // Null when a device here can host the renderer; otherwise {why, device
    // name, PCI vendor ID in hex} (native/src/seam/shared_device_jni.cpp).
    public static native String[] unsupportedDevice();

    // DXGI flip-model presentation (GOAL.md "Host composite", C7): Minecraft's
    // window presents through the renderer's own FLIP_DISCARD swapchain on its
    // HWND (presentation.FlipGpuSurface). presentMode is a DXGI_PRESENT_*
    // constant. After failure, dxgiStop() must succeed before vanilla starts.
    public static native boolean dxgiStart(long hwnd, int queueFamily, int width, int height, int presentMode);

    public static native boolean dxgiConfigure(int width, int height, int presentMode, boolean hdr, float peakNits);

    public static native boolean dxgiNeedsConfigure();
    // {active HDR10, DXGI colour-space enum, display MaxLuminance nits, peak/203,
    // hardware-composition flags or -1}.
    public static native double[] dxgiOutputInfo();
    public static native boolean dxgiRequestCapture();
    public static native int dxgiWriteCapture(String path); // 0 pending, 1 saved, -1 failed
    public static native byte[] dxgiReadCapture(); // null pending, empty failed, otherwise HDR10 DDS
    public static native void dxgiCancelDraw(boolean enqueued);
    public static native void dxgiDiscardFrameSource();

    // The top of Minecraft's loop, before it pumps its messages: the frame's
    // Streamline token, which names the PC Latency pings of its pumps.
    public static native void dxgiOpenFrame();
    public static native void dxgiInputPolled();

    // After the frame's packets and ticks, before Minecraft polls input
    // again: its frame limit (0 or 260+ unlimited) for Reflex's limiter;
    // with Reflex's low latency and no frames generated the just-in-time
    // pacer's sleep, planned with the ticks this frame ran and the next will
    // run (native/src/present/frame_pacer.h), else the frame-latency waitable
    // while the presenter owns one (not with frame generation); then
    // Streamline's Reflex sleep and SIMULATION_START
    // (native/src/present/streamline.h). True when Reflex limits frames, so
    // Minecraft's own limiter must not.
    public static native boolean dxgiBeginFrame(int frameLimit, int ticksThisFrame, int ticksNextFrame);

    // Where Minecraft acquires its image: the frame-latency wait of a frame
    // that did not begin through dxgiBeginFrame (one Minecraft renders
    // outside its loop). False on timeout or when no waitable is available.
    public static native boolean dxgiWaitFrameLatency();

    // A Reflex/PCL marker (MARKER_*) of the frame dxgiOpenFrame opened.
    public static native void dxgiMark(int marker);

    // Whether DLSS Frame Generation may generate from this frame: it shows the
    // world with no screen open and no full-frame effect. After rendering.
    public static native void dxgiSetGameplay(boolean gameplay);

    // Minecraft is about to change its window (fullscreen). True while DLSS
    // Frame Generation ran at the last present: it is turned off, and the
    // change must wait for the next frame.
    public static native boolean dxgiDeferWindowChange();

    // Spectra's Frame Generation & Latency settings; any thread, applied at
    // the next frame (a frame generation on/off makes a new swapchain).
    public static native void dxgiSetPacing(int reflexMode, int frameGenerationMode, int framesToGenerate,
        float dynamicTargetFps, boolean uiRecomposition, boolean showOnlyGenerated);

    // What this system supports, indexed by the PACING_* constants.
    public static native long[] dxgiPacingSupport();

    public static final int MARKER_RENDER_SUBMIT_START = 0;
    public static final int MARKER_TRIGGER_FLASH = 4;

    public static final int PACING_STREAMLINE = 0;     // 1: Streamline attached to the presenter
    public static final int PACING_REFLEX = 1;         // 1: Reflex runs on this GPU
    public static final int PACING_LOW_LATENCY = 2;    // 1: Reflex Low Latency available (UI)
    public static final int PACING_FRAME_GENERATION = 3; // 1: DLSS-G supported
    public static final int PACING_MAX_MULTIPLIER = 4; // presented frames per rendered, e.g. 4 for 4x
    public static final int PACING_DYNAMIC = 5;        // 1: Dynamic Multi Frame Generation supported
    public static final int PACING_VSYNC = 6;          // 1: VSync with frame generation supported
    public static final int PACING_GENERATING = 7;     // 1: the last frame generated frames
    public static final int PACING_STATUS = 8;         // DLSSGStatus bits of the last frame
    public static final int PACING_COUNT = 9;

    // Records PresentPS from Minecraft main into the presenter's shared ring. Returns
    // {waitSemaphore, waitValue, signalSemaphore, signalValue} for the submit,
    // or null when nothing was recorded.
    public static native long[] dxgiRecordPresent(
        long commandBuffer, long sourceView, int sourceWidth, int sourceHeight, boolean sourceHdr);

    // The present's number (1, 2, ...), or 0 when the frame was skipped.
    public static native long dxgiPresent();

    // Bench: four values a present: its number, System.nanoTime() when its
    // copy into the back buffer ended (when a tearing flip shows it), and the
    // copy's begin and end on the GPU's own clock in nanoseconds; oldest first.
    public static native long[] dxgiDrainDisplayNanos();

    // Bench: eleven values a frame whose trace the just-in-time pacer timed
    // (native/src/present/frame_pacer.h FrameRecord), on System.nanoTime()'s
    // clock: when it reached its wait, its planned wake (0: none) and its
    // wake, its trace's submit, its present's return, its trace's begin and
    // end on the GPU, ticks this frame and next, final input poll, recent frame generation status.
    public static native long[] dxgiDrainPacerFrames();

    // True only after releasing everything, including the swapchain; false
    // keeps the failed presenter for a later drain retry.
    public static native boolean dxgiStop();

    public static native boolean dxgiFailed();

    // Counts since the previous call, indexed by the PRESENT_STAT_* constants.
    public static native long[] dxgiDrainStats();

    // The start-up summary, or the reason of the last failure.
    public static native String dxgiReport();

    public static final int DXGI_PRESENT_FIFO = 0;
    public static final int DXGI_PRESENT_IMMEDIATE = 1;
    public static final int DXGI_PRESENT_MAILBOX = 2;

    // DXGI_FRAME_PRESENTATION_MODE, or -1 when not reported.
    public static final int PRESENT_STAT_MODE = 0;
    public static final int PRESENT_STAT_PRESENTS = 1;
    public static final int PRESENT_STAT_SKIPS = 2;
    public static final int PRESENT_STAT_COPY_SAMPLES = 3;
    public static final int PRESENT_STAT_COPY_NANOS_SUM = 4;
    public static final int PRESENT_STAT_COPY_NANOS_MAX = 5;
    public static final int PRESENT_STAT_TEARING = 6;
    public static final int PRESENT_STAT_LATENCY_WAITS = 7;
    public static final int PRESENT_STAT_LATENCY_WAIT_NANOS_SUM = 8;
    public static final int PRESENT_STAT_LATENCY_WAIT_NANOS_MAX = 9;
    public static final int PRESENT_STAT_LATENCY_TIMEOUTS = 10;
    public static final int PRESENT_STAT_OCCLUDED = 11;
    // Streamline: frames Minecraft rendered, frames shown (rendered and
    // generated), generated frames, the Reflex sleep (sum and max, ns), the
    // driver's latency reports (count, sum of simulation start to GPU render
    // end and of GPU active render time, us), PC latency pings, flash
    // markers, failed calls and the last frame's DLSSGStatus.
    public static final int PRESENT_STAT_FRAMES = 12;
    public static final int PRESENT_STAT_SHOWN = 13;
    public static final int PRESENT_STAT_GENERATED = 14;
    public static final int PRESENT_STAT_SLEEP_NANOS_SUM = 15;
    public static final int PRESENT_STAT_SLEEP_NANOS_MAX = 16;
    public static final int PRESENT_STAT_LATENCY_SAMPLES = 17;
    public static final int PRESENT_STAT_LATENCY_MICROS_SUM = 18;
    public static final int PRESENT_STAT_GPU_RENDER_MICROS_SUM = 19;
    public static final int PRESENT_STAT_PINGS = 20;
    public static final int PRESENT_STAT_FLASHES = 21;
    public static final int PRESENT_STAT_STREAMLINE_FAILURES = 22;
    public static final int PRESENT_STAT_FRAME_GENERATION_STATUS = 23;
    // The just-in-time pacer: frames it slept (and the sleep's sum and max,
    // ns), traces it timed, their wait in the queue (sum, ns), and those that
    // began after the queue ran dry (count and idle sum, ns).
    public static final int PRESENT_STAT_PACED_FRAMES = 24;
    public static final int PRESENT_STAT_PACER_SLEEP_NANOS_SUM = 25;
    public static final int PRESENT_STAT_PACER_SLEEP_NANOS_MAX = 26;
    public static final int PRESENT_STAT_PACER_TRACES = 27;
    public static final int PRESENT_STAT_PACER_QUEUED_NANOS_SUM = 28;
    public static final int PRESENT_STAT_PACER_STARVED = 29;
    public static final int PRESENT_STAT_PACER_IDLE_NANOS_SUM = 30;
    // DLSS Frame Generation on the GPU, per present it generated from
    // (count, sum and max, ns).
    public static final int PRESENT_STAT_FRAME_GENERATION_SAMPLES = 31;
    public static final int PRESENT_STAT_FRAME_GENERATION_NANOS_SUM = 32;
    public static final int PRESENT_STAT_FRAME_GENERATION_NANOS_MAX = 33;
    public static final int PRESENT_STAT_COUNT = 34;

    // Host composite (GOAL.md): Minecraft keeps its window and present;
    // the renderer traces into width x height images composited into its frame.
    // SDR only at init; HDR native pipelines are lazy at the drained transaction.
    public static native void initRendererHost(int width, int height);

    // Drained surface transaction only; creates HDR once on demand, never in a draw.
    public static native boolean setHostOutputHdr(boolean hdr, float peak);

    // Ten float4 records (present::OutputControls); copies constants, never reallocates. The first
    // choice of PsychoV35 or PsychoV32 for an output makes its composite pipelines.
    public static native boolean setOutputOptions(ByteBuffer options);

    // The settings packet (contracts/include/r2/r2_settings.h, encoded by
    // renderer.seam.R2Settings) in the first `bytes` of a direct buffer:
    // applied whole for the next frame, or refused (false) with the reason in
    // the engine log.
    public static native boolean setRendererSettings(ByteBuffer packet, int bytes);

    // DLSS Ray Reconstruction: 0 Off, 1 Ultra Performance, 2 Performance,
    // 3 Balanced, 4 Quality, 5 DLAA. Any thread; the next frame applies it.
    // False, and counted, for anything else.
    public static native boolean setRayReconstruction(int quality);

    // Effective mip bias on the last trace, or NaN before the first one.
    public static native float textureLodBias();

    // Ray Reconstruction runs through OpenRR on this device (native/src/ngx/
    // openrr.h), which has one model. Any thread.
    public static native boolean openRrServing();

    // Spectra Boost: Spectra's kernels in place of DLSS Frame Generation's
    // where they write the same bytes (native/src/present/dlssg_kernels.h).
    // Any thread; the next launch takes it.
    public static native void setBoost(boolean on);

    // Indexed by BOOST_*.
    public static native long[] boostCounts();
    public static final int BOOST_FG_READY = 0;        // Frame Generation's kernels with Spectra's ready
    public static final int BOOST_FG_NAMED = 1;        // the kernels Spectra has its own for
    public static final int BOOST_FG_MODULES = 2;      // Frame Generation's modules now; 0 before it starts
    public static final int BOOST_FG_REFUSED = 3;      // 1: the GPU refused Spectra's (not an RTX 50)
    public static final int BOOST_FG_UNHOOKED = 4;     // 1: the driver could not be hooked
    public static final int BOOST_FG_LAUNCHES = 5;     // Frame Generation's kernel launches so far
    public static final int BOOST_FG_SUBSTITUTED = 6;  // of them, Spectra's in place of NVIDIA's
    public static final int BOOST_FG_KEPT = 7;         // NVIDIA's, of a kernel Spectra has, at a shape it lacks

    // The runtime files the renderer looks for and does not find: "dlssd"
    // ("dlssd:openrr" where only NVIDIA's 310.9.1 release will do, also in
    // place of another build), "openrr", "streamline:<SDK version>", "prague"
    // (renderer.client.setup.RuntimeFiles). Any thread; null on failure.
    public static native String[] missingRuntimeFiles();

    // Vanilla's weather falls in this frame: its trace keeps its depth for the
    // composite.
    public static native void setHostWeatherWanted(boolean wanted);

    // Columns are read from these region files from here on, for the views
    // regionReadView gives. False until native can; a later frame tries again.
    public static native boolean beginRegionRead(
        String regionDir,
        String dimension,
        int minSectionY,
        int sectionCount,
        int seaLevel,
        boolean hasCeiling,
        int dataVersion,
        String[] biomeNames,
        long worldGeneration);

    // The server's view of the player: the columns it is about to send.
    public static native void regionReadView(int centerX, int centerZ, int radius);

    // {asked for and not read yet, read, not on disk, still being generated, left to
    // the server, packets that found a read column as read, that had to correct one,
    // sections corrected}.
    public static native long[] regionReadCounts();

    // How many columns of vanilla's view of this centre native holds, or -1.
    public static native int terrainColumnsHeld(String dimension, int centerX, int centerZ, int radius);

    // The world loader holds its screen and nothing is traced: section builds
    // and their publication go flat out.
    public static native void setWorldLoading(boolean loading);

    // The world loader traces its warm-up frames under its screen: the eye adapts
    // afresh at each, so that it opens on what they settled to.
    public static native void setWorldWarming(boolean warming);

    // In place of beginFrame and present while it holds, and at each frame
    // without a world: what a frame does for the world's streaming, without
    // tracing, and the path tracer made once its pipelines, compiled from the
    // game's start, are done. True while they still compile.
    public static native boolean worldLoadingFrame();

    // Records the composite of the latest traced image into a host command
    // buffer. Returns {waitSemaphore, waitValue, signalSemaphore, signalValue,
    // depthWritten} or null when no traced image exists yet. With a depth image
    // and view the traced depth goes there too, a + b / d at a distance d.
    // A nonzero afterBlocks buffer executes after vanilla draws the selection
    // and before the composite signal, while both targets are still owned.
    public static native long[] recordHostComposite(
        long commandBuffer,
        long afterBlocks,
        long destinationImage,
        long destinationView,
        int destinationWidth,
        int destinationHeight,
        long depthImage,
        long depthView,
        float depthA,
        float depthB);

    // Around Minecraft's own submits, presents and idles (renderer.mixin.*LockMixin):
    // its queue carries the renderer's bake and frame too, and the renderer's
    // queue-submit mutex is the external synchronization Vulkan asks of every
    // such call. True when it is held; unlockHostQueue then releases it, on the
    // same thread.
    public static native boolean lockHostQueue();

    public static native void unlockHostQueue();

    public static native void resize(int width, int height);

    public static native void notifyWorldState(boolean inWorld, String dimension, String state, long worldGeneration);

    public static native void invalidateRenderFrame(String reason);

    // Minecraft found the device lost in a call of its own, before it ends the
    // game: the renderer writes the driver's fault record and the pass the GPU
    // had reached.
    public static native void reportHostDeviceLoss(String message);

    // Terrain seam (GOAL.md G1 item 10): one R2 packet per call, of type
    // CHUNK_COLUMN, CHUNK_COLUMN_REMOVE, BIOME_COLORS, BLOCK_STATE_REGISTRY or
    // SOURCE_MANIFEST (layouts in contracts/include/r2/r2_packet.h). Native
    // copies the bytes and returns at once; content it cannot decode is
    // omitted and counted, never thrown.
    public static native void submitTerrainPacket(ByteBuffer packet);

    // The camera frame's entities: one ENTITY_FRAME packet, its first
    // usedBytes bytes, on the render thread before beginFrame. Returns
    // R2Abi.REJECT_NONE when native keeps it for the frame, else why it was
    // refused; a refused packet registered none of its textures.
    public static native int submitEntityFramePacket(ByteBuffer packet, int usedBytes);

    // The camera frame's particles: one PARTICLE_FRAME packet, its first
    // usedBytes bytes, on the render thread before beginFrame. Returns
    // R2Abi.REJECT_NONE when native keeps it for the frame, else why it was
    // refused; a refused packet registered none of its textures.
    public static native int submitParticleFramePacket(ByteBuffer packet, int usedBytes);

    // The black-body group a block's light is given off in (native
    // material/black_body_emitters.h, 0 for none), for the materials of its
    // break debris; blockId is its registry id, "minecraft:magma_block".
    public static native int blockEmitterGroup(String blockId);

    // The camera frame's weather: one WEATHER_FRAME packet, its first
    // usedBytes bytes, on the render thread before beginFrame. Returns
    // R2Abi.REJECT_NONE when native keeps it for the frame.
    public static native int submitWeatherFramePacket(ByteBuffer packet, int usedBytes);

    public static native void submitFrameSnapshot(ByteBuffer packet);

    public static native void submitMinecraftFrameFacts(ByteBuffer packet);

    public static native int beginFrame();

    public static native int present();

    public static native void shutdown();

    public static native String getStatusJson();

    // The colour a black-body emitter group glows in at a temperature (K), a
    // purity wavelength (nm) and a purity (0 to 1): linear Rec.709 at unit
    // luminance, or null outside the settings' domains. Spectra's swatches.
    public static native double[] emitterColour(double kelvin, double purityNm, double purity);

    // {the scene's metered EV100, the exposure in use as a camera EV100}, or
    // null before a frame has been metered. Spectra's metering readout.
    public static native double[] exposureReadout();

    public static native String getChunkPipelineStatusJson();

    // Runtime counters (GOAL.md G1 item 9): one cheap snapshot, indexed by the
    // COUNTER_* constants. "Now" counters are current sizes; the rest are
    // cumulative since the renderer started.
    public static native long[] runtimeCounters();

    public static final int COUNTER_VERSION = 0;
    public static final int COUNTER_FRAMES_BEGUN = 1;
    public static final int COUNTER_FRAMES_SUBMITTED = 2;
    public static final int COUNTER_FRAMES_SKIPPED = 3;
    public static final int COUNTER_DEVICE_LOCAL_USAGE_BYTES = 4;
    public static final int COUNTER_DEVICE_LOCAL_BUDGET_BYTES = 5;
    public static final int COUNTER_SECTIONS_RECEIVED = 6;
    public static final int COUNTER_SECTIONS_MESHED = 7;
    public static final int COUNTER_SECTIONS_BLAS_BUILT = 8;
    public static final int COUNTER_SECTIONS_FAILED = 9;
    public static final int COUNTER_SECTIONS_QUEUED_NOW = 10;
    public static final int COUNTER_SECTIONS_MESHING_NOW = 11;
    public static final int COUNTER_SECTIONS_AWAITING_BUILD_NOW = 12;
    public static final int COUNTER_SECTIONS_BUILDING_NOW = 13;
    public static final int COUNTER_SECTIONS_RESIDENT_NOW = 14;
    public static final int COUNTER_SECTIONS_EMPTY_NOW = 15;
    public static final int COUNTER_HOST_COMPOSITE_FAILED = 16;
    // Now: emitting block states drawn without emission maps, which glow all
    // over (GOAL.md G2).
    public static final int COUNTER_EMITTER_STATES_UNMAPPED_NOW = 17;
    // Since start: GPU time of section BLAS builds and their vertex uploads.
    public static final int COUNTER_BLAS_BUILD_GPU_MICROS = 18;
    public static final int COUNTER_BLAS_UPLOAD_GPU_MICROS = 19;
    public static final int COUNTER_OMITTED_BLOCKS = 20;
    public static final int COUNTER_COUNT = 21;

    // The bench's converged reference (GOAL.md G4 exit): while enabled, frames
    // show the mean of their traces, made without Ray Reconstruction, the
    // radiance cache or reuse; referenceFrames counts the frames in it, 0 while
    // it is off. An exposure hold, which the reference also applies, freezes
    // the auto exposure's adaptation.
    public static native void setReferenceAccumulation(boolean enabled);

    public static native void setExposureHold(boolean hold);

    public static native int referenceFrames();

    // While enabled, each frame adds the luminance of what it shows to the
    // burst's mean, a new enabling starting a new mean.
    public static native void setBurstAccumulation(boolean enabled);

    // The burst's bias against the converged reference, in scene luminance
    // (frame/world_rt_reference.h): a later frame copies the reference's two
    // halves and the burst's mean to the host; referenceStatistics then
    // returns, for the latest request, blocks, coverage, energy, the energy's
    // reference error, mean |relative|, the reference's noise (mean and p95),
    // the reference's frames and the burst's, or null until that frame
    // completed. blocks 0: the copy lacked a half, the burst or finite data.
    public static native void requestReferenceStatistics();

    public static native double[] referenceStatistics();

    // GPU times of frames completed since the last call, as {wholeFrameMicros,
    // tlasMicros, traceMicros, reconstructionMicros, compositeMicros,
    // presentMicros} records; -1 marks an absent pass (trace, composite and
    // present retire independently). Empty when unavailable; tlasMicros is 0
    // when the TLAS was reused, reconstructionMicros when Ray Reconstruction
    // did not run.
    // Twenty-two values a sample: whole, tlas, trace, reconstruction,
    // composite, present (micros; -1 where the sample has none), the sample's
    // begin and end on the GPU's own clock in nanoseconds, the frame's serial
    // (frameSerial; 0 for composite and present samples), then the trace's
    // passes: clouds, RTXPT's build, SHaRC's training and resolve, RTXPT's
    // fill, and overlay, and within the clouds the cloud map's and the
    // shadow passes' (micros, part of trace); then the rest of the frame: the
    // entities' uploads and BLAS builds before the TLAS, the work between the
    // TLAS and the trace, and the output after Ray Reconstruction; and
    // the RTXPT guides, the overlay barrier and the rain dispatch within
    // the guides window (micros, -1 where the sample has none).
    public static native long[] drainGpuPassMicros();

    // The shader swap (Bench's serve step): each directory of SPIR-V
    // (WorldRtPipelineBackendContext.shader_directory) gets its pipeline
    // built once, on a thread of its own; returns how many are still
    // building, -1 before the world's pipeline exists.
    public static native int warmShaderVariants(String[] directories);

    // The frames from the next one on are traced with the shaders in
    // `directory`, "" for the build's: 1 once the pipeline is built from
    // them, 0 until a frame rebuilds it, -1 where that failed.
    public static native int useShaderVariant(String directory);

    // The serial of the last world frame beginFrame began (drainGpuPassMicros
    // names each frame sample by it).
    public static native long frameSerial();

    // The process's and the renderer's own native threads' CPU time, as JSON
    // (native/src/diag/thread_cpu.h). Any thread; touches no renderer state.
    public static native String threadCpuJson();

    // Microseconds from the section's arrival in submitTerrainPacket to the
    // first submitted frame whose TLAS contains it, for sections that became
    // visible since the last call.
    public static native long[] drainSectionVisibleMicros();

    // Sections whose latest packet a submitted frame first traced since the last
    // call: {native's steady clock now, then for each the dimension hash, x, y,
    // z and when its packet came, in that clock's nanoseconds}. Render thread.
    public static native long[] drainVisibleSections();

    // Frames begun but not submitted, by reason, as a JSON object of counts.
    public static native String skipReasonCounts();

    // For sections given as x, y, z triples in one dimension, returns
    // {unknown, pending, overBudget, pendingUnderSurface}: never received by
    // native; received but neither resident nor settled without geometry; the
    // same, but outside the residency horizon the section budget holds the camera
    // to; those of the pending wholly under their column's lowest surface.
    public static native int[] sectionCoverage(String dimension, int[] sectionXyz);

    public static String safeStatusJson() {
        try {
            return getStatusJson();
        } catch (Throwable t) {
            return unavailableCountersJson();
        }
    }

    public static String safeChunkPipelineStatusJson() {
        try {
            return getChunkPipelineStatusJson();
        } catch (Throwable t) {
            return unavailableCountersJson();
        }
    }

    private static String unavailableCountersJson() {
        return "{\"initialized\":false,"
            + "\"presentAvailable\":false,"
            + "\"worldInGame\":false,"
            + "\"frameIndex\":0,"
            + "\"worldGeneration\":0,"
            + "\"resourceGeneration\":0,"
            + "\"framesBegun\":0,"
            + "\"framesSubmitted\":0,"
            + "\"framesSkipped\":0,"
            + "\"hostCompositeFailures\":0,"
            + "\"sectionsReceived\":0,"
            + "\"sectionsMeshed\":0,"
            + "\"meshingFailures\":0,"
            + "\"meshQueued\":0,"
            + "\"meshInFlight\":0,"
            + "\"meshReady\":0,"
            + "\"residencyPending\":0,"
            + "\"residencyInFlight\":0,"
            + "\"residencyReady\":0,"
            + "\"residencyDropped\":0,"
            + "\"residencyCompleted\":0,"
            + "\"residencyBudgetRejections\":0,"
            + "\"residencyStaleDiscards\":0,"
            + "\"opacityMicromapFallbacks\":0,"
            + "\"residentSections\":0,"
            + "\"noSurfaceSections\":0,"
            + "\"publicationFailures\":0,"
            + "\"memoryBudgetValid\":false,"
            + "\"deviceLocalBudgetBytes\":0,"
            + "\"deviceLocalUsageBytes\":0,"
            + "\"sectionBudgetBytes\":0,"
            + "\"sectionAllocatedBytes\":0,"
            + "\"frameFactsAvailable\":false,"
            + "\"cameraFrameId\":0,"
            + "\"minecraftFrameId\":0,"
            + "\"dimensionHash\":0,"
            + "\"providedFactsMask\":0,"
            + "\"missingRequiredFactsMask\":0,"
            + "\"contentMode\":0,"
            + "\"weatherMode\":0,"
            + "\"skybox\":0,"
            + "\"fogType\":0}";
    }
}
