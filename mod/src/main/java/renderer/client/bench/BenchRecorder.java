package renderer.client.bench;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.IntPredicate;
import java.util.function.IntToLongFunction;
import net.minecraft.client.Minecraft;
import renderer.client.RendererClient;
import renderer.client.capture.terrain.ColumnCapture;
import renderer.client.nativebridge.RendererNative;
import renderer.client.presentation.FlipGpuSurface;
import renderer.client.presentation.NativeFrameDisposition;
import renderer.client.spectra.SpectraSettings;

// Collects the bench measurements on the render thread and turns them into
// summary.json. Times are stored in microseconds and reported in milliseconds.
final class BenchRecorder {
    private static final long STALL_NANOS = 2_000_000_000L;

    private final List<String> legs = new ArrayList<>();
    private int leg;

    private final IntSeries beginMicros = new IntSeries();
    private final IntSeries presentMicros = new IntSeries();
    private final IntSeries frameLeg = new IntSeries();
    private final Map<String, Long> dispositions = new TreeMap<>();
    private long submittedFrames;
    private long lastFrameNanos;
    private long longestFrameGapNanos;
    // Time from one world frame to the next: the frame time the player sees.
    private static final int FRAME_BUDGET_MICROS = 8333;
    private final IntSeries intervalMicros = new IntSeries();
    private final IntSeries intervalLeg = new IntSeries();
    private final JsonArray stalls = new JsonArray();
    private final BenchPhases phases = new BenchPhases();
    private BenchCpu threadCpu;

    private final LongSeries gpuWholeMicros = new LongSeries();
    private final LongSeries gpuTlasMicros = new LongSeries();
    private final LongSeries gpuTraceMicros = new LongSeries();
    private final LongSeries gpuReconstructionMicros = new LongSeries();
    // The trace's passes (RendererNative.drainGpuPassMicros); paths is the
    // rest of the trace, RTXPT's paths: its build, SHaRC's training and
    // resolve, its fill and its guides, each within paths.
    private final LongSeries gpuCloudsMicros = new LongSeries();
    private final LongSeries gpuCloudMapMicros = new LongSeries();
    private final LongSeries gpuCloudShadowMicros = new LongSeries();
    private final LongSeries gpuOverlayMicros = new LongSeries();
    private final LongSeries gpuPathsMicros = new LongSeries();
    private final LongSeries gpuRtxptBuildMicros = new LongSeries();
    private final LongSeries gpuRtxptCacheMicros = new LongSeries();
    private final LongSeries gpuRtxptFillMicros = new LongSeries();
    private final LongSeries gpuRtxptGuidesMicros = new LongSeries();
    // Within the overlay: its clouds over the pixels by twos.
    private final LongSeries gpuOverlayCloudsMicros = new LongSeries();
    private final LongSeries gpuRainProjectMicros = new LongSeries();
    // The rest of the frame (RendererNative.drainGpuPassMicros).
    private final LongSeries gpuEntitiesMicros = new LongSeries();
    private final LongSeries gpuBeforeTraceMicros = new LongSeries();
    private final LongSeries gpuOutputMicros = new LongSeries();
    private final IntSeries gpuLeg = new IntSeries();
    private final LongSeries gpuCompositeMicros = new LongSeries();
    private final LongSeries gpuPresentMicros = new LongSeries();
    // Each frame sample's serial (RendererNative.frameSerial).
    private final LongSeries gpuSerials = new LongSeries();
    // GPU clock nanoseconds: each frame's begin and end, each composite's.
    private final LongSeries gpuBeginNanos = new LongSeries();
    private final LongSeries gpuEndNanos = new LongSeries();
    private final LongSeries compositeBeginNanos = new LongSeries();
    private final LongSeries compositeEndNanos = new LongSeries();
    private final LongSeries drawBeginNanos = new LongSeries();
    private final LongSeries drawEndNanos = new LongSeries();
    // RendererNative.dxgiDrainPacerFrames, eleven values a frame.
    private final LongSeries pacerFrames = new LongSeries();
    // Each measured frame's serial and leg, in order, so a GPU sample is
    // counted under the frame it timed (the reference's left-out frames have
    // none, and their samples are dropped).
    private final LongSeries frameSerials = new LongSeries();
    private final IntSeries frameSerialLegs = new IntSeries();
    private final LongSeries displayNumber = new LongSeries();
    private final LongSeries displayNanos = new LongSeries();
    private final LongSeries copyBeginGpuNanos = new LongSeries();
    private final LongSeries copyEndGpuNanos = new LongSeries();
    // When DLSS Frame Generation released the present's queue, 0 for a
    // present that generated nothing (RendererNative.dxgiDrainDisplayNanos).
    private final LongSeries frameGenerationEndGpuNanos = new LongSeries();
    private final LongSeries visibleMicros = new LongSeries();
    private final IntSeries visibleLeg = new IntSeries();

    private final List<long[]> secondCounters = new ArrayList<>();
    private final LongSeries secondMillis = new LongSeries();
    private final LongSeries secondChunks = new LongSeries();
    private final IntSeries secondLeg = new IntSeries();

    private long startNanos;
    private long chunksReceived;
    private long lastChunkNanos;
    private long[] startCounters;
    private long[] startPresentTotals;
    private long startColumns;
    private long startSections;
    private long startCaptureNanos;
    private long startFailedColumns;
    private long startSkippedComposites;
    private long[] loadedCounters;
    private final JsonArray waypoints = new JsonArray();
    private final Map<String, List<Path>> bursts = new TreeMap<>();
    private final Map<String, List<Path>> responses = new TreeMap<>();
    private final Map<String, Integer> responseBefore = new TreeMap<>();
    private boolean excluded;
    private final Map<String, JsonObject> references = new TreeMap<>();
    private final JsonObject spawn = new JsonObject();

    void start(long nowNanos) {
        startNanos = nowNanos;
        startCounters = counters();
        startPresentTotals = FlipGpuSurface.totals();
        startColumns = ColumnCapture.columnsSent();
        startSections = ColumnCapture.sectionsSent();
        startCaptureNanos = ColumnCapture.captureNanos();
        startFailedColumns = ColumnCapture.columnsFailed();
        startSkippedComposites = RendererClient.hostCompositeSkippedCount();
        phases.start(nowNanos);
        threadCpu = new BenchCpu(nowNanos);
    }

    boolean started() {
        return startNanos != 0;
    }

    BenchPhases phases() {
        return phases;
    }

    // The reference step's frames are not the game's: while excluded, frames
    // and GPU samples record nothing.
    void exclude(boolean value) {
        excluded = value;
        if (threadCpu != null) {
            threadCpu.exclude(value);
        }
    }

    void enterLeg(String name) {
        int index = legs.indexOf(name);
        if (index < 0) {
            legs.add(name);
            index = legs.size() - 1;
        }
        leg = index;
        if (threadCpu != null) {
            threadCpu.enterLeg(name);
        }
    }

    String currentLeg() {
        return legs.isEmpty() ? "" : legs.get(leg);
    }

    long submittedFrames() {
        return submittedFrames;
    }

    double seconds(long nowNanos) {
        return startNanos == 0 ? 0.0 : (nowNanos - startNanos) / 1e9;
    }

    // Render thread, once per world frame. presentNanos is negative when
    // beginFrame did not record a frame.
    void frame(long beginNanos, long presentNanos, int disposition, long serial) {
        long now = System.nanoTime();
        if (excluded) {
            phases.skip(now);
            lastFrameNanos = now;
            return;
        }
        dispositions.merge(NativeFrameDisposition.name(disposition), 1L, Long::sum);
        if (NativeFrameDisposition.isSubmitted(disposition)) {
            submittedFrames++;
        }
        phases.frame(now, lastFrameNanos == 0 ? 0 : now - lastFrameNanos, currentLeg(), seconds(now),
            beginNanos + Math.max(presentNanos, 0),
            Math.round(Minecraft.getInstance().getDeltaTracker().getGameTimeDeltaTicks() * 50_000.0f));
        if (startNanos == 0) {
            lastFrameNanos = now;
            return;
        }
        frameSerials.add(serial);
        frameSerialLegs.add(leg);
        beginMicros.add((int) Math.min(Integer.MAX_VALUE, beginNanos / 1000L));
        presentMicros.add(presentNanos < 0 ? -1 : (int) Math.min(Integer.MAX_VALUE, presentNanos / 1000L));
        frameLeg.add(leg);
        if (lastFrameNanos != 0) {
            long gap = now - lastFrameNanos;
            longestFrameGapNanos = Math.max(longestFrameGapNanos, gap);
            intervalMicros.add((int) Math.min(Integer.MAX_VALUE, gap / 1000L));
            intervalLeg.add(leg);
            if (gap >= STALL_NANOS) {
                JsonObject stall = new JsonObject();
                stall.addProperty("atSeconds", round(seconds(now)));
                stall.addProperty("millis", gap / 1_000_000L);
                stall.addProperty("leg", currentLeg());
                stalls.add(stall);
            }
        }
        lastFrameNanos = now;
    }

    void chunkLoaded() {
        chunksReceived++;
        lastChunkNanos = System.nanoTime();
    }

    long chunksReceived() {
        return chunksReceived;
    }

    long lastChunkNanos() {
        return lastChunkNanos;
    }

    // Client tick, once per second.
    void sample(long nowNanos) {
        secondMillis.add((nowNanos - startNanos) / 1_000_000L);
        secondChunks.add(chunksReceived);
        secondLeg.add(leg);
        secondCounters.add(counters());
        drainNative();
    }

    void markLoaded(long settledNanos, boolean settled, int chunkCount) {
        loadedCounters = counters();
        spawn.addProperty("settled", settled);
        spawn.addProperty("chunks", chunkCount);
        spawn.addProperty("lastChunkAtSeconds", lastChunkNanos == 0 ? 0.0 : round(seconds(lastChunkNanos)));
        if (settled) {
            spawn.addProperty("completeAtSeconds", round(seconds(settledNanos)));
            spawn.addProperty(
                "completeAfterLastChunkMillis",
                Math.max(0L, (settledNanos - lastChunkNanos) / 1_000_000L));
        }
    }

    void waypoint(JsonObject waypoint) {
        waypoints.add(waypoint);
    }

    // Measured when the summary is written, after the run's frames.
    void burst(String waypoint, List<Path> frames) {
        bursts.put(waypoint, frames);
    }

    // A change's frames, `before` of them taken before it, measured as
    // bursts are (BenchFlicker.response).
    void response(String waypoint, List<Path> frames, int before) {
        responses.put(waypoint, frames);
        responseBefore.put(waypoint, before);
    }

    private JsonObject responses() {
        JsonObject json = new JsonObject();
        for (Map.Entry<String, List<Path>> response : responses.entrySet()) {
            json.add(response.getKey(), BenchFlicker.response(response.getValue(), responseBefore.get(response.getKey())));
        }
        return json;
    }

    // The burst's bias against the converged reference, in scene luminance
    // (RendererNative.referenceStatistics); null statistics when the
    // renderer gave none in time, and no measures where it had none to give.
    void reference(String waypoint, int frames, double[] statistics) {
        JsonObject bias = new JsonObject();
        bias.addProperty("referenceFrames", frames);
        if (statistics != null && statistics.length >= 9) {
            bias.addProperty("blocks", (int) statistics[0]);
            bias.addProperty("referenceFrames", (int) statistics[7]);
            bias.addProperty("burstFrames", (int) statistics[8]);
            if (statistics[0] > 0) {
                bias.addProperty("coverage", round(statistics[1]));
                bias.addProperty("energy", round(statistics[2]));
                bias.addProperty("energyReferenceError", round(statistics[3]));
                bias.addProperty("meanAbsRelative", round(statistics[4]));
                bias.addProperty("referenceNoise", round(statistics[5]));
                bias.addProperty("referenceNoiseP95", round(statistics[6]));
            }
        }
        references.put(waypoint, bias);
    }

    private JsonObject flicker() {
        JsonObject json = new JsonObject();
        for (Map.Entry<String, List<Path>> burst : bursts.entrySet()) {
            JsonObject measured = BenchFlicker.measure(burst.getValue());
            if (references.containsKey(burst.getKey())) {
                measured.add("bias", references.get(burst.getKey()));
            }
            json.add(burst.getKey(), measured);
        }
        return json;
    }

    private void drainNative() {
        long[] gpu = safeLongs(RendererNative::drainGpuPassMicros);
        for (int i = 0; i + 21 < gpu.length; i += 22) {
            int frameLeg = legOfSerial(gpu[i + 8]);
            if (gpu[i] >= 0 && frameLeg >= 0) {
                gpuWholeMicros.add(gpu[i]);
                gpuTlasMicros.add(gpu[i + 1]);
                gpuTraceMicros.add(gpu[i + 2]);
                gpuReconstructionMicros.add(gpu[i + 3]);
                gpuCloudsMicros.add(gpu[i + 9]);
                gpuRtxptBuildMicros.add(gpu[i + 10]);
                gpuRtxptCacheMicros.add(gpu[i + 11]);
                gpuRtxptFillMicros.add(gpu[i + 12]);
                gpuOverlayMicros.add(gpu[i + 13]);
                gpuCloudMapMicros.add(gpu[i + 14]);
                gpuCloudShadowMicros.add(gpu[i + 15]);
                gpuEntitiesMicros.add(gpu[i + 16]);
                gpuBeforeTraceMicros.add(gpu[i + 17]);
                gpuOutputMicros.add(gpu[i + 18]);
                gpuRtxptGuidesMicros.add(gpu[i + 19]);
                gpuOverlayCloudsMicros.add(gpu[i + 20]);
                gpuRainProjectMicros.add(gpu[i + 21]);
                gpuPathsMicros.add(Math.max(0L, gpu[i + 2] - gpu[i + 9] - gpu[i + 13]));
                gpuSerials.add(gpu[i + 8]);
                gpuLeg.add(frameLeg);
                gpuBeginNanos.add(gpu[i + 6]);
                gpuEndNanos.add(gpu[i + 7]);
            }
            if (excluded) {
                continue;
            }
            if (gpu[i + 4] >= 0) {
                gpuCompositeMicros.add(gpu[i + 4]);
                compositeBeginNanos.add(gpu[i + 6]);
                compositeEndNanos.add(gpu[i + 7]);
            }
            if (gpu[i + 5] >= 0) {
                gpuPresentMicros.add(gpu[i + 5]);
                drawBeginNanos.add(gpu[i + 6]);
                drawEndNanos.add(gpu[i + 7]);
            }
        }
        long[] display = safeLongs(RendererNative::dxgiDrainDisplayNanos);
        for (int i = 0; i + 4 < display.length; i += 5) {
            displayNumber.add(display[i]);
            displayNanos.add(display[i + 1]);
            copyBeginGpuNanos.add(display[i + 2]);
            copyEndGpuNanos.add(display[i + 3]);
            frameGenerationEndGpuNanos.add(display[i + 4]);
        }
        for (long value : safeLongs(RendererNative::dxgiDrainPacerFrames)) {
            pacerFrames.add(value);
        }
        long[] visible = safeLongs(RendererNative::drainSectionVisibleMicros);
        for (long micros : visible) {
            visibleMicros.add(micros);
            visibleLeg.add(leg);
        }
    }

    static long[] counters() {
        long[] values = safeLongs(RendererNative::runtimeCounters);
        return values.length >= RendererNative.COUNTER_COUNT
            ? values
            : Arrays.copyOf(values, RendererNative.COUNTER_COUNT);
    }

    private interface LongsCall {
        long[] call();
    }

    private static long[] safeLongs(LongsCall call) {
        try {
            long[] values = call.call();
            return values == null ? new long[0] : values;
        } catch (Throwable t) {
            return new long[0];
        }
    }

    JsonObject summary(JsonObject run) {
        drainNative();
        long[] end = counters();
        JsonObject root = new JsonObject();
        root.add("run", run);
        root.add("frameIntervalMillis", frameIntervals());
        root.add("cpu", cpu());
        if (threadCpu != null) {
            threadCpu.stop();
            root.add("threadCpu", threadCpu.summary());
        }
        root.add("gpu", gpu());
        root.add("vram", vram(end));
        root.add("sections", sections(end));
        root.add("javaCapture", javaCapture());
        root.add("frames", frames(end));
        root.add("spawn", spawn);
        root.add("waypoints", waypoints);
        root.add("flicker", flicker());
        root.add("response", responses());
        root.add("timeToVisibleMillis", timeToVisible());
        root.add("slowFrames", phases.summary());
        root.add("streaming", streaming());
        root.add("pacing", pacing());
        JsonObject stallJson = new JsonObject();
        stallJson.addProperty("longestFrameGapMillis", longestFrameGapNanos / 1_000_000L);
        stallJson.add("over2s", stalls);
        root.add("stalls", stallJson);
        return root;
    }

    // Streamline over the run (native/src/present/streamline.h): frames shown
    // per rendered frame (DLSS Frame Generation), the Reflex sleep, and the
    // driver's simulation-start-to-GPU-end latency. The presenter drains its
    // counters once a second, so the last second may be missing.
    private JsonObject pacing() {
        long[] end = FlipGpuSurface.totals();
        long[] start = startPresentTotals == null ? new long[end.length] : startPresentTotals;
        IntToLongFunction delta = index -> end[index] - start[index];
        JsonObject json = new JsonObject();
        json.addProperty("reflex", SpectraSettings.REFLEX.format(SpectraSettings.REFLEX.value()));
        json.addProperty("frameGeneration", SpectraSettings.FRAME_GENERATION.format(SpectraSettings.FRAME_GENERATION.value()));
        long frames = delta.applyAsLong(RendererNative.PRESENT_STAT_FRAMES);
        long shown = delta.applyAsLong(RendererNative.PRESENT_STAT_SHOWN);
        long samples = delta.applyAsLong(RendererNative.PRESENT_STAT_LATENCY_SAMPLES);
        json.addProperty("framesRendered", frames);
        json.addProperty("framesShown", shown);
        json.addProperty("framesGenerated", delta.applyAsLong(RendererNative.PRESENT_STAT_GENERATED));
        json.addProperty("shownPerRendered", frames == 0 ? 0 : round((double) shown / frames));
        json.addProperty("reflexSleepMillisMean",
            frames == 0 ? 0 : round(delta.applyAsLong(RendererNative.PRESENT_STAT_SLEEP_NANOS_SUM) / 1e6 / frames));
        json.addProperty("latencySamples", samples);
        json.addProperty("simulationToGpuEndMillisMean",
            samples == 0 ? 0 : round(delta.applyAsLong(RendererNative.PRESENT_STAT_LATENCY_MICROS_SUM) / 1e3 / samples));
        json.addProperty("gpuActiveRenderMillisMean",
            samples == 0 ? 0 : round(delta.applyAsLong(RendererNative.PRESENT_STAT_GPU_RENDER_MICROS_SUM) / 1e3 / samples));
        json.addProperty("pings", delta.applyAsLong(RendererNative.PRESENT_STAT_PINGS));
        json.addProperty("streamlineFailures", delta.applyAsLong(RendererNative.PRESENT_STAT_STREAMLINE_FAILURES));
        json.addProperty("frameGenerationStatus", end[RendererNative.PRESENT_STAT_FRAME_GENERATION_STATUS]);
        // DLSS Frame Generation's GPU time per present it generated from:
        // the copy's end to the queue's release after Streamline's Present.
        LongSeries generation = new LongSeries();
        for (int i = 0; i < frameGenerationEndGpuNanos.size(); i++) {
            long fgEnd = frameGenerationEndGpuNanos.get(i);
            if (fgEnd > copyEndGpuNanos.get(i)) {
                generation.add((fgEnd - copyEndGpuNanos.get(i)) / 1000L);
            }
        }
        json.add("frameGenerationGpuMillis", stats(generation));
        // The just-in-time pacer (native/src/present/frame_pacer.h): its
        // sleep per rendered frame, per timed trace the wait from its submit
        // to its GPU start, and the traces that began after the queue idled,
        // with their idle each.
        long traces = delta.applyAsLong(RendererNative.PRESENT_STAT_PACER_TRACES);
        json.addProperty("pacedFrames", delta.applyAsLong(RendererNative.PRESENT_STAT_PACED_FRAMES));
        json.addProperty("pacerSleepMillisMean",
            frames == 0 ? 0 : round(delta.applyAsLong(RendererNative.PRESENT_STAT_PACER_SLEEP_NANOS_SUM) / 1e6 / frames));
        json.addProperty("tracesTimed", traces);
        json.addProperty("traceQueuedMillisMean",
            traces == 0 ? 0 : round(delta.applyAsLong(RendererNative.PRESENT_STAT_PACER_QUEUED_NANOS_SUM) / 1e6 / traces));
        json.addProperty("tracesStarved", delta.applyAsLong(RendererNative.PRESENT_STAT_PACER_STARVED));
        long starved = delta.applyAsLong(RendererNative.PRESENT_STAT_PACER_STARVED);
        json.addProperty("starvedIdleMillisMean",
            starved == 0 ? 0 : round(delta.applyAsLong(RendererNative.PRESENT_STAT_PACER_IDLE_NANOS_SUM) / 1e6 / starved));
        return json;
    }

    private JsonObject frameIntervals() {
        JsonObject json = new JsonObject();
        json.add("all", intervalStats(-1));
        JsonObject byLeg = new JsonObject();
        for (int i = 0; i < legs.size(); i++) {
            byLeg.add(legs.get(i), intervalStats(i));
        }
        json.add("byLeg", byLeg);
        JsonObject steps = new JsonObject();
        steps.add("all", stepStats(-1));
        JsonObject stepsByLeg = new JsonObject();
        for (int i = 0; i < legs.size(); i++) {
            stepsByLeg.add(legs.get(i), stepStats(i));
        }
        steps.add("byLeg", stepsByLeg);
        json.add("stepPercent", steps);
        return json;
    }

    // Frame pacing, the owner's gate (consecutive frames within 10-20% of each
    // other): how far each interval lies from the one before it in the same
    // leg, in percent of the earlier, and the share over 20%.
    private JsonObject stepStats(int onlyLeg) {
        LongSeries tenths = new LongSeries();
        int over = 0;
        for (int i = 1; i < intervalMicros.size(); i++) {
            int leg = intervalLeg.get(i);
            int before = intervalMicros.get(i - 1);
            if (leg != intervalLeg.get(i - 1) || (onlyLeg >= 0 && leg != onlyLeg) || before <= 0) {
                continue;
            }
            long tenth = Math.round(1000.0 * Math.abs(intervalMicros.get(i) - before) / before);
            tenths.add(tenth);
            if (tenth > 200) {
                over++;
            }
        }
        JsonObject json = stats(tenths, 10.0);
        json.addProperty("over20", tenths.size() == 0 ? 0.0 : round((double) over / tenths.size()));
        return json;
    }

    // overBudget: the share of frames longer than 8.33 ms (120 fps), which
    // miss their refresh under the owner's frame cap and vsync: stutter.
    private JsonObject intervalStats(int onlyLeg) {
        LongSeries values = new LongSeries();
        int over = 0;
        for (int i = 0; i < intervalMicros.size(); i++) {
            if (onlyLeg < 0 || intervalLeg.get(i) == onlyLeg) {
                values.add(intervalMicros.get(i));
                if (intervalMicros.get(i) > FRAME_BUDGET_MICROS) {
                    over++;
                }
            }
        }
        JsonObject json = stats(values);
        json.addProperty("overBudget", values.size() == 0 ? 0.0 : round((double) over / values.size()));
        return json;
    }

    private JsonObject cpu() {
        JsonObject cpu = new JsonObject();
        cpu.add("all", cpuStats(-1));
        JsonObject byLeg = new JsonObject();
        for (int i = 0; i < legs.size(); i++) {
            byLeg.add(legs.get(i), cpuStats(i));
        }
        cpu.add("byLeg", byLeg);
        return cpu;
    }

    private JsonObject cpuStats(int onlyLeg) {
        LongSeries begin = new LongSeries();
        LongSeries present = new LongSeries();
        LongSeries both = new LongSeries();
        for (int i = 0; i < beginMicros.size(); i++) {
            if (onlyLeg >= 0 && frameLeg.get(i) != onlyLeg) {
                continue;
            }
            int b = beginMicros.get(i);
            int p = presentMicros.get(i);
            begin.add(b);
            if (p >= 0) {
                present.add(p);
            }
            both.add(b + Math.max(p, 0));
        }
        JsonObject json = new JsonObject();
        json.add("beginMillis", stats(begin));
        json.add("presentMillis", stats(present));
        json.add("beginPlusPresentMillis", stats(both));
        return json;
    }

    // The leg of the measured frame with this serial, -1 when it was not one.
    private int legOfSerial(long serial) {
        int low = 0;
        int high = frameSerials.size() - 1;
        while (low <= high) {
            int mid = (low + high) >>> 1;
            long value = frameSerials.get(mid);
            if (value < serial) {
                low = mid + 1;
            } else if (value > serial) {
                high = mid - 1;
            } else {
                return frameSerialLegs.get(mid);
            }
        }
        return -1;
    }

    // display.csv: when each present's copy into the back buffer ended, on
    // System.nanoTime()'s clock and the GPU's, by the present numbers
    // timeline.csv names. A tearing flip can show the frame then; this is not
    // proof of scan-out.
    String displayCsv() {
        drainNative();
        StringBuilder csv = new StringBuilder(
            "presentNumber,copyEndAtMicros,copyBeginGpuNanos,copyEndGpuNanos,frameGenerationEndGpuNanos\n");
        for (int i = 0; i < displayNumber.size(); i++) {
            csv.append(displayNumber.get(i)).append(',')
                .append((displayNanos.get(i) - startNanos) / 1000L).append(',')
                .append(copyBeginGpuNanos.get(i)).append(',').append(copyEndGpuNanos.get(i)).append(',')
                .append(frameGenerationEndGpuNanos.get(i)).append('\n');
        }
        return csv.toString();
    }

    // cpu.csv: per-second CPU use by thread group (BenchCpu).
    String cpuCsv() {
        return threadCpu == null ? "" : threadCpu.csv();
    }

    // gpu.csv: every traced frame's GPU times in submission order, the
    // excluded frames' left out.
    String gpuCsv() {
        StringBuilder csv = new StringBuilder(
            "leg,wholeMicros,tlasMicros,traceMicros,reconstructionMicros,beginGpuNanos,endGpuNanos,"
                + "cloudsMicros,rtxptBuildMicros,rtxptCacheMicros,rtxptFillMicros,pathsMicros,overlayMicros,"
                + "cloudMapMicros,cloudShadowMicros,entitiesMicros,beforeTraceMicros,outputMicros,rtxptGuidesMicros,"
                + "overlayBarrierMicros,rainProjectMicros\n");
        for (int i = 0; i < gpuWholeMicros.size(); i++) {
            csv.append(legs.get(gpuLeg.get(i))).append(',').append(gpuWholeMicros.get(i))
                .append(',').append(gpuTlasMicros.get(i)).append(',').append(gpuTraceMicros.get(i))
                .append(',').append(gpuReconstructionMicros.get(i)).append(',').append(gpuBeginNanos.get(i))
                .append(',').append(gpuEndNanos.get(i)).append(',').append(gpuCloudsMicros.get(i))
                .append(',').append(gpuRtxptBuildMicros.get(i)).append(',').append(gpuRtxptCacheMicros.get(i))
                .append(',').append(gpuRtxptFillMicros.get(i)).append(',').append(gpuPathsMicros.get(i))
                .append(',').append(gpuOverlayMicros.get(i)).append(',').append(gpuCloudMapMicros.get(i))
                .append(',').append(gpuCloudShadowMicros.get(i)).append(',').append(gpuEntitiesMicros.get(i))
                .append(',').append(gpuBeforeTraceMicros.get(i)).append(',').append(gpuOutputMicros.get(i))
                .append(',').append(gpuRtxptGuidesMicros.get(i)).append(',').append(gpuOverlayCloudsMicros.get(i))
                .append(',').append(gpuRainProjectMicros.get(i))
                .append('\n');
        }
        return csv.toString();
    }

    // composite.csv: each host composite (in Minecraft's command buffer) on
    // the GPU's clock, to place it against the frames in gpu.csv.
    String compositeCsv() {
        StringBuilder csv = new StringBuilder("beginGpuNanos,endGpuNanos\n");
        for (int i = 0; i < compositeBeginNanos.size(); i++) {
            csv.append(compositeBeginNanos.get(i)).append(',').append(compositeEndNanos.get(i)).append('\n');
        }
        return csv.toString();
    }

    // pacer.csv: each frame the just-in-time pacer timed, in microseconds
    // from the start (0 stays 0): when it reached its wait, its planned wake
    // and its wake, its trace's submit, its present's return, its trace on
    // the GPU, its tick counts, the final input poll and recent generation status.
    String pacerCsv() {
        drainNative();
        StringBuilder csv = new StringBuilder(
            "arriveAtMicros,targetAtMicros,wakeAtMicros,submitAtMicros,presentAtMicros,gpuBeginAtMicros,gpuEndAtMicros,ticks,ticksNext,inputAtMicros,generatedRecently\n");
        for (int i = 0; i + 10 < pacerFrames.size(); i += 11) {
            for (int v = 0; v < 7; v++) {
                long nanos = pacerFrames.get(i + v);
                csv.append(nanos == 0 ? 0 : (nanos - startNanos) / 1000L).append(',');
            }
            long input = pacerFrames.get(i + 9);
            csv.append(pacerFrames.get(i + 7)).append(',').append(pacerFrames.get(i + 8)).append(',')
                .append(input == 0 ? 0 : (input - startNanos) / 1000L).append(',')
                .append(pacerFrames.get(i + 10)).append('\n');
        }
        return csv.toString();
    }

    // draw.csv: each present draw (the last of Minecraft's commands in a
    // frame) on the GPU's clock, between the composite and the D3D12 copy.
    String drawCsv() {
        StringBuilder csv = new StringBuilder("beginGpuNanos,endGpuNanos\n");
        for (int i = 0; i < drawBeginNanos.size(); i++) {
            csv.append(drawBeginNanos.get(i)).append(',').append(drawEndNanos.get(i)).append('\n');
        }
        return csv.toString();
    }

    private JsonObject gpu() {
        JsonObject gpu = new JsonObject();
        gpu.add("wholeFrameMillis", stats(gpuWholeMicros));
        LongSeries built = new LongSeries();
        for (int i = 0; i < gpuTlasMicros.size(); i++) {
            if (gpuTlasMicros.get(i) > 0) {
                built.add(gpuTlasMicros.get(i));
            }
        }
        gpu.add("tlasBuildMillis", stats(built));
        gpu.add("traceMillis", stats(gpuTraceMicros));
        gpu.add("reconstructionMillis", stats(gpuReconstructionMicros));
        gpu.add("cloudsMillis", stats(gpuCloudsMicros));
        gpu.add("pathsMillis", stats(gpuPathsMicros));
        gpu.add("rtxptBuildMillis", stats(gpuRtxptBuildMicros));
        gpu.add("rtxptCacheMillis", stats(gpuRtxptCacheMicros));
        gpu.add("rtxptFillMillis", stats(gpuRtxptFillMicros));
        gpu.add("rtxptGuidesMillis", stats(gpuRtxptGuidesMicros));
        gpu.add("overlayMillis", stats(gpuOverlayMicros));
        gpu.add("overlayBarrierMillis", stats(gpuOverlayCloudsMicros));
        gpu.add("rainProjectMillis", stats(gpuRainProjectMicros));
        gpu.add("entitiesMillis", stats(gpuEntitiesMicros));
        gpu.add("beforeTraceMillis", stats(gpuBeforeTraceMicros));
        gpu.add("outputMillis", stats(gpuOutputMicros));
        addCycle(gpu, leg -> true);
        gpu.add("compositeMicros", stats(gpuCompositeMicros, 1.0));
        gpu.add("presentMicros", stats(gpuPresentMicros, 1.0));
        JsonObject byLeg = new JsonObject();
        for (int i = 0; i < legs.size(); i++) {
            int index = i;
            byLeg.add(legs.get(i), gpuTimes(leg -> leg == index));
        }
        gpu.add("byLeg", byLeg);
        return gpu;
    }

    // The GPU times of the frames in these legs so far (Bench's serve step).
    JsonObject gpuOfLegs(List<String> names) {
        drainNative();
        return gpuTimes(leg -> names.contains(legs.get(leg)));
    }

    private JsonObject gpuTimes(IntPredicate inLeg) {
        JsonObject times = new JsonObject();
        times.add("wholeFrameMillis", stats(ofLegs(gpuWholeMicros, gpuLeg, inLeg)));
        times.add("traceMillis", stats(ofLegs(gpuTraceMicros, gpuLeg, inLeg)));
        times.add("cloudsMillis", stats(ofLegs(gpuCloudsMicros, gpuLeg, inLeg)));
        times.add("pathsMillis", stats(ofLegs(gpuPathsMicros, gpuLeg, inLeg)));
        times.add("rtxptBuildMillis", stats(ofLegs(gpuRtxptBuildMicros, gpuLeg, inLeg)));
        times.add("rtxptCacheMillis", stats(ofLegs(gpuRtxptCacheMicros, gpuLeg, inLeg)));
        times.add("rtxptFillMillis", stats(ofLegs(gpuRtxptFillMicros, gpuLeg, inLeg)));
        times.add("rtxptGuidesMillis", stats(ofLegs(gpuRtxptGuidesMicros, gpuLeg, inLeg)));
        times.add("overlayMillis", stats(ofLegs(gpuOverlayMicros, gpuLeg, inLeg)));
        times.add("overlayBarrierMillis", stats(ofLegs(gpuOverlayCloudsMicros, gpuLeg, inLeg)));
        times.add("rainProjectMillis", stats(ofLegs(gpuRainProjectMicros, gpuLeg, inLeg)));
        times.add("reconstructionMillis", stats(ofLegs(gpuReconstructionMicros, gpuLeg, inLeg)));
        times.add("entitiesMillis", stats(ofLegs(gpuEntitiesMicros, gpuLeg, inLeg)));
        times.add("beforeTraceMillis", stats(ofLegs(gpuBeforeTraceMicros, gpuLeg, inLeg)));
        times.add("outputMillis", stats(ofLegs(gpuOutputMicros, gpuLeg, inLeg)));
        addCycle(times, inLeg);
        return times;
    }

    // The GPU's frame cycle, one frame's start to the next's, and the idle gap
    // before a frame, its start less the previous frame's end, over frames
    // whose serials follow one another. A frame that starts early waits inside
    // its first pass, so the cycle, not the passes, measures throughput.
    private void addCycle(JsonObject times, IntPredicate inLeg) {
        LongSeries cycle = new LongSeries();
        LongSeries gap = new LongSeries();
        for (int j = 1; j < gpuBeginNanos.size(); j++) {
            if (inLeg.test(gpuLeg.get(j)) && gpuSerials.get(j) == gpuSerials.get(j - 1) + 1) {
                cycle.add((gpuBeginNanos.get(j) - gpuBeginNanos.get(j - 1)) / 1000L);
                gap.add((gpuBeginNanos.get(j) - gpuEndNanos.get(j - 1)) / 1000L);
            }
        }
        times.add("cycleMillis", stats(cycle));
        times.add("gapMillis", stats(gap));
    }

    private static LongSeries ofLeg(LongSeries values, IntSeries valueLegs, int leg) {
        return ofLegs(values, valueLegs, of -> of == leg);
    }

    private static LongSeries ofLegs(LongSeries values, IntSeries valueLegs, IntPredicate inLeg) {
        LongSeries of = new LongSeries();
        for (int j = 0; j < values.size(); j++) {
            if (inLeg.test(valueLegs.get(j))) {
                of.add(values.get(j));
            }
        }
        return of;
    }

    private JsonObject vram(long[] end) {
        JsonObject vram = new JsonObject();
        long[] load = loadedCounters == null ? startCounters : loadedCounters;
        vram.addProperty("atLoadBytes", load[RendererNative.COUNTER_DEVICE_LOCAL_USAGE_BYTES]);
        vram.addProperty("atEndBytes", end[RendererNative.COUNTER_DEVICE_LOCAL_USAGE_BYTES]);
        long max = 0;
        for (long[] row : secondCounters) {
            max = Math.max(max, row[RendererNative.COUNTER_DEVICE_LOCAL_USAGE_BYTES]);
        }
        vram.addProperty("maxBytes", max);
        vram.addProperty("budgetBytes", end[RendererNative.COUNTER_DEVICE_LOCAL_BUDGET_BYTES]);
        return vram;
    }

    private JsonObject sections(long[] end) {
        JsonObject sections = new JsonObject();
        sections.add("atLoad", sectionStates(loadedCounters == null ? startCounters : loadedCounters));
        sections.add("atEnd", sectionStates(end));
        JsonObject during = new JsonObject();
        during.addProperty("received", end[RendererNative.COUNTER_SECTIONS_RECEIVED]
            - startCounters[RendererNative.COUNTER_SECTIONS_RECEIVED]);
        during.addProperty("meshed", end[RendererNative.COUNTER_SECTIONS_MESHED]
            - startCounters[RendererNative.COUNTER_SECTIONS_MESHED]);
        during.addProperty("blasBuilt", end[RendererNative.COUNTER_SECTIONS_BLAS_BUILT]
            - startCounters[RendererNative.COUNTER_SECTIONS_BLAS_BUILT]);
        during.addProperty("failed", end[RendererNative.COUNTER_SECTIONS_FAILED]
            - startCounters[RendererNative.COUNTER_SECTIONS_FAILED]);
        sections.add("duringRun", during);
        sections.addProperty("omittedBlockOccurrences", end[RendererNative.COUNTER_OMITTED_BLOCKS]
            - startCounters[RendererNative.COUNTER_OMITTED_BLOCKS]);
        sections.addProperty("unmappedEmitterStates", end[RendererNative.COUNTER_EMITTER_STATES_UNMAPPED_NOW]);
        return sections;
    }

    // Client-thread column capture during the run (GOAL.md C4: at most 30 us per section).
    private JsonObject javaCapture() {
        long columns = ColumnCapture.columnsSent() - startColumns;
        long sections = ColumnCapture.sectionsSent() - startSections;
        double micros = (ColumnCapture.captureNanos() - startCaptureNanos) / 1000.0;
        JsonObject capture = new JsonObject();
        capture.addProperty("columns", columns);
        capture.addProperty("sections", sections);
        capture.addProperty("failedColumns", ColumnCapture.columnsFailed() - startFailedColumns);
        capture.addProperty("microsPerColumn", columns == 0 ? 0.0 : round(micros / columns));
        capture.addProperty("microsPerSection", sections == 0 ? 0.0 : round(micros / sections));
        // What native traced, and what it left out, at the run's end.
        JsonObject counters = JsonParser.parseString(RendererNative.safeStatusJson()).getAsJsonObject();
        capture.add("entities", counters.get("entities"));
        capture.add("particles", counters.get("particles"));
        capture.add("textures", counters.get("textures"));
        return capture;
    }

    private static JsonObject sectionStates(long[] counters) {
        JsonObject states = new JsonObject();
        states.addProperty("queued", counters[RendererNative.COUNTER_SECTIONS_QUEUED_NOW]);
        states.addProperty("meshing", counters[RendererNative.COUNTER_SECTIONS_MESHING_NOW]);
        states.addProperty("awaitingBuild", counters[RendererNative.COUNTER_SECTIONS_AWAITING_BUILD_NOW]);
        states.addProperty("building", counters[RendererNative.COUNTER_SECTIONS_BUILDING_NOW]);
        states.addProperty("resident", counters[RendererNative.COUNTER_SECTIONS_RESIDENT_NOW]);
        states.addProperty("empty", counters[RendererNative.COUNTER_SECTIONS_EMPTY_NOW]);
        return states;
    }

    private JsonObject frames(long[] end) {
        JsonObject frames = new JsonObject();
        long begun = end[RendererNative.COUNTER_FRAMES_BEGUN] - startCounters[RendererNative.COUNTER_FRAMES_BEGUN];
        long submitted = end[RendererNative.COUNTER_FRAMES_SUBMITTED]
            - startCounters[RendererNative.COUNTER_FRAMES_SUBMITTED];
        long skipped = end[RendererNative.COUNTER_FRAMES_SKIPPED]
            - startCounters[RendererNative.COUNTER_FRAMES_SKIPPED];
        frames.addProperty("begun", begun);
        frames.addProperty("submitted", submitted);
        frames.addProperty("skipped", skipped);
        frames.addProperty("skipRate", begun == 0 ? 0.0 : round((double) skipped / begun));
        // Composites native refused, and those Java skipped before or while
        // recording them.
        frames.addProperty("compositeFailed", end[RendererNative.COUNTER_HOST_COMPOSITE_FAILED]
            - startCounters[RendererNative.COUNTER_HOST_COMPOSITE_FAILED]
            + RendererClient.hostCompositeSkippedCount() - startSkippedComposites);
        JsonObject java = new JsonObject();
        dispositions.forEach(java::addProperty);
        frames.add("javaDispositionsSinceLaunch", java);
        try {
            frames.add("skipReasonsSinceLaunch", JsonParser.parseString(RendererNative.skipReasonCounts()));
        } catch (Throwable t) {
            frames.addProperty("skipReasonsSinceLaunch", "unavailable: " + t);
        }
        return frames;
    }

    private JsonObject timeToVisible() {
        JsonObject ttv = new JsonObject();
        ttv.add("all", stats(visibleMicros));
        JsonObject byLeg = new JsonObject();
        for (int i = 0; i < legs.size(); i++) {
            byLeg.add(legs.get(i), stats(ofLeg(visibleMicros, visibleLeg, i)));
        }
        ttv.add("byLeg", byLeg);
        return ttv;
    }

    // Per-second rates from consecutive counter samples.
    private JsonArray streaming() {
        JsonArray rows = new JsonArray();
        for (int i = 1; i < secondCounters.size(); i++) {
            long[] prev = secondCounters.get(i - 1);
            long[] now = secondCounters.get(i);
            double seconds = Math.max(1, secondMillis.get(i) - secondMillis.get(i - 1)) / 1000.0;
            JsonObject row = new JsonObject();
            row.addProperty("t", round(secondMillis.get(i) / 1000.0));
            row.addProperty("leg", legs.isEmpty() ? "" : legs.get(secondLeg.get(i)));
            row.addProperty("chunksReceived", rate(secondChunks.get(i) - secondChunks.get(i - 1), seconds));
            row.addProperty("sectionsReceived", rate(now, prev, RendererNative.COUNTER_SECTIONS_RECEIVED, seconds));
            row.addProperty("sectionsMeshed", rate(now, prev, RendererNative.COUNTER_SECTIONS_MESHED, seconds));
            row.addProperty("blasBuilt", rate(now, prev, RendererNative.COUNTER_SECTIONS_BLAS_BUILT, seconds));
            // GPU milliseconds per second the section builds and uploads took.
            row.addProperty("blasBuildGpuMillis",
                round(rate(now, prev, RendererNative.COUNTER_BLAS_BUILD_GPU_MICROS, seconds) / 1000.0));
            row.addProperty("blasUploadGpuMillis",
                round(rate(now, prev, RendererNative.COUNTER_BLAS_UPLOAD_GPU_MICROS, seconds) / 1000.0));
            row.addProperty("framesSubmitted", rate(now, prev, RendererNative.COUNTER_FRAMES_SUBMITTED, seconds));
            row.addProperty("framesSkipped", rate(now, prev, RendererNative.COUNTER_FRAMES_SKIPPED, seconds));
            row.addProperty("vramMiB", now[RendererNative.COUNTER_DEVICE_LOCAL_USAGE_BYTES] >> 20);
            row.addProperty("residentNow", now[RendererNative.COUNTER_SECTIONS_RESIDENT_NOW]);
            row.addProperty("pendingNow",
                now[RendererNative.COUNTER_SECTIONS_QUEUED_NOW]
                    + now[RendererNative.COUNTER_SECTIONS_MESHING_NOW]
                    + now[RendererNative.COUNTER_SECTIONS_AWAITING_BUILD_NOW]
                    + now[RendererNative.COUNTER_SECTIONS_BUILDING_NOW]);
            rows.add(row);
        }
        return rows;
    }

    private static double rate(long[] now, long[] prev, int index, double seconds) {
        return rate(now[index] - prev[index], seconds);
    }

    private static double rate(long delta, double seconds) {
        return round(delta / seconds);
    }

    // Count, mean and nearest-rank percentiles of microsecond samples, in ms.
    private static JsonObject stats(LongSeries micros) {
        return stats(micros, 1000.0);
    }

    private static JsonObject stats(LongSeries micros, double divisor) {
        JsonObject json = new JsonObject();
        int n = micros.size();
        json.addProperty("count", n);
        if (n == 0) {
            return json;
        }
        long[] sorted = micros.toSortedArray();
        double sum = 0;
        for (long value : sorted) {
            sum += value;
        }
        json.addProperty("mean", round(sum / n / divisor));
        json.addProperty("p50", round(percentile(sorted, 500) / divisor));
        json.addProperty("p95", round(percentile(sorted, 950) / divisor));
        json.addProperty("p99", round(percentile(sorted, 990) / divisor));
        json.addProperty("p999", round(percentile(sorted, 999) / divisor));
        json.addProperty("max", round(sorted[n - 1] / divisor));
        return json;
    }

    // Nearest rank, ceil(perMille / 1000 * n), in exact integer arithmetic.
    private static long percentile(long[] sorted, int perMille) {
        int rank = (int) ((perMille * (long) sorted.length + 999) / 1000);
        return sorted[Math.max(0, Math.min(sorted.length - 1, rank - 1))];
    }

    static double round(double value) {
        return Math.round(value * 1000.0) / 1000.0;
    }

    private static final class IntSeries {
        private int[] values = new int[1024];
        private int size;

        void add(int value) {
            if (size == values.length) {
                values = Arrays.copyOf(values, size * 2);
            }
            values[size++] = value;
        }

        int get(int index) {
            return values[index];
        }

        int size() {
            return size;
        }
    }

    private static final class LongSeries {
        private long[] values = new long[1024];
        private int size;

        void add(long value) {
            if (size == values.length) {
                values = Arrays.copyOf(values, size * 2);
            }
            values[size++] = value;
        }

        long get(int index) {
            return values[index];
        }

        int size() {
            return size;
        }

        long[] toSortedArray() {
            long[] copy = Arrays.copyOf(values, size);
            Arrays.sort(copy);
            return copy;
        }
    }
}
