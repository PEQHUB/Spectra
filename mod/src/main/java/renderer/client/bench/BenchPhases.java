package renderer.client.bench;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import net.minecraft.util.profiling.ProfilerFiller;
import net.minecraft.util.profiling.Zone;
import net.minecraft.util.profiling.metrics.MetricCategory;

// Dev-only bench: times Minecraft's own render-thread profiler sections per
// world frame (MinecraftBenchProfilerMixin adds this filler to every frame's
// profiler), so every frame over SLOW_NANOS names where its time went. Paths
// are section names joined by '/' up to MAX_DEPTH; deeper sections count
// toward their ancestor at that depth. Render thread only; no allocation per
// section once a path has been seen.
final class BenchPhases implements ProfilerFiller {
    static final long SLOW_NANOS = 5_000_000L;
    private static final int MAX_DEPTH = 6;
    private static final int KEEP_PHASES = 8;
    private static final long PHASE_FRAME_NANOS = 1_000_000L;

    // Path 0 is time outside every section (event polling, the loop itself).
    private final List<String> paths = new ArrayList<>(List.of("(outside sections)"));
    private final List<Map<String, Integer>> children = new ArrayList<>(List.of(new HashMap<>()));
    private final int[] stack = new int[MAX_DEPTH + 1];
    private int depth;
    private long mark = System.nanoTime();
    private long[] frameNanos = new long[64];
    private long[] allNanos = new long[64];
    private long[] slowNanos = new long[64];
    private long[] slowMaxNanos = new long[64];
    private int[] slowFrames = new int[64];
    private long frames;
    private boolean started;
    private Zone zone;

    // Pause time is summed over the pausing collectors, in milliseconds, and
    // read once per world frame: a pause counts toward the frame whose read
    // first sees it, so a pause at a frame's very end can land one frame late.
    // ZGC's "Minor Cycles" and "Major Cycles" collectors time concurrent work
    // that stops no thread, so they are left out.
    private final List<GarbageCollectorMXBean> collectors = ManagementFactory.getGarbageCollectorMXBeans()
        .stream()
        .filter(collector -> !collector.getName().endsWith(" Cycles"))
        .toList();
    private long gcMillis;
    private long slowGcFrames;
    private long slowGcMillis;
    private final JsonArray slow = new JsonArray();
    private final Map<String, Integer> slowByLeg = new HashMap<>();
    private int slowCount;

    // timeline.csv: a row per measured frame, for pacing. Its head is the
    // frame's end, its leg, the bench's interval to the previous measured
    // frame (left-out frames are not in it), the start of its loop (where
    // Minecraft reads the game clock, before packets and ticks), the start of
    // its "frame/update", the end of the previous loop's "frame/present" and
    // that present's number (display.csv), all times in microseconds from the
    // start, the native begin and present time, and the game time the frame
    // advanced (DeltaTracker's delta ticks at 50 ms a tick); then the frame's
    // time per group of paths: "frame/<section>", or the top-level section.
    private static final int MAX_GROUPS = 40;
    private static final int ROW_HEAD = 9;
    private static final int ROW_INTS = ROW_HEAD + MAX_GROUPS;
    private final List<String> groups = new ArrayList<>();
    private int[] groupOfPath = new int[64];
    private final long[] groupNanos = new long[MAX_GROUPS];
    private final List<String> rowLegs = new ArrayList<>();
    private int[] rows = new int[ROW_INTS * 4096];
    private int rowInts;
    private long startNanos;
    private int updatePath = -1;
    private int presentPath = -1;
    private long updateAtNanos;
    private long presentAtNanos;
    private long loopAtNanos;
    private long presentNumber;

    BenchPhases() {
        groupOfPath[0] = group(paths.get(0));
    }

    void start(long nowNanos) {
        started = true;
        startNanos = nowNanos;
    }

    void presented(long number) {
        presentNumber = number;
    }

    void loopStart(long nanos) {
        loopAtNanos = nanos;
    }

    // One world frame ended at nowNanos, intervalNanos after the previous one
    // (0 for the first). Frames before start() only reset the totals, so the
    // first measured frame covers its whole interval.
    // A frame the run leaves out: its phases and GC time go with it, not to
    // the next frame counted.
    void skip(long nowNanos) {
        account(nowNanos);
        gcMillis = gcMillis();
        Arrays.fill(frameNanos, 0, paths.size(), 0L);
    }

    void frame(long nowNanos, long intervalNanos, String leg, double atSeconds, long nativeNanos,
        int gameStepMicros) {
        account(nowNanos);
        long gc = gcMillis();
        long gcDelta = gc - gcMillis;
        gcMillis = gc;
        int count = paths.size();
        if (started && intervalNanos > 0) {
            frames++;
            for (int id = 0; id < count; id++) {
                allNanos[id] += frameNanos[id];
            }
        }
        if (started && intervalNanos >= SLOW_NANOS) {
            slowCount++;
            slowByLeg.merge(leg, 1, Integer::sum);
            if (gcDelta > 0) {
                slowGcFrames++;
                slowGcMillis += gcDelta;
            }
            for (int id = 0; id < count; id++) {
                long nanos = frameNanos[id];
                slowNanos[id] += nanos;
                slowMaxNanos[id] = Math.max(slowMaxNanos[id], nanos);
                if (nanos >= PHASE_FRAME_NANOS) {
                    slowFrames[id]++;
                }
            }
            slow.add(slowFrame(intervalNanos, leg, atSeconds, gcDelta, nativeNanos));
        }
        if (started && intervalNanos > 0) {
            addRow(nowNanos, leg, intervalNanos, nativeNanos, gameStepMicros, count);
        }
        Arrays.fill(frameNanos, 0, count, 0L);
    }

    private void addRow(
        long nowNanos, String leg, long intervalNanos, long nativeNanos, int gameStepMicros, int count) {
        Arrays.fill(groupNanos, 0L);
        for (int id = 0; id < count; id++) {
            if (groupOfPath[id] >= 0) {
                groupNanos[groupOfPath[id]] += frameNanos[id];
            }
        }
        if (rowInts + ROW_INTS > rows.length) {
            rows = Arrays.copyOf(rows, rows.length * 2);
        }
        int legIndex = rowLegs.indexOf(leg);
        if (legIndex < 0) {
            rowLegs.add(leg);
            legIndex = rowLegs.size() - 1;
        }
        rows[rowInts++] = sinceStart(nowNanos);
        rows[rowInts++] = legIndex;
        rows[rowInts++] = (int) Math.min(Integer.MAX_VALUE, intervalNanos / 1000L);
        rows[rowInts++] = sinceStart(loopAtNanos);
        rows[rowInts++] = sinceStart(updateAtNanos);
        rows[rowInts++] = sinceStart(presentAtNanos);
        rows[rowInts++] = (int) presentNumber;
        rows[rowInts++] = (int) (nativeNanos / 1000L);
        rows[rowInts++] = gameStepMicros;
        for (int group = 0; group < MAX_GROUPS; group++) {
            rows[rowInts++] = (int) (groupNanos[group] / 1000L);
        }
    }

    private int sinceStart(long nanos) {
        return nanos < startNanos ? -1 : (int) ((nanos - startNanos) / 1000L);
    }

    String timelineCsv() {
        StringBuilder csv = new StringBuilder(
            "atMicros,leg,intervalMicros,loopAtMicros,updateAtMicros,presentAtMicros,presentNumber,nativeMicros,"
                + "gameStepMicros");
        for (String group : groups) {
            csv.append(",\"").append(group).append('"');
        }
        csv.append('\n');
        for (int row = 0; row + ROW_INTS <= rowInts; row += ROW_INTS) {
            csv.append(rows[row]).append(',').append(rowLegs.get(rows[row + 1]));
            for (int i = 2; i < ROW_HEAD + groups.size(); i++) {
                csv.append(',').append(rows[row + i]);
            }
            csv.append('\n');
        }
        return csv.toString();
    }

    // A path's timeline group, or -1 past MAX_GROUPS.
    private int group(String path) {
        String[] parts = path.split("/", 3);
        String key = parts[0].equals("frame") && parts.length > 1 ? parts[0] + "/" + parts[1] : parts[0];
        int group = groups.indexOf(key);
        if (group < 0 && groups.size() < MAX_GROUPS) {
            groups.add(key);
            group = groups.size() - 1;
        }
        return group;
    }

    private JsonObject slowFrame(long intervalNanos, String leg, double atSeconds, long gcDelta, long nativeNanos) {
        JsonObject json = new JsonObject();
        json.addProperty("atSeconds", BenchRecorder.round(atSeconds));
        json.addProperty("leg", leg);
        json.addProperty("millis", BenchRecorder.round(intervalNanos / 1e6));
        json.addProperty("gcMillis", gcDelta);
        json.addProperty("nativeMillis", BenchRecorder.round(nativeNanos / 1e6));
        JsonObject phases = new JsonObject();
        for (int id : top(frameNanos, KEEP_PHASES)) {
            phases.addProperty(paths.get(id), BenchRecorder.round(frameNanos[id] / 1e6));
        }
        json.add("phases", phases);
        return json;
    }

    // summary.json: slow-frame counts and the phases that filled them.
    JsonObject summary() {
        JsonObject json = new JsonObject();
        json.addProperty("thresholdMillis", SLOW_NANOS / 1e6);
        json.addProperty("frames", slowCount);
        json.addProperty("ofFrames", frames);
        json.addProperty("withGc", slowGcFrames);
        json.addProperty("gcMillis", slowGcMillis);
        JsonObject byLeg = new JsonObject();
        slowByLeg.forEach(byLeg::addProperty);
        json.add("byLeg", byLeg);
        JsonArray byPhase = new JsonArray();
        for (int id : top(slowNanos, 20)) {
            JsonObject phase = new JsonObject();
            phase.addProperty("phase", paths.get(id));
            phase.addProperty("millis", BenchRecorder.round(slowNanos[id] / 1e6));
            phase.addProperty("framesOver1ms", slowFrames[id]);
            phase.addProperty("maxMillis", BenchRecorder.round(slowMaxNanos[id] / 1e6));
            byPhase.add(phase);
        }
        json.add("byPhase", byPhase);
        JsonArray perFrame = new JsonArray();
        for (int id : top(allNanos, 15)) {
            JsonObject phase = new JsonObject();
            phase.addProperty("phase", paths.get(id));
            phase.addProperty("meanMillis", frames == 0 ? 0.0 : BenchRecorder.round(allNanos[id] / 1e6 / frames));
            perFrame.add(phase);
        }
        json.add("meanPerFrame", perFrame);
        return json;
    }

    // frames.json: every slow frame with its largest phases.
    JsonArray slowFrames() {
        return slow;
    }

    private int[] top(long[] nanos, int limit) {
        int count = paths.size();
        Integer[] ids = new Integer[count];
        for (int id = 0; id < count; id++) {
            ids[id] = id;
        }
        Arrays.sort(ids, (a, b) -> Long.compare(nanos[b], nanos[a]));
        int n = 0;
        while (n < Math.min(limit, count) && nanos[ids[n]] > 0) {
            n++;
        }
        int[] result = new int[n];
        for (int i = 0; i < n; i++) {
            result[i] = ids[i];
        }
        return result;
    }

    private long gcMillis() {
        long total = 0;
        for (GarbageCollectorMXBean collector : collectors) {
            total += Math.max(0L, collector.getCollectionTime());
        }
        return total;
    }

    private void account(long nowNanos) {
        frameNanos[stack[Math.min(depth, MAX_DEPTH)]] += nowNanos - mark;
        mark = nowNanos;
    }

    private void enter(String name) {
        if (depth < MAX_DEPTH) {
            long now = System.nanoTime();
            account(now);
            stack[depth + 1] = child(stack[depth], name);
            if (stack[depth + 1] == updatePath) {
                updateAtNanos = now;
            }
        }
        depth++;
    }

    private void leave() {
        if (depth == 0) {
            return;
        }
        if (depth <= MAX_DEPTH) {
            long now = System.nanoTime();
            account(now);
            if (stack[depth] == presentPath) {
                presentAtNanos = now;
            }
        }
        depth--;
    }

    private int child(int parent, String name) {
        Integer known = children.get(parent).get(name);
        if (known != null) {
            return known;
        }
        int id = paths.size();
        paths.add(parent == 0 ? name : paths.get(parent) + "/" + name);
        children.add(new HashMap<>());
        children.get(parent).put(name, id);
        if (id == frameNanos.length) {
            frameNanos = Arrays.copyOf(frameNanos, id * 2);
            allNanos = Arrays.copyOf(allNanos, id * 2);
            slowNanos = Arrays.copyOf(slowNanos, id * 2);
            slowMaxNanos = Arrays.copyOf(slowMaxNanos, id * 2);
            slowFrames = Arrays.copyOf(slowFrames, id * 2);
            groupOfPath = Arrays.copyOf(groupOfPath, id * 2);
        }
        groupOfPath[id] = group(paths.get(id));
        if (paths.get(id).equals("frame/update")) {
            updatePath = id;
        } else if (paths.get(id).equals("frame/present")) {
            presentPath = id;
        }
        return id;
    }

    @Override
    public void startTick() {
        account(System.nanoTime());
        depth = 0;
    }

    @Override
    public void endTick() {
        account(System.nanoTime());
        depth = 0;
    }

    @Override
    public void push(String name) {
        enter(name);
    }

    // Dynamic names are never evaluated: that would allocate per section.
    @Override
    public void push(Supplier<String> name) {
        enter("(dynamic)");
    }

    @Override
    public void pop() {
        leave();
    }

    @Override
    public void popPush(String name) {
        leave();
        enter(name);
    }

    @Override
    public void popPush(Supplier<String> name) {
        leave();
        enter("(dynamic)");
    }

    // A zone is a section that Zone.close() pops, timed as an active profiler
    // would time it. One Zone is reused: its constructor is package-private,
    // so the interface default (push, then wrap this filler) makes the first.
    @Override
    public Zone zone(String name) {
        if (zone == null) {
            return zone = ProfilerFiller.super.zone(name);
        }
        push(name);
        return zone;
    }

    @Override
    public Zone zone(Supplier<String> name) {
        if (zone == null) {
            return zone = ProfilerFiller.super.zone(name);
        }
        push(name);
        return zone;
    }

    @Override
    public void markForCharting(MetricCategory category) {
    }

    @Override
    public void incrementCounter(String name, int amount) {
    }

    @Override
    public void incrementCounter(Supplier<String> name, int amount) {
    }
}
