package renderer.client.bench;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.lang.management.ManagementFactory;
import java.lang.management.ThreadInfo;
import java.lang.management.ThreadMXBean;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import renderer.client.nativebridge.RendererNative;

// The bench's CPU use by thread group, sampled once a second on its own
// thread, so a stalled frame or tick cannot stretch a sample. Java threads
// come from ThreadMXBean (a thread's time includes the native code it calls
// through JNI); the renderer's own native threads, named "r2-...", and the
// whole process from RendererNative.threadCpuJson. What neither names (GC,
// JIT, the driver's threads, parallel algorithms' pools) is the rest of the
// process. Values are logical processors busy: 1.0 is one hardware thread,
// all of them is Runtime.availableProcessors().
//
// A second spent partly in the reference's left-out frames is labelled
// "(excluded)", one spanning two legs "(transition)"; neither counts toward a
// leg. A thread first seen after the first sample counts from zero, so a
// thread started during the run, or restarted, is counted whole.
final class BenchCpu {
    private static final long PERIOD_NANOS = 1_000_000_000L;
    private static final String EXCLUDED = "(excluded)";
    private static final String TRANSITION = "(transition)";
    static final List<String> GROUPS = List.of(
        "render", "server", "worldgenWorkers", "ioWorkers", "netty", "otherJava",
        "nativeMesh", "nativeRegion", "nativeIngest", "nativePublication", "nativeResidency", "otherNative",
        "unnamed", "process");

    private record Row(double atSeconds, String leg, double[] busy) {
    }

    private final ThreadMXBean threads = ManagementFactory.getThreadMXBean();
    private final Thread sampler;
    private final long startNanos;
    private volatile boolean running = true;
    private volatile String leg = "";
    private volatile boolean excluded;
    private volatile boolean excludedDuring;

    // Sampler thread only.
    private final Map<Long, Long> javaCpu = new HashMap<>();
    private final Map<Long, String> javaNames = new HashMap<>();
    private final Map<String, Long> nativeCpu = new HashMap<>();
    private final List<Row> rows = new ArrayList<>();
    private final Map<String, Double> javaThreadCpu = new HashMap<>();
    private long processCpu = -1;
    private long lastNanos;
    private String legAtLastSample = "";
    private boolean baselineTaken;

    // Copies published after every sample: summary() and csv() read these, so
    // a sampler that outlives stop() cannot change what they traverse.
    private volatile List<Row> publishedRows = List.of();
    private volatile Map<String, Double> publishedJavaThreadCpu = Map.of();

    BenchCpu(long startNanos) {
        this.startNanos = startNanos;
        if (threads.isThreadCpuTimeSupported() && !threads.isThreadCpuTimeEnabled()) {
            threads.setThreadCpuTimeEnabled(true);
        }
        sampler = new Thread(this::run, "radser2-bench-cpu");
        sampler.setDaemon(true);
        sampler.start();
    }

    void enterLeg(String name) {
        leg = name;
    }

    void exclude(boolean value) {
        excluded = value;
        if (value) {
            excludedDuring = true;
        }
    }

    void stop() {
        running = false;
        sampler.interrupt();
        try {
            sampler.join(2_000L);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private void run() {
        long next = System.nanoTime();
        sample(next);
        while (running) {
            next += PERIOD_NANOS;
            long wait = next - System.nanoTime();
            if (wait > 0) {
                try {
                    Thread.sleep(wait / 1_000_000L, (int) (wait % 1_000_000L));
                } catch (InterruptedException e) {
                    break;
                }
            }
            sample(System.nanoTime());
        }
    }

    private void sample(long now) {
        boolean record = baselineTaken;
        double[] row = new double[GROUPS.size()];
        double wall = now - lastNanos;
        double javaTotal = 0;
        for (long id : threads.getAllThreadIds()) {
            String name = javaNames.get(id);
            if (name == null) {
                // Without a stack trace, no safepoint; once per new thread.
                ThreadInfo info = threads.getThreadInfo(id);
                if (info == null) {
                    continue;
                }
                name = info.getThreadName();
                javaNames.put(id, name);
            }
            // A native worker the VM knows by its native name: native counts it.
            if (name.startsWith("r2-")) {
                continue;
            }
            long cpu = threads.getThreadCpuTime(id);
            if (cpu < 0) {
                continue;
            }
            Long before = javaCpu.put(id, cpu);
            if (!record) {
                continue;
            }
            double delta = Math.max(0L, cpu - (before == null ? 0L : before));
            row[GROUPS.indexOf(javaGroup(name))] += delta;
            javaTotal += delta;
            javaThreadCpu.merge(name, delta / 1e9, Double::sum);
        }
        double nativeTotal = 0;
        long process = -1;
        try {
            JsonObject json = JsonParser.parseString(RendererNative.threadCpuJson()).getAsJsonObject();
            process = json.get("process").getAsLong() * 100L;
            JsonObject named = json.getAsJsonObject("threads");
            for (String key : named.keySet()) {
                long cpu = named.get(key).getAsLong() * 100L;
                Long before = nativeCpu.put(key, cpu);
                if (record) {
                    double delta = Math.max(0L, cpu - (before == null ? 0L : before));
                    int at = key.indexOf('#');
                    row[GROUPS.indexOf(nativeGroup(at < 0 ? key : key.substring(0, at)))] += delta;
                    nativeTotal += delta;
                }
            }
        } catch (Throwable unavailable) {
            // No native renderer: Java threads only.
        }
        String legNow = leg;
        boolean wasExcluded = excludedDuring || excluded;
        excludedDuring = excluded;
        if (record && wall > 0) {
            if (process >= 0 && processCpu >= 0) {
                double processDelta = Math.max(0L, process - processCpu);
                row[GROUPS.indexOf("process")] = processDelta;
                row[GROUPS.indexOf("unnamed")] = Math.max(0.0, processDelta - javaTotal - nativeTotal);
            }
            for (int g = 0; g < row.length; g++) {
                row[g] /= wall;
            }
            String label = wasExcluded ? EXCLUDED : (legNow.equals(legAtLastSample) ? legNow : TRANSITION);
            rows.add(new Row((now - startNanos) / 1e9, label, row));
            publishedRows = List.copyOf(rows);
            publishedJavaThreadCpu = Map.copyOf(javaThreadCpu);
        }
        baselineTaken = true;
        legAtLastSample = legNow;
        processCpu = process;
        lastNanos = now;
    }

    private static String javaGroup(String name) {
        if (name.equals("Render thread")) {
            return "render";
        }
        if (name.equals("Server thread")) {
            return "server";
        }
        if (name.startsWith("Worker-Main-")) {
            return "worldgenWorkers";
        }
        if (name.startsWith("IO-Worker-")) {
            return "ioWorkers";
        }
        if (name.startsWith("Netty")) {
            return "netty";
        }
        return "otherJava";
    }

    private static String nativeGroup(String name) {
        if (name.startsWith("r2-mesh")) {
            return "nativeMesh";
        }
        if (name.startsWith("r2-region")) {
            return "nativeRegion";
        }
        return switch (name) {
            case "r2-ingest" -> "nativeIngest";
            case "r2-publication" -> "nativePublication";
            case "r2-residency" -> "nativeResidency";
            default -> "otherNative";
        };
    }

    // summary.json: mean and peak logical processors busy per group: "all"
    // over every second but the excluded ones, then by leg; the seconds left
    // out of the legs; the Java threads that used the most CPU.
    JsonObject summary() {
        List<Row> snapshot = publishedRows;
        JsonObject json = new JsonObject();
        json.addProperty("logicalProcessors", Runtime.getRuntime().availableProcessors());
        json.addProperty("seconds", snapshot.size());
        json.addProperty("excludedSeconds", snapshot.stream().filter(r -> r.leg().equals(EXCLUDED)).count());
        json.addProperty("transitionSeconds", snapshot.stream().filter(r -> r.leg().equals(TRANSITION)).count());
        JsonObject byLeg = new JsonObject();
        List<String> legs = new ArrayList<>();
        legs.add("all");
        for (Row row : snapshot) {
            if (!row.leg().startsWith("(") && !legs.contains(row.leg())) {
                legs.add(row.leg());
            }
        }
        for (String name : legs) {
            double[] mean = new double[GROUPS.size()];
            double[] peak = new double[GROUPS.size()];
            int count = 0;
            for (Row row : snapshot) {
                boolean member = name.equals("all") ? !row.leg().equals(EXCLUDED) : row.leg().equals(name);
                if (member) {
                    count++;
                    for (int g = 0; g < mean.length; g++) {
                        mean[g] += row.busy()[g];
                        peak[g] = Math.max(peak[g], row.busy()[g]);
                    }
                }
            }
            JsonObject leg = new JsonObject();
            leg.addProperty("seconds", count);
            JsonObject means = new JsonObject();
            JsonObject peaks = new JsonObject();
            for (int g = 0; g < mean.length; g++) {
                means.addProperty(GROUPS.get(g), BenchRecorder.round(count == 0 ? 0.0 : mean[g] / count));
                peaks.addProperty(GROUPS.get(g), BenchRecorder.round(peak[g]));
            }
            leg.add("mean", means);
            leg.add("peak", peaks);
            byLeg.add(name, leg);
        }
        json.add("byLeg", byLeg);
        JsonObject top = new JsonObject();
        publishedJavaThreadCpu.entrySet().stream()
            .sorted((a, b) -> Double.compare(b.getValue(), a.getValue()))
            .limit(16)
            .forEach(entry -> top.addProperty(entry.getKey(), BenchRecorder.round(entry.getValue())));
        json.add("topJavaThreadSeconds", top);
        return json;
    }

    // cpu.csv: every second's logical processors busy per group.
    String csv() {
        StringBuilder csv = new StringBuilder("atSeconds,leg");
        for (String group : GROUPS) {
            csv.append(',').append(group);
        }
        csv.append('\n');
        for (Row row : publishedRows) {
            csv.append(BenchRecorder.round(row.atSeconds())).append(',').append(row.leg());
            for (double value : row.busy()) {
                csv.append(',').append(BenchRecorder.round(value));
            }
            csv.append('\n');
        }
        return csv.toString();
    }
}
