package renderer.client.lifecycle;

import java.util.concurrent.atomic.AtomicLongArray;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.server.level.progress.LevelLoadListener;
import net.minecraft.world.level.ChunkPos;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import renderer.client.nativebridge.RendererNative;

// The time from the player's Play to each step of a world's load, one line when they
// enter (RADSER2_LOAD_TIMELINE, milliseconds from Play, "-" for a step that did not
// come). Steps are marked from the render, server and network threads; the first
// mark of a step holds. Never throws.
public final class LoadTimeline {
    private LoadTimeline() {}

    public enum Step {
        // Minecraft.doWorldLoad: the world's data and data packs are loaded.
        STEM,
        // The scene read from the region files (RegionRead): its server made and the
        // read being opened, the read begun, the read done, every column of the view
        // held with nothing left to mesh, nothing left to build.
        OPENING, READING, READ, MESHED, BUILT,
        // The server's own stages (LevelLoadListener.Stage), each begun and ended.
        SERVER, SERVER_DONE, SPAWN, SPAWN_DONE, CHUNKS, CHUNKS_DONE, PLAYER_CHUNKS, PLAYER_CHUNKS_DONE,
        // The server ticks and the client connects to it.
        READY,
        // The client's level and player exist, then their position (LevelLoadTracker).
        LOGIN, POSITION,
        // WorldLoader: holding the screen, the path tracer made (its pipelines
        // compiled), the scene whole, the first traced frame done, the client's
        // chunks the first frames draw in, the warm-up's frames done, the player in.
        HOLD, TRACER, SCENE, TRACED, CLIENT, WARMED, ENTERED
    }

    private static final Logger LOGGER = LoggerFactory.getLogger("radser2-world-loader");
    private static final Step[] STEPS = Step.values();
    private static final AtomicLongArray MARKS = new AtomicLongArray(STEPS.length);
    // The client's chunks around the player, whole out to each of these radii
    // (ChunkTrackingView's distance): when each ring was first whole.
    private static final int[] RINGS = {2, 4, 6, 8, 10, 12};
    private static final long[] RING_MARKS = new long[RINGS.length];
    private static volatile long openedAt;

    // Render thread, when the player opens a world.
    public static void open() {
        for (int i = 0; i < STEPS.length; i++) {
            MARKS.set(i, 0L);
        }
        java.util.Arrays.fill(RING_MARKS, 0L);
        openedAt = System.nanoTime();
    }

    public static void mark(Step step) {
        if (openedAt != 0L) {
            MARKS.compareAndSet(step.ordinal(), 0L, System.nanoTime());
        }
    }

    public static void serverStage(LevelLoadListener.Stage stage, boolean done) {
        switch (stage) {
            case START_SERVER -> mark(done ? Step.SERVER_DONE : Step.SERVER);
            case PREPARE_GLOBAL_SPAWN -> mark(done ? Step.SPAWN_DONE : Step.SPAWN);
            case LOAD_INITIAL_CHUNKS -> mark(done ? Step.CHUNKS_DONE : Step.CHUNKS);
            case LOAD_PLAYER_CHUNKS -> mark(done ? Step.PLAYER_CHUNKS_DONE : Step.PLAYER_CHUNKS);
        }
    }

    // Render thread, at each frame of a held load: which rings of the client's chunks
    // around the player are whole.
    public static void clientRings(ClientLevel level, ChunkPos center) {
        if (openedAt == 0L || level == null || center == null || RING_MARKS[RINGS.length - 1] != 0L) {
            return;
        }
        int outer = RINGS[RINGS.length - 1];
        int firstBroken = RINGS.length;
        for (int dx = -outer - 1; dx <= outer + 1; dx++) {
            for (int dz = -outer - 1; dz <= outer + 1; dz++) {
                long l = Math.max(0, Math.abs(dx) - 1);
                long m = Math.max(0, Math.abs(dz) - 1);
                long distance = l * l + m * m;
                int ring = 0;
                while (ring < firstBroken && distance >= (long) RINGS[ring] * RINGS[ring]) {
                    ring++;
                }
                if (ring < firstBroken && !level.getChunkSource().hasChunk(center.x() + dx, center.z() + dz)) {
                    firstBroken = ring;
                }
            }
        }
        long now = System.nanoTime();
        for (int ring = 0; ring < firstBroken; ring++) {
            if (RING_MARKS[ring] == 0L) {
                RING_MARKS[ring] = now;
            }
        }
    }

    // Render thread, each frame of a load: how far the scene read from the region files
    // has come (READ, MESHED, BUILT), in the view of (x, z) and radius.
    public static void sceneProgress(String dimension, int x, int z, int radius) {
        if (openedAt == 0L || MARKS.get(Step.BUILT.ordinal()) != 0L) {
            return;
        }
        long[] reads = RendererNative.regionReadCounts();
        if (reads == null || reads.length < 2 || reads[0] != 0L || reads[1] == 0L) {
            return;
        }
        mark(Step.READ);
        long[] counters = RendererNative.runtimeCounters();
        if (counters == null || counters.length < RendererNative.COUNTER_COUNT
            || RendererNative.terrainColumnsHeld(dimension, x, z, radius) < WorldLoader.viewColumns(x, z, radius)
            || counters[RendererNative.COUNTER_SECTIONS_QUEUED_NOW]
                + counters[RendererNative.COUNTER_SECTIONS_MESHING_NOW] != 0L) {
            return;
        }
        mark(Step.MESHED);
        if (counters[RendererNative.COUNTER_SECTIONS_AWAITING_BUILD_NOW]
            + counters[RendererNative.COUNTER_SECTIONS_BUILDING_NOW] == 0L) {
            mark(Step.BUILT);
        }
    }

    // The player is in: the line, once per opened world.
    public static void entered(String reason) {
        long opened = openedAt;
        if (opened == 0L) {
            return;
        }
        mark(Step.ENTERED);
        openedAt = 0L;
        StringBuilder line = new StringBuilder("RADSER2_LOAD_TIMELINE");
        for (Step step : STEPS) {
            long at = MARKS.get(step.ordinal());
            line.append(' ').append(step.name().toLowerCase()).append('=');
            if (at == 0L) {
                line.append('-');
            } else {
                line.append((at - opened) / 1_000_000L);
            }
        }
        line.append(" rings=");
        for (int ring = 0; ring < RINGS.length; ring++) {
            line.append(ring == 0 ? "" : ",").append(RINGS[ring]).append(':')
                .append(RING_MARKS[ring] == 0L ? "-" : String.valueOf((RING_MARKS[ring] - opened) / 1_000_000L));
        }
        line.append(" reason=").append(reason);
        LOGGER.info(line.toString());
    }
}
