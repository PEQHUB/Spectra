package renderer.client.bench;

import com.google.gson.JsonObject;
import java.util.List;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.level.ChunkPos;
import renderer.client.lifecycle.WorldLoader;

// Travel between dimensions, as a portal's but for the wait in it: terrain never generated, then
// the same terrain again, each hop timed from the server's teleport. The route's legs are the hops,
// so a run's frames, GPU and threads come by hop too, and each hop's milestones go to summary.json.
final class BenchTravel {
    private BenchTravel() {}

    // What a hop waits for: the player's column, then each disc of columns, whole in the scene,
    // and of each the sections not under the surface, which are what can be seen from afar.
    private static final int[] RADII = {0, 4, 8, 16, 32};
    private static final int[] SURFACE_RADII = {8, 16, 32};
    private static final long POLL_MILLIS = 2L;
    private static final long AFTER_NANOS = 500_000_000L;
    private static final long TIMEOUT_NANOS = 30_000_000_000L;

    static List<BenchRoute.Step> route() {
        final double x = -48.5;
        final double y = 130.0;
        final double z = 30.5;
        return List.of(
            new BenchRoute.Settle("spawn", 100),
            new BenchRoute.Hop("nether-new", "minecraft:the_nether", 0.5, 120.0, 0.5),
            new BenchRoute.Hop("overworld-back", "minecraft:overworld", x, y, z),
            new BenchRoute.Hop("nether-back", "minecraft:the_nether", 0.5, 120.0, 0.5),
            new BenchRoute.Hop("end-new", "minecraft:the_end", 0.5, 90.0, 0.5),
            new BenchRoute.Hop("overworld-back-2", "minecraft:overworld", x, y, z),
            new BenchRoute.Hop("nether-far-new", "minecraft:the_nether", 2000.5, 120.0, 2000.5));
    }

    static final class Tracker {
        private final String leg;
        private final ClientLevel from;
        private final ChunkPos target;
        private volatile long commandNanos;
        private long levelNanos;
        private long enteredNanos;
        private long groundNanos;
        private int framesEntered;
        private final long[] radiusNanos = new long[RADII.length];
        private final long[] surfaceNanos = new long[SURFACE_RADII.length];
        private volatile ChunkPos center;
        private volatile boolean abandoned;
        private volatile long wholeNanos;

        Tracker(String leg, ClientLevel from, ChunkPos target) {
            this.leg = leg;
            this.from = from;
            this.target = target;
        }

        // Server thread, as it teleports.
        void commandRan(long now) {
            commandNanos = now;
        }

        boolean switched() {
            return levelNanos != 0L;
        }

        // Render thread, at the top of each frame.
        void poll(Minecraft client, long now) {
            ClientLevel level = client.level;
            LocalPlayer player = client.player;
            if (commandNanos == 0L || level == null || player == null || level == from) {
                return;
            }
            if (levelNanos == 0L) {
                levelNanos = now;
            }
            if (center == null && player.chunkPosition().equals(target)) {
                center = target;
                Thread watcher = new Thread(() -> watch(level), "radser2-bench-hop");
                watcher.setDaemon(true);
                watcher.start();
            }
            if (enteredNanos == 0L && client.gui.screen() == null && !WorldLoader.holding()) {
                enteredNanos = now;
            } else if (enteredNanos != 0L) {
                framesEntered++;
            }
            if (groundNanos == 0L && center != null && hasGround(level, center)) {
                groundNanos = now;
            }
        }

        private static boolean hasGround(ClientLevel level, ChunkPos at) {
            for (int x = -1; x <= 1; x++) {
                for (int z = -1; z <= 1; z++) {
                    if (!level.getChunkSource().hasChunk(at.x() + x, at.z() + z)) {
                        return false;
                    }
                }
            }
            return true;
        }

        // Off the render thread: a wide disc's lookups take milliseconds, in the frames
        // being timed.
        private void watch(ClientLevel level) {
            int nextRadius = 0;
            int nextSurface = 0;
            try {
                while (!abandoned && (nextRadius < RADII.length || nextSurface < SURFACE_RADII.length)) {
                    ChunkPos at = center;
                    while (nextRadius < RADII.length && WorldLoader.discInScene(level, at, RADII[nextRadius])) {
                        radiusNanos[nextRadius++] = System.nanoTime();
                    }
                    while (nextSurface < SURFACE_RADII.length) {
                        int[] counts = WorldLoader.discCoverage(level, at, SURFACE_RADII[nextSurface]);
                        if (counts == null || counts.length < 4 || counts[0] != 0 || counts[1] != counts[3]) {
                            break;
                        }
                        surfaceNanos[nextSurface++] = System.nanoTime();
                    }
                    Thread.sleep(POLL_MILLIS);
                }
                if (!abandoned) {
                    wholeNanos = System.nanoTime();
                }
            } catch (InterruptedException failure) {
                Thread.currentThread().interrupt();
            }
        }

        // A frame of the world has been drawn since, too: the one the entry began.
        boolean enteredFor(long nanos, long now) {
            return framesEntered >= 1 && now - enteredNanos >= nanos;
        }

        void abandon() {
            abandoned = true;
        }

        boolean finished(long now) {
            if (commandNanos == 0L) {
                return false;
            }
            return now - commandNanos >= TIMEOUT_NANOS
                || (enteredNanos != 0L && wholeNanos != 0L && now - Math.max(enteredNanos, wholeNanos) >= AFTER_NANOS);
        }

        JsonObject json() {
            JsonObject hop = new JsonObject();
            hop.addProperty("leg", leg);
            hop.addProperty("levelMillis", millis(levelNanos));
            hop.addProperty("enteredMillis", millis(enteredNanos));
            hop.addProperty("groundMillis", millis(groundNanos));
            for (int i = 0; i < RADII.length; i++) {
                hop.addProperty("radius" + RADII[i] + "Millis", millis(radiusNanos[i]));
            }
            for (int i = 0; i < SURFACE_RADII.length; i++) {
                hop.addProperty("surface" + SURFACE_RADII[i] + "Millis", millis(surfaceNanos[i]));
            }
            return hop;
        }

        private double millis(long at) {
            return at == 0L ? -1.0 : BenchRecorder.round((at - commandNanos) / 1e6);
        }
    }
}
