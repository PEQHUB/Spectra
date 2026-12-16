package renderer.client.lifecycle;

import java.lang.ref.WeakReference;
import java.util.Arrays;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.LevelLoadingScreen;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.multiplayer.ClientPacketListener;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ChunkTrackingView;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.level.ThrottlingChunkTaskDispatcher;
import net.minecraft.world.level.ChunkPos;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;
import renderer.client.presentation.FrozenFrame;
import renderer.client.spectra.SpectraSettings;
import renderer.mixin.DistanceManagerAccessor;

// Holds the level loading screen until the world is whole. Vanilla opens it as
// soon as the player's own section is ready, with most of the render distance
// still to come. Here it stays until native holds every column in range, read from
// disk or sent by the server, and every section of them is in the scene, with builds
// and packets flat out; until the server's copy of the chunks the world simulates around
// the player, and of those whose entities and block entities the first frames draw, has
// reached the client (pollClient); and until traced frames have filled the radiance
// cache and Ray Reconstruction's history under the screen, the eye adapting afresh at
// each. Those frames begin once the path tracer is made, while the rest still builds.
// The server's copy of the rest, already in the scene, streams in in play.
// "Enter now" skips the remaining work once one frame can be shown.
// A stalled load has a time limit, and the setting turns the hold off.
//
// The world stands still under the screen: vanilla's tick freeze (TickRateManager),
// set as this game's own server places its player. The server still loads and sends
// the chunks and tracks the entities; no time, weather, block, fluid or entity tick
// runs, so nothing moves or sounds while the screen is up. Once the scene and the
// client's near chunks are in, the freeze lifts and the world runs two ticks before
// the player goes in: its first ticks after the freeze (the entities', the particles',
// the client's animate ticks) run cold, and would land in the first frames in. However
// else the hold ends, the freeze lifts with it. The player waits for the level as in
// vanilla (LocalPlayer.tick, hasClientLoaded).
//
// A trip to another dimension is not a load: the window keeps the last frame up
// (FrozenFrame) until the player's surroundings are in the scene and a few traced
// frames have run behind it. The rest streams in play. The player looks around from
// there and moves once the client holds the ground (vanilla's wait for the player's
// section, which keeps them from ticking). Only a wait that goes on brings the screen
// up after all.
public final class WorldLoader {
    private WorldLoader() {}

    private enum Stage { IDLE, LOADING, WARMING }

    private static final Logger LOGGER = LoggerFactory.getLogger("radser2-world-loader");
    // The scene's counts, a few JNI calls; inScene walks the view only once they pass.
    private static final long POLL_NANOS = 20_000_000L;
    private static final long STALL_NANOS = 15_000_000_000L;
    // Traced frames before the player goes in: the radiance cache's accumulation
    // (RTXPT's SHaRC, 10 frames) three times over, within which Ray Reconstruction's
    // history fills. The eye adapts afresh at each (RendererNative.setWorldWarming),
    // so it opens on what they settled to. Of them, the last WHOLE_FRAMES come after
    // the scene is whole: one accumulation for its last sections, the farthest.
    private static final int WARM_FRAMES = 30;
    private static final int WHOLE_FRAMES = 10;
    // A trip's surroundings: what goes first and whole (seam::kTerrainWorkNearRing).
    private static final int TRAVEL_NEAR_RADIUS = 4;
    private static final int TRAVEL_GROUND_RADIUS = 1;
    // New terrain comes a column at a time: this long after the player's own column,
    // the player goes in with what there is.
    private static final long TRAVEL_NEAR_WAIT_NANOS = 300_000_000L;
    private static final int TRAVEL_WARM_FRAMES = 8;
    private static final long TRAVEL_SCREEN_NANOS = 2_000_000_000L;
    // The client's ticks the world runs under the screen once the freeze lifts, and
    // how long the hold waits for them at most.
    private static final int RUN_AHEAD_TICKS = 2;
    private static final long RUN_AHEAD_NANOS = 500_000_000L;
    // However the load fares, the player goes in this long after the hold began.
    // The stall timer waits as long as the path tracer's pipelines compile, which
    // took 24-60 s cold on the RTX 5090 (GOAL.md); a compile that never ends must
    // not hold the screen for good.
    private static final long HOLD_LIMIT_NANOS = 180_000_000_000L;

    // Read off the render thread: by the server's thread for the player's safety.
    private static volatile Stage stage = Stage.IDLE;
    private static volatile boolean enterNow;
    private static boolean heldThisLoad;
    private static WeakReference<ClientPacketListener> played = new WeakReference<>(null);
    private static boolean travel;
    private static boolean positionKnown;
    private static ClientLevel heldLevel;
    private static long ownColumnAt;
    private static long startedAt;
    private static long nextPollAt;
    private static long lastProgressAt;
    private static long lastProgress = -1;
    private static boolean compiling;
    private static int warmFrames;
    // Every column and section of the view in the scene, and the frame it came at.
    private static boolean sceneWhole;
    private static int wholeFrame;
    private static boolean awaitClient;
    private static int expectedChunks;
    private static int presentChunks;
    // The client's chunks within pollClient's radius, and how many there are.
    private static int clientChunks;
    private static int nearChunks;
    private static long pendingSections;
    private static float shownProgress;
    // The server whose world the hold froze, until it goes on; its world's game time as
    // the freeze began (-1: none), for the log's count of the ticks it ran meanwhile.
    private static volatile MinecraftServer frozenServer;
    private static volatile long frozenGameTime = -1L;
    // Only a fresh world's first join. An open that never connects retains no server.
    private static volatile WeakReference<IntegratedServer> creating = new WeakReference<>(null);
    private static volatile ThrottlingChunkTaskDispatcher firstView;
    // When the freeze lifted ahead of the player going in (0: not yet), and the
    // client's game time as its level first ran again.
    private static long thawedAt;
    private static long runAheadFrom;

    // The screen is held: true from the moment it would have opened the world
    // until the world is whole, on any thread.
    public static boolean holding() {
        return stage != Stage.IDLE;
    }

    // Whether this frame traces the world: not while the loader only loads.
    public static boolean tracing() {
        return stage != Stage.LOADING;
    }

    public static void enterNow() {
        enterNow = true;
    }

    // Render thread, as Minecraft.doWorldLoad installs this world's server.
    public static void opening(IntegratedServer server, boolean newWorld) {
        creating = new WeakReference<>(newWorld ? server : null);
    }

    // The dispatcher runs on a worker. Its identity is published by the server
    // thread, so the worker need not touch the level or the player's state.
    public static boolean generatingFirstView(ThrottlingChunkTaskDispatcher dispatcher) {
        return frozenServer != null && dispatcher == firstView;
    }

    // Server thread, as a player joins (PlayerList.placeNewPlayer): the player of this
    // game's own server, whose load the screen holds, freezes the world. A world already
    // frozen (a debug world, vanilla's own) is left as it is.
    public static void playerJoins(MinecraftServer server, ServerPlayer player) {
        if (!(server instanceof IntegratedServer integrated) || !server.isSingleplayerOwner(player.nameAndId())) {
            return;
        }
        WeakReference<IntegratedServer> opening = creating;
        boolean fresh = opening.refersTo(integrated);
        if (fresh) opening.clear();
        if (!SpectraSettings.WHOLE_WORLD_LOAD.on() || !RendererClient.hostCompositeActive()
            || server.tickRateManager().isFrozen()) {
            return;
        }
        if (fresh && !integrated.isPublished() && !FabricLoader.getInstance().isModLoaded("c2me")
            && server.overworld().getChunkSource().chunkMap.getDistanceManager() instanceof DistanceManagerAccessor manager) {
            firstView = manager.renderer$ticketDispatcher();
        }
        server.tickRateManager().setFrozen(true);
        frozenGameTime = server.overworld().getGameTime();
        frozenServer = server;
    }

    // The world goes on, on its server's thread. Any thread; a world the hold did not
    // freeze is left as it is.
    private static void thaw() {
        MinecraftServer server = frozenServer;
        if (server != null) {
            frozenServer = null;
            firstView = null;
            server.execute(() -> server.tickRateManager().setFrozen(false));
        }
    }

    // Whether the world has run its first ticks after the freeze: once `ready` (the
    // scene and the client's near chunks in), the freeze lifts, and the client's level
    // runs RUN_AHEAD_TICKS ticks, or RUN_AHEAD_NANOS pass. A world the hold did not
    // freeze has nothing to run ahead.
    private static boolean ranAhead(Minecraft client, boolean ready, long now) {
        if (!ready) {
            return false;
        }
        if (thawedAt == 0L) {
            if (frozenServer == null) {
                return true;
            }
            thaw();
            thawedAt = now;
        }
        ClientLevel level = client.level;
        if (level == null || now - thawedAt >= RUN_AHEAD_NANOS) {
            return true;
        }
        if (level.tickRateManager().isFrozen()) {
            return false;
        }
        if (runAheadFrom < 0L) {
            runAheadFrom = level.getGameTime();
        }
        return level.getGameTime() - runAheadFrom >= RUN_AHEAD_TICKS;
    }

    // Render thread: the hold ends where no traced frame will end it, once the world
    // is left (a disconnect mid-load) or vanilla draws it. Never throws.
    public static void release(Minecraft client) {
        // The level left behind is not kept.
        heldLevel = null;
        if (stage == Stage.IDLE) {
            thaw();
            frozenGameTime = -1L;
            return;
        }
        try {
            finish(client, "released");
        } catch (Throwable failure) {
            stage = Stage.IDLE;
        }
        FrozenFrame.release();
    }

    // Render thread, at each frame of the world: `levelLoading` while vanilla
    // waits for the player's section. Never throws.
    public static void hostFrame(Minecraft client, boolean levelLoading) {
        RegionRead.frame(client);
        try {
            if (stage == Stage.IDLE) {
                boolean loadingScreen = client.gui.screen() instanceof LevelLoadingScreen;
                ClientPacketListener connection = client.getConnection();
                if (!levelLoading && !loadingScreen) {
                    heldThisLoad = false;
                    heldLevel = null;
                    // A freeze no hold took up.
                    thaw();
                    if (connection != played.get()) {
                        played = new WeakReference<>(connection);
                    }
                    return;
                }
                boolean trip = connection != null && connection == played.get();
                // A remote server protects a player who joins or travels only until
                // the client's level is ready (ServerPlayer.isInvulnerableTo,
                // hasClientLoaded), which a hold would hold back: there worlds load
                // as vanilla's do. This game's own server holds its player safe
                // (ServerPlayerWorldLoaderMixin), but not once it is open to LAN,
                // where others play on meanwhile.
                if ((heldThisLoad && client.level == heldLevel) || !client.hasSingleplayerServer()
                    || openToLan(client) || !(trip || SpectraSettings.WHOLE_WORLD_LOAD.on())) {
                    thaw();
                    if (loadingScreen) {
                        FrozenFrame.renew();
                    }
                    return;
                }
                begin(client, trip);
            } else {
                FrozenFrame.renew();
            }
            long now = System.nanoTime();
            if (!travel && client.player != null) {
                LoadTimeline.clientRings(client.level, client.player.chunkPosition());
            }
            if (enterNow && warmFrames > 0) {
                finish(client, "entered early");
            } else if (now - startedAt >= HOLD_LIMIT_NANOS) {
                finish(client, "limit");
            } else if (stage == Stage.LOADING) {
                // Query this load before the first poll. An uninitialised or
                // previous load's result could otherwise skip LOADING entirely.
                compiling = RendererClient.prepareLoadingFrame(client);
                if (!compiling) {
                    LoadTimeline.mark(LoadTimeline.Step.TRACER);
                }
                if (travel) {
                    pollTrip(client, now);
                }
                if (stage == Stage.LOADING && now >= nextPollAt) {
                    nextPollAt = now + POLL_NANOS;
                    poll(client, now);
                }
            } else if (travel) {
                if (warmFrames >= TRAVEL_WARM_FRAMES) {
                    finish(client, "near");
                }
            } else {
                if (!sceneWhole && now >= nextPollAt) {
                    nextPollAt = now + POLL_NANOS;
                    poll(client, now);
                }
                boolean warmed = sceneWhole && warmFrames >= WARM_FRAMES && warmFrames - wholeFrame >= WHOLE_FRAMES;
                if (warmed) {
                    LoadTimeline.mark(LoadTimeline.Step.WARMED);
                }
                pollClient(client, now);
                boolean arrived = !awaitClient || clientChunks >= nearChunks;
                if (arrived) {
                    LoadTimeline.mark(LoadTimeline.Step.CLIENT);
                }
                boolean ranAhead = ranAhead(client, arrived && sceneWhole, now);
                if (warmed && (arrived ? ranAhead : now - lastProgressAt >= STALL_NANOS)) {
                    finish(client, "whole");
                }
            }
        } catch (Throwable failure) {
            LOGGER.warn("RADSER2_WORLD_LOADER failed, letting the player in", failure);
            finish(client, "failed");
        }
    }

    // Render thread, after the native submission and the host composite.
    public static void frameRendered(boolean submitted, boolean composited) {
        if (stage == Stage.WARMING && submitted && composited) {
            if (++warmFrames == 1 && !travel) {
                LoadTimeline.mark(LoadTimeline.Step.TRACED);
            }
        }
    }

    // Whether the loading screen is the loader's: while it holds, and from the start of a load
    // it will hold (Spectra draws the world, this game's own server not open to LAN, the whole
    // world loaded first). Otherwise it is vanilla's.
    public static boolean screenHeld(Minecraft client) {
        return holding() || (SpectraSettings.WHOLE_WORLD_LOAD.on() && RendererClient.hostCompositeActive()
            && client.hasSingleplayerServer() && !openToLan(client));
    }

    private static boolean openToLan(Minecraft client) {
        IntegratedServer server = client.getSingleplayerServer();
        return server != null && server.isPublished();
    }

    private static void begin(Minecraft client, boolean trip) {
        stage = Stage.LOADING;
        enterNow = false;
        heldThisLoad = true;
        heldLevel = client.level;
        travel = trip;
        ownColumnAt = 0L;
        startedAt = System.nanoTime();
        nextPollAt = startedAt;
        lastProgressAt = startedAt;
        lastProgress = -1;
        compiling = true;
        warmFrames = 0;
        sceneWhole = false;
        wholeFrame = 0;
        expectedChunks = 0;
        presentChunks = 0;
        clientChunks = 0;
        pendingSections = 0;
        shownProgress = 0.0f;
        thawedAt = 0L;
        runAheadFrom = -1L;
        RendererNative.setWorldLoading(true);
        if (!trip) {
            LoadTimeline.mark(LoadTimeline.Step.HOLD);
        }
    }

    private static void poll(Minecraft client, long now) {
        ClientLevel level = client.level;
        LocalPlayer player = client.player;
        if (level == null || player == null) {
            if (!compiling && now - lastProgressAt >= STALL_NANOS) {
                whole("no level");
            }
            return;
        }
        // Not the effective distance: until the server's first tick with the player
        // in, that is the server's own 10, and the scene would pass as whole within it.
        int radius = RegionRead.integratedViewRadius(client);
        ChunkPos center = player.chunkPosition();
        String dimension = RendererClient.dimensionName(level);
        int expected = viewColumns(center.x(), center.z(), radius);
        int present = Math.max(0, RendererNative.terrainColumnsHeld(dimension, center.x(), center.z(), radius));
        expectedChunks = expected;
        presentChunks = present;
        long[] counters = RendererNative.runtimeCounters();
        long[] reads = RendererNative.regionReadCounts();
        long pending = reads != null && reads.length > 0 ? reads[0] : 0;
        long progress = present;
        if (counters != null && counters.length >= RendererNative.COUNTER_COUNT) {
            pending += counters[RendererNative.COUNTER_SECTIONS_QUEUED_NOW]
                + counters[RendererNative.COUNTER_SECTIONS_MESHING_NOW]
                + counters[RendererNative.COUNTER_SECTIONS_AWAITING_BUILD_NOW]
                + counters[RendererNative.COUNTER_SECTIONS_BUILDING_NOW];
            // Not what is received: a stray block update every few seconds is no
            // progress for a load that has stopped.
            progress += counters[RendererNative.COUNTER_SECTIONS_MESHED]
                + counters[RendererNative.COUNTER_SECTIONS_BLAS_BUILT];
        }
        pendingSections = pending;
        // The path tracer's compile is progress too: cold, after a new driver or new
        // shaders, it can outlast the rest of the load.
        if (progress != lastProgress || compiling) {
            lastProgress = progress;
            lastProgressAt = now;
        }
        if (compiling) {
            return;
        }
        // A trip goes in long before the whole view is in, and this walks all of it.
        if (!travel && present >= expected && pending == 0
            && inScene(level, dimension, center, radius, expected)) {
            awaitClient = true;
            whole("whole");
        } else if (now - lastProgressAt >= STALL_NANOS) {
            awaitClient = false;
            whole("no progress");
        } else if (!travel && stage == Stage.LOADING && positionKnown) {
            awaitClient = true;
            trace();
        }
    }

    // Vanilla's wait for the player's section may end: LevelRenderer.render, in place
    // of the sections it would have compiled.
    public static boolean playerSectionReady(Minecraft client) {
        if (holding()) {
            return false;
        }
        ClientLevel level = client.level;
        LocalPlayer player = client.player;
        return !travel || level == null || player == null || hasGround(level, player.chunkPosition());
    }

    // Minecraft opens its screen with a frame of it at once (Minecraft.setScreenAndShow). On a
    // trip it goes unseen, and the window keeps the last frame, which the main target still
    // holds here: true if this is one. Once Spectra stops the trip is vanilla's.
    public static boolean tripOpens(Minecraft client, Screen screen) {
        ClientPacketListener connection = client.getConnection();
        if (!(screen instanceof LevelLoadingScreen) || connection == null || connection != played.get()
            || !client.hasSingleplayerServer() || !RendererClient.hostCompositeActive()) {
            return false;
        }
        FrozenFrame.freeze(client.gameRenderer.mainRenderTarget());
        return true;
    }

    // The player's position comes before the packet that starts vanilla's wait for their
    // section (LevelLoadTracker.loadingPacketsReceived; ServerPlayer.teleport,
    // PlayerList.sendLevelInfo). Before it they stand at the level's origin, whose
    // surroundings a dimension the scene held may hold.
    public static void playerPositionKnown(boolean known) {
        positionKnown = known;
    }

    private static void pollTrip(Minecraft client, long now) {
        ClientLevel level = client.level;
        LocalPlayer player = client.player;
        if (now - startedAt >= TRAVEL_SCREEN_NANOS) {
            FrozenFrame.release();
        }
        if (compiling || level == null || player == null || !positionKnown) {
            return;
        }
        ChunkPos center = player.chunkPosition();
        if (ownColumnAt == 0L && discInScene(level, center, 0)) {
            ownColumnAt = now;
        }
        if (ownColumnAt != 0L
            && (now - ownColumnAt >= TRAVEL_NEAR_WAIT_NANOS || discInScene(level, center, TRAVEL_NEAR_RADIUS))) {
            awaitClient = false;
            whole("near");
        }
    }

    private static boolean hasGround(ClientLevel level, ChunkPos center) {
        for (int x = -TRAVEL_GROUND_RADIUS; x <= TRAVEL_GROUND_RADIUS; x++) {
            for (int z = -TRAVEL_GROUND_RADIUS; z <= TRAVEL_GROUND_RADIUS; z++) {
                if (!level.getChunkSource().hasChunk(center.x() + x, center.z() + z)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Every section of the disc of columns around center is in the scene, or
    // settled as having nothing to show.
    public static boolean discInScene(ClientLevel level, ChunkPos center, int radius) {
        int[] counts = discCoverage(level, center, radius);
        return counts != null && counts.length >= 2 && counts[0] == 0 && counts[1] == 0;
    }

    // RendererNative.sectionCoverage of the disc.
    public static int[] discCoverage(ClientLevel level, ChunkPos center, int radius) {
        int minY = level.getMinSectionY();
        int sections = level.getSectionsCount();
        int[] cells = new int[(2 * radius + 1) * (2 * radius + 1) * sections * 3];
        int at = 0;
        for (int x = -radius; x <= radius; x++) {
            for (int z = -radius; z <= radius; z++) {
                if (x * x + z * z <= radius * radius) {
                    for (int y = minY; y < minY + sections; y++) {
                        cells[at++] = center.x() + x;
                        cells[at++] = y;
                        cells[at++] = center.z() + z;
                    }
                }
            }
        }
        return RendererNative.sectionCoverage(RendererClient.dimensionName(level), Arrays.copyOf(cells, at));
    }

    // The client's chunks whose content the first frames draw: an entity of up to two
    // blocks' size within 128 blocks times the entity distance scaling (Entity.shouldRender,
    // kept by the trace's extraction), every block entity but a beacon's beam within 64
    // (BlockEntityRenderer.getViewDistance). Farther chunks bring only bigger entities,
    // which the server sends within 10 chunks at most (EntityType.clientTrackingRange).
    private static int drawnReachChunks(Minecraft client) {
        double scale = Math.max(1.0, client.options.entityDistanceScaling().get());
        return (int) Math.ceil(128.0 * scale / 16.0);
    }

    // The client's chunks out to the simulation distance, where the world moves and the
    // player acts in it from their first tick, or to drawnReachChunks if that is farther,
    // within the view; counted as they arrive.
    private static void pollClient(Minecraft client, long now) {
        ClientLevel level = client.level;
        LocalPlayer player = client.player;
        if (level == null || player == null) {
            return;
        }
        int radius = Math.min(RegionRead.integratedViewRadius(client),
            Math.max(client.options.simulationDistance().get(), drawnReachChunks(client)));
        ChunkPos center = player.chunkPosition();
        int near = 0;
        int arrived = 0;
        for (int x = center.x() - radius; x <= center.x() + radius; x++) {
            for (int z = center.z() - radius; z <= center.z() + radius; z++) {
                if (ChunkTrackingView.isInViewDistance(center.x(), center.z(), radius, x, z)) {
                    near++;
                    if (level.getChunkSource().hasChunk(x, z)) {
                        arrived++;
                    }
                }
            }
        }
        nearChunks = near;
        if (arrived != clientChunks) {
            clientChunks = arrived;
            lastProgressAt = now;
        }
    }

    // Every section in range is in the scene, or settled as having nothing to show.
    // Sections over the memory budget wait on it, not on this.
    private static boolean inScene(ClientLevel level, String dimension, ChunkPos center, int radius, int columns) {
        int minY = level.getMinSectionY();
        int sections = level.getSectionsCount();
        int[] cells = new int[columns * sections * 3];
        int at = 0;
        for (int x = center.x() - radius; x <= center.x() + radius; x++) {
            for (int z = center.z() - radius; z <= center.z() + radius; z++) {
                if (ChunkTrackingView.isInViewDistance(center.x(), center.z(), radius, x, z)) {
                    for (int y = minY; y < minY + sections; y++) {
                        cells[at++] = x;
                        cells[at++] = y;
                        cells[at++] = z;
                    }
                }
            }
        }
        int[] counts = RendererNative.sectionCoverage(dimension, cells);
        return counts != null && counts.length >= 2 && counts[0] == 0 && counts[1] == 0;
    }

    // The columns of vanilla's view of (x, z) at radius.
    static int viewColumns(int centerX, int centerZ, int radius) {
        int columns = 0;
        for (int x = centerX - radius; x <= centerX + radius; x++) {
            for (int z = centerZ - radius; z <= centerZ + radius; z++) {
                if (ChunkTrackingView.isInViewDistance(centerX, centerZ, radius, x, z)) {
                    columns++;
                }
            }
        }
        return columns;
    }

    // The frames under the screen begin to trace; builds stay flat out.
    private static void trace() {
        if (!travel) {
            // A trip keeps the eye's adaptation, as a portal does.
            RendererNative.setWorldWarming(true);
        }
        warmFrames = 0;
        clientChunks = 0;
        nearChunks = Integer.MAX_VALUE;
        stage = Stage.WARMING;
    }

    // The scene holds the view (or the load stopped making progress): builds go back
    // to their pace in play, and the frames from here on count as after it.
    private static void whole(String reason) {
        long[] reads = RendererNative.regionReadCounts();
        LOGGER.info("RADSER2_WORLD_LOADER loaded chunks={}/{} pending={} millis={} reason={} read={}", presentChunks,
            expectedChunks, pendingSections, (System.nanoTime() - startedAt) / 1_000_000L, reason,
            Arrays.toString(reads));
        RendererNative.setWorldLoading(false);
        if (!travel) {
            LoadTimeline.mark(LoadTimeline.Step.SCENE);
        }
        lastProgressAt = System.nanoTime();
        if (stage == Stage.LOADING) {
            trace();
        }
        sceneWhole = true;
        wholeFrame = warmFrames;
    }

    private static void finish(Minecraft client, String reason) {
        thaw();
        // The game ticks the world ran under the screen: only those after its freeze lifted.
        MinecraftServer server = client.getSingleplayerServer();
        long ticks = server != null && frozenGameTime >= 0L ? server.overworld().getGameTime() - frozenGameTime : -1L;
        frozenGameTime = -1L;
        LOGGER.info("RADSER2_WORLD_LOADER entered millis={} warmFrames={} reason={} travel={} worldTicks={}",
            (System.nanoTime() - startedAt) / 1_000_000L, warmFrames, reason, travel, ticks);
        if (!travel) {
            LoadTimeline.entered(reason);
        }
        stage = Stage.IDLE;
        enterNow = false;
        try {
            RendererNative.setWorldLoading(false);
            RendererNative.setWorldWarming(false);
        } catch (Throwable ignored) { }
        // Vanilla would close the screen at a tick or two from here, with this frame
        // gone by and its own bar up meanwhile. This frame still goes behind the frozen one.
        if (travel && client.gui.screen() instanceof LevelLoadingScreen screen) {
            screen.onClose();
        }
    }

    // The server's own start, before there is a world to hold: the bar's first
    // tenth.
    public static float startingProgress(float serverProgress) {
        return 0.1f * Math.clamp(serverProgress, 0.0f, 1.0f);
    }

    // What the screen shows while the loader holds it, in 0..1 and in words.
    public static float progress() {
        float chunks = expectedChunks > 0 ? Math.min(1.0f, presentChunks / (float) expectedChunks) : 0.0f;
        float building = presentChunks > 0
            ? 1.0f - Math.min(1.0f, pendingSections / (presentChunks * 24.0f)) : 0.0f;
        float warmed = Math.min(1.0f, Math.min(warmFrames / (float) WARM_FRAMES, (warmFrames - wholeFrame) / (float) WHOLE_FRAMES));
        float now = stage == Stage.WARMING && sceneWhole
            ? 0.95f + 0.05f * warmed : 0.1f + 0.7f * chunks + 0.15f * building * chunks;
        shownProgress = Math.max(shownProgress, now);
        return shownProgress;
    }

    public static String status() {
        if (stage == Stage.LOADING && compiling) {
            return "Compiling shaders";
        }
        if (enterNow && warmFrames == 0) {
            return "Preparing the first frame";
        }
        if (stage == Stage.WARMING && sceneWhole) {
            return awaitClient && clientChunks < nearChunks && nearChunks != Integer.MAX_VALUE
                ? String.format("Joining the world: %,d of %,d chunks", clientChunks, nearChunks)
                : "Warming up";
        }
        if (expectedChunks > 0 && presentChunks < expectedChunks) {
            return String.format("Reading the world: %,d of %,d chunks", presentChunks, expectedChunks);
        }
        return pendingSections > 0
            ? String.format("Building the world: %,d sections to go", pendingSections)
            : "Building the world";
    }
}
