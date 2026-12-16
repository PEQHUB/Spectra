package renderer.client.bench;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.logging.LogUtils;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientChunkEvents;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Hud;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.client.input.KeyEvent;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.ParseBox;
import net.minecraft.commands.ParseContext;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.registries.Registries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.profiling.ProfilerFiller;
import net.minecraft.world.clock.ClockTimeMarkers;
import net.minecraft.world.clock.ServerClockManager;
import net.minecraft.world.clock.WorldClock;
import net.minecraft.world.clock.WorldClocks;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EntityTypes;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.Relative;
import net.minecraft.world.item.DyeColor;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.gamerules.GameRules;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import renderer.client.RendererClient;
import renderer.client.lifecycle.ClientChunkLifecycleBridge;
import renderer.client.lifecycle.LoadTimeline;
import renderer.client.lifecycle.WorldLoader;
import renderer.client.nativebridge.RendererNative;
import renderer.client.presentation.FlipGpuSurface;
import renderer.client.spectra.Spectra;
import renderer.client.spectra.SpectraSettings;

// Dev-only benchmark (GOAL.md G1 C2). -Dradser2.bench=<route> flies the route
// and writes <radser2.benchOut>/summary.json; -Dradser2.bench=pregen:<route>
// only walks the pregenerated legs until their chunks are loaded, then quits
// so the world saves. tools/bench.ps1 sets both properties.
public final class Bench implements RendererClient.FrameObserver {
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final int TICKS_PER_SECOND = 20;
    private static final int SETTLE_POLL_TICKS = 2;
    private static final int SCENE_SETTLE_TICKS = 40;
    private static final int SCREENSHOT_DELAY_TICKS = 10;
    // The still view a burst waits before its first frame, so the radiance
    // cache and Ray Reconstruction's history have warmed up however soon after
    // the teleport its waypoint settled.
    private static final int BURST_WARMUP_TICKS = 40;
    private static final int SCREENSHOT_TIMEOUT_TICKS = 100;
    private static final int PREGEN_HOP_BLOCKS = 64;
    private static final int PREGEN_STABLE_TICKS = 60;
    private static final int PREGEN_TIMEOUT_TICKS = 1200;
    private static final float CAVE_PITCH = 10.0f;
    private static final long QUIET_NANOS = 2_000_000_000L;
    private static final Executor COVERAGE = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "radser2-bench-coverage");
        thread.setDaemon(true);
        return thread;
    });
    private static final int CLOCK_TIMEOUT_TICKS = 100;
    private static final int WEATHER_TIMEOUT_TICKS = 300;
    private static final int COMMAND_SETTLE_TICKS = 20;
    private static final UUID MATERIAL_PIG = UUID.fromString("72506f72-4d61-7465-7269-616c00000001");
    private static final UUID MATERIAL_SHEEP = UUID.fromString("72506f72-4d61-7465-7269-616c00000002");

    private static volatile Bench active;
    // How long the game idles at the title screen, its own start's overlay gone,
    // before a load route opens its world as the Play button would.
    private static final long TITLE_IDLE_NANOS = 5_000_000_000L;

    private enum Phase { WAIT_FOR_WORLD, RUN, DONE }

    private final String route;
    private final boolean pregenerate;
    private final List<BenchRoute.Step> steps;
    private final Path outDir;
    private final BenchRecorder recorder = new BenchRecorder();
    private final JsonObject pregen = new JsonObject();

    private Phase phase = Phase.WAIT_FOR_WORLD;
    // The world a load route opens from the title screen (-Dradser2.benchOpen,
    // tools/bench.ps1), null where quick play opens it during the game's start;
    // since when the title screen has shown with no overlay, and whether it has.
    private final String openWorld = System.getProperty("radser2.benchOpen");
    private long titleIdleSince;
    private boolean opened;
    private final boolean create;
    private long seed;
    private long createStartedAt;
    private long screenReadyAt;
    private long screenPresentedAt;
    private long confirmedAt;
    private long playPresentedAt;
    // The CPU by thread group from the world's open to the player in
    // (load-cpu.csv): what the load's seconds go to.
    private BenchCpu loadCpu;
    private int stepIndex;
    private int stepTick;
    private long tick;
    private long quitTick = -1;

    // Where the player joined; pregeneration returns there before saving.
    private double startX;
    private double startY;
    private double startZ;
    private float startYaw;
    private float startPitch;

    // Route pose of the player. In a measured run it is where the current
    // move ends; the move starts at the from pose.
    private double x;
    private double y;
    private double z;
    private float yaw;
    private float pitch;

    // State of the current step.
    private double fromX;
    private double fromY;
    private double fromZ;
    private float fromYaw;
    private float fromPitch;
    private long moveStartNanos;
    // The current loop's start (loopStart), 0 before the first.
    private long loopNanos;
    private long moveNanos;
    private boolean diving;
    private int hop;
    private int hops;
    private int waitTicks;
    private int stableTicks;
    private int lastChunkCount;
    private boolean settled;
    private boolean timedOut;
    private long settleStartNanos;
    private long settledNanos;
    private long zeroSinceNanos;
    private int[] coverage;
    private CompletableFuture<int[]> coveragePoll;
    private long coveragePollNanos;
    private int checkedSections;
    private int screenshotTick;
    private CompletableFuture<String> screenshotResult;
    private final List<CompletableFuture<String>> burstFrames = new ArrayList<>();
    // A Toggle step's flashlight as the run found it, and the tick a Recover
    // step's turn ended (-1 before it has).
    private boolean toggleWasOn;
    private int recoverFrom = -1;
    private CompletableFuture<String> referenceShot;
    private int referenceTick;
    private int referenceFrames;
    private double[] referenceStatistics;
    private int referenceStatisticsTick;
    private String pendingScreenshot;
    private static final long[] HOP_SHOT_NANOS = {30_000_000L, 500_000_000L, 1_500_000_000L};
    private BenchTravel.Tracker hopTracker;
    private boolean hopPosed;
    private int hopShots;
    private static final int OUTPUT_MENU_TICKS = 20;
    private static final int OUTPUT_TIMEOUT_TICKS = 400;
    private boolean outputWanted;
    private int outputDoneTick;
    private volatile float heldWalkDistance = -1.0f;
    private final JsonArray travelHops = new JsonArray();
    private String hdrCaptureFile;
    private String hdrCapturePath;
    private double[] captureOutput;
    private boolean hdrCapturePending;
    private volatile boolean caveSearched;
    private final AtomicReference<BlockPos> cave = new AtomicReference<>();
    // The overworld clock's total ticks after the server moved it; -1 until
    // the server has run the move.
    private final AtomicLong clockTarget = new AtomicLong(-1L);
    private final AtomicBoolean sceneBuilt = new AtomicBoolean();
    private int sceneBuiltTick = -1;
    // The serve step's request (serve), null between requests: its
    // variants' names and directories, and the variant of each block.
    private JsonObject serveRequest;
    private String serveId;
    private ServeState serveState;
    private final List<String> serveNames = new ArrayList<>();
    private final List<String> serveDirectories = new ArrayList<>();
    private final List<Integer> serveOrder = new ArrayList<>();
    private double serveSeconds;
    private double serveWarmupSeconds;
    private int serveBlock;
    private long serveSinceNanos;
    private long serveIdleSinceNanos;

    private enum ServeState { WARM, SWITCH, SETTLE, MEASURE, CAPTURE }

    private Bench(String route, boolean pregenerate, Path outDir) {
        this.route = route;
        this.create = route.equals("create");
        this.pregenerate = pregenerate;
        this.steps = BenchRoute.named(route);
        this.outDir = outDir;
    }

    public static boolean requested() {
        return renderer.client.setup.Support.developmentBench();
    }

    public static void installIfRequested() {
        if (!requested()) {
            return;
        }
        String property = System.getProperty("radser2.bench");
        boolean pregenerate = property.startsWith("pregen:");
        String route = pregenerate ? property.substring("pregen:".length()) : property;
        String out = System.getProperty("radser2.benchOut", "");
        Path outDir = out.isBlank()
            ? Minecraft.getInstance().gameDirectory.toPath().resolve("bench")
            : Path.of(out);
        try {
            Files.createDirectories(outDir);
        } catch (IOException e) {
            throw new IllegalStateException("bench output directory " + outDir, e);
        }
        Bench bench = new Bench(route, pregenerate, outDir);
        active = bench;
        RendererClient.observer = bench;
        ClientTickEvents.END_CLIENT_TICK.register(bench::tick);
        ClientChunkEvents.CHUNK_LOAD.register((level, chunk) -> bench.recorder.chunkLoaded());
        LOGGER.info("RADSER2_BENCH installed route={} pregenerate={} out={}", route, pregenerate, outDir);
    }

    // Render thread, at the top of Minecraft's loop, where it reads the game
    // clock for the frame (RendererClient.frameStart): the camera's clock.
    @Override public void loopStart() {
        long now = System.nanoTime();
        this.loopNanos = now;
        this.recorder.phases().loopStart(now);
        BenchTravel.Tracker tracker = this.hopTracker;
        if (tracker != null) {
            tracker.poll(Minecraft.getInstance(), now);
        }
    }

    // Render thread, after each DXGI present: its number, 0 when skipped.
    @Override public void presented(long number) {
        this.recorder.phases().presented(number);
        if (number > 0 && this.create && this.playPresentedAt == 0) {
            Minecraft client = Minecraft.getInstance();
            if (this.screenReadyAt != 0 && this.screenPresentedAt == 0 && client.gui.overlay() == null
                && client.gui.screen() instanceof CreateWorldScreen) {
                this.screenPresentedAt = System.nanoTime();
            } else if (this.confirmedAt != 0 && this.worldReady(client)) {
                this.playPresentedAt = System.nanoTime();
            }
        }
    }

    // Render thread, once per world frame; see RendererClient.renderNativeFrame.
    @Override public void recordFrame(long beginNanos, long presentNanos, int disposition, long serial) {
        this.recorder.frame(beginNanos, presentNanos, disposition, serial);
    }

    // Render thread, once per loop: the profiler Minecraft built for this
    // frame, plus the bench's phase timer during a measured run.
    public static ProfilerFiller profiler(ProfilerFiller filler) {
        Bench bench = active;
        return bench == null || bench.pregenerate ? filler : ProfilerFiller.combine(filler, bench.recorder.phases());
    }

    // Render thread, every frame just before Minecraft sets up the camera. A
    // measured run puts the player at the route's pose for the frame's loop
    // start, where Minecraft reads its game clock, old pose included, so the
    // camera follows the frame clock rather than 20 Hz ticks and Minecraft's
    // millisecond partial tick.
    public static void poseCamera() {
        Bench bench = active;
        LocalPlayer player = Minecraft.getInstance().player;
        if (bench == null || bench.pregenerate || bench.create || bench.phase != Phase.RUN || player == null) {
            return;
        }
        double f = bench.moveNanos <= 0L
            ? 1.0
            : Math.clamp((double) ((bench.loopNanos != 0L ? bench.loopNanos : System.nanoTime())
                - bench.moveStartNanos) / bench.moveNanos, 0.0, 1.0);
        player.snapTo(
            bench.fromX + (bench.x - bench.fromX) * f,
            bench.fromY + (bench.y - bench.fromY) * f,
            bench.fromZ + (bench.z - bench.fromZ) * f,
            (float) (bench.fromYaw + (bench.yaw - bench.fromYaw) * f),
            (float) (bench.fromPitch + (bench.pitch - bench.fromPitch) * f));
        player.setDeltaMovement(Vec3.ZERO);
    }

    private void tick(Minecraft client) {
        tick++;
        try {
            switch (phase) {
                case WAIT_FOR_WORLD -> {
                    openFromTitle(client);
                    if (worldReady(client)) {
                        begin(client);
                    }
                }
                case RUN -> {
                    if (!create) keepFlying(client);
                    run(client);
                    if (tick % TICKS_PER_SECOND == 0) {
                        if (!pregenerate) {
                            recorder.sample(System.nanoTime());
                        }
                        writeProgress();
                    }
                }
                case DONE -> {
                }
            }
        } catch (Throwable t) {
            LOGGER.error("RADSER2_BENCH failed at step {}", stepIndex, t);
            phase = Phase.DONE;
            writeJson("error.json", errorJson(t));
            client.stop();
        }
    }

    // Start at the same point as the world list's Play or Create New World button.
    private void openFromTitle(Minecraft client) {
        // Catch-up ticks may share a frame. Render the setup screen first.
        if (create && screenReadyAt != 0 && loopNanos > screenReadyAt && confirmedAt == 0) {
            if (!(client.gui.screen() instanceof CreateWorldScreen screen)) {
                throw new IllegalStateException("Creation screen closed before the benchmark could confirm it");
            }
            var state = screen.getUiState();
            state.setName(openWorld);
            state.setSeed(Long.toString(seed));
            if (!openWorld.equals(state.getTargetFolder()) || state.getSettings().options().seed() != seed) {
                throw new IllegalStateException("World creation changed the bench folder or seed");
            }
            // Vanilla's confirmation key and Create button both call onCreate.
            // Its new-world flow does not pass through WorldOpenFlows.openWorld.
            LoadTimeline.open();
            confirmedAt = System.nanoTime();
            if (!screen.keyPressed(new KeyEvent(InputConstants.KEY_RETURN, InputConstants.KEYCODE_RETURN, 0, false))
                || client.gui.screen() == screen) {
                throw new IllegalStateException("World creation did not start");
            }
            return;
        }
        if (openWorld == null || openWorld.isBlank() || opened) {
            return;
        }
        if (!(client.gui.screen() instanceof TitleScreen) || client.gui.overlay() != null) {
            titleIdleSince = 0L;
            return;
        }
        long now = System.nanoTime();
        if (titleIdleSince == 0L) {
            titleIdleSince = now;
        } else if (now - titleIdleSince >= TITLE_IDLE_NANOS) {
            opened = true;
            loadCpu = new BenchCpu(now);
            loadCpu.enterLeg("load");
            if (create) {
                seed = Long.parseLong(System.getProperty("radser2.benchSeed"));
                LOGGER.info("RADSER2_BENCH creating {} with seed {}", openWorld, seed);
                createStartedAt = System.nanoTime();
                CreateWorldScreen.openFresh(client, client::stop);
                screenReadyAt = System.nanoTime();
                if (!(client.gui.screen() instanceof CreateWorldScreen)) {
                    throw new IllegalStateException("World creation screen did not open");
                }
                return;
            }
            LOGGER.info("RADSER2_BENCH opening {} from the title screen", openWorld);
            client.createWorldOpenFlows().openWorld(openWorld, () -> {
                LOGGER.error("RADSER2_BENCH could not open {}", openWorld);
                client.stop();
            });
        }
    }

    private boolean worldReady(Minecraft client) {
        if (create && (confirmedAt == 0 || client.gui.screen() != null || client.gui.overlay() != null)) {
            return false;
        }
        if (client.level == null || client.player == null || client.getSingleplayerServer() == null) {
            return false;
        }
        return RendererClient.vanillaReference()
            ? client.gui.screen() == null
            : RendererClient.hostCompositeActive() && !WorldLoader.holding() && recorder.submittedFrames() > 0;
    }

    private void begin(Minecraft client) {
        IntegratedServer server = client.getSingleplayerServer();
        if (create) {
            if (server.overworld().getSeed() != seed) {
                throw new IllegalStateException("Integrated server started with a different seed");
            }
        } else {
            server.execute(() -> prepareWorld(server, !pregenerate));
            setHudHidden(client, true);
        }
        x = startX = client.player.getX();
        y = startY = client.player.getY();
        z = startZ = client.player.getZ();
        yaw = startYaw = client.player.getYRot();
        pitch = startPitch = client.player.getXRot();
        if (loadCpu != null) {
            loadCpu.stop();
            writeText("load-cpu.csv", loadCpu.csv());
            writeJson("load-cpu.json", loadCpu.summary());
            loadCpu = null;
        }
        recorder.start(System.nanoTime());
        // Frames before the first route tick belong to the first leg.
        recorder.enterLeg(legOf(steps.getFirst()));
        phase = Phase.RUN;
        LOGGER.info("RADSER2_BENCH started at {} {} {}", x, y, z);
    }

    // Server thread: fixed noon, clear weather, no spawning or random ticks,
    // and flight, so every run sees the same world. A measured run flies as a
    // spectator: the camera passes through terrain into the cave, and the
    // server takes each position the client sends without collision checks.
    // Pregeneration flies in creative, so the world it saves stays creative.
    private static void prepareWorld(IntegratedServer server, boolean spectator) {
        ServerLevel level = server.overworld();
        GameRules rules = level.getGameRules();
        rules.set(GameRules.ADVANCE_TIME, false, server);
        rules.set(GameRules.ADVANCE_WEATHER, false, server);
        rules.set(GameRules.SPAWN_MOBS, false, server);
        rules.set(GameRules.SPAWN_MONSTERS, false, server);
        rules.set(GameRules.SPAWN_PATROLS, false, server);
        rules.set(GameRules.SPAWN_PHANTOMS, false, server);
        rules.set(GameRules.SPAWN_WANDERING_TRADERS, false, server);
        rules.set(GameRules.RANDOM_TICK_SPEED, 0, server);
        level.resetWeatherCycle();
        setClock(level, false);
        for (ServerPlayer player : server.getPlayerList().getPlayers()) {
            if (spectator) {
                player.setGameMode(GameType.SPECTATOR);
            } else {
                player.getAbilities().flying = true;
                player.onUpdateAbilities();
            }
        }
    }

    private static long setClock(ServerLevel level, boolean midnight) {
        Holder<WorldClock> clock =
            level.registryAccess().lookupOrThrow(Registries.WORLD_CLOCK).getOrThrow(WorldClocks.OVERWORLD);
        ServerClockManager clocks = level.clockManager();
        clocks.moveToTimeMarker(clock, midnight ? ClockTimeMarkers.MIDNIGHT : ClockTimeMarkers.NOON);
        clocks.setPaused(clock, true);
        return clocks.getInstance(clock).totalTicks();
    }

    private static long clientClockTicks(Minecraft client) {
        Holder<WorldClock> clock =
            client.level.registryAccess().lookupOrThrow(Registries.WORLD_CLOCK).getOrThrow(WorldClocks.OVERWORLD);
        return client.level.clockManager().getInstance(clock).totalTicks();
    }

    private void run(Minecraft client) {
        if (stepIndex >= steps.size()) {
            finish(client);
            return;
        }
        BenchRoute.Step step = steps.get(stepIndex);
        if (stepTick == 0) {
            recorder.enterLeg(legOf(step));
        }
        boolean done = switch (step) {
            case BenchRoute.Place place -> place(client, place);
            case BenchRoute.Fly fly -> fly(client, fly);
            case BenchRoute.FlyShots shots -> flyShots(client, shots);
            case BenchRoute.Turn turn -> turn(turn);
            case BenchRoute.Settle settle -> settle(client, settle);
            case BenchRoute.Clock clock -> clock(client, clock);
            case BenchRoute.Weather weather -> weather(client, weather);
            case BenchRoute.Command command -> command(client, command);
            case BenchRoute.Commands commands -> scene(client, () -> runCommands(client, commands.commands()));
            case BenchRoute.CommandShots shots -> commandShots(client, shots);
            case BenchRoute.Hop hop -> hop(client, hop);
            case BenchRoute.Output output -> output(client);
            case BenchRoute.Bob bob -> bob(client, bob);
            case BenchRoute.Crack crack -> crack(client, crack);
            case BenchRoute.Cave dive -> cave(client, dive);
            case BenchRoute.Glow glow -> glow(client, glow);
            case BenchRoute.Materials materials -> scene(client,
                () -> buildMaterials(client.getSingleplayerServer().overworld(), materials.x(), materials.y(), materials.z()));
            case BenchRoute.Relief relief -> scene(client,
                () -> buildRelief(client.getSingleplayerServer().overworld(), relief.x(), relief.y(), relief.z()));
            case BenchRoute.EntityMaterials materials -> entityMaterials(client, materials);
            case BenchRoute.Burst burst -> burst(client, burst);
            case BenchRoute.Pan pan -> pan(client, pan);
            case BenchRoute.Toggle toggle -> toggle(client, toggle);
            case BenchRoute.Recover recover -> recover(client, recover);
            case BenchRoute.Reference reference -> reference(client, reference);
            case BenchRoute.Serve serve -> serve(serve);
        };
        stepTick++;
        if (done) {
            stepIndex++;
            stepTick = 0;
        }
    }

    private static String legOf(BenchRoute.Step step) {
        return switch (step) {
            case BenchRoute.Place place -> place.leg();
            case BenchRoute.Fly fly -> fly.leg();
            case BenchRoute.FlyShots shots -> shots.leg();
            case BenchRoute.Turn turn -> turn.leg();
            case BenchRoute.Settle settle -> "spawn".equals(settle.waypoint()) ? "spawn" : "stop";
            case BenchRoute.Clock clock -> "stop";
            case BenchRoute.Weather weather -> "stop";
            case BenchRoute.Command command -> command.leg();
            case BenchRoute.Commands commands -> commands.leg();
            case BenchRoute.CommandShots shots -> "stop";
            case BenchRoute.Hop hop -> hop.leg();
            case BenchRoute.Output output -> output.leg();
            case BenchRoute.Bob bob -> bob.leg();
            case BenchRoute.Crack crack -> crack.leg();
            case BenchRoute.Cave dive -> dive.leg();
            case BenchRoute.Glow glow -> glow.leg();
            case BenchRoute.Materials materials -> materials.leg();
            case BenchRoute.Relief relief -> relief.leg();
            case BenchRoute.EntityMaterials materials -> materials.leg();
            case BenchRoute.Burst burst -> "stop";
            case BenchRoute.Pan pan -> "stop";
            case BenchRoute.Toggle toggle -> "stop";
            case BenchRoute.Recover recover -> "stop";
            case BenchRoute.Reference reference -> "stop";
            case BenchRoute.Serve serve -> "serve";
        };
    }

    private boolean place(Minecraft client, BenchRoute.Place place) {
        if (!pregenerate) {
            moveTo(place.x(), place.y(), place.z(), place.yaw(), place.pitch(), 0L);
            return true;
        }
        if (stepTick == 0) {
            x = place.x();
            y = place.y();
            z = place.z();
            yaw = place.yaw();
            pitch = place.pitch();
            teleport(client);
            resetWait();
            return false;
        }
        return chunksStable(client, "place-" + place.leg());
    }

    private boolean fly(Minecraft client, BenchRoute.Fly fly) {
        if (pregenerate) {
            return fly.pregenerate() ? pregenerateFly(client, fly) : true;
        }
        if (stepTick == 0) {
            moveTo(fly.x(), fly.y(), fly.z(), yaw, pitch, travelNanos(fly.x(), fly.y(), fly.z(), fly.blocksPerSecond()));
        }
        return moved();
    }

    private boolean flyShots(Minecraft client, BenchRoute.FlyShots shots) {
        if (pregenerate) {
            return pregenerateFly(client,
                new BenchRoute.Fly(shots.leg(), shots.x(), shots.y(), shots.z(), shots.blocksPerSecond(), true));
        }
        if (stepTick == 0) {
            burstFrames.clear();
            moveTo(shots.x(), shots.y(), shots.z(), yaw, pitch,
                travelNanos(shots.x(), shots.y(), shots.z(), shots.blocksPerSecond()));
        }
        if (!moved()) {
            if (stepTick % shots.everyTicks() == 0) {
                Path file = outDir.resolve(String.format("%s-%03d.png", shots.leg(), stepTick));
                try {
                    burstFrames.add(BenchScreenshot.capture(client.gameRenderer.mainRenderTarget(), file));
                } catch (Throwable failure) {
                    RendererClient.outputSkippedDraws++;
                }
            }
            return false;
        }
        return burstFrames.stream().allMatch(CompletableFuture::isDone);
    }

    private boolean pregenerateFly(Minecraft client, BenchRoute.Fly fly) {
        if (stepTick == 0) {
            fromX = x;
            fromY = y;
            fromZ = z;
            double distance = distance(fromX, fromY, fromZ, fly.x(), fly.y(), fly.z());
            hops = Math.max(1, (int) Math.ceil(distance / PREGEN_HOP_BLOCKS));
            hop = 0;
            resetWait();
        }
        if (waitTicks == 0) {
            hop++;
            double f = (double) hop / hops;
            x = fromX + (fly.x() - fromX) * f;
            y = fromY + (fly.y() - fromY) * f;
            z = fromZ + (fly.z() - fromZ) * f;
            teleport(client);
        }
        if (!chunksStable(client, "fly-" + fly.leg() + "-" + hop)) {
            return false;
        }
        resetWait();
        return hop >= hops;
    }

    private boolean turn(BenchRoute.Turn turn) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            moveTo(x, y, z, yaw + turn.degrees(), pitch, (long) (turn.seconds() * 1e9));
        }
        return moved();
    }

    // The selected scene, built on the server (pregeneration builds nothing),
    // then SCENE_SETTLE_TICKS for the client to receive and re-mesh the
    // sections it edited; the Settle after it waits for the rest.
    private boolean scene(Minecraft client, Runnable build) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            sceneBuilt.set(false);
            sceneBuiltTick = -1;
            IntegratedServer server = client.getSingleplayerServer();
            server.execute(() -> {
                build.run();
                sceneBuilt.set(true);
            });
            return false;
        }
        if (sceneBuiltTick < 0) {
            if (sceneBuilt.get()) {
                sceneBuiltTick = stepTick;
            }
            return false;
        }
        return stepTick - sceneBuiltTick >= SCENE_SETTLE_TICKS;
    }

    private boolean entityMaterials(Minecraft client, BenchRoute.EntityMaterials materials) {
        boolean built = scene(client, () -> {
            ServerLevel level = client.getSingleplayerServer().overworld();
            buildMaterials(level, materials.x(), materials.y(), materials.z());
            placeMaterialMob(level, EntityTypes.PIG.create(level, EntitySpawnReason.COMMAND), MATERIAL_PIG,
                materials.x() - 2.0, materials.y() + 1.0, materials.z() - 2.0, 140.0f);
            placeMaterialMob(level, EntityTypes.SHEEP.create(level, EntitySpawnReason.COMMAND), MATERIAL_SHEEP,
                materials.x() + 2.0, materials.y() + 1.0, materials.z() - 2.0, 220.0f);
        });
        if (!built || pregenerate) {
            return built;
        }
        int found = 0;
        for (Entity entity : client.level.entitiesForRendering()) {
            UUID id = entity.getUUID();
            if (id.equals(MATERIAL_PIG) || id.equals(MATERIAL_SHEEP)) {
                // The fixed age also fixes the pack's procedural idle pose.
                // Freeze is Minecraft's own /tick freeze, not a rendering
                // override: normal entity extraction and CEM remain active.
                entity.tickCount = 120;
                entity.setOnGround(true);
                entity.setDeltaMovement(Vec3.ZERO);
                found++;
            }
        }
        if (found < 2 && stepTick < CLOCK_TIMEOUT_TICKS) {
            return false;
        }
        if (found < 2) {
            LOGGER.warn("RADSER2_BENCH entity scene received {} of 2 animals", found);
        }
        client.level.tickRateManager().setFrozen(true);
        client.getSingleplayerServer().execute(() -> client.getSingleplayerServer().tickRateManager().setFrozen(true));
        return true;
    }

    private static void placeMaterialMob(ServerLevel level, Mob mob, UUID id,
        double x, double y, double z, float yaw) {
        if (mob == null) {
            return;
        }
        mob.setUUID(id);
        mob.setNoAi(true);
        mob.setNoGravity(true);
        mob.setPersistenceRequired();
        mob.absSnapTo(x, y, z, yaw, 0.0f);
        mob.setOnGround(true);
        mob.setYBodyRot(yaw);
        mob.yBodyRotO = yaw;
        mob.setYHeadRot(yaw);
        mob.yHeadRotO = yaw;
        mob.setDeltaMovement(Vec3.ZERO);
        level.addFreshEntity(mob);
    }

    // Ordinary Minecraft blocks in the copied bench save: their geometry,
    // UVs, connected textures and PBR maps all travel through the real seam.
    private static void buildMaterials(ServerLevel level, int x, int y, int z) {
        BlockState[] materials = {
            Blocks.STONE.defaultBlockState(), Blocks.BRICKS.defaultBlockState(),
            Blocks.OAK_PLANKS.defaultBlockState(), Blocks.IRON_BLOCK.defaultBlockState(),
            Blocks.GOLD_BLOCK.defaultBlockState(), Blocks.DIAMOND_BLOCK.defaultBlockState(),
            Blocks.OBSIDIAN.defaultBlockState(), Blocks.GLASS.defaultBlockState()
        };
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockPos.MutableBlockPos at = new BlockPos.MutableBlockPos();
        for (int dx = -16; dx <= 16; dx++) {
            for (int dz = -18; dz <= 12; dz++) {
                level.setBlock(at.set(x + dx, y, z + dz), stone, Block.UPDATE_CLIENTS);
                for (int dy = 1; dy <= 15; dy++) {
                    level.setBlock(at.set(x + dx, y + dy, z + dz), air, Block.UPDATE_CLIENTS);
                }
            }
        }
        for (int band = 0; band < materials.length; band++) {
            for (int dx = -12 + band * 3; dx < -9 + band * 3; dx++) {
                for (int dy = 1; dy <= 5; dy++) {
                    level.setBlock(at.set(x + dx, y + dy, z + 4), materials[band], Block.UPDATE_CLIENTS);
                }
                if (band < materials.length - 1) {
                    for (int dz = -1; dz <= 3; dz++) {
                        level.setBlock(at.set(x + dx, y, z + dz), materials[band], Block.UPDATE_CLIENTS);
                    }
                }
            }
        }
        for (int dx = -14; dx <= 14; dx++) {
            for (int dy = 1; dy <= 8; dy++) {
                Block checker = Blocks.CONCRETE.pick(((dx + dy) & 1) == 0 ? DyeColor.WHITE : DyeColor.BLACK);
                boolean luminous = Math.floorMod(dx, 8) == 4 && dy >= 4 && dy <= 7;
                level.setBlock(at.set(x + dx, y + dy, z - 14),
                    (luminous ? Blocks.GLOWSTONE : checker).defaultBlockState(), Block.UPDATE_CLIENTS);
            }
        }
        for (int dx = 8; dx <= 12; dx++) {
            for (int dy = 1; dy <= 6; dy++) {
                Block checker = Blocks.CONCRETE.pick(((dx + dy) & 1) == 0 ? DyeColor.WHITE : DyeColor.RED);
                level.setBlock(at.set(x + dx, y + dy, z + 9),
                    (dy == 6 ? Blocks.GLOWSTONE : checker).defaultBlockState(), Block.UPDATE_CLIENTS);
            }
        }
    }

    // The displacement gallery (BenchRoute.Relief): a stone platform 33 by 31
    // blocks, and on it, in bands of 5 blocks from the west, floor patches 13
    // deep and wall panels 4 tall, 15 blocks north of the patches' middle, of
    // blocks whose textures carry the finest relief: sand, dirt, stone,
    // cobblestone, stone bricks and bricks.
    private static void buildRelief(ServerLevel level, int x, int y, int z) {
        BlockState[] bands = {
            Blocks.SAND.defaultBlockState(), Blocks.DIRT.defaultBlockState(), Blocks.STONE.defaultBlockState(),
            Blocks.COBBLESTONE.defaultBlockState(), Blocks.STONE_BRICKS.defaultBlockState(),
            Blocks.BRICKS.defaultBlockState()
        };
        BlockState platform = Blocks.SMOOTH_STONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockPos.MutableBlockPos at = new BlockPos.MutableBlockPos();
        for (int dx = -16; dx <= 16; dx++) {
            for (int dz = -18; dz <= 12; dz++) {
                level.setBlock(at.set(x + dx, y, z + dz), platform, Block.UPDATE_CLIENTS);
                for (int dy = 1; dy <= 15; dy++) {
                    level.setBlock(at.set(x + dx, y + dy, z + dz), air, Block.UPDATE_CLIENTS);
                }
            }
        }
        for (int band = 0; band < bands.length; band++) {
            for (int dx = -15 + 5 * band; dx <= -11 + 5 * band; dx++) {
                for (int dz = -6; dz <= 6; dz++) {
                    // Sand and gravel fall unless something holds them.
                    level.setBlock(at.set(x + dx, y - 1, z + dz), platform, Block.UPDATE_CLIENTS);
                    level.setBlock(at.set(x + dx, y, z + dz), bands[band], Block.UPDATE_CLIENTS);
                }
                for (int dy = 1; dy <= 4; dy++) {
                    level.setBlock(at.set(x + dx, y + dy, z - 10), bands[band], Block.UPDATE_CLIENTS);
                }
            }
        }
    }

    // The glow gallery (BenchRoute.Glow), frozen like the material scene once
    // the client has it: flames, lava and the mobs hold still for the views.
    private boolean glow(Minecraft client, BenchRoute.Glow glow) {
        boolean built = scene(client,
            () -> buildGlow(client.getSingleplayerServer().overworld(), glow.x(), glow.y(), glow.z()));
        if (!built || pregenerate) {
            return built;
        }
        client.level.tickRateManager().setFrozen(true);
        client.getSingleplayerServer().execute(() -> client.getSingleplayerServer().tickRateManager().setFrozen(true));
        return true;
    }

    // The glow audit's gallery: a hall of polished deepslate 41 blocks
    // square under a roof, and in it one block of each kind that gives off
    // light or that Minecraft draws at full brightness
    // (Block.BLOCK_STATE_REGISTRY), in its brightest state, 2 blocks apart
    // in rows of 16, with the plants whose model elements glow
    // (cross_emissive); in front of them a row of the mobs Minecraft draws
    // lit or with glowing layers, a zombie among them on fire. Client
    // updates only, so nothing flows, burns out or drops before the freeze.
    private static void buildGlow(ServerLevel level, int x, int y, int z) {
        final int half = 20;
        final int height = 9;
        BlockState wall = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockPos.MutableBlockPos at = new BlockPos.MutableBlockPos();
        for (int dx = -half; dx <= half; dx++) {
            for (int dz = -half; dz <= half; dz++) {
                boolean rim = Math.abs(dx) == half || Math.abs(dz) == half;
                level.setBlock(at.set(x + dx, y - 1, z + dz), wall, Block.UPDATE_CLIENTS);
                level.setBlock(at.set(x + dx, y + height, z + dz), wall, Block.UPDATE_CLIENTS);
                for (int dy = 0; dy < height; dy++) {
                    level.setBlock(at.set(x + dx, y + dy, z + dz), rim ? wall : air, Block.UPDATE_CLIENTS);
                }
            }
        }
        // Of a block's equally bright states, a dry one: a waterlogged lit
        // candle or campfire is a state Minecraft never makes, water putting
        // it out; a sea pickle glows only in water and keeps it.
        Map<Block, BlockState> brightest = new LinkedHashMap<>();
        for (BlockState state : Block.BLOCK_STATE_REGISTRY) {
            if (state.getLightEmission() <= 0 && !state.emissiveRendering()) {
                continue;
            }
            BlockState kept = brightest.get(state.getBlock());
            if (kept == null || state.getLightEmission() > kept.getLightEmission()
                || (state.getLightEmission() == kept.getLightEmission()
                    && !kept.getFluidState().isEmpty() && state.getFluidState().isEmpty())) {
                brightest.put(state.getBlock(), state);
            }
        }
        brightest.putIfAbsent(Blocks.OPEN_EYEBLOSSOM, Blocks.OPEN_EYEBLOSSOM.defaultBlockState());
        brightest.putIfAbsent(Blocks.POTTED_OPEN_EYEBLOSSOM, Blocks.POTTED_OPEN_EYEBLOSSOM.defaultBlockState());
        int index = 0;
        for (BlockState state : brightest.values()) {
            level.setBlock(at.set(x - 15 + 2 * (index % 16), y, z - 13 + 2 * (index / 16)), state, Block.UPDATE_CLIENTS);
            index++;
        }
        EntityType<?>[] mobs = {
            EntityTypes.BLAZE, EntityTypes.MAGMA_CUBE, EntityTypes.GLOW_SQUID, EntityTypes.ALLAY, EntityTypes.VEX,
            EntityTypes.SPIDER, EntityTypes.CAVE_SPIDER, EntityTypes.ENDERMAN, EntityTypes.PHANTOM, EntityTypes.BREEZE,
            EntityTypes.CREAKING, EntityTypes.COPPER_GOLEM, EntityTypes.SULFUR_CUBE, EntityTypes.FROSTBITE,
            EntityTypes.ZOMBIE, EntityTypes.WARDEN
        };
        for (int i = 0; i < mobs.length; i++) {
            if (mobs[i].create(level, EntitySpawnReason.COMMAND) instanceof Mob mob) {
                if (mobs[i] == EntityTypes.ZOMBIE) {
                    mob.setRemainingFireTicks(Integer.MAX_VALUE / 2);
                }
                placeMaterialMob(level, mob, UUID.nameUUIDFromBytes(("radser2-glow-" + i).getBytes(StandardCharsets.UTF_8)),
                    x - 15.0 + 2.0 * i + 0.5, y, z + 8.5, 0.0f);
            }
        }
    }

    // Done once the client's clock shows the move, so the next screenshot has
    // the new sky. A move the client never sees is logged, not waited on.
    private boolean clock(Minecraft client, BenchRoute.Clock clock) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            clockTarget.set(-1L);
            IntegratedServer server = client.getSingleplayerServer();
            server.execute(() -> clockTarget.set(setClock(server.overworld(), clock.midnight())));
            return false;
        }
        long target = clockTarget.get();
        if (target >= 0 && clientClockTicks(client) == target) {
            return true;
        }
        if (stepTick >= CLOCK_TIMEOUT_TICKS) {
            LOGGER.warn("RADSER2_BENCH clock move to {} not seen by the client after {} ticks",
                clock.midnight() ? "midnight" : "noon", stepTick);
            return true;
        }
        return false;
    }

    // The weather holds for a million ticks either way; the cycle that would
    // end it stays off. Done once the client's rain and thunder levels, which
    // Minecraft moves a hundredth a tick, reach the weather's, or after
    // WEATHER_TIMEOUT_TICKS, logged.
    private boolean weather(Minecraft client, BenchRoute.Weather weather) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            IntegratedServer server = client.getSingleplayerServer();
            server.execute(() -> server.setWeatherParameters(
                weather.rain() ? 0 : 1_000_000, weather.rain() ? 1_000_000 : 0, weather.rain(), weather.thunder()));
            return false;
        }
        float rain = client.level.getRainLevel(1.0f);
        float thunder = client.level.getThunderLevel(1.0f);
        if (rain == (weather.rain() ? 1.0f : 0.0f) && thunder == (weather.thunder() ? 1.0f : 0.0f)) {
            return true;
        }
        if (stepTick >= WEATHER_TIMEOUT_TICKS) {
            LOGGER.warn("RADSER2_BENCH weather rain={} thunder={} not reached by the client after {} ticks: {} {}",
                weather.rain(), weather.thunder(), stepTick, rain, thunder);
            return true;
        }
        return false;
    }

    // A server command, run once as the server with its output suppressed;
    // done after COMMAND_SETTLE_TICKS, by which the client has its result.
    private boolean command(Minecraft client, BenchRoute.Command command) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            IntegratedServer server = client.getSingleplayerServer();
            server.execute(() -> server.getCommands().performPrefixedCommand(
                server.createCommandSourceStack().withSuppressedOutput(), command.command()));
            LOGGER.info("RADSER2_BENCH command {}", command.command());
            return false;
        }
        return stepTick >= COMMAND_SETTLE_TICKS;
    }

    private boolean hop(Minecraft client, BenchRoute.Hop hop) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            BenchTravel.Tracker tracker = new BenchTravel.Tracker(hop.leg(), client.level,
                new net.minecraft.world.level.ChunkPos(net.minecraft.util.Mth.floor(hop.x()) >> 4, net.minecraft.util.Mth.floor(hop.z()) >> 4));
            hopTracker = tracker;
            hopPosed = false;
            String command = "execute in " + hop.dimension() + " run tp @a " + hop.x() + " " + hop.y() + " " + hop.z();
            client.getSingleplayerServer().execute(() -> {
                tracker.commandRan(System.nanoTime());
                runCommands(client, List.of(command));
            });
            return false;
        }
        if (!hopPosed && hopTracker.switched()) {
            hopPosed = true;
            moveTo(hop.x(), hop.y(), hop.z(), 180.0f, 15.0f, 0L);
        }
        // What the player first sees of it, and what a little later: the first frame of
        // the world goes by before a tick does.
        long now = System.nanoTime();
        if (hopShots < HOP_SHOT_NANOS.length && hopTracker.enteredFor(HOP_SHOT_NANOS[hopShots], now)) {
            BenchScreenshot.capture(client.gameRenderer.mainRenderTarget(), outDir.resolve(hop.leg() + "-" + hopShots + ".png"));
            hopShots++;
        }
        if (!hopTracker.finished(now) || hopShots < HOP_SHOT_NANOS.length) {
            return false;
        }
        hopShots = 0;
        hopTracker.abandon();
        JsonObject record = hopTracker.json();
        travelHops.add(record);
        LOGGER.info("RADSER2_BENCH hop {}", record);
        hopTracker = null;
        return true;
    }

    // A second of Spectra's menu in this mode, the switch asked for in it, and a second of the
    // menu after it. The waypoints that follow record the mode each frame went out in.
    private boolean output(Minecraft client) {
        if (stepTick == 0) {
            setHudHidden(client, false);
            Spectra.open(null);
            outputDoneTick = -1;
        } else if (stepTick == OUTPUT_MENU_TICKS) {
            outputWanted = !SpectraSettings.hdrRequested();
            SpectraSettings.benchOutput(outputWanted);
        } else if (stepTick > OUTPUT_MENU_TICKS && outputDoneTick < 0) {
            String failure = RendererClient.hdrFailureReason();
            boolean active = !RendererClient.hdrReloadPending() && RendererClient.hdrOutputActive() == outputWanted;
            if (active || !failure.isEmpty() || stepTick >= OUTPUT_TIMEOUT_TICKS) {
                outputDoneTick = stepTick;
                LOGGER.info("RADSER2_BENCH output asked {} active {} after {} ticks failure '{}'",
                    outputWanted ? "hdr" : "sdr", RendererClient.hdrOutputActive() ? "hdr" : "sdr",
                    stepTick - OUTPUT_MENU_TICKS, failure);
            }
        } else if (outputDoneTick >= 0 && stepTick >= outputDoneTick + OUTPUT_MENU_TICKS) {
            client.gui.setScreen(null);
            return true;
        }
        return false;
    }

    private boolean bob(Minecraft client, BenchRoute.Bob bob) {
        setHudHidden(client, false);
        client.options.bobView().set(true);
        heldWalkDistance = bob.walkDistance();
        return true;
    }

    // Render thread, each frame once the camera is extracted, before it is sent and drawn: the
    // bob of a walk, which a route's pose has no speed to give. As in Player.aiStep, 0.1 at most.
    @Override public void holdBob(GameRenderer gameRenderer) {
        if (this.heldWalkDistance < 0.0f) {
            return;
        }
        var state = gameRenderer.gameRenderState().levelRenderState.cameraRenderState.entityRenderState;
        state.bob = 0.1f;
        state.backwardsInterpolatedWalkDistance = -this.heldWalkDistance;
    }

    private static boolean crack(Minecraft client, BenchRoute.Crack crack) {
        BlockPos at = new BlockPos(crack.x(), crack.y(), crack.z());
        client.level.destroyBlockProgress((int) at.asLong(), at, crack.progress());
        return true;
    }

    private static void runCommands(Minecraft client, List<String> commands) {
        IntegratedServer server = client.getSingleplayerServer();
        CommandSourceStack source = server.createCommandSourceStack().withSuppressedOutput();
        ParseBox parser = server.getCommands().parseBox();
        int failed = 0;
        for (String command : commands) {
            try {
                ParseBox.Result parsed = parser.parse(command, ParseContext.of(source));
                // Throws for a command that does not parse.
                parsed.unpack();
                // A run that throws reports itself failed to the source's callback.
                boolean[] runFailed = new boolean[1];
                Commands.performCommand(source.withCallback((success, result) -> runFailed[0] |= !success), parsed, command);
                if (runFailed[0]) {
                    throw new IllegalStateException("its run failed");
                }
            } catch (Exception failure) {
                failed++;
                LOGGER.warn("RADSER2_BENCH command failed: {}: {}", command, failure.getMessage());
            }
        }
        LOGGER.info("RADSER2_BENCH ran {} commands, {} failed", commands.size(), failed);
    }

    private boolean cave(Minecraft client, BenchRoute.Cave dive) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            caveSearched = false;
            cave.set(null);
            diving = false;
            IntegratedServer server = client.getSingleplayerServer();
            int cx = (int) Math.floor(x);
            int cz = (int) Math.floor(z);
            server.execute(() -> {
                cave.set(findCave(server.overworld(), cx, cz, dive.searchRadius()));
                caveSearched = true;
            });
            return false;
        }
        if (!diving) {
            if (!caveSearched) {
                return false;
            }
            BlockPos target = cave.get();
            if (target == null) {
                JsonObject missing = new JsonObject();
                missing.addProperty("name", "cave");
                missing.addProperty("skipped", "no air pocket within " + dive.searchRadius() + " blocks");
                recorder.waypoint(missing);
                LOGGER.warn("RADSER2_BENCH no cave near {} {}", x, z);
                return true;
            }
            // Hover half a block above the floor; the view levels out to
            // CAVE_PITCH on the way down.
            double toX = target.getX() + 0.5;
            double toY = target.getY() + 0.5;
            double toZ = target.getZ() + 0.5;
            moveTo(toX, toY, toZ, yaw, CAVE_PITCH, travelNanos(toX, toY, toZ, dive.blocksPerSecond()));
            diving = true;
        }
        return moved();
    }

    // Deterministic search for a 3x3x3 air pocket with a solid floor, at least
    // 12 blocks below the surface, in rings of growing radius.
    private static BlockPos findCave(ServerLevel level, int cx, int cz, int radius) {
        BlockPos.MutableBlockPos probe = new BlockPos.MutableBlockPos();
        for (int ring = 0; ring <= radius; ring += 4) {
            for (int dx = -ring; dx <= ring; dx += 4) {
                for (int dz = -ring; dz <= ring; dz += 4) {
                    if (Math.max(Math.abs(dx), Math.abs(dz)) != ring) {
                        continue;
                    }
                    int px = cx + dx;
                    int pz = cz + dz;
                    if (!level.hasChunkAt(probe.set(px, 0, pz))) {
                        continue;
                    }
                    int top = Math.min(level.getHeight(Heightmap.Types.WORLD_SURFACE, px, pz) - 12, 64);
                    for (int py = top; py > level.getMinY() + 4; py--) {
                        if (airPocket(level, probe, px, py, pz)) {
                            return new BlockPos(px, py, pz);
                        }
                    }
                }
            }
        }
        return null;
    }

    private static boolean airPocket(ServerLevel level, BlockPos.MutableBlockPos probe, int px, int py, int pz) {
        for (int dy = 0; dy < 3; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                for (int dz = -1; dz <= 1; dz++) {
                    if (!level.getBlockState(probe.set(px + dx, py + dy, pz + dz)).isAir()) {
                        return false;
                    }
                }
            }
        }
        return level.getBlockState(probe.set(px, py - 1, pz)).isSolidRender();
    }

    private boolean settle(Minecraft client, BenchRoute.Settle settle) {
        if (pregenerate) {
            if (stepTick == 0) {
                resetWait();
            }
            return chunksStable(client, "settle-" + settle.waypoint());
        }
        long now = System.nanoTime();
        if (stepTick == 0) {
            settleStartNanos = now;
            settled = false;
            timedOut = false;
            zeroSinceNanos = 0;
            coverage = null;
            coveragePoll = null;
            screenshotTick = -1;
            screenshotResult = new CompletableFuture<>();
            pendingScreenshot = null;
            hdrCaptureFile = null;
            hdrCapturePath = null;
            captureOutput = null;
            hdrCapturePending = false;
        }
        if (!settled && !timedOut) {
            // Settled once nothing is missing and no chunk has arrived for
            // QUIET_NANOS; the settle time is when that last zero streak began.
            // A poll's lookups run off the client thread and count from the
            // tick that listed the sections.
            if (coveragePoll == null) {
                if (stepTick % SETTLE_POLL_TICKS == 0) {
                    coveragePollNanos = now;
                    coveragePoll = coverage(client);
                }
            } else if (coveragePoll.isDone()) {
                coverage = coveragePoll.join();
                coveragePoll = null;
                if (coverage[0] != 0 || coverage[1] != 0 || coverage[2] != 0) {
                    zeroSinceNanos = 0;
                } else if (zeroSinceNanos == 0) {
                    zeroSinceNanos = coveragePollNanos;
                }
                if (zeroSinceNanos != 0 && now - recorder.lastChunkNanos() >= QUIET_NANOS) {
                    settled = true;
                    settledNanos = zeroSinceNanos;
                }
            }
            if (!settled && stepTick >= settle.timeoutTicks()) {
                timedOut = true;
            }
            if (settled || timedOut) {
                screenshotTick = stepTick + SCREENSHOT_DELAY_TICKS;
                if ("spawn".equals(settle.waypoint())) {
                    recorder.markLoaded(settledNanos, settled, loadedChunks(client));
                }
            }
            return false;
        }
        if (stepTick == screenshotTick) {
            // A capture reads the 4K frame back and copies it on the render
            // thread: its frames are the bench's, not the game's, and are
            // left out of the timings like the reference's.
            recorder.exclude(true);
            screenshot(client, settle.waypoint());
        }
        if (stepTick < screenshotTick || ((!screenshotResult.isDone() || hdrCapturePending) && stepTick < screenshotTick + SCREENSHOT_TIMEOUT_TICKS)) {
            return false;
        }
        recorder.exclude(false);
        recorder.waypoint(waypointJson(settle.waypoint(), now));
        return true;
    }

    // Shader swap requests from outside the game (tools/swap.py), served at
    // the pose the route left until <out>/swap/quit appears or none has come
    // for the step's idle seconds; <out>/swap/serving.json, with the game's
    // process id, says it serves. A request, <out>/swap/request.json:
    //   {"id": "...", "variants": {"<name>": "<directory of SPIR-V>", ...},
    //    "rounds": 4, "seconds": 2.0, "warmupSeconds": 1.0}
    // where "" names the build's shaders. Each variant is first built on a
    // thread of its own (RendererNative.warmShaderVariants), the driver
    // compiling them side by side; then each round measures every variant
    // for `seconds` after `warmupSeconds` on it, in A B then B A order so
    // that a drift in clocks falls on both, and <out>/swap/result-<id>.json
    // gives each variant's GPU times over its blocks and each block's. The
    // build's shaders come back after; rounds 0 instead switches to the
    // first variant and leaves it on, for a profiler.
    private boolean serve(BenchRoute.Serve serve) {
        long now = System.nanoTime();
        Path swap = outDir.resolve("swap");
        if (stepTick == 0) {
            try {
                Files.createDirectories(swap);
            } catch (IOException e) {
                throw new IllegalStateException("swap directory " + swap, e);
            }
            JsonObject serving = new JsonObject();
            serving.addProperty("pid", ProcessHandle.current().pid());
            writeJson("swap/serving.json", serving);
            serveIdleSinceNanos = now;
            serveRequest = null;
            LOGGER.info("RADSER2_BENCH serving shader swaps at {}", swap);
        }
        if (serveRequest == null) {
            if (Files.exists(swap.resolve("quit")) || now - serveIdleSinceNanos > (long) (serve.idleSeconds() * 1e9)) {
                return true;
            }
            Path request = swap.resolve("request.json");
            if (Files.exists(request)) {
                try {
                    String text = Files.readString(request, StandardCharsets.UTF_8);
                    Files.delete(request);
                    beginServe(JsonParser.parseString(text).getAsJsonObject());
                } catch (IOException | RuntimeException e) {
                    serveRequest = new JsonObject();
                    serveId = "unreadable-" + System.currentTimeMillis();
                    endServe("unreadable request: " + e);
                }
            }
            return false;
        }
        switch (serveState) {
            case WARM -> {
                String[] built = serveDirectories.stream().filter(directory -> !directory.isEmpty())
                    .distinct().toArray(String[]::new);
                if (RendererNative.warmShaderVariants(built) == 0) {
                    serveState = ServeState.SWITCH;
                }
            }
            case SWITCH -> {
                int variant = serveOrder.get(serveBlock);
                int used = RendererNative.useShaderVariant(serveDirectories.get(variant));
                if (used < 0) {
                    endServe("variant " + serveNames.get(variant) + " failed to build");
                } else if (used > 0 && serveSeconds <= 0.0) {
                    // A held request: its scene, and its capture once the
                    // picture has settled, else its result at once.
                    serveScene(serveRequest);
                    if (serveRequest.has("capture")) {
                        serveSinceNanos = now;
                        serveState = ServeState.CAPTURE;
                    } else {
                        serveHeld(now, null);
                    }
                } else if (used > 0) {
                    recorder.enterLeg("serve-settle");
                    serveSinceNanos = now;
                    serveState = ServeState.SETTLE;
                }
            }
            case SETTLE -> {
                if (now - serveSinceNanos >= (long) (serveWarmupSeconds * 1e9)) {
                    recorder.enterLeg(serveLeg(serveBlock));
                    serveSinceNanos = now;
                    serveState = ServeState.MEASURE;
                }
            }
            case CAPTURE -> {
                double settle = serveRequest.has("settleSeconds") ? serveRequest.get("settleSeconds").getAsDouble() : 3.0;
                if (now - serveSinceNanos >= (long) (settle * 1e9)) {
                    String name = "swap/" + serveRequest.get("capture").getAsString();
                    screenshot(Minecraft.getInstance(), name);
                    serveHeld(now, name);
                }
            }
            case MEASURE -> {
                if (now - serveSinceNanos >= (long) (serveSeconds * 1e9)) {
                    recorder.enterLeg("serve-switch");
                    serveBlock++;
                    if (serveBlock < serveOrder.size()) {
                        serveState = ServeState.SWITCH;
                    } else {
                        endServe(null);
                    }
                }
            }
        }
        return false;
    }

    // A held request's scene: "place" [x, y, z, yaw, pitch] moves the
    // camera, "command" runs a server command (a time of day), "set" applies
    // Spectra settings as tools/bench.ps1 -Set does, never saved. Its frames,
    // to the next request, are the leg serve-<id>.
    private void serveScene(JsonObject request) {
        recorder.enterLeg("serve-" + serveId);
        if (request.has("place")) {
            JsonArray at = request.getAsJsonArray("place");
            moveTo(at.get(0).getAsDouble(), at.get(1).getAsDouble(), at.get(2).getAsDouble(),
                at.get(3).getAsFloat(), at.get(4).getAsFloat(), 0L);
        }
        if (request.has("command")) {
            String command = request.get("command").getAsString();
            IntegratedServer server = Minecraft.getInstance().getSingleplayerServer();
            server.execute(() -> server.getCommands().performPrefixedCommand(
                server.createCommandSourceStack().withSuppressedOutput(), command));
        }
        if (request.has("set")) {
            SpectraSettings.benchSet(request.get("set").getAsString());
        }
    }

    // A held request's result: the variant held, the capture's name, and
    // Spectra Boost's counts (RendererNative.BOOST_*), whose difference from
    // the next request's is its leg's.
    private void serveHeld(long now, String capture) {
        JsonObject result = new JsonObject();
        result.addProperty("id", serveId);
        result.addProperty("holding", serveNames.get(serveOrder.get(serveBlock)));
        if (capture != null) {
            result.addProperty("capture", capture);
        }
        long[] boost = RendererNative.boostCounts();
        if (boost != null) {
            JsonArray counts = new JsonArray();
            for (long count : boost) {
                counts.add(count);
            }
            result.add("boost", counts);
        }
        writeJson("swap/result-" + serveId + ".json", result);
        serveRequest = null;
        serveIdleSinceNanos = now;
    }

    private void beginServe(JsonObject request) {
        serveRequest = request;
        serveId = request.has("id") ? request.get("id").getAsString() : String.valueOf(System.currentTimeMillis());
        serveNames.clear();
        serveDirectories.clear();
        serveOrder.clear();
        for (Map.Entry<String, JsonElement> variant : request.getAsJsonObject("variants").entrySet()) {
            serveNames.add(variant.getKey());
            serveDirectories.add(variant.getValue().getAsString());
        }
        if (serveNames.isEmpty()) {
            throw new IllegalArgumentException("no variants");
        }
        int rounds = request.has("rounds") ? request.get("rounds").getAsInt() : 4;
        serveSeconds = rounds <= 0 ? 0.0 : request.has("seconds") ? request.get("seconds").getAsDouble() : 2.0;
        serveWarmupSeconds = request.has("warmupSeconds") ? request.get("warmupSeconds").getAsDouble() : 1.0;
        if (rounds <= 0) {
            serveOrder.add(0);
        }
        for (int round = 0; round < rounds; round++) {
            for (int i = 0; i < serveNames.size(); i++) {
                serveOrder.add(round % 2 == 0 ? i : serveNames.size() - 1 - i);
            }
        }
        serveBlock = 0;
        serveState = ServeState.WARM;
        LOGGER.info("RADSER2_BENCH shader swap {}: {} over {} blocks", serveId, serveNames, serveOrder.size());
    }

    private String serveLeg(int block) {
        return "serve-" + serveId + "-" + block + "-" + serveNames.get(serveOrder.get(block));
    }

    // The request's result, or its error, and the build's shaders back.
    private void endServe(String error) {
        JsonObject result = new JsonObject();
        result.addProperty("id", serveId);
        result.add("request", serveRequest);
        if (error != null) {
            result.addProperty("error", error);
        } else {
            JsonObject variants = new JsonObject();
            for (int v = 0; v < serveNames.size(); v++) {
                List<String> legs = new ArrayList<>();
                for (int block = 0; block < serveOrder.size(); block++) {
                    if (serveOrder.get(block) == v) {
                        legs.add(serveLeg(block));
                    }
                }
                JsonObject variant = new JsonObject();
                variant.addProperty("directory", serveDirectories.get(v));
                variant.add("gpu", recorder.gpuOfLegs(legs));
                JsonArray blocks = new JsonArray();
                for (String leg : legs) {
                    blocks.add(recorder.gpuOfLegs(List.of(leg)));
                }
                variant.add("blocks", blocks);
                variants.add(serveNames.get(v), variant);
            }
            result.add("variants", variants);
        }
        writeJson("swap/result-" + serveId + ".json", result);
        RendererNative.useShaderVariant("");
        LOGGER.info("RADSER2_BENCH shader swap {} done{}", serveId, error == null ? "" : ": " + error);
        serveRequest = null;
        serveIdleSinceNanos = System.nanoTime();
    }

    // <waypoint>-burst-NN.png, one frame per tick after BURST_WARMUP_TICKS;
    // done once every frame is written or failed. The summary measures them
    // after the run.
    private boolean burst(Minecraft client, BenchRoute.Burst burst) {
        if (pregenerate) {
            return true;
        }
        int shown = stepTick - BURST_WARMUP_TICKS;
        if (shown < 0) {
            return false;
        }
        if (shown == 0) {
            burstFrames.clear();
            RendererNative.setExposureHold(true);
            RendererNative.setBurstAccumulation(true);
            // Each burst frame is read back and copied (see screenshot):
            // left out of the timings.
            recorder.exclude(true);
        }
        if (shown == burst.frames()) {
            RendererNative.setBurstAccumulation(false);
        }
        if (shown < burst.frames()) {
            Path file = outDir.resolve(String.format("%s-burst-%02d.png", burst.waypoint(), shown));
            try {
                burstFrames.add(BenchScreenshot.capture(client.gameRenderer.mainRenderTarget(), file));
            } catch (Throwable failure) {
                RendererClient.outputSkippedDraws++;
                burstFrames.add(CompletableFuture.completedFuture(null));
            }
            return false;
        }
        boolean written = burstFrames.stream().allMatch(CompletableFuture::isDone);
        if (!written && shown < burst.frames() + SCREENSHOT_TIMEOUT_TICKS) {
            return false;
        }
        recorder.exclude(false);
        recorder.burst(burst.waypoint(), burstFrames.stream()
            .map(frame -> frame.getNow(null))
            .filter(name -> name != null)
            .map(outDir::resolve)
            .toList());
        return true;
    }

    // The command goes to the server on the first tick; each tick's frame from
    // then on is read back and copied, left out of the timings as a pan's are.
    private boolean commandShots(Minecraft client, BenchRoute.CommandShots shots) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            burstFrames.clear();
            recorder.exclude(true);
            IntegratedServer server = client.getSingleplayerServer();
            server.execute(() -> server.getCommands().performPrefixedCommand(
                server.createCommandSourceStack().withSuppressedOutput(), shots.command()));
            LOGGER.info("RADSER2_BENCH command {}", shots.command());
        }
        if (stepTick < shots.frames()) {
            captureFrame(client, shots.waypoint(), "shot", stepTick);
            return false;
        }
        boolean written = burstFrames.stream().allMatch(CompletableFuture::isDone);
        if (!written && stepTick < shots.frames() + SCREENSHOT_TIMEOUT_TICKS) {
            return false;
        }
        recorder.exclude(false);
        return true;
    }

    // The turn starts with the first capture; each tick's frame is read back
    // and copied, left out of the timings as a burst's are.
    private boolean pan(Minecraft client, BenchRoute.Pan pan) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            burstFrames.clear();
            recorder.exclude(true);
            moveTo(x, y, z, yaw + pan.degrees(), pitch, pan.frames() * 50_000_000L);
        }
        if (stepTick < pan.frames()) {
            Path file = outDir.resolve(String.format("%s-pan-%02d.png", pan.waypoint(), stepTick));
            try {
                burstFrames.add(BenchScreenshot.capture(client.gameRenderer.mainRenderTarget(), file));
            } catch (Throwable failure) {
                RendererClient.outputSkippedDraws++;
                burstFrames.add(CompletableFuture.completedFuture(null));
            }
            return false;
        }
        boolean written = burstFrames.stream().allMatch(CompletableFuture::isDone);
        if (!written && stepTick < pan.frames() + SCREENSHOT_TIMEOUT_TICKS) {
            return false;
        }
        recorder.exclude(false);
        return true;
    }

    // Captures this tick's frame as <waypoint>-<kind>-NN.png into burstFrames.
    private void captureFrame(Minecraft client, String waypoint, String kind, int index) {
        Path file = outDir.resolve(String.format("%s-%s-%02d.png", waypoint, kind, index));
        try {
            burstFrames.add(BenchScreenshot.capture(client.gameRenderer.mainRenderTarget(), file));
        } catch (Throwable failure) {
            RendererClient.outputSkippedDraws++;
            burstFrames.add(CompletableFuture.completedFuture(null));
        }
    }

    // Once every captured frame is written or SCREENSHOT_TIMEOUT_TICKS have
    // passed since `last`, the response to a change `before` frames in; the
    // exposure hold is released.
    private boolean respond(String waypoint, int sinceLast, int before) {
        boolean written = burstFrames.stream().allMatch(CompletableFuture::isDone);
        if (!written && sinceLast < SCREENSHOT_TIMEOUT_TICKS) {
            return false;
        }
        RendererNative.setExposureHold(false);
        recorder.exclude(false);
        recorder.response(waypoint, burstFrames.stream()
            .map(frame -> frame.getNow(null))
            .filter(name -> name != null)
            .map(outDir::resolve)
            .toList(), before);
        return true;
    }

    // The flashlight off for BURST_WARMUP_TICKS at the still view, then
    // <waypoint>-toggle-NN.png a tick apart, switched on `before` frames in;
    // afterwards as the run found it. The exposure holds meanwhile, so the
    // frames show the light's own settling.
    private boolean toggle(Minecraft client, BenchRoute.Toggle toggle) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            toggleWasOn = SpectraSettings.FLASHLIGHT.on();
            SpectraSettings.set(SpectraSettings.FLASHLIGHT, 0);
        }
        int shown = stepTick - BURST_WARMUP_TICKS;
        if (shown < 0) {
            return false;
        }
        if (shown == 0) {
            burstFrames.clear();
            RendererNative.setExposureHold(true);
            recorder.exclude(true);
        }
        if (shown == toggle.before()) {
            SpectraSettings.set(SpectraSettings.FLASHLIGHT, 1);
        }
        int total = toggle.before() + toggle.after();
        if (shown < total) {
            captureFrame(client, toggle.waypoint(), "toggle", shown);
            return false;
        }
        if (!respond(toggle.waypoint(), shown - total, toggle.before())) {
            return false;
        }
        SpectraSettings.set(SpectraSettings.FLASHLIGHT, toggleWasOn ? 1 : 0);
        return true;
    }

    // The turn, then <waypoint>-recover-NN.png a tick apart from the tick
    // it ends, the exposure held from there.
    private boolean recover(Minecraft client, BenchRoute.Recover recover) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            recoverFrom = -1;
            moveTo(x, y, z, yaw + recover.degrees(), pitch, (long) (recover.seconds() * 1e9));
        }
        if (recoverFrom < 0) {
            if (!moved()) {
                return false;
            }
            recoverFrom = stepTick;
            burstFrames.clear();
            RendererNative.setExposureHold(true);
            recorder.exclude(true);
        }
        int shown = stepTick - recoverFrom;
        if (shown < recover.frames()) {
            captureFrame(client, recover.waypoint(), "recover", shown);
            return false;
        }
        return respond(recover.waypoint(), shown - recover.frames(), 0);
    }

    // The converged reference: once the renderer's mean holds the frames
    // asked for, or the timeout passes, <waypoint>-reference.png and the
    // burst's bias against it in radiance; then the reference and the
    // burst's exposure hold are released.
    private boolean reference(Minecraft client, BenchRoute.Reference reference) {
        if (pregenerate) {
            return true;
        }
        if (stepTick == 0) {
            referenceShot = null;
            referenceStatistics = null;
            referenceStatisticsTick = -1;
            recorder.exclude(true);
            RendererNative.setReferenceAccumulation(true);
            return false;
        }
        if (referenceShot == null) {
            referenceFrames = RendererNative.referenceFrames();
            if (referenceFrames < reference.frames() && stepTick < reference.timeoutTicks()) {
                return false;
            }
            Path file = outDir.resolve(reference.waypoint() + "-reference.png");
            try {
                referenceShot = BenchScreenshot.capture(client.gameRenderer.mainRenderTarget(), file);
            } catch (Throwable failure) {
                RendererClient.outputSkippedDraws++;
                referenceShot = CompletableFuture.completedFuture(null);
            }
            referenceTick = stepTick;
            return false;
        }
        if (!referenceShot.isDone() && stepTick < referenceTick + SCREENSHOT_TIMEOUT_TICKS) {
            return false;
        }
        if (referenceStatisticsTick < 0) {
            RendererNative.requestReferenceStatistics();
            referenceStatisticsTick = stepTick;
            return false;
        }
        if (referenceStatistics == null) {
            referenceStatistics = RendererNative.referenceStatistics();
            if (referenceStatistics == null && stepTick < referenceStatisticsTick + SCREENSHOT_TIMEOUT_TICKS) {
                return false;
            }
        }
        RendererNative.setReferenceAccumulation(false);
        RendererNative.setExposureHold(false);
        recorder.exclude(false);
        recorder.reference(reference.waypoint(), referenceFrames, referenceStatistics);
        return true;
    }

    private JsonObject waypointJson(String name, long now) {
        JsonObject waypoint = new JsonObject();
        waypoint.addProperty("name", name);
        waypoint.addProperty("atSeconds", BenchRecorder.round(recorder.seconds(now)));
        waypoint.addProperty("x", BenchRecorder.round(x));
        waypoint.addProperty("y", BenchRecorder.round(y));
        waypoint.addProperty("z", BenchRecorder.round(z));
        waypoint.addProperty("yaw", yaw);
        waypoint.addProperty("pitch", pitch);
        waypoint.addProperty("settled", settled);
        if (settled) {
            waypoint.addProperty("settleMillis", (settledNanos - settleStartNanos) / 1_000_000L);
        }
        waypoint.addProperty("chunks", loadedChunks(Minecraft.getInstance()));
        waypoint.addProperty("nonEmptySections", checkedSections);
        waypoint.addProperty("holesUnknown", coverage == null ? -1 : coverage[0]);
        waypoint.addProperty("holesPending", coverage == null ? -1 : coverage[1]);
        waypoint.addProperty("holesOverBudget", coverage == null ? -1 : coverage[2]);
        waypoint.addProperty("screenshot", screenshotResult.getNow(null));
        waypoint.addProperty("hdrCapture", hdrCaptureFile);
        if (captureOutput != null) addOutput(waypoint, captureOutput);
        long[] counters = BenchRecorder.counters();
        waypoint.addProperty("residentNow", counters[RendererNative.COUNTER_SECTIONS_RESIDENT_NOW]);
        waypoint.addProperty("vramBytes", counters[RendererNative.COUNTER_DEVICE_LOCAL_USAGE_BYTES]);
        return waypoint;
    }

    // Holes against the client chunk cache: every non-empty section the client
    // holds, as {unknown to native, received but not yet resident, held back
    // by the residency budget}. Settling waits on all three: a section held
    // back is as missing from the picture as one not yet received. The
    // client thread lists the sections; the native lookups, 2-7 ms per poll
    // with every section resident, run on COVERAGE.
    private CompletableFuture<int[]> coverage(Minecraft client) {
        ClientLevel level = client.level;
        int[] sectionXyz = ClientChunkLifecycleBridge.loadedSectionCells(level);
        checkedSections = sectionXyz.length / 3;
        String dimension = RendererClient.dimensionName(level);
        return CompletableFuture.supplyAsync(() -> {
            try {
                int[] result = RendererNative.sectionCoverage(dimension, sectionXyz);
                return result != null && result.length >= 3 ? result : new int[] {-1, -1, -1};
            } catch (Throwable t) {
                return new int[] {-1, -1, -1};
            }
        }, COVERAGE);
    }

    private void screenshot(Minecraft client, String waypoint) {
        if (RendererClient.hdrOutputActive()) {
            // Capture the completed main and its encoded ring slot in the
            // same frame as FlipGpuSurface submits PresentPS.
            pendingScreenshot = waypoint;
        } else {
            captureOutput = FlipGpuSurface.outputInfo().clone();
            screenshotPreview(client, waypoint + ".png");
        }
    }

    @Override public void capturePresentedFrame() {
        if (this.pendingScreenshot == null) return;
        String name = this.pendingScreenshot;
        this.pendingScreenshot = null;
        this.captureOutput = FlipGpuSurface.outputInfo().clone();
        try {
            this.hdrCapturePending = RendererNative.dxgiRequestCapture();
            if (this.hdrCapturePending) this.hdrCapturePath = this.outDir.resolve(name + ".dds").toAbsolutePath().toString();
            this.screenshotPreview(Minecraft.getInstance(), name + "-sdr-preview.png");
        } catch (Throwable failure) {
            RendererClient.outputSkippedDraws++;
            this.screenshotResult.complete(null);
        }
    }

    @Override public void finishPresentedCapture() {
        if (!this.hdrCapturePending) return;
        int result = RendererNative.dxgiWriteCapture(this.hdrCapturePath);
        if (result == 0) return; // only poll on frames with a pending capture
        this.hdrCapturePending = false;
        if (result == 1) this.hdrCaptureFile = Path.of(this.hdrCapturePath).getFileName().toString();
        else RendererClient.outputSkippedDraws++;
    }

    private void screenshotPreview(Minecraft client, String file) {
        CompletableFuture<String> result = screenshotResult;
        try {
            BenchScreenshot.capture(client.gameRenderer.mainRenderTarget(), outDir.resolve(file))
                .thenAccept(result::complete);
        } catch (Throwable failure) {
            RendererClient.outputSkippedDraws++;
            result.complete(null);
        }
    }

    private static void addOutput(JsonObject json, double[] output) {
        boolean hdr = output[0] == 1;
        json.addProperty("output", hdr ? "hdr10" : "sdr");
        json.addProperty("dxgiColorSpace", output[1] == 12 ? "RGB_FULL_G2084_NONE_P2020" : "RGB_FULL_G22_NONE_P709");
        json.addProperty("displayMaxLuminance", output[2]);
        json.addProperty("peak", output[3]); // dimensionless relative to paper white
        json.addProperty("paperWhite", 203);
        // DXGI hardware composition flags of the output (fullscreen 1, windowed 2,
        // cursor stretched 4), -1 unknown. Only runs in the owner's state count.
        json.addProperty("hwComposition", (int) output[4]);
        if (hdr) {
            json.addProperty("captureTransfer", "ST2084");
            json.addProperty("capturePrimaries", "BT.2020");
            json.addProperty("pngPreview", "sdr-clamped");
        }
    }

    // Pregeneration: the loaded chunk count has not changed for 3 s, which
    // means the server has generated and sent everything in view distance.
    private static int loadedChunks(Minecraft client) {
        return ClientChunkLifecycleBridge.forEachLoadedChunk(client.level, chunk -> { });
    }

    private boolean chunksStable(Minecraft client, String label) {
        int count = loadedChunks(client);
        waitTicks++;
        if (count == lastChunkCount && count > 0) {
            stableTicks++;
        } else {
            stableTicks = 0;
            lastChunkCount = count;
        }
        boolean stable = stableTicks >= PREGEN_STABLE_TICKS;
        if (stable || waitTicks >= PREGEN_TIMEOUT_TICKS) {
            JsonObject entry = new JsonObject();
            entry.addProperty("chunks", count);
            entry.addProperty("stable", stable);
            entry.addProperty("seconds", BenchRecorder.round(waitTicks / (double) TICKS_PER_SECOND));
            pregen.add(stepIndex + "-" + label, entry);
            return true;
        }
        return false;
    }

    private void resetWait() {
        waitTicks = 0;
        stableTicks = 0;
        lastChunkCount = -1;
    }

    // Measured runs: moves the route pose to the given one over nanos, from
    // now; 0 cuts to it. poseCamera places the player along the way.
    private void moveTo(double toX, double toY, double toZ, float toYaw, float toPitch, long nanos) {
        fromX = x;
        fromY = y;
        fromZ = z;
        fromYaw = yaw;
        fromPitch = pitch;
        x = toX;
        y = toY;
        z = toZ;
        yaw = toYaw;
        pitch = toPitch;
        moveStartNanos = System.nanoTime();
        moveNanos = nanos;
    }

    private long travelNanos(double toX, double toY, double toZ, double blocksPerSecond) {
        return (long) (distance(x, y, z, toX, toY, toZ) / blocksPerSecond * 1e9);
    }

    // The step that started the move ends on the first tick after it.
    private boolean moved() {
        return System.nanoTime() - moveStartNanos >= moveNanos;
    }

    private static double distance(double ax, double ay, double az, double bx, double by, double bz) {
        double dx = bx - ax;
        double dy = by - ay;
        double dz = bz - az;
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    // Pregeneration: the server moves the player and sends the client there.
    private void teleport(Minecraft client) {
        IntegratedServer server = client.getSingleplayerServer();
        if (server == null) {
            return;
        }
        double tx = x;
        double ty = y;
        double tz = z;
        float tYaw = yaw;
        float tPitch = pitch;
        server.execute(() -> {
            for (ServerPlayer player : server.getPlayerList().getPlayers()) {
                player.teleportTo(player.level(), tx, ty, tz, Set.<Relative>of(), tYaw, tPitch, false);
            }
        });
    }

    private void finish(Minecraft client) {
        if (pregenerate && quitTick < 0) {
            // Save the player where it joined, so a bench run starts with a
            // real join at the template spawn.
            x = startX;
            y = startY;
            z = startZ;
            yaw = startYaw;
            pitch = startPitch;
            teleport(client);
            quitTick = tick + TICKS_PER_SECOND;
            return;
        }
        if (tick < quitTick) {
            return;
        }
        phase = Phase.DONE;
        if (pregenerate) {
            pregen.addProperty("route", route);
            writeJson("pregen.json", pregen);
            LOGGER.info("RADSER2_BENCH pregeneration finished");
        } else {
            JsonObject summary = recorder.summary(runJson(client));
            summary.add("hops", travelHops);
            writeJson("summary.json", summary);
            writeJson("frames.json", recorder.phases().slowFrames());
            writeText("timeline.csv", recorder.phases().timelineCsv());
            writeText("gpu.csv", recorder.gpuCsv());
            writeText("cpu.csv", recorder.cpuCsv());
            writeText("display.csv", recorder.displayCsv());
            writeText("composite.csv", recorder.compositeCsv());
            writeText("draw.csv", recorder.drawCsv());
            writeText("pacer.csv", recorder.pacerCsv());
            LOGGER.info("RADSER2_BENCH finished: {}", outDir.resolve("summary.json"));
        }
        if (!create) setHudHidden(client, false);
        client.stop();
    }

    private JsonObject runJson(Minecraft client) {
        JsonObject run = new JsonObject();
        run.addProperty("route", route);
        if (create) {
            run.addProperty("seed", Long.toString(seed));
            run.addProperty("createSetupMillis", (screenReadyAt - createStartedAt) / 1_000_000L);
            // Only DXGI reports actual presents. Leave an unobserved frame absent.
            if (screenPresentedAt != 0) {
                run.addProperty("createScreenMillis", (screenPresentedAt - createStartedAt) / 1_000_000L);
            }
            if (playPresentedAt != 0) {
                run.addProperty("createPlayMillis", (playPresentedAt - confirmedAt) / 1_000_000L);
            }
        }
        addOutput(run, FlipGpuSurface.outputInfo());
        run.addProperty("outputSkippedDraws", RendererClient.outputSkippedDraws);
        run.addProperty("finishedAt", Instant.now().toString());
        run.addProperty("durationSeconds", BenchRecorder.round(recorder.seconds(System.nanoTime())));
        run.addProperty("outcome", "completed");
        run.addProperty("c2me", FabricLoader.getInstance().isModLoaded("c2me"));
        run.addProperty("renderDistance", client.options.renderDistance().get());
        run.addProperty("windowWidth", client.getWindow().getWidth());
        run.addProperty("windowHeight", client.getWindow().getHeight());
        run.add("settingsChanged", SpectraSettings.changedFromDefaults());
        return run;
    }

    private void writeProgress() {
        JsonObject progress = new JsonObject();
        progress.addProperty("atSeconds", BenchRecorder.round(recorder.seconds(System.nanoTime())));
        progress.addProperty("step", stepIndex);
        progress.addProperty("steps", steps.size());
        progress.addProperty("leg", recorder.currentLeg());
        progress.addProperty("submittedFrames", recorder.submittedFrames());
        progress.addProperty("chunksReceived", recorder.chunksReceived());
        writeJson("progress.json", progress);
    }

    private void writeJson(String name, JsonElement json) {
        writeText(name, GSON.toJson(json));
    }

    private void writeText(String name, String text) {
        Path target = outDir.resolve(name);
        Path temp = outDir.resolve(name + ".tmp");
        try {
            Files.writeString(temp, text, StandardCharsets.UTF_8);
            Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            LOGGER.warn("RADSER2_BENCH could not write {}", target, e);
        }
    }

    private JsonObject errorJson(Throwable t) {
        JsonObject error = new JsonObject();
        error.addProperty("step", stepIndex);
        error.addProperty("atSeconds", BenchRecorder.round(recorder.seconds(System.nanoTime())));
        error.addProperty("error", String.valueOf(t));
        return error;
    }

    // Vanilla turns creative flight off whenever the player touches the
    // ground (for example at join), and pregeneration teleports through the
    // air. A spectator always flies.
    private static void keepFlying(Minecraft client) {
        LocalPlayer player = client.player;
        if (player != null && player.getAbilities().mayfly && !player.getAbilities().flying) {
            player.getAbilities().flying = true;
            player.onUpdateAbilities();
        }
    }

    private static void setHudHidden(Minecraft client, boolean hidden) {
        Hud hud = client.gui.hud;
        if (hud.isHidden() != hidden) {
            hud.toggle();
        }
    }
}
