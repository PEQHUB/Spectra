package renderer.client.bench;

import java.util.ArrayList;
import java.util.List;

// Deterministic flight routes for the dev-only bench (GOAL.md G1 C2).
// Coordinates are absolute, so every run flies the same path over the same
// copy of the template world. Moves follow the frame clock, not ticks.
final class BenchRoute {
    private BenchRoute() {}

    sealed interface Step permits Place, Fly, FlyShots, Turn, Settle, Clock, Weather, Command, Commands, CommandShots, Hop, Output, Bob, Crack, Cave, Glow, Materials, Relief, EntityMaterials, Burst, Pan, Toggle, Recover, Reference, Serve {}

    // Teleports the player and sets the view.
    record Place(String leg, double x, double y, double z, float yaw, float pitch) implements Step {}

    // Flies in a straight line from the current position at a constant speed.
    // Pregeneration covers the leg only when pregenerate is true.
    record Fly(String leg, double x, double y, double z, double blocksPerSecond, boolean pregenerate)
        implements Step {}

    // Flies like Fly and captures a frame every so many ticks on the way: what the
    // terrain shows at speed, which a stop gives it time to fill in.
    record FlyShots(String leg, double x, double y, double z, double blocksPerSecond, int everyTicks)
        implements Step {}

    // Turns the view in place at a constant rate over the given time.
    record Turn(String leg, float degrees, double seconds) implements Step {}

    // Stops and waits until every non-empty section in the client chunk cache
    // is resident (or the timeout passes), then records the waypoint and takes
    // a screenshot.
    record Settle(String waypoint, int timeoutTicks) implements Step {}

    // Moves the overworld clock to midnight or back to noon. The clock stays
    // paused for the whole run.
    record Clock(boolean midnight) implements Step {}

    // Sets the weather, which holds for the rest of the run, and waits until
    // the client's rain and thunder levels reach it.
    record Weather(boolean rain, boolean thunder) implements Step {}

    // Runs a server command (without its slash) as the server itself, such as
    // a time the clock's markers do not name, then gives the client a second
    // to see it.
    record Command(String leg, String command) implements Step {}

    // Runs server commands in one server task, each logged if it fails, then gives
    // the client time to see them.
    record Commands(String leg, List<String> commands) implements Step {}

    // Runs a server command on its first tick and captures one frame a tick from
    // then on: what a change at once shows while the renderer catches up.
    record CommandShots(String waypoint, String command, int frames) implements Step {}

    // The server sends the player to another dimension; done when the scene is whole there
    // and the player in it (BenchTravel).
    record Hop(String leg, String dimension, double x, double y, double z) implements Step {}

    // The output mode changed to the other one as a player changes it: the HUD on, Spectra's menu
    // open through the switch.
    record Output(String leg) implements Step {}

    // Minecraft's view bob on and held where walking puts it at this walked distance, a negative
    // one none at all; the HUD on, and with it the selection outline.
    record Bob(String leg, float walkDistance) implements Step {}

    // A block breaking, as the client is told of another player's, from here on.
    record Crack(String leg, int x, int y, int z, int progress) implements Step {}

    // Dives from the current position into the nearest air pocket below it.
    record Cave(String leg, int searchRadius, double blocksPerSecond) implements Step {}

    // Builds the glow gallery on the server, its floor's middle at x, y, z
    // (Bench.buildGlow): every block that gives off light or that Minecraft
    // draws at full brightness, and the mobs it draws lit or with glowing
    // layers, in a roofed hall, then freezes the simulation.
    record Glow(String leg, int x, int y, int z) implements Step {}

    // Builds real block panels and floor strips for material comparisons, an
    // emissive checker behind the camera and a checker behind the glass.
    record Materials(String leg, int x, int y, int z) implements Step {}

    // Builds the displacement gallery: floor patches and wall panels of the
    // blocks whose height maps show it, in a row on a stone platform.
    record Relief(String leg, int x, int y, int z) implements Step {}

    // Adds two fixed-UUID, NoAI animals to the material scene and freezes
    // simulation after the client receives them, including CEM's age input.
    record EntityMaterials(String leg, int x, int y, int z) implements Step {}

    // Holds the view, warms up, then holds the exposure and captures one
    // frame per tick, from which the summary measures how much each pixel
    // changes while nothing moves: flicker.
    record Burst(String waypoint, int frames) implements Step {}

    // Turns the view in place by `degrees` over `frames` ticks and captures
    // one frame per tick: what the denoiser's history leaves while it moves.
    record Pan(String waypoint, float degrees, int frames) implements Step {}

    // Still holding the view and the exposure, has the renderer average its
    // trace over `frames` frames without Ray Reconstruction, the radiance
    // cache or reuse, captures that converged reference, and releases both;
    // the summary measures the burst's bias against it.
    record Reference(String waypoint, int frames, int timeoutTicks) implements Step {}

    // The flashlight switching on at a still view (BenchFlicker.response):
    // a frame a tick, `before` with it off and `after` from the switch on,
    // the setting as the run found it afterwards.
    record Toggle(String waypoint, int before, int after) implements Step {}

    // A turn of `degrees` over `seconds`, then the still view's first
    // `frames` frames, a tick apart: how soon the picture settles after the
    // motion (BenchFlicker.response).
    record Recover(String waypoint, float degrees, double seconds, int frames) implements Step {}

    // Shader swap requests served at the pose the route left (Bench.serve)
    // until one asks to quit or none has come for idleSeconds.
    record Serve(double idleSeconds) implements Step {}

    static List<Step> named(String name) {
        return switch (name) {
            case "standard" -> standard();
            case "water" -> water();
            case "stability" -> stability();
            case "flight-shots" -> flightShots();
            case "coverage" -> BenchCoverage.route();
            case "travel" -> BenchTravel.route();
            case "output" -> output();
            case "bob" -> bob();
            case "fog-portal" -> fogPortal();
            case "load-full" -> loadFull();
            case "load", "create" -> load();
            case "water-night" -> waterNight();
            case "water-edge" -> waterEdge();
            case "storm-scene" -> stormScene();
            case "storm-serve" -> stormServe();
            case "clouds-serve" -> cloudsServe();
            case "clouds" -> clouds();
            case "underground" -> underground();
            case "village" -> village();
            case "mall" -> mall();
            case "mall-reference" -> mallReference();
            case "mall-hold" -> mallHold();
            case "mall-serve" -> mallServe();
            case "storm" -> storm();
            case "rain-impact" -> rainImpact();
            case "materials" -> materials();
            case "relief" -> relief();
            case "relief-serve" -> reliefServe();
            case "materials-entity" -> entityMaterials();
            case "glow" -> glow();
            case "highlights" -> highlights();
            case "lake" -> lake();
            case "lake-hold" -> lakeHold();
            case "scene" -> scene();
            case "scene-hold" -> sceneHold();
            case "scene-serve" -> sceneServe();
            case "sky-jumps" -> skyJumps();
            case "bolt-check" -> boltCheck();
            default -> throw new IllegalArgumentException("unknown bench route: " + name);
        };
    }

    // Each output mode with what other routes leave out and a player sees: a hand, the HUD, the
    // menu over the world, then a trip. tools/bench.ps1 -Output says which mode it starts in.
    private static List<Step> output() {
        return List.of(
            new Settle("spawn", 100),
            new Commands("output", List.of("gamemode creative @a",
                "item replace entity @a weapon.mainhand with minecraft:diamond_sword[minecraft:enchantment_glint_override=true]")),
            new Output("switch"),
            new Settle("switched", 20),
            new Hop("trip-there", "minecraft:the_nether", 0.5, 70.0, 0.5),
            new Hop("trip-back", "minecraft:overworld", -48.5, 130.0, 30.5),
            new Settle("returned", 20),
            new Output("switch-back"),
            new Settle("switched-back", 20));
    }

    // What is drawn over the trace against what is traced, in Minecraft's view bob: the outline of
    // a block in the air, 3 blocks away, with the bob at its most to the side and then down.
    private static List<Step> bob() {
        return List.of(
            new Settle("spawn", 100),
            new Commands("bob", List.of("gamemode creative @a", "setblock -49 130 27 minecraft:stone")),
            new Place("bob", -48.5, 129.0, 30.5, 180.0f, 2.3f),
            new Bob("bob", 0.5f),
            new Settle("bob-side", 20),
            new Bob("bob", 0.0f),
            new Settle("bob-down", 20),
            new Bob("bob", -1.0f),
            new Settle("bob-none", 20));
    }

    // The owner's lake in their own world (tools/bench.ps1 -Template), where what the water
    // reflects meets the end of the loaded world, then a nether portal beside it in daylight, half
    // a second apart, for what its texture's animation does to it.
    private static List<Step> fogPortal() {
        return List.of(
            new Settle("spawn", 200),
            new Place("lake", -2135.7, 63.9, 719.3, -66.9f, 9.1f),
            new Turn("lake", 0.0f, 2.0),
            new Settle("lake", 40),
            new Commands("portal", List.of("fill -2140 64 718 -2140 68 721 minecraft:obsidian",
                "fill -2140 65 719 -2140 67 720 minecraft:nether_portal[axis=z]")),
            new Place("portal", -2137.0, 64.5, 719.5, 90.0f, 0.0f),
            new Turn("portal", 0.0f, 1.0),
            new Settle("portal", 20),
            new Turn("portal", 0.0f, 0.5),
            new Settle("portal-later", 20));
    }

    // Template spawn is (-32, 109, 48). About 10 s after the join: the
    // spawn's stop (up to 5 s; it loads in about 2), 300 blocks east along
    // z = 48 at 100 b/s over pregenerated terrain, a turn in place over 1 s,
    // a dive into the cave below the flight's end held 1 s, and 1 s at
    // midnight over it. Stops after the spawn wait at most 1 s.
    private static List<Step> standard() {
        final double z = 48.5;
        final double altitude = 160.0;
        final float east = -90.0f;
        final float down = 25.0f;
        final double speed = 100.0;
        return List.of(
            new Settle("spawn", 100),
            new Place("flight", 268.5, altitude, z, east, down),
            new Fly("flight", 568.5, altitude, z, speed, true),
            new Turn("turn", 360.0f, 1.0),
            new Cave("cave", 48, speed),
            new Settle("cave", 20),
            new Turn("cave", 0.0f, 1.0),
            new Place("night", 568.5, altitude, z, east, down),
            new Clock(true),
            new Settle("night", 20),
            new Turn("night", 0.0f, 1.0));
    }

    // How still views hold and how views settle (GOAL.md, temporal stability),
    // in the standard route's world: at noon over the end of its flight,
    // looking east down at the terrain, and over the lake east of the spawn
    // (the water route's surface view), each a burst of 32 frames; then a
    // 90-degree turn there and the 24 frames after it; then at midnight the
    // flashlight switching on over the lake's shallows by the hill (the
    // water-night route's view), 8 frames before and 24 after, and a burst.
    // About 40 s. The frames are left out of the timings.
    private static List<Step> stability() {
        final float east = -90.0f;
        final float west = 90.0f;
        return List.of(
            new Settle("spawn", 200),
            new Place("far", 568.5, 160.0, 48.5, east, 25.0f),
            new Settle("far", 200),
            new Burst("far", 32),
            new Place("lake", 100.5, 66.0, 95.5, west, 6.0f),
            new Settle("lake", 100),
            new Burst("lake", 32),
            new Recover("lake-turn", 90.0f, 1.0, 24),
            new Clock(true),
            new Place("night", 44.5, 68.0, 90.5, west, 52.0f),
            new Settle("night", 100),
            new Toggle("flashlight", 8, 24),
            new Burst("night", 32));
    }

    // Stays at the spawn until the whole render distance has arrived and is
    // resident, up to a minute, then holds the view for its frame times.
    // A world's load and its first seconds in play: the load's timeline (RADSER2_LOAD_TIMELINE) in the
    // owner's lake world, then the view held for 8 s, where what the load leaves behind would hitch.
    private static List<Step> load() {
        return List.of(new Settle("spawn", 60), new Turn("held", 0.0f, 8.0));
    }

    private static List<Step> loadFull() {
        return List.of(
            new Settle("spawn", 1200),
            new Turn("held", 0.0f, 5.0));
    }

    // The standard route's flight with a frame every quarter of a second.
    private static List<Step> flightShots() {
        return List.of(
            new Settle("spawn", 100),
            new Place("flight", 268.5, 160.0, 48.5, -90.0f, 25.0f),
            new FlyShots("flight", 568.5, 160.0, 48.5, 100.0, 5));
    }

    // Water (GOAL.md G6) at noon: the lake east of the spawn, 26 blocks deep
    // around (53, 95), its surface at y 63. Three views, each held for 1.5 s
    // for its own timings (about 100 frames, enough for their medians): from
    // 3 blocks over the water, looking west across 70 blocks of it to a hill;
    // from 11 blocks under it, looking west along its floor; and from 32
    // blocks over its south end, looking north down at it, the noon sun's
    // glint below.
    private static List<Step> water() {
        final float west = 90.0f;
        final float north = 180.0f;
        return List.of(
            new Settle("spawn", 200),
            new Place("surface", 100.5, 66.0, 95.5, west, 6.0f),
            new Settle("surface", 100),
            new Turn("surface", 0.0f, 1.5),
            new Place("underwater", 53.5, 52.0, 95.5, west, -10.0f),
            new Settle("underwater", 100),
            new Turn("underwater", 0.0f, 1.5),
            new Place("lake", 53.5, 95.0, 128.5, north, 50.0f),
            new Settle("lake", 100),
            new Turn("lake", 0.0f, 1.5));
    }

    // The same lake at midnight, for the camera's lights (a flashlight, a held
    // torch): from 5 blocks over its shallows by the hill, looking down at them,
    // and from the underwater view's place, a second each.
    private static List<Step> waterNight() {
        final float west = 90.0f;
        return List.of(
            new Settle("spawn", 100),
            new Clock(true),
            new Place("over", 44.5, 68.0, 90.5, west, 52.0f),
            new Settle("over", 60),
            new Turn("over", 0.0f, 1.0),
            new Place("under", 53.5, 52.0, 95.5, west, -10.0f),
            new Settle("under", 60),
            new Turn("under", 0.0f, 1.0));
    }

    // What the same lake's edge can be: a row of blocks at its surface, on a wall
    // of stone under them, from slabs and stairs that lie against the water to
    // what lets it through, with a full cube and grass among them. From under the
    // water, then over it, a second each.
    private static List<Step> waterEdge() {
        final String[] row = {"oak_slab[type=bottom]", "oak_slab[type=top]", "oak_stairs[facing=west]",
            "oak_stairs[facing=east]", "oak_stairs[facing=north]", "stone_brick_slab[type=bottom]", "stone",
            "grass_block", "dirt_path", "farmland", "oak_trapdoor", "cobblestone_wall", "oak_fence", "glass",
            "oak_leaves[persistent=true]", "snow[layers=4]"};
        final float west = 90.0f;
        final List<Step> steps = new java.util.ArrayList<>();
        steps.add(new Settle("spawn", 100));
        steps.add(new Command("build", "fill 46 40 88 46 61 103 minecraft:stone"));
        for (int i = 0; i < row.length; ++i) {
            steps.add(new Command("build", "setblock 46 62 " + (88 + i) + " minecraft:" + row[i]));
        }
        steps.add(new Place("under", 54.5, 58.0, 95.5, west, -20.0f));
        steps.add(new Settle("under", 60));
        steps.add(new Turn("under", 0.0f, 1.0));
        steps.add(new Place("over", 56.5, 66.0, 95.5, west, 20.0f));
        steps.add(new Settle("over", 60));
        steps.add(new Turn("over", 0.0f, 1.0));
        return steps;
    }

    // The owner's storm scene (results/scenes/storm-scene.json, 2026-10-10
    // 21:28), in a copy of their world: a thunderstorm at 08:00 over the
    // water at (3801, -809), looking south-west along it, the camera 1.6
    // blocks over the surface. The renderer closes the rain's deck and its
    // sky over about a minute, so the view holds 60 s before its stop and
    // screenshot, then 10 s more for its timings.
    private static List<Step> stormScene() {
        return List.of(
            new Settle("spawn", 200),
            new Command("storm", "time set 626000"),
            new Weather(true, true),
            new Place("storm", 3800.885, 62.938, -808.519, 144.91f, -1.45f),
            new Turn("storm", 0.0f, 60.0),
            new Settle("storm", 200),
            new Turn("storm-hold", 0.0f, 10.0));
    }

    // The owner's storm scene held for a shader swap session (Bench.java's
    // serve step), as storm-scene holds it: the deck and its sky close over
    // the first minute, then the session serves its requests.
    private static List<Step> stormServe() {
        return List.of(
            new Settle("spawn", 200),
            new Command("storm", "time set 626000"),
            new Weather(true, true),
            new Place("storm", 3800.885, 62.938, -808.519, 144.91f, -1.45f),
            new Turn("storm", 0.0f, 60.0),
            new Serve(900.0));
    }

    // The clouds (GOAL.md G6) at noon, the sun to the south: from 57 blocks
    // over the lake, clear of its hills, looking 35 degrees up, north at
    // their sunlit sides and south into the light through them; level at
    // 1.5 km, among the cumulus, looking east; and from 3.5 km, looking down
    // 30 degrees on their tops, north with the sun behind and east with it
    // to the side.
    // Each view turns 30 degrees over 6 s, so that a watcher sees the clouds
    // move against the turn; two first hold still for a half-second burst, from
    // which the summary measures how much the clouds flicker as they churn.
    private static List<Step> clouds() {
        final float south = 0.0f;
        final float east = -90.0f;
        final float north = 180.0f;
        return List.of(
            new Settle("spawn", 200),
            new Place("up-north", 53.5, 120.0, 95.5, north, -35.0f),
            new Settle("up-north", 60),
            new Burst("up-north", 10),
            new Turn("up-north", 30.0f, 6.0),
            new Place("up-south", 53.5, 120.0, 95.5, south, -35.0f),
            new Settle("up-south", 60),
            new Turn("up-south", 30.0f, 6.0),
            new Place("among", 100.5, 1563.0, 95.5, east, 0.0f),
            new Settle("among", 60),
            new Burst("among", 10),
            new Turn("among", 30.0f, 6.0),
            new Place("above", 100.5, 3563.0, 95.5, north, 30.0f),
            new Settle("above", 60),
            new Turn("above", 30.0f, 6.0),
            new Place("above-east", 100.5, 3563.0, 95.5, east, 30.0f),
            new Settle("above-east", 60),
            new Turn("above-east", 30.0f, 6.0));
    }

    // The clouds route's view from above, held for a session of the serve
    // step's requests (Bench.java), which move the camera, set the time of
    // day and Spectra's settings, swap shaders and capture.
    private static List<Step> cloudsServe() {
        return List.of(
            new Settle("spawn", 200),
            new Place("above", 100.5, 3563.0, 95.5, 180.0f, 30.0f),
            new Settle("above", 60),
            new Serve(900.0));
    }

    // Identical clear and wet views at fixed noon, plus a close burst of
    // real frames for tracking the flight, rebound and capillary rings.
    private static List<Step> rainImpact() {
        return List.of(
            new Settle("spawn", 200),
            new Place("bank-dry", 53.5, 118.0, 95.5, 165.0f, 4.0f),
            new Settle("bank-dry", 60),
            new Turn("bank-dry", 0.0f, 3.0),
            new Place("river-dry", 53.5, 64.8, 95.5, 165.0f, 25.0f),
            new Settle("river-dry", 60),
            new Turn("river-dry", 0.0f, 3.0),
            new Place("front", 53.5, 118.0, 95.5, 165.0f, 4.0f),
            new Weather(true, false),
            new Turn("front", 0.0f, 7.0),
            new Settle("front", 60),
            new Turn("closing", 0.0f, 18.0),
            new Settle("bank-rain", 60),
            new Turn("bank-rain", 0.0f, 3.0),
            new Place("river-rain", 53.5, 64.8, 95.5, 165.0f, 25.0f),
            new Settle("river-rain", 60),
            new Turn("river-rain", 0.0f, 3.0),
            new Place("impact", 53.5, 64.1, 95.5, 180.0f, 60.0f),
            new Settle("impact", 60),
            new Burst("impact", 10));
    }

    // Rain, then a thunderstorm (GOAL.md G6), at noon over the clouds route's
    // lake: from 3 blocks over the water, looking west across it at the hill,
    // its silhouette against the veiled sky; flying 150 blocks north over it,
    // the clouds' shadows moving over the veil; and looking 35 degrees up
    // into the rain's deck, a burst. Each weather holds the view 30 s first,
    // as the deck closes over 20 s.
    private static List<Step> storm() {
        final float west = 90.0f;
        final float north = 180.0f;
        return List.of(
            new Settle("spawn", 200),
            new Place("rain", 100.5, 66.0, 95.5, west, 6.0f),
            new Weather(true, false),
            new Turn("rain", 0.0f, 30.0),
            new Settle("rain", 100),
            new Turn("rain", 0.0f, 1.5),
            new Fly("rain-flight", 100.5, 66.0, -54.5, 10.0, false),
            new Place("rain-up", 53.5, 120.0, 95.5, north, -35.0f),
            new Settle("rain-up", 60),
            new Burst("rain-up", 10),
            new Weather(true, true),
            new Place("storm", 100.5, 66.0, 95.5, west, 6.0f),
            new Turn("storm", 0.0f, 30.0),
            new Settle("storm", 100),
            new Turn("storm", 0.0f, 1.5),
            new Fly("storm-flight", 100.5, 66.0, -54.5, 10.0, false),
            new Place("storm-up", 53.5, 120.0, 95.5, north, -35.0f),
            new Settle("storm-up", 60),
            new Burst("storm-up", 10));
    }

    // The owner's cavern (2026-10-06), whose frame time rose and fell in a
    // sawtooth: deep under (-127, -46, -408) in the world they played, copied
    // as the template "RADSER2 Underground" (bench.ps1 -Template). The view
    // they stood at, held still 3 s for its frame-to-frame times, then a
    // quarter turn over 6 s.
    private static List<Step> underground() {
        return List.of(
            new Settle("spawn", 200),
            new Place("cavern", -127.36, -46.38, -408.26, 221.13f, -15.83f),
            new Settle("cavern", 100),
            new Turn("cavern", 0.0f, 3.0),
            new Turn("cavern", 90.0f, 6.0));
    }

    // The owner's savanna village (2026-10-06), where the game was bound by
    // the CPU: around (-1848, -984) in the world they played, copied as the
    // template "RADSER2 Village". About 95 saved entities stand within six
    // chunks of it (chickens, armadillos, pigs, villagers, sheep, falling
    // blocks). The view from 35 blocks over its south-east corner, held still
    // 3 s for its frame-to-frame times, a quarter turn over 6 s;
    // then a flight over it, west to east at 10 blocks a second.
    private static List<Step> village() {
        return List.of(
            new Settle("spawn", 200),
            new Place("village", -1807.5, 100.0, -943.5, 135.0f, 31.0f),
            new Settle("village", 100),
            new Turn("village", 0.0f, 3.0),
            new Turn("village", 90.0f, 6.0),
            new Place("village-flight", -1928.5, 90.0, -984.5, -90.0f, 20.0f),
            new Settle("village-flight", 60),
            new Fly("village-flight", -1768.5, 90.0, -984.5, 10.0, true));
    }

    // The owner's glass mall (2026-10-07): the "FRUTIGER AERO MALL" map, a
    // 1.21.1 world opened once in this client, copied as the template
    // "RADSER2 Mall". Light blue stained glass in panes, railings and a
    // ceiling over the floors of a hall, with an aquarium's tropical fish,
    // armour stands, item frames and paintings. The view they chose, down
    // the hall at the bench's noon, held still: 2 s for the frame rate to
    // settle, then 3 s measured, under 10 s with the stops. The scene's cost
    // is the scene itself, so nothing moves.
    private static List<Step> mall() {
        return List.of(
            new Settle("spawn", 60),
            new Place("mall-settle", -37.0, -22.0, -116.42, -271.93f, 4.59f),
            new Settle("mall", 20),
            new Turn("mall-settle", 0.0f, 2.0),
            new Turn("mall", 0.0f, 3.0));
    }

    // The mall, then its ground truth: the frames Ray Reconstruction shows
    // and the trace averaged over 2,048 frames without it, the radiance
    // cache or reuse, against which the summary measures their bias. A
    // change to the transport is judged against this, not the last image.
    private static List<Step> mallReference() {
        return List.of(
            new Settle("spawn", 200),
            new Place("mall-settle", -37.0, -22.0, -116.42, -271.93f, 4.59f),
            new Settle("mall", 100),
            new Turn("mall-settle", 0.0f, 5.0),
            new Turn("mall", 0.0f, 3.0),
            new Burst("mall", 20),
            new Reference("mall", 2048, 2400));
    }

    // The mall's view held still for 15 minutes, for a profiler that starts
    // on a timer from outside the game (Nsight Graphics' GPU Trace).
    private static List<Step> mallHold() {
        return List.of(
            new Settle("spawn", 200),
            new Place("mall-settle", -37.0, -22.0, -116.42, -271.93f, 4.59f),
            new Settle("mall", 100),
            new Turn("mall", 0.0f, 900.0));
    }

    // The mall's view held for shader swap requests (tools/swap.py), each
    // A/B measured in the one session; 15 idle minutes end it.
    private static List<Step> mallServe() {
        return List.of(
            new Settle("spawn", 200),
            new Place("mall-settle", -37.0, -22.0, -116.42, -271.93f, 4.59f),
            new Settle("mall", 100),
            new Serve(900.0));
    }

    // Above the template spawn, so the scene's edited chunks are already
    // loaded. From left to right its 3-block bands are stone, bricks, oak,
    // iron, gold, diamond, obsidian and glass. Close views hold the rough and
    // shiny halves independently, with references; the glass sees a checker
    // through it. The far view is elevated to see over the rear reflector
    // and puts the 32x maps into their lower mips. Every view is held 4 s for
    // timings; setup, settle, readbacks and references remain separate legs.
    private static List<Step> materials() {
        return List.of(
            new Settle("spawn", 200),
            new Clock(false),
            new Weather(false, false),
            new Materials("materials-setup", -32, 150, 48),
            new Place("rough-close", -39.5, 152.0, 44.5, 0.0f, 0.0f),
            new Settle("rough-close", 100),
            new Turn("rough-close", 0.0f, 4.0),
            new Burst("rough-close", 20),
            new Reference("rough-close", 1024, 240),
            new Place("shiny-close", -29.0, 152.0, 43.0, 0.0f, 0.0f),
            new Settle("shiny-close", 100),
            new Turn("shiny-close", 0.0f, 4.0),
            new Burst("shiny-close", 20),
            new Reference("shiny-close", 1024, 240),
            new Place("glass-close", -24.0, 152.0, 44.0, -17.354f, 0.0f),
            new Settle("glass-close", 100),
            new Turn("glass-close", 0.0f, 4.0),
            new Place("materials-far", -31.5, 171.0, 1.5, 0.0f, 20.739f),
            new Settle("materials-far", 100),
            new Turn("materials-far", 0.0f, 4.0));
    }

    // The displacement gallery's views, in the morning's low sun. Its blocks, in
    // bands of 5 from the west: sand, dirt, stone, cobblestone, stone bricks and
    // bricks, each a floor patch and a wall panel (Bench.buildRelief), seen from
    // above and from near, in pairs, and from far away. Two views hold still
    // for a burst, which measures how much their pixels flicker.
    private static List<Step> relief() {
        final double x = -32.0;
        final double y = 150.0;
        final double z = 48.0;
        List<Step> steps = new ArrayList<>(List.of(
            new Settle("spawn", 200),
            new Clock(false),
            new Weather(false, false),
            new Command("relief-setup", "time set 625500"),
            new Relief("relief-setup", -32, 150, 48),
            new Place("relief-wide", x + 0.5, y + 9.0, z + 24.0, 180.0f, 28.0f),
            new Settle("relief-wide", 100),
            new Turn("relief-wide", 0.0f, 3.0)));
        final String[] pairs = {"sand-dirt", "stone-cobble", "bricks"};
        for (int pair = 0; pair < pairs.length; pair++) {
            final double centre = x - 10.0 + 10.0 * pair;
            final String near = "relief-near-" + pairs[pair];
            steps.add(new Place(near, centre, y + 1.8, z + 8.5, 180.0f, 35.0f));
            steps.add(new Settle(near, 100));
            steps.add(new Turn(near, 0.0f, 3.0));
            if (pair == 0) {
                steps.add(new Burst(near, 20));
            }
            final String close = "relief-close-" + pairs[pair];
            steps.add(new Place(close, centre, y + 1.2, z + 7.5, 180.0f, 50.0f));
            steps.add(new Settle(close, 100));
            steps.add(new Turn(close, 0.0f, 3.0));
            final String wall = "relief-wall-" + pairs[pair];
            steps.add(new Place(wall, centre, y + 1.4, z - 6.5, 180.0f, 0.0f));
            steps.add(new Settle(wall, 100));
            steps.add(new Turn(wall, 0.0f, 3.0));
        }
        steps.add(new Place("relief-far", x + 0.5, y + 9.0, z + 60.0, 180.0f, 12.0f));
        steps.add(new Settle("relief-far", 100));
        steps.add(new Turn("relief-far", 0.0f, 3.0));
        steps.add(new Burst("relief-far", 20));
        return steps;
    }

    // The displacement gallery (relief()) at noon, held for a session of the
    // serve step's requests (tools/swap.py) over the stone and cobblestone
    // bands: one launch shows and times each mode at the same views.
    private static List<Step> reliefServe() {
        return List.of(
            new Settle("spawn", 200),
            new Clock(false),
            new Weather(false, false),
            new Command("relief-setup", "time set 625500"),
            new Relief("relief-setup", -32, 150, 48),
            new Place("relief-near-stone-cobble", -32.0, 151.8, 56.5, 180.0f, 35.0f),
            new Settle("relief-near-stone-cobble", 100),
            new Serve(900.0));
    }

    // Independent of materials(), so its baseline poses remain unchanged.
    // Patrix's pig skin and sheep fleece both contain authored normal maps;
    // each stationary animal gets a close view, timings and a reference.
    private static List<Step> entityMaterials() {
        return List.of(
            new Settle("spawn", 200),
            new Clock(false),
            new Weather(false, false),
            new EntityMaterials("entity-setup", -32, 150, 48),
            new Place("pig-close", -34.5, 151.0, 43.0, -9.462f, 13.494f),
            new Settle("pig-close", 100),
            new Turn("pig-close", 0.0f, 4.0),
            new Burst("pig-close", 20),
            new Reference("pig-close", 1024, 240),
            new Place("sheep-close", -29.5, 151.0, 43.0, 9.462f, 13.494f),
            new Settle("sheep-close", 100),
            new Turn("sheep-close", 0.0f, 4.0),
            new Burst("sheep-close", 20),
            new Reference("sheep-close", 1024, 240));
    }

    // The glow audit's gallery (Bench.buildGlow) above the template spawn,
    // at midnight under its roof, the simulation frozen: the hall from its
    // south end, the blocks' rows from above with a held burst for flicker,
    // and the mobs. About 40 s after the join.
    private static List<Step> glow() {
        return List.of(
            new Settle("spawn", 200),
            new Clock(true),
            new Glow("glow-setup", -32, 150, 48),
            new Place("glow-hall", -31.5, 156.0, 65.5, 180.0f, 30.0f),
            new Settle("glow-hall", 100),
            new Turn("glow-hall", 0.0f, 2.0),
            new Place("glow-blocks", -31.5, 153.0, 50.5, 180.0f, 50.0f),
            new Settle("glow-blocks", 100),
            new Turn("glow-blocks", 0.0f, 2.0),
            new Place("glow-mobs", -31.5, 152.0, 63.5, 180.0f, 5.0f),
            new Settle("glow-mobs", 100),
            new Turn("glow-mobs", 0.0f, 2.0));
    }

    // The owner's lake, 11-27 ("I want to hit 90 FPS in this scene at minimum", every frame): a copy
    // of their world 'RADSER2 Clear Scene' (bench.ps1 -Template) at its own clock (75150 ticks, 09:09),
    // clear, from the sand stairs on its shore across the water at the cumulus over it. Held 5 s for
    // its frame times, a full turn over 6 s, then 60 blocks out over the water along the view at 10
    // blocks a second and the turn back: every frame's cost while the view changes.
    private static List<Step> lake() {
        final double x = 4273.06;
        final double z = 1152.16;
        final float yaw = 157.33f;
        return List.of(
            new Settle("spawn", 200),
            new Command("lake", "time set 75150"),
            new Place("lake", x, 69.0, z, yaw, 3.72f),
            new Settle("lake", 200),
            new Turn("lake-settle", 0.0f, 2.0),
            new Turn("lake", 0.0f, 5.0),
            new Turn("lake-turn", 360.0f, 6.0),
            new Fly("lake-flight", x - 23.1, 70.0, z - 55.4, 10.0, false),
            new Turn("lake-back", 180.0f, 3.0));
    }

    // Changes of the sky at once at the lake (the lake's world), each captured tick by tick (11-30,
    // before the release: the sky cube and the maps cut from it are redrawn by parts, which such a
    // change would show in stripes): two lightning bolts across the water on a clear midnight, a /time
    // add that moves the moon 6 degrees, then two bolts in a thunderstorm.
    private static List<Step> skyJumps() {
        final String bolt = "summon minecraft:lightning_bolt 4227 63 1041";
        return List.of(
            new Settle("spawn", 200),
            new Command("sky-jumps", "time set 90000"),
            new Place("sky-jumps", 4273.06, 69.0, 1152.16, 157.33f, -12.0f),
            new Settle("night", 200),
            new Turn("night", 0.0f, 3.0),
            new CommandShots("bolt-clear-a", bolt, 16),
            new Turn("night", 0.0f, 1.0),
            new CommandShots("bolt-clear-b", bolt, 16),
            new Turn("night", 0.0f, 1.0),
            new CommandShots("time-add", "time add 400", 12),
            new Weather(true, true),
            new Settle("storm", 100),
            new Turn("storm", 0.0f, 3.0),
            new CommandShots("bolt-storm-a", bolt, 16),
            new Turn("storm", 0.0f, 1.0),
            new CommandShots("bolt-storm-b", bolt, 16));
    }

    // The lightning's light, shadows and reflections (11-30, in the lake's world): on a stone floor
    // high over the lake, three posts and a pane of glass, with a bolt striking beside the floor,
    // which casts the posts' shadows across it and shows through the pane; then a bolt close by in
    // a thunderstorm, seen looking up into the clouds over it.
    private static List<Step> boltCheck() {
        return List.of(
            new Settle("spawn", 200),
            new Command("bolt-check", "time set 90000"),
            new Command("bolt-check", "fill 4262 200 1130 4298 200 1170 minecraft:smooth_stone"),
            new Command("bolt-check", "fill 4274 201 1150 4274 204 1150 minecraft:oak_log"),
            new Command("bolt-check", "fill 4283 201 1146 4283 205 1146 minecraft:oak_log"),
            new Command("bolt-check", "fill 4287 201 1157 4287 203 1157 minecraft:oak_log"),
            new Command("bolt-check", "fill 4294 201 1150 4298 207 1150 minecraft:glass"),
            new Place("bolt-check", 4278.5, 209.0, 1172.5, 180.0f, 24.0f),
            new Settle("near", 200),
            new Turn("near", 0.0f, 2.0),
            new CommandShots("bolt-near", "summon minecraft:lightning_bolt 4304 201 1145", 14),
            new Turn("near", 0.0f, 1.0),
            // A stone pool west of the floor, with two posts in it: under water, a bolt west of it
            // lights its floor through the surface, the posts casting shadows, and shows up through it.
            new Command("bolt-check", "fill 4230 194 1130 4248 199 1150 minecraft:smooth_stone"),
            new Command("bolt-check", "fill 4231 195 1131 4247 199 1149 minecraft:water"),
            new Command("bolt-check", "fill 4238 195 1141 4238 197 1141 minecraft:oak_log"),
            new Command("bolt-check", "fill 4241 195 1137 4241 196 1137 minecraft:oak_log"),
            new Place("bolt-check", 4245.5, 196.3, 1147.5, 135.0f, 30.0f),
            new Settle("pool", 200),
            new Turn("pool", 0.0f, 1.0),
            new CommandShots("bolt-pool", "summon minecraft:lightning_bolt 4222 200 1136", 14),
            new Turn("pool", 0.0f, 1.0),
            new Place("bolt-check", 4240.5, 195.2, 1141.5, 90.0f, -70.0f),
            new Settle("pool-up", 100),
            new CommandShots("bolt-pool-up", "summon minecraft:lightning_bolt 4222 200 1136", 14),
            new Turn("pool-up", 0.0f, 1.0),
            new Weather(true, true),
            new Place("bolt-check", 4273.06, 69.0, 1152.16, 157.33f, -62.0f),
            new Settle("storm", 200),
            new Turn("storm", 0.0f, 2.0),
            new CommandShots("bolt-up", "summon minecraft:lightning_bolt 4257 63 1112", 14));
    }

    // The lake's view held still for 15 minutes, for a profiler that starts on a timer from outside
    // the game (Nsight Graphics' GPU Trace), as mall-hold holds the mall's.
    private static List<Step> lakeHold() {
        return List.of(
            new Settle("spawn", 200),
            new Command("lake", "time set 75150"),
            new Place("lake", 4273.06, 69.0, 1152.16, 157.33f, 3.72f),
            new Settle("lake", 200),
            new Turn("lake", 0.0f, 900.0));
    }

    // The owner's view of 12-10 in the lake's world (tools/bench.ps1 -Template "RADSER2 Lake",
    // pregen-scene: the release candidate's save of it), where the owner saw the release candidate
    // at about 80 fps, at noon in clear weather and without a resource pack: the view held, a full
    // turn, then 60 m along it.
    private static final double SCENE_X = 4040.75;
    private static final double SCENE_Y = 92.58;
    private static final double SCENE_Z = 1574.05;
    private static final float SCENE_YAW = 67.55f;
    private static final float SCENE_PITCH = 17.45f;

    private static List<Step> scene() {
        return List.of(
            new Settle("spawn", 200),
            new Command("scene", "time set 78000"),
            new Place("scene", SCENE_X, SCENE_Y, SCENE_Z, SCENE_YAW, SCENE_PITCH),
            new Settle("scene", 200),
            new Turn("scene-settle", 0.0f, 2.0),
            new Turn("scene", 0.0f, 20.0),
            new Turn("scene-turn", 360.0f, 8.0),
            new Fly("scene-flight", SCENE_X - 55.5, SCENE_Y, SCENE_Z + 22.9, 10.0, false));
    }

    // The owner's view of 12-10 held for captures (GPU cost, GPU Trace).
    private static List<Step> sceneHold() {
        return List.of(
            new Settle("spawn", 200),
            new Command("scene", "time set 78000"),
            new Place("scene", SCENE_X, SCENE_Y, SCENE_Z, SCENE_YAW, SCENE_PITCH),
            new Settle("scene", 200),
            new Turn("scene", 0.0f, 900.0));
    }

    // The owner's view of 12-10 held for serve requests (tools/swap.py): the
    // settings a request sets, live, timed against each other by its legs.
    private static List<Step> sceneServe() {
        return List.of(
            new Settle("spawn", 200),
            new Command("scene", "time set 78000"),
            new Place("scene", SCENE_X, SCENE_Y, SCENE_Z, SCENE_YAW, SCENE_PITCH),
            new Settle("scene", 200),
            new Serve(900.0));
    }

    // Light far above the room's at arm's length, in the glow hall at
    // midnight: a lava source, planks and a torch against its south wall,
    // held, then turned across while frames are captured.
    private static List<Step> highlights() {
        return List.of(
            new Settle("spawn", 200),
            new Clock(true),
            new Glow("glow-setup", -32, 150, 48),
            new Command("highlights-setup", "setblock -40 150 67 minecraft:lava"),
            new Command("highlights-setup", "fill -39 150 67 -38 151 67 minecraft:oak_planks"),
            new Command("highlights-setup", "setblock -37 150 67 minecraft:torch"),
            new Place("highlights", -38.0, 150.0, 64.8, 15.0f, 20.0f),
            new Settle("highlights", 100),
            new Turn("highlights", 0.0f, 2.0),
            new Pan("highlights", -30.0f, 30));
    }
}
