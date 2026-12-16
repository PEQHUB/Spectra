package renderer.client.lifecycle;

import com.mojang.authlib.GameProfile;
import java.lang.ref.WeakReference;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.UUID;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.SharedConstants;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.core.Registry;
import net.minecraft.core.RegistryAccess;
import net.minecraft.core.SectionPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.NbtAccounter;
import net.minecraft.nbt.NbtIo;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.WorldStem;
import net.minecraft.server.level.ChunkTrackingView;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.storage.LevelResource;
import net.minecraft.world.level.storage.LevelStorageSource;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import renderer.client.RendererClient;
import renderer.client.capture.terrain.ColumnCapture;
import renderer.client.nativebridge.RendererNative;

// In a world this game's own server keeps, native reads the columns of the player's
// view from the region files itself (scene_async/region_column_reader.h), ahead of the
// server, whose packets then find them there. This tells it where they are and what
// the server's view of the player is, which is what the server is about to send. It
// begins as the world opens, from where the player was saved (open), so the second
// or more the server takes to start and the client to connect goes to the scene.
public final class RegionRead {
    private RegionRead() {}

    private static final Logger LOGGER = LoggerFactory.getLogger("radser2-region-read");

    private static volatile ClientLevel reading;
    private static WeakReference<ClientLevel> failed = new WeakReference<>(null);
    private static int centerX;
    private static int centerZ;
    private static int radius;

    // The server's view of this game's player. Its player list and players are its
    // own thread's, which publishes the view at the end of each of its ticks.
    private record ServerView(WeakReference<MinecraftServer> server, ResourceKey<Level> dimension, int x, int z, int radius) {}
    private static volatile ServerView serverView;

    // A read begun as the world opened, in its session (RendererClient.openWorldSession),
    // with the dimension's facts as its server's registries give them.
    private record Opened(long session, WeakReference<IntegratedServer> server, ResourceKey<Level> dimension,
        int minSectionY, int sections, int seaLevel, boolean ceiling, String[] biomes, int centerX, int centerZ,
        int radius) {
        boolean holds(ClientLevel level) {
            return minSectionY == level.getMinSectionY() && sections == level.getSectionsCount()
                && seaLevel == level.getSeaLevel() && ceiling == level.dimensionType().hasCeiling();
        }
    }
    private static volatile Opened opened;

    public static void register() {
        ServerTickEvents.END_SERVER_TICK.register(RegionRead::publishView);
    }

    // The server's thread. Never throws.
    private static void publishView(MinecraftServer server) {
        try {
            GameProfile profile = server.getSingleplayerProfile();
            ServerPlayer player = profile == null ? null : server.getPlayerList().getPlayer(profile.id());
            serverView = player != null && player.getChunkTrackingView() instanceof ChunkTrackingView.Positioned view
                ? new ServerView(new WeakReference<>(server), player.level().dimension(), view.center().x(), view.center().z(), view.viewDistance())
                : null;
        } catch (Throwable failure) {
            serverView = null;
        }
    }

    // Whether the store's view comes from here, and not from the column packets, which
    // carry the client's view a moment behind the server's.
    // A level that takes on the read begun as the world opened is read from its first
    // packet: one that carried the client's own view (its center not yet the player's)
    // would have the store drop what was read outside it.
    public static boolean active(ClientLevel level) {
        if (level != null && level != reading && opened != null) {
            RendererClient.worldSessionId(level);
        }
        return level != null && level == reading;
    }

    // Render thread, each frame of the world. Never throws.
    public static void frame(Minecraft client) {
        ClientLevel level = client.level;
        try {
            IntegratedServer server = client.getSingleplayerServer();
            if (level == null || server == null || client.player == null) {
                reading = null;
                return;
            }
            if (reading != null && reading != level) reading = null;
            if (failed.refersTo(level) || !RendererClient.nativeWorldSessionObserved(level)) {
                return;
            }
            ServerView view = serverView;
            if (view == null || !view.server().refersTo(server) || !view.dimension().equals(level.dimension())) {
                return;
            }
            if (level != reading) {
                if (!begin(server, level)) {
                    return;
                }
                reading = level;
                radius = -1;
            }
            // Never the server's first 10 (integratedViewRadius), which would have the
            // store drop what was read beyond it and read it again a tick later.
            int viewRadius = Math.max(view.radius(), integratedViewRadius(client));
            if (view.x() != centerX || view.z() != centerZ || viewRadius != radius) {
                centerX = view.x();
                centerZ = view.z();
                radius = viewRadius;
                RendererNative.regionReadView(centerX, centerZ, radius);
            }
        } catch (Throwable failure) {
            LOGGER.warn("RADSER2_REGION_READ failed, the server's chunks alone from here", failure);
            failed = new WeakReference<>(level);
            reading = null;
        }
    }

    // Render thread, each frame: the read scene's progress on the load's timeline, in
    // the view read as the world opened, then in the level's. Never throws.
    public static void timeline(Minecraft client) {
        try {
            Opened read = opened;
            ClientLevel level = reading;
            if (read != null) {
                LoadTimeline.sceneProgress(read.dimension().toString(), read.centerX(), read.centerZ(), read.radius());
            } else if (level != null && level == client.level && radius > 0) {
                LoadTimeline.sceneProgress(level.dimension().toString(), centerX, centerZ, radius);
            }
        } catch (Throwable ignored) {
        }
    }

    private static boolean begin(IntegratedServer server, ClientLevel level) {
        Path root = server.getWorldPath(LevelResource.ROOT).toAbsolutePath().normalize();
        Path regions = DimensionType.getStorageFolder(level.dimension(), root).resolve("region");
        return RendererNative.beginRegionRead(
            regions.toString(),
            RendererClient.dimensionName(level),
            level.getMinSectionY(),
            level.getSectionsCount(),
            level.getSeaLevel(),
            level.dimensionType().hasCeiling(),
            SharedConstants.getCurrentVersion().dataVersion().version(),
            biomeNames(level.registryAccess().lookupOrThrow(Registries.BIOME)),
            RendererClient.worldSessionId(level));
    }

    // The view radius the integrated server gives its player: the client's render
    // distance, which it takes on only at its first tick with the player in
    // (IntegratedServer.tickServer), having let them in at its own 10.
    static int integratedViewRadius(Minecraft client) {
        return Math.clamp(client.options.renderDistance().get(), 2, 32);
    }

    private static String[] biomeNames(Registry<Biome> biomes) {
        String[] names = new String[biomes.size()];
        for (int id = 0; id < names.length; id++) {
            names[id] = biomes.getKey(biomes.byId(id)).toString();
        }
        return names;
    }

    // Render thread, as the world's server is made (Minecraft.doWorldLoad), before it
    // starts: native reads the region files around where the player was saved, in a
    // session the connection to this server takes on (opened). A new world, one
    // without its player's file, or one that cannot be read leaves the reading to
    // the level, as before. Never throws.
    public static void open(Minecraft client, LevelStorageSource.LevelStorageAccess access, WorldStem stem,
        boolean newWorld) {
        opened = null;
        LoadTimeline.mark(LoadTimeline.Step.OPENING);
        try {
            IntegratedServer server = client.getSingleplayerServer();
            UUID owner = stem.worldDataAndGenSettings().data().getSinglePlayerUUID();
            if (newWorld || server == null || owner == null || !RendererClient.hostCompositeActive()) {
                return;
            }
            Path file = access.getLevelPath(LevelResource.PLAYER_DATA_DIR).resolve(owner + ".dat");
            if (!Files.isRegularFile(file)) {
                return;
            }
            CompoundTag player = NbtIo.readCompressed(file, NbtAccounter.unlimitedHeap());
            ListTag pos = player.getListOrEmpty("Pos");
            Identifier dimensionId = Identifier.tryParse(player.getStringOr("Dimension", "minecraft:overworld"));
            if (pos.size() != 3 || dimensionId == null) {
                return;
            }
            RegistryAccess registries = stem.registries().compositeAccess();
            LevelStem levelStem = registries.lookupOrThrow(Registries.LEVEL_STEM)
                .getValue(ResourceKey.create(Registries.LEVEL_STEM, dimensionId));
            if (levelStem == null) {
                return;
            }
            DimensionType type = levelStem.type().value();
            LevelHeightAccessor height = LevelHeightAccessor.create(type.minY(), type.height());
            ResourceKey<Level> dimension = ResourceKey.create(Registries.DIMENSION, dimensionId);
            String[] biomes = biomeNames(registries.lookupOrThrow(Registries.BIOME));
            int x = SectionPos.blockToSectionCoord(Mth.floor(pos.getDoubleOr(0, 0.0)));
            int z = SectionPos.blockToSectionCoord(Mth.floor(pos.getDoubleOr(2, 0.0)));
            int viewRadius = integratedViewRadius(client);
            Path root = access.getLevelPath(LevelResource.ROOT).toAbsolutePath().normalize();
            Path regions = DimensionType.getStorageFolder(dimension, root).resolve("region");
            long session = RendererClient.openWorldSession(dimension.toString());
            if (session == 0L) {
                return;
            }
            // Before the first column, which meshes with them.
            ColumnCapture.sendBiomeColors(registries.lookupOrThrow(Registries.BIOME), session);
            Opened read = new Opened(session, new WeakReference<>(server), dimension, height.getMinSectionY(),
                height.getSectionsCount(), levelStem.generator().getSeaLevel(), type.hasCeiling(), biomes, x, z,
                viewRadius);
            if (!RendererNative.beginRegionRead(regions.toString(), dimension.toString(), read.minSectionY(),
                read.sections(), read.seaLevel(), read.ceiling(), SharedConstants.getCurrentVersion().dataVersion().version(),
                biomes, session)) {
                RendererClient.endOpenedWorldSession();
                return;
            }
            RendererNative.regionReadView(x, z, viewRadius);
            LoadTimeline.mark(LoadTimeline.Step.READING);
            opened = read;
            LOGGER.info("RADSER2_REGION_READ opened dimension={} column={},{} radius={}", dimensionId, x, z, viewRadius);
        } catch (Throwable failure) {
            LOGGER.warn("RADSER2_REGION_READ could not read ahead as the world opened", failure);
            opened = null;
            RendererClient.endOpenedWorldSession();
        }
    }

    // Whether what native read as the world opened (open) is this level's: its own
    // server's, with the biomes' ids the level has, and, in the dimension read, its
    // heights; the level then reads on from it. Either way the opened read is used
    // up. Render thread: RendererClient.worldSessionId asks, for a new connection.
    public static boolean opened(ClientLevel level) {
        Opened read = opened;
        opened = null;
        IntegratedServer server = Minecraft.getInstance().getSingleplayerServer();
        boolean ours = read != null && server != null && read.server().get() == server
            && Arrays.equals(read.biomes(), biomeNames(level.registryAccess().lookupOrThrow(Registries.BIOME)))
            && (!read.dimension().equals(level.dimension()) || read.holds(level));
        if (ours && read.dimension().equals(level.dimension())) {
            // Read since the world opened: from here the view is the server's (frame).
            centerX = read.centerX();
            centerZ = read.centerZ();
            radius = read.radius();
            reading = level;
        }
        return ours;
    }

    public static void release() {
        reading = null;
        failed.clear();
        opened = null;
        serverView = null;
        radius = -1;
    }

    // The world opened never connected (RendererClient.observeWorld).
    public static void abandon() {
        opened = null;
    }
}
