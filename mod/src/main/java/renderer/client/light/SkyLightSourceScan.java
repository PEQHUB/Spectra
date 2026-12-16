package renderer.client.light;

import com.mojang.logging.LogUtils;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.Arrays;
import net.minecraft.core.Direction;
import net.minecraft.core.SectionPos;
import net.minecraft.util.BitStorage;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.Palette;
import net.minecraft.world.level.chunk.PalettedContainer;
import net.minecraft.world.level.chunk.Strategy;
import net.minecraft.world.level.lighting.LightEngine;
import net.minecraft.world.phys.shapes.Shapes;
import org.slf4j.Logger;

// ChunkSkyLightSources.fillFrom's scan, with the same result
// (mixin/ChunkSkyLightSourcesFillMixin). Vanilla walks each of a chunk's 256
// columns down from its highest filled section, reads every block through
// its section's palette and tests the edge between it and the block above
// (isEdgeOccluded) until an edge stops the sky's light. The test depends on
// the two block states alone, so along a run of one palette id it answers
// the same at every step: this reads the ids straight from each section's
// storage and tests an edge where the id changes and once per run. On the
// render thread the scan was 39% of chunk packet handling (JFR, standard
// route at render distance 32, 2026-10-10).
public final class SkyLightSourceScan {
    private static final Logger LOGGER = LogUtils.getLogger();

    // PalettedContainer's data (a package-private record holding the storage
    // and the palette together) and strategy; null where they cannot be
    // reached, and vanilla's scan runs.
    private static final MethodHandle DATA;
    private static final MethodHandle STORAGE;
    private static final MethodHandle PALETTE;
    private static final MethodHandle STRATEGY;

    static {
        MethodHandle data = null;
        MethodHandle storage = null;
        MethodHandle palette = null;
        MethodHandle strategy = null;
        try {
            final Class<?> record = Class.forName(
                "net.minecraft.world.level.chunk.PalettedContainer$Data", false,
                PalettedContainer.class.getClassLoader());
            final MethodHandles.Lookup container =
                MethodHandles.privateLookupIn(PalettedContainer.class, MethodHandles.lookup());
            final MethodHandles.Lookup records = MethodHandles.privateLookupIn(record, MethodHandles.lookup());
            data = container.findGetter(PalettedContainer.class, "data", record)
                .asType(MethodType.methodType(Object.class, PalettedContainer.class));
            strategy = container.findGetter(PalettedContainer.class, "strategy", Strategy.class);
            storage = records.findVirtual(record, "storage", MethodType.methodType(BitStorage.class))
                .asType(MethodType.methodType(BitStorage.class, Object.class));
            palette = records.findVirtual(record, "palette", MethodType.methodType(Palette.class))
                .asType(MethodType.methodType(Palette.class, Object.class));
        } catch (ReflectiveOperationException | RuntimeException error) {
            LOGGER.warn("Sky light source scan unavailable, vanilla's walk runs instead: {}", error.toString());
            data = null;
        }
        DATA = data;
        STORAGE = storage;
        PALETTE = palette;
        STRATEGY = strategy;
    }

    private SkyLightSourceScan() {
    }

    // ChunkSkyLightSources.isEdgeOccluded: whether the sky's light stops
    // between a block and the one below it.
    private static boolean occluded(BlockState above, BlockState below) {
        return below.getLightDampening() != 0
            || Shapes.faceShapeOccludes(
                LightEngine.getOcclusionShape(above, Direction.DOWN),
                LightEngine.getOcclusionShape(below, Direction.UP));
    }

    // Each column's lowest sky light source Y, as findLowestSourceY finds it
    // (minY where the light reaches the bottom), into lowest[x + 16 * z];
    // false, with lowest unspecified, where the sections' storage cannot be
    // read and vanilla's scan should run. highest: the chunk's highest
    // filled section index, not -1.
    @SuppressWarnings("unchecked")
    public static boolean scan(ChunkAccess chunk, int highest, int minY, int[] lowest) {
        if (DATA == null) {
            return false;
        }
        final BlockState air = Blocks.AIR.defaultBlockState();
        // Per column: the block above the next edge and its Y; done columns
        // hold their answer in lowest.
        final BlockState[] above = new BlockState[256];
        final int[] aboveY = new int[256];
        final boolean[] done = new boolean[256];
        Arrays.fill(above, air);
        Arrays.fill(aboveY, SectionPos.sectionToBlockCoord(chunk.getSectionYFromSectionIndex(highest) + 1));
        int open = 256;
        try {
            for (int index = highest; index >= 0 && open > 0; --index) {
                final LevelChunkSection section = chunk.getSection(index);
                final int bottom = SectionPos.sectionToBlockCoord(chunk.getSectionYFromSectionIndex(index));
                if (section.hasOnlyAir()) {
                    for (int column = 0; column < 256; ++column) {
                        if (!done[column]) {
                            above[column] = air;
                            aboveY[column] = bottom;
                        }
                    }
                    continue;
                }
                final PalettedContainer<BlockState> states = section.getStates();
                final Object data = (Object) DATA.invokeExact(states);
                final BitStorage storage = (BitStorage) STORAGE.invokeExact(data);
                final Palette<BlockState> palette = (Palette<BlockState>) (Palette<?>) PALETTE.invokeExact(data);
                final Strategy<?> strategy = (Strategy<?>) STRATEGY.invokeExact(states);
                for (int z = 0; z < 16; ++z) {
                    for (int x = 0; x < 16; ++x) {
                        final int column = x + 16 * z;
                        if (done[column]) {
                            continue;
                        }
                        BlockState state = above[column];
                        int y0 = aboveY[column];
                        // The palette id of the run the walk is in, and whether
                        // an edge inside it stops the light (-1 not yet known).
                        int run = -1;
                        int runOccluded = -1;
                        boolean stopped = false;
                        for (int y = 15; y >= 0; --y) {
                            final int id = storage.get(strategy.getIndex(x, y, z));
                            final boolean stops;
                            if (id == run) {
                                if (runOccluded < 0) {
                                    runOccluded = occluded(state, state) ? 1 : 0;
                                }
                                stops = runOccluded == 1;
                            } else {
                                final BlockState below = palette.valueFor(id);
                                stops = occluded(state, below);
                                state = below;
                                run = id;
                                runOccluded = -1;
                            }
                            if (stops) {
                                lowest[column] = y0;
                                done[column] = true;
                                --open;
                                stopped = true;
                                break;
                            }
                            y0 = bottom + y;
                        }
                        if (!stopped) {
                            above[column] = state;
                            aboveY[column] = y0;
                        }
                    }
                }
            }
        } catch (Throwable error) {
            if (error instanceof Error fatal && !(error instanceof LinkageError)) {
                throw fatal;
            }
            return false;
        }
        for (int column = 0; column < 256; ++column) {
            if (!done[column]) {
                lowest[column] = minY;
            }
        }
        return true;
    }
}
