package renderer.client.lifecycle;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.function.Consumer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientChunkEvents;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import renderer.client.RendererClient;
import renderer.client.capture.terrain.ColumnCapture;

public final class ClientChunkLifecycleBridge {
    private ClientChunkLifecycleBridge() {}

    // Both run inside vanilla's chunk packet handling, where a throw drops the
    // connection: what they throw stops Spectra instead.
    public static void register() {
        ClientChunkEvents.CHUNK_LOAD.register((level, chunk) -> {
            try {
                ColumnCapture.columnLoaded(level, chunk);
            } catch (Throwable t) {
                RendererClient.stopForSession("chunk-load-failed", t);
            }
        });
        ClientChunkEvents.CHUNK_UNLOAD.register((level, chunk) -> {
            try {
                if (replacedInCache(level, chunk)) {
                    return;
                }
                ColumnCapture.columnUnloaded(level, chunk);
            } catch (Throwable t) {
                RendererClient.stopForSession("chunk-unload-failed", t);
            }
        });
    }

    // Columns are sent only once native knows the level's session, and chunks of a
    // new level or dimension arrive before observeWorld sees it: send every column
    // the client chunk cache serves.
    public static int replayLoadedTerrain(ClientLevel level) {
        return forEachLoadedChunk(level, chunk -> ColumnCapture.columnLoaded(level, chunk));
    }

    // Visits every chunk the client chunk cache serves right now and returns how
    // many there were.
    public static int forEachLoadedChunk(ClientLevel level, Consumer<LevelChunk> action) {
        if (level == null) {
            return 0;
        }
        ClientChunkCacheStorageIntrospector.Snapshot storage =
            ClientChunkCacheStorageIntrospector.snapshot(level.getChunkSource());
        if (storage == null) {
            return 0;
        }
        AtomicReferenceArray<LevelChunk> chunks = storage.chunks();
        int visited = 0;
        for (int index = 0; index < chunks.length(); index++) {
            LevelChunk chunk = chunks.get(index);
            if (chunk != null && storage.serves(chunk.getPos().x(), chunk.getPos().z())) {
                action.accept(chunk);
                visited++;
            }
        }
        return visited;
    }

    // Every section with something in it that the client holds, as x, y, z triples.
    public static int[] loadedSectionCells(ClientLevel level) {
        int[][] buffer = {new int[3 * 4096]};
        int[] count = {0};
        forEachLoadedChunk(level, chunk -> {
            LevelChunkSection[] sections = chunk.getSections();
            int minSectionY = chunk.getMinSectionY();
            for (int i = 0; i < sections.length; i++) {
                LevelChunkSection section = sections[i];
                if (section == null || section.hasOnlyAir()) {
                    continue;
                }
                if (count[0] * 3 + 3 > buffer[0].length) {
                    buffer[0] = Arrays.copyOf(buffer[0], buffer[0].length * 2);
                }
                int base = count[0] * 3;
                buffer[0][base] = chunk.getPos().x();
                buffer[0][base + 1] = minSectionY + i;
                buffer[0][base + 2] = chunk.getPos().z();
                count[0]++;
            }
        });
        return Arrays.copyOf(buffer[0], count[0] * 3);
    }

    // A newer chunk object already holds this position, and its CHUNK_LOAD sent it.
    private static boolean replacedInCache(ClientLevel level, LevelChunk chunk) {
        ChunkPos pos = chunk.getPos();
        LevelChunk current = level.getChunkSource().getChunk(pos.x(), pos.z(), ChunkStatus.FULL, false);
        return current != null && current != chunk;
    }
}
