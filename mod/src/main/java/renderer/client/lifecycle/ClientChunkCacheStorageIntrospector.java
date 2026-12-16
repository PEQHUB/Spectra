package renderer.client.lifecycle;

import java.lang.reflect.Field;
import java.util.concurrent.atomic.AtomicReferenceArray;
import net.fabricmc.loader.api.FabricLoader;
import net.fabricmc.loader.api.MappingResolver;
import net.minecraft.client.multiplayer.ClientChunkCache;
import net.minecraft.world.level.chunk.LevelChunk;
import renderer.client.RendererClient;

// Reads ClientChunkCache's private storage: its chunk slots and its view square.
public final class ClientChunkCacheStorageIntrospector {
    private static final String CLIENT_CHUNK_CACHE_OWNER = "net.minecraft.client.multiplayer.ClientChunkCache";
    private static final String STORAGE_OWNER = "net.minecraft.client.multiplayer.ClientChunkCache$Storage";
    private static final String STORAGE_DESC = "Lnet/minecraft/client/multiplayer/ClientChunkCache$Storage;";
    private static final String CHUNKS_DESC = "Ljava/util/concurrent/atomic/AtomicReferenceArray;";

    private static volatile Field storageField;
    private static volatile Field chunksField;
    private static volatile Field viewCenterXField;
    private static volatile Field viewCenterZField;
    private static volatile Field chunkRadiusField;
    private static volatile boolean failureLogged;

    private ClientChunkCacheStorageIntrospector() {}

    // The cache serves a column only while |x - viewCenterX| <= viewRadius and
    // |z - viewCenterZ| <= viewRadius (ClientChunkCache.Storage.inRange); a slot
    // can still hold a chunk that has left that square.
    public record Snapshot(AtomicReferenceArray<LevelChunk> chunks, int viewCenterX, int viewCenterZ, int viewRadius) {
        public boolean serves(int chunkX, int chunkZ) {
            return Math.abs(chunkX - viewCenterX) <= viewRadius && Math.abs(chunkZ - viewCenterZ) <= viewRadius;
        }
    }

    // Null when the storage cannot be read.
    public static Snapshot snapshot(ClientChunkCache cache) {
        if (cache == null) {
            return null;
        }
        try {
            Field localStorageField = storageField;
            if (localStorageField == null) {
                localStorageField = resolveField(cache.getClass(), CLIENT_CHUNK_CACHE_OWNER, "storage", STORAGE_DESC);
                storageField = localStorageField;
            }
            Object storage = localStorageField.get(cache);
            if (storage == null) {
                return null;
            }
            Class<?> storageClass = storage.getClass();
            Field localChunksField = chunksField;
            if (localChunksField == null || localChunksField.getDeclaringClass() != storageClass) {
                viewCenterXField = resolveField(storageClass, STORAGE_OWNER, "viewCenterX", "I");
                viewCenterZField = resolveField(storageClass, STORAGE_OWNER, "viewCenterZ", "I");
                chunkRadiusField = resolveField(storageClass, STORAGE_OWNER, "chunkRadius", "I");
                localChunksField = resolveField(storageClass, STORAGE_OWNER, "chunks", CHUNKS_DESC);
                chunksField = localChunksField;
            }
            if (!(localChunksField.get(storage) instanceof AtomicReferenceArray<?> chunks)) {
                return null;
            }
            @SuppressWarnings("unchecked")
            AtomicReferenceArray<LevelChunk> levelChunks = (AtomicReferenceArray<LevelChunk>) chunks;
            return new Snapshot(
                levelChunks,
                viewCenterXField.getInt(storage),
                viewCenterZField.getInt(storage),
                chunkRadiusField.getInt(storage));
        } catch (ReflectiveOperationException | RuntimeException e) {
            if (!failureLogged) {
                failureLogged = true;
                RendererClient.LOGGER.warn("RADSER2_CLIENT_CHUNK_CACHE_UNREADABLE", e);
            }
            return null;
        }
    }

    private static Field resolveField(
        Class<?> runtimeOwner,
        String namedOwner,
        String namedField,
        String namedDescriptor) throws NoSuchFieldException {
        String runtimeName = mapFieldName(namedOwner, namedField, namedDescriptor);
        Field field = findDeclaredField(runtimeOwner, runtimeName);
        if (field == null && !runtimeName.equals(namedField)) {
            field = findDeclaredField(runtimeOwner, namedField);
        }
        if (field == null) {
            field = findByShape(runtimeOwner, namedField);
        }
        if (field == null) {
            throw new NoSuchFieldException(runtimeOwner.getName() + "." + namedField + " mapped as " + runtimeName);
        }
        field.setAccessible(true);
        return field;
    }

    private static String mapFieldName(String namedOwner, String namedField, String namedDescriptor) {
        try {
            MappingResolver resolver = FabricLoader.getInstance().getMappingResolver();
            return resolver.mapFieldName("named", namedOwner, namedField, namedDescriptor);
        } catch (Throwable ignored) {
            return namedField;
        }
    }

    private static Field findDeclaredField(Class<?> owner, String name) {
        try {
            return owner.getDeclaredField(name);
        } catch (NoSuchFieldException ignored) {
            return null;
        }
    }

    private static Field findByShape(Class<?> owner, String namedField) {
        for (Field field : owner.getDeclaredFields()) {
            if ("storage".equals(namedField) && field.getType().getName().endsWith("ClientChunkCache$Storage")) {
                return field;
            }
            if ("chunks".equals(namedField) && AtomicReferenceArray.class.isAssignableFrom(field.getType())) {
                return field;
            }
        }
        return null;
    }
}
