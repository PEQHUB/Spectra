package renderer.client.capture.terrain;

import com.mojang.logging.LogUtils;
import io.netty.buffer.Unpooled;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectMaps;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.BitSet;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.levelgen.Heightmap;
import org.slf4j.Logger;
import renderer.client.RendererClient;
import renderer.client.capture.section.BlockStateRegistryCapture;
import renderer.client.capture.section.ResourceSourceManifestCapture;
import renderer.client.lifecycle.ClientChunkCacheStorageIntrospector;
import renderer.client.lifecycle.RegionRead;
import renderer.client.weather.BiomeClimate;
import renderer.client.nativebridge.RendererNative;
import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;

// Java half of the terrain seam (GOAL.md G1 item 10; layouts in r2_packet.h).
// Client chunk columns go to native as Minecraft's own LevelChunkSection.write
// bytes, one packet and one JNI call per column: a load sends the whole column,
// an unload removes it, and block changes re-send only the sections they touch,
// once per client tick. A column loaded from a chunk packet sends the packet's
// own bytes for its sections, which are what write gives once they are read
// (LevelChunkPacketSectionsMixin). Client thread; one reused buffer and no
// queues.
public final class ColumnCapture {
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final long FNV64_OFFSET = 0xcbf29ce484222325L;
    private static final long FNV64_PRIME = 0x100000001b3L;
    private static final int FIRST_SECTION = R2Abi.PACKET_HEADER_BYTES + R2Abi.CHUNK_COLUMN_BYTES;

    // Native copies a packet before submitTerrainPacket returns, so one buffer
    // serves every packet. It grows to the largest column seen.
    private static ByteBuffer packet = allocate(512 * 1024);
    private static FriendlyByteBuf sectionWriter = writerOver(packet);
    private static long sequence;

    // Sections changed since the last tick: section-index bits by ChunkPos.pack.
    private static final Long2ObjectOpenHashMap<BitSet> dirtySections = new Long2ObjectOpenHashMap<>();
    // The level of dirtySections, until the tick that drains them: not held
    // past it, so a level left keeps nothing of itself reachable here.
    private static ClientLevel dirtyLevel;
    private static int sentBlendRadius = -1;

    // Client-thread cost of the columns sent (GOAL.md C4: at most 30 us per section).
    private static long columnsSent;
    private static long sectionsSent;
    private static long captureNanos;
    private static long columnsFailed;

    // The column a chunk packet is being read into, the packet's bytes, and
    // where each of its sections lies in them; packetChunk null where the
    // read did not go section by section through one heap array.
    private static LevelChunk packetChunk;
    private static byte[] packetBytes;
    private static int[] packetStarts = new int[0];
    private static int[] packetEnds = new int[0];
    private static int packetSections;

    private ColumnCapture() {}

    // LevelChunk.replaceWithPacketData begins.
    public static synchronized void packetReadBegins(LevelChunk chunk, int sectionCount) {
        if (!RendererClient.rendererRuns()) {
            return;
        }
        packetChunk = chunk;
        packetBytes = null;
        packetSections = 0;
        if (packetStarts.length < sectionCount) {
            packetStarts = new int[sectionCount];
            packetEnds = new int[sectionCount];
        }
    }

    // The next section of the chunk was read from buffer between start and end.
    public static synchronized void packetSectionRead(LevelChunk chunk, FriendlyByteBuf buffer, int start, int end) {
        if (packetChunk == null) {
            return;
        }
        if (chunk != packetChunk || !buffer.hasArray() || packetSections == packetStarts.length
            || (packetSections > 0 && buffer.array() != packetBytes)) {
            packetChunk = null;
            packetBytes = null;
            return;
        }
        packetBytes = buffer.array();
        packetStarts[packetSections] = buffer.arrayOffset() + start;
        packetEnds[packetSections] = buffer.arrayOffset() + end;
        packetSections++;
    }

    // CHUNK_LOAD and the world-entry replay: the whole column.
    public static synchronized void columnLoaded(ClientLevel level, LevelChunk chunk) {
        final byte[] bytes = chunk == packetChunk && packetSections == chunk.getSections().length ? packetBytes : null;
        packetChunk = null;
        packetBytes = null;
        if (RendererClient.nativeWorldSessionObserved(level)) {
            if (bytes != null) {
                sendPacketColumn(level, chunk, bytes);
            } else {
                sendColumn(level, chunk, null);
            }
        }
    }

    // CHUNK_UNLOAD: the column left the client chunk cache.
    public static synchronized void columnUnloaded(ClientLevel level, LevelChunk chunk) {
        ChunkPos pos = chunk.getPos();
        if (level == dirtyLevel) {
            dirtySections.remove(pos.pack());
        }
        if (!RendererClient.nativeWorldSessionObserved(level)) {
            return;
        }
        int base = R2Abi.PACKET_HEADER_BYTES;
        packet.putLong(base, dimensionHash(RendererClient.dimensionName(level)));
        packet.putInt(base + 8, pos.x());
        packet.putInt(base + 12, pos.z());
        submit(RendererClient.worldSessionId(level), R2Abi.SCHEMA_HASH_CHUNK_COLUMN_REMOVE, R2Abi.PKT_CHUNK_COLUMN_REMOVE,
            R2Abi.CHUNK_COLUMN_REMOVE_BYTES);
    }

    // ClientLevel.setBlocksDirty: the block's section is re-sent at the end of the tick.
    public static synchronized void blockChanged(ClientLevel level, BlockPos pos) {
        if (!RendererClient.rendererRuns()) {
            return;
        }
        int index = level.getSectionIndex(pos.getY());
        if (index < 0 || index >= level.getSectionsCount()) {
            return;
        }
        dirty(level, ChunkPos.pack(pos)).set(index);
    }

    // LevelChunk.replaceBiomes (the server's /fillbiome): every section of the
    // column is re-sent at the end of the tick.
    public static synchronized void biomesReplaced(ClientLevel level, LevelChunk chunk) {
        if (!RendererClient.rendererRuns()) {
            return;
        }
        dirty(level, chunk.getPos().pack()).set(0, level.getSectionsCount());
    }

    private static BitSet dirty(ClientLevel level, long column) {
        if (level != dirtyLevel) {
            dirtySections.clear();
            dirtyLevel = level;
        }
        BitSet sections = dirtySections.get(column);
        if (sections == null) {
            sections = new BitSet();
            dirtySections.put(column, sections);
        }
        return sections;
    }

    // End of every client tick: one packet per column with changed sections, and
    // the biome colours again when the blend radius option changed.
    public static synchronized void tick(Minecraft client) {
        ClientLevel level = client.level;
        if (level == null || !RendererClient.nativeWorldSessionObserved(level)) {
            dirtySections.clear();
            dirtyLevel = null;
            return;
        }
        if (client.options.biomeBlendRadius().get() != sentBlendRadius) {
            sendBiomeColors(level);
        }
        if (level == dirtyLevel) {
            for (Long2ObjectMap.Entry<BitSet> entry : Long2ObjectMaps.fastIterable(dirtySections)) {
                ChunkPos pos = ChunkPos.unpack(entry.getLongKey());
                LevelChunk chunk = level.getChunkSource().getChunk(pos.x(), pos.z(), ChunkStatus.FULL, false);
                if (chunk != null) {
                    sendColumn(level, chunk, entry.getValue());
                }
            }
        }
        dirtySections.clear();
        dirtyLevel = null;
    }

    // World entry, and a change of the blend radius: tint colours by biome registry id.
    public static synchronized void sendBiomeColors(ClientLevel level) {
        if (!RendererClient.nativeWorldSessionObserved(level)) {
            return;
        }
        sendBiomeColors(level.registryAccess().lookupOrThrow(Registries.BIOME), RendererClient.worldSessionId(level));
    }

    // In `session`: by `biomes`' ids, the client level's own or, as a world opens
    // (RegionRead.open), its server's, which the level's will have by the same ids.
    public static synchronized void sendBiomeColors(Registry<Biome> biomes, long session) {
        int count = biomes.size();
        int blendRadius = Minecraft.getInstance().options.biomeBlendRadius().get();
        int payloadBytes = R2Abi.BIOME_COLORS_BYTES + count * R2Abi.BIOME_COLOR_BYTES;
        reserve(R2Abi.PACKET_HEADER_BYTES + payloadBytes);
        int base = R2Abi.PACKET_HEADER_BYTES;
        packet.putInt(base, count);
        packet.putInt(base + 4, blendRadius);
        for (int id = 0; id < count; id++) {
            Biome biome = biomes.byId(id);
            int offset = base + R2Abi.BIOME_COLORS_BYTES + id * R2Abi.BIOME_COLOR_BYTES;
            packet.putInt(offset, biome.getGrassColor(0.0, 0.0) & 0xFFFFFF);
            packet.putInt(offset + 4, biome.getFoliageColor() & 0xFFFFFF);
            packet.putInt(offset + 8, biome.getDryFoliageColor() & 0xFFFFFF);
            packet.putInt(offset + 12, biome.getWaterColor() & 0xFFFFFF);
            packet.putInt(offset + 16, switch (biome.getSpecialEffects().grassColorModifier()) {
                case NONE -> R2Abi.GRASS_MODIFIER_NONE;
                case DARK_FOREST -> R2Abi.GRASS_MODIFIER_DARK_FOREST;
                case SWAMP -> R2Abi.GRASS_MODIFIER_SWAMP;
            });
            int climate = biome.hasPrecipitation() ? R2Abi.BIOME_PRECIPITATION : 0;
            if (((BiomeClimate) (Object) biome).renderer$frozen()) {
                climate |= R2Abi.BIOME_FROZEN;
            }
            packet.putInt(offset + 20, climate);
            packet.putFloat(offset + 24, biome.getBaseTemperature());
            packet.putFloat(offset + 28, ((BiomeClimate) (Object) biome).renderer$downfall());
        }
        sentBlendRadius = blendRadius;
        submit(session, R2Abi.SCHEMA_HASH_BIOME_COLORS, R2Abi.PKT_BIOME_COLORS, payloadBytes);
    }

    public static synchronized long columnsSent() { return columnsSent; }

    public static synchronized long sectionsSent() { return sectionsSent; }

    public static synchronized long captureNanos() { return captureNanos; }

    public static synchronized long columnsFailed() { return columnsFailed; }

    // One CHUNK_COLUMN: every section (only == null, flag FULL), or the sections
    // whose index bits are set in only. A column that fails to encode is omitted
    // and counted.
    private static void sendColumn(ClientLevel level, LevelChunk chunk, BitSet only) {
        long start = System.nanoTime();
        BlockStateRegistryCapture.ensureSent();
        ChunkPos pos = chunk.getPos();
        LevelChunkSection[] sections = chunk.getSections();
        int minSectionY = level.getMinSectionY();
        int sectionCount = 0;
        int end = FIRST_SECTION;
        try {
            int size = FIRST_SECTION;
            for (int i = 0; i < sections.length; i++) {
                if (sections[i] != null && (only == null || only.get(i))) {
                    size += R2Abi.CHUNK_SECTION_BYTES + align4(sections[i].getSerializedSize());
                }
            }
            reserve(size);
            for (int i = 0; i < sections.length; i++) {
                if (sections[i] == null || (only != null && !only.get(i))) {
                    continue;
                }
                int bytesStart = end + R2Abi.CHUNK_SECTION_BYTES;
                sectionWriter.writerIndex(bytesStart);
                sections[i].write(sectionWriter);
                int bytesEnd = sectionWriter.writerIndex();
                packet.putInt(end, minSectionY + i);
                packet.putInt(end + 4, bytesEnd - bytesStart);
                end = align4(bytesEnd);
                for (int pad = bytesEnd; pad < end; pad++) {
                    packet.put(pad, (byte) 0);
                }
                sectionCount++;
            }
        } catch (RuntimeException e) {
            columnsFailed++;
            if (Long.bitCount(columnsFailed) == 1) {
                LOGGER.warn("RADSER2_COLUMN_ENCODE_FAILED failures={} chunk={}", columnsFailed, pos, e);
            }
            return;
        }
        if (sectionCount == 0) {
            return;
        }
        submitColumn(level, chunk, minSectionY, sectionCount, only == null, end, start);
    }

    // A whole column just read from its chunk packet: each section's bytes
    // copied from the packet.
    private static void sendPacketColumn(ClientLevel level, LevelChunk chunk, byte[] bytes) {
        long start = System.nanoTime();
        int sectionCount = packetSections;
        int minSectionY = level.getMinSectionY();
        int end = FIRST_SECTION;
        try {
            BlockStateRegistryCapture.ensureSent();
            int size = FIRST_SECTION;
            for (int i = 0; i < sectionCount; i++) {
                size += R2Abi.CHUNK_SECTION_BYTES + align4(packetEnds[i] - packetStarts[i]);
            }
            reserve(size);
            for (int i = 0; i < sectionCount; i++) {
                int length = packetEnds[i] - packetStarts[i];
                int bytesStart = end + R2Abi.CHUNK_SECTION_BYTES;
                packet.putInt(end, minSectionY + i);
                packet.putInt(end + 4, length);
                packet.put(bytesStart, bytes, packetStarts[i], length);
                int bytesEnd = bytesStart + length;
                end = align4(bytesEnd);
                for (int pad = bytesEnd; pad < end; pad++) {
                    packet.put(pad, (byte) 0);
                }
            }
        } catch (RuntimeException e) {
            columnsFailed++;
            if (Long.bitCount(columnsFailed) == 1) {
                LOGGER.warn("RADSER2_COLUMN_ENCODE_FAILED failures={} chunk={}", columnsFailed, chunk.getPos(), e);
            }
            return;
        }
        submitColumn(level, chunk, minSectionY, sectionCount, true, end, start);
    }

    // The column's header after its sections, which end at end; start: when
    // its capture began. Its heights are where rain stops as they stand now,
    // after the load or the tick's changes; a chunk without the heightmap
    // sends 32767, which native reads as not known. So does one under a ceiling,
    // where no rain falls and the heights are the roof's: nothing under it is out
    // of sight for being under the surface.
    private static void submitColumn(
            ClientLevel level, LevelChunk chunk, int minSectionY, int sectionCount, boolean full, int end, long start) {
        ChunkPos pos = chunk.getPos();
        // The server's view distance is the cache radius minus 3
        // (ClientChunkCache.calculateStorageRange). An unreadable cache sends
        // -1, and native keeps the last view it had; as does a world whose columns
        // native reads, where the view comes straight from the server's.
        ClientChunkCacheStorageIntrospector.Snapshot view =
            ClientChunkCacheStorageIntrospector.snapshot(level.getChunkSource());
        int base = R2Abi.PACKET_HEADER_BYTES;
        packet.putLong(base, dimensionHash(RendererClient.dimensionName(level)));
        packet.putInt(base + 8, pos.x());
        packet.putInt(base + 12, pos.z());
        packet.putInt(base + 16, minSectionY);
        packet.putInt(base + 20, view == null ? pos.x() : view.viewCenterX());
        packet.putInt(base + 24, view == null ? pos.z() : view.viewCenterZ());
        packet.putInt(base + 28, view == null || RegionRead.active(level) ? -1 : Math.max(1, view.viewRadius() - 3));
        packet.putInt(base + 32, sectionCount);
        packet.putInt(base + 36, full ? R2Abi.CHUNK_COLUMN_FLAG_FULL : 0);
        packet.putInt(base + 40, level.getSeaLevel());
        packet.putInt(base + 44, 0);
        Heightmap heights = level.dimensionType().hasCeiling() ? null : chunk.getHeightmap(Heightmap.Types.MOTION_BLOCKING);
        for (int z = 0; z < 16; z++) {
            for (int x = 0; x < 16; x++) {
                // Level.getHeight(MOTION_BLOCKING, x, z) in a loaded chunk.
                int height = heights == null ? Short.MAX_VALUE : heights.getFirstAvailable(x, z);
                packet.putShort(base + 48 + ((z << 4 | x) << 1),
                    (short) Math.clamp(height, Short.MIN_VALUE, Short.MAX_VALUE));
            }
        }
        submit(RendererClient.worldSessionId(level), R2Abi.SCHEMA_HASH_CHUNK_COLUMN, R2Abi.PKT_CHUNK_COLUMN,
            end - R2Abi.PACKET_HEADER_BYTES);
        columnsSent++;
        sectionsSent += sectionCount;
        captureNanos += System.nanoTime() - start;
    }

    private static void submit(long session, long schemaHash, int packetType, int payloadBytes) {
        sequence++;
        R2PacketWriter.writeHeader(
            packet,
            schemaHash,
            sequence,
            sequence,
            session,
            Math.max(1L, ResourceSourceManifestCapture.currentGeneration()),
            packetType,
            payloadBytes);
        try {
            RendererNative.submitTerrainPacket(packet.slice(0, R2Abi.PACKET_HEADER_BYTES + payloadBytes));
        } catch (Throwable error) {
            // Native omits and counts content it cannot decode; a throw means the seam is broken.
            RendererClient.recordFatalNativeAsyncFailure("native-terrain-submit-failed", error);
        }
    }

    // FNV-1a 64 over the UTF-8 bytes of level.dimension().toString(), the name
    // the camera packet hashes too.
    public static long dimensionHash(String dimensionName) {
        long hash = FNV64_OFFSET;
        for (byte b : dimensionName.getBytes(StandardCharsets.UTF_8)) {
            hash ^= b & 0xFF;
            hash *= FNV64_PRIME;
        }
        return hash;
    }

    private static int align4(int bytes) {
        return (bytes + 3) & ~3;
    }

    private static void reserve(int bytes) {
        if (packet.capacity() < bytes) {
            packet = allocate(Math.max(bytes, 2 * packet.capacity()));
            sectionWriter = writerOver(packet);
        }
    }

    private static ByteBuffer allocate(int capacity) {
        return ByteBuffer.allocateDirect(capacity).order(ByteOrder.LITTLE_ENDIAN);
    }

    // LevelChunkSection.write output (big-endian) lands directly in the packet.
    private static FriendlyByteBuf writerOver(ByteBuffer buffer) {
        return new SectionWriter(buffer);
    }

    // The packed block and biome storage is most of a section's bytes. Netty
    // writes it one writeLong at a time; this writes the same big-endian bytes
    // with one bulk copy.
    private static final class SectionWriter extends FriendlyByteBuf {
        private final ByteBuffer target;

        SectionWriter(ByteBuffer target) {
            super(Unpooled.wrappedBuffer(target));
            this.target = target;
        }

        @Override
        public FriendlyByteBuf writeFixedSizeLongArray(long[] values) {
            int at = writerIndex();
            int bytes = values.length * Long.BYTES;
            target.slice(at, bytes).order(ByteOrder.BIG_ENDIAN).asLongBuffer().put(values);
            writerIndex(at + bytes);
            return this;
        }
    }
}
