package renderer.client.entity;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;
import java.util.Arrays;
import java.util.HashMap;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.world.entity.Entity;
import renderer.client.cem.CemEntityHolder;
import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;

/**
 * One camera frame's ENTITY_FRAME packet (r2_packet.h), written into a direct
 * buffer made once for the caps. Its entities are drawn into lanes
 * (EntityFrameLane) and merged here in the frame's entity order: each
 * entity's textures and materials are registered as it first named them, its
 * quads' materials renumbered to the packet's, and it is taken whole or,
 * where it would pass a cap, left out and counted, exactly as drawing the
 * entities one after another into this packet would. Each entity taken with
 * quads gets a record naming it, for its motion vectors. Its quads stay in their
 * lanes, as the words the packet holds them in, and are copied in behind the
 * texture and material tables in finish(): a direct buffer's puts, one
 * bounds-checked call a field, had been a quarter of the export.
 */
final class EntityFramePacket {
    private static final int MAX_QUADS = R2Abi.ENTITY_FRAME_MAX_QUADS;
    private static final int MAX_MATERIALS = R2Abi.ENTITY_FRAME_MAX_MATERIALS;
    private static final int MAX_NEW_TEXTURES = R2Abi.ENTITY_FRAME_MAX_NEW_TEXTURES;
    private static final int FRAME = R2Abi.PACKET_HEADER_BYTES;
    private static final int TEXTURES = FRAME + R2Abi.ENTITY_FRAME_BYTES;
    private static final int TABLES_END = TEXTURES
        + MAX_NEW_TEXTURES * (R2Abi.ENTITY_TEXTURE_BYTES + R2Abi.ENTITY_TEXTURE_ID_MAX_BYTES)
        + MAX_MATERIALS * R2Abi.ENTITY_MATERIAL_BYTES;
    private static final int RECORD = R2Abi.ENTITY_RECORD_BYTES;
    private static final int RECORD_WORDS = RECORD / 4;
    private static final int QUAD = R2Abi.ENTITY_QUAD_BYTES;
    // A quad's words: its corners' float bits, its four packed UVs, its material.
    private static final int QUAD_WORDS = QUAD / 4;
    private static final int MAX_MASKS = R2Abi.ENTITY_FRAME_MAX_WATER_MASKS;
    private static final int MASK_FLOATS = EntityFrameLane.MASK_FLOATS;
    // Open-addressed tables at most half full.
    private static final int MATERIAL_SLOTS = MAX_MATERIALS * 2;

    // An entity has a quad at least, so a frame has at most as many records.
    private final ByteBuffer buffer = R2PacketWriter.allocatePacket(
        TABLES_END - FRAME + MAX_QUADS * (RECORD + QUAD) + MAX_MASKS * R2Abi.ENTITY_WATER_MASK_BYTES);
    // The packet as words, for copying the lanes' quads in.
    private final IntBuffer words = buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
    final int[] omitted = new int[R2Abi.ENTITY_OMIT_COUNT];

    private int origin0;
    private int origin1;
    private int origin2;
    private int entityCount;
    private int quadCount;
    // The water mask boxes (R2EntityWaterMask) of the entities taken.
    private final float[] masks = new float[MAX_MASKS * MASK_FLOATS];
    private int maskCount;
    // The entities' records (R2EntityRecord), as words.
    private int[] records = new int[64 * RECORD_WORDS];

    // The merged quads in order, as runs of one lane's quads.
    private EntityFrameLane[] spanLane = new EntityFrameLane[64];
    private int[] spanFirst = new int[64];
    private int[] spanQuads = new int[64];
    private int spanCount;

    // Materials: (color << 32 | alpha cutoff << 12 | texture) in index order,
    // found through slots stamped with the frame.
    private final long[] materialKeys = new long[MAX_MATERIALS];
    private final int[] materialSlot = new int[MAX_MATERIALS];
    private final int[] materialSlotIndex = new int[MATERIAL_SLOTS];
    private final int[] materialSlotFrame = new int[MATERIAL_SLOTS];
    private int materialCount;
    private int lastMaterial = -1;
    private int frameStamp;

    // Texture indices of one resource generation: [0, accepted) are registered
    // natively, [accepted, textureCount) are new in this packet.
    private final HashMap<String, Integer> textureIndex = new HashMap<>();
    private final String[] textureIds = new String[R2Abi.ENTITY_TEXTURE_CAPACITY];
    private final byte[][] textureIdBytes = new byte[R2Abi.ENTITY_TEXTURE_CAPACITY][];
    private long textureGeneration;
    private int acceptedTextures;
    private int textureCount;

    ByteBuffer buffer() {
        return buffer;
    }

    void begin(long resourceGeneration, int x, int y, int z) {
        if (resourceGeneration != textureGeneration) {
            // Native forgets every texture with the generation.
            textureIndex.clear();
            Arrays.fill(textureIds, null);
            Arrays.fill(textureIdBytes, null);
            textureGeneration = resourceGeneration;
            acceptedTextures = 0;
            textureCount = 0;
        }
        origin0 = x;
        origin1 = y;
        origin2 = z;
        entityCount = 0;
        quadCount = 0;
        maskCount = 0;
        materialCount = 0;
        lastMaterial = -1;
        Arrays.fill(spanLane, 0, spanCount, null);
        spanCount = 0;
        Arrays.fill(omitted, 0);
        if (++frameStamp == 0) {
            Arrays.fill(materialSlotFrame, 0);
            frameStamp = 1;
        }
    }

    void omit(int reason, int count) {
        omitted[reason] += count;
    }

    // The frame's next entity, as its lane recorded it from its state: taken
    // whole, or left out and counted when it threw or would pass a cap, its
    // textures and materials then unregistered. False when it was left out.
    boolean merge(EntityFrameLane lane, int record, EntityRenderState state) {
        Entity entity = ((CemEntityHolder) state).renderer$cemEntity();
        return merge(lane, record, entity != null ? entity.getId() : 0, entity != null ? R2Abi.ENTITY_RECORD_ID : 0,
            state.x, state.y, state.z);
    }

    // A block entity, which has no id to follow it by, its motion none.
    boolean mergeBlockEntity(EntityFrameLane lane, int record, net.minecraft.core.BlockPos at) {
        return merge(lane, record, 0, 0, at.getX(), at.getY(), at.getZ());
    }

    // One of the camera's hands (EntityFrameHands), its flags its own and its
    // position where its light stands.
    boolean mergeHand(EntityFrameLane lane, int record, int id, int flags, double x, double y, double z) {
        return merge(lane, record, id, flags, x, y, z);
    }

    private boolean merge(EntityFrameLane lane, int record, int id, int idFlag, double x, double y, double z) {
        int outcome = lane.outcome(record);
        if (outcome == EntityFrameLane.THREW) {
            omitted[R2Abi.ENTITY_OMIT_EXCEPTION]++;
            return false;
        }
        if (outcome == EntityFrameLane.OVERFLOWED) {
            omitted[R2Abi.ENTITY_OMIT_BUDGET]++;
            return false;
        }
        int markMaterials = materialCount;
        int markTextures = textureCount;
        boolean fits = true;
        for (int k = lane.firstTexture(record), end = k + lane.textures(record); fits && k < end; k++) {
            int texture = lane.namedTextures[k];
            int index = texture(lane.textureIds[texture], lane.textureBytes[texture]);
            fits = index >= 0;
            lane.packetTexture[texture] = index;
        }
        for (int k = lane.firstMaterial(record), end = k + lane.materials(record); fits && k < end; k++) {
            int material = lane.namedMaterials[k];
            long key = lane.materialKeys[material];
            int high = (int) (key >>> 32);
            int index = material(lane.packetTexture[(int) (key & 0xFFFFF)], high | 0xFF000000,
                (int) ((key >>> 24) & 0xFF),
                (int) ((key >>> 20) & R2Abi.ENTITY_MATERIAL_EMISSION_MASK) | (high >>> 24) << 4);
            fits = index >= 0;
            lane.packetMaterial[material] = index;
        }
        int quads = lane.quads(record);
        if (!fits || quads > MAX_QUADS - quadCount) {
            for (int index = markMaterials; index < materialCount; index++) {
                materialSlotFrame[materialSlot[index]] = 0;
            }
            materialCount = markMaterials;
            lastMaterial = -1;
            forgetTextures(markTextures);
            omitted[R2Abi.ENTITY_OMIT_BUDGET]++;
            return false;
        }
        for (int reason = 0, at = record * omitted.length; reason < omitted.length; reason++, at++) {
            omitted[reason] += lane.recordOmitted[at];
        }
        // Its water mask, which keeps the water's surface out of it whether or
        // not its quads are traced; the boxes past the frame's are counted.
        for (int k = lane.firstMask(record), end = k + lane.masks(record); k < end; k++) {
            if (maskCount == MAX_MASKS) {
                omitted[R2Abi.ENTITY_OMIT_WATER_MASK]++;
                continue;
            }
            System.arraycopy(lane.maskFloats, k * MASK_FLOATS, masks, maskCount * MASK_FLOATS, MASK_FLOATS);
            maskCount++;
        }
        if (quads == 0) {
            return true;
        }
        lane.remapMaterials(record);
        int first = lane.firstQuad(record);
        int last = spanCount - 1;
        if (last >= 0 && spanLane[last] == lane && spanFirst[last] + spanQuads[last] == first) {
            spanQuads[last] += quads;
        } else {
            if (spanCount == spanFirst.length) {
                spanLane = Arrays.copyOf(spanLane, spanCount * 2);
                spanFirst = Arrays.copyOf(spanFirst, spanCount * 2);
                spanQuads = Arrays.copyOf(spanQuads, spanCount * 2);
            }
            spanLane[spanCount] = lane;
            spanFirst[spanCount] = first;
            spanQuads[spanCount] = quads;
            spanCount++;
        }
        if ((entityCount + 1) * RECORD_WORDS > records.length) {
            records = Arrays.copyOf(records, records.length * 2);
        }
        int at = entityCount * RECORD_WORDS;
        records[at] = id;
        records[at + 1] = idFlag;
        records[at + 2] = quads;
        records[at + 3] = Float.floatToRawIntBits((float) (x - origin0));
        records[at + 4] = Float.floatToRawIntBits((float) (y - origin1));
        records[at + 5] = Float.floatToRawIntBits((float) (z - origin2));
        quadCount += quads;
        entityCount++;
        return true;
    }

    // The index of the texture with this file id, registering it with this
    // packet; -1 when the generation's indices or the packet's new textures
    // are used up.
    private int texture(String id, byte[] idBytes) {
        Integer known = textureIndex.get(id);
        if (known != null) {
            return known;
        }
        if (textureCount == textureIds.length || textureCount - acceptedTextures == MAX_NEW_TEXTURES) {
            return -1;
        }
        int index = textureCount++;
        textureIndex.put(id, index);
        textureIds[index] = id;
        textureIdBytes[index] = idBytes;
        return index;
    }

    // The index of the material, adding it; -1 when the frame has no room.
    // Its key holds the texture in 12 bits, the cutoff in the 8 above and
    // the flags in the 12 above those.
    private int material(int texture, int color, int alphaCutoff, int flags) {
        long key = ((long) color << 32) | ((long) flags << 20) | ((long) alphaCutoff << 12) | texture;
        if (lastMaterial >= 0 && materialKeys[lastMaterial] == key) {
            return lastMaterial;
        }
        int slot = EntityFrameLane.mix(Long.hashCode(key)) & (MATERIAL_SLOTS - 1);
        while (materialSlotFrame[slot] == frameStamp) {
            int index = materialSlotIndex[slot];
            if (materialKeys[index] == key) {
                lastMaterial = index;
                return index;
            }
            slot = (slot + 1) & (MATERIAL_SLOTS - 1);
        }
        if (materialCount == MAX_MATERIALS) {
            return -1;
        }
        int index = materialCount++;
        materialKeys[index] = key;
        materialSlot[index] = slot;
        materialSlotIndex[slot] = index;
        materialSlotFrame[slot] = frameStamp;
        lastMaterial = index;
        return index;
    }

    // Lays out the packet and returns its bytes.
    int finish(long sequence, long frameId, long worldGeneration, long resourceGeneration) {
        int newTextures = textureCount - acceptedTextures;
        int ids = TEXTURES + newTextures * R2Abi.ENTITY_TEXTURE_BYTES;
        int idBytes = 0;
        for (int i = 0; i < newTextures; i++) {
            int index = acceptedTextures + i;
            byte[] id = textureIdBytes[index];
            int entry = TEXTURES + i * R2Abi.ENTITY_TEXTURE_BYTES;
            buffer.putInt(entry, idBytes);
            buffer.putInt(entry + 4, id.length);
            buffer.putInt(entry + 8, index);
            buffer.putInt(entry + 12, R2Abi.ENTITY_TEXTURE_KIND_FILE);
            buffer.put(ids + idBytes, id);
            idBytes += id.length;
        }
        int materials = ids + ((idBytes + 3) & ~3);
        for (int at = ids + idBytes; at < materials; at++) {
            buffer.put(at, (byte) 0);
        }
        for (int index = 0; index < materialCount; index++) {
            long key = materialKeys[index];
            int at = materials + index * R2Abi.ENTITY_MATERIAL_BYTES;
            buffer.putInt(at, (int) (key & 0xFFF));
            buffer.putInt(at + 4, (int) (key >>> 32));
            buffer.putInt(at + 8, (int) ((key >>> 12) & 0xFF));
            buffer.putInt(at + 12, (int) ((key >>> 20) & 0xFFF));
        }
        int entities = materials + materialCount * R2Abi.ENTITY_MATERIAL_BYTES;
        words.put(entities / 4, records, 0, entityCount * RECORD_WORDS);
        int quads = entities + entityCount * RECORD;
        for (int span = 0, word = quads / 4; span < spanCount; span++) {
            words.put(word, spanLane[span].quadWords, spanFirst[span] * QUAD_WORDS, spanQuads[span] * QUAD_WORDS);
            word += spanQuads[span] * QUAD_WORDS;
        }
        int waterMasks = quads + quadCount * QUAD;
        for (int i = 0; i < maskCount * MASK_FLOATS; i++) {
            buffer.putFloat(waterMasks + i * 4, masks[i]);
        }
        buffer.putInt(FRAME, origin0);
        buffer.putInt(FRAME + 4, origin1);
        buffer.putInt(FRAME + 8, origin2);
        buffer.putInt(FRAME + 12, entityCount);
        buffer.putInt(FRAME + 16, quadCount);
        buffer.putInt(FRAME + 20, materialCount);
        buffer.putInt(FRAME + 24, newTextures);
        buffer.putInt(FRAME + 28, idBytes);
        buffer.putInt(FRAME + 32, maskCount);
        for (int reason = 0; reason < omitted.length; reason++) {
            buffer.putInt(FRAME + 36 + reason * 4, omitted[reason]);
        }
        int payload = waterMasks + maskCount * R2Abi.ENTITY_WATER_MASK_BYTES - FRAME;
        R2PacketWriter.writeHeader(buffer, R2Abi.SCHEMA_HASH_ENTITY_FRAME, sequence, frameId,
            worldGeneration, resourceGeneration, R2Abi.PKT_ENTITY_FRAME, payload);
        return FRAME + payload;
    }

    // Native kept the packet: its textures are registered.
    void accepted() {
        acceptedTextures = textureCount;
    }

    // Native refused the packet and registered none of its textures: the
    // next packet registers them again.
    void refused() {
        forgetTextures(acceptedTextures);
    }

    private void forgetTextures(int count) {
        for (int index = count; index < textureCount; index++) {
            textureIndex.remove(textureIds[index]);
            textureIds[index] = null;
            textureIdBytes[index] = null;
        }
        textureCount = count;
    }
}
