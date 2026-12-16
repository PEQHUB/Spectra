package renderer.client.entity;

import com.mojang.blaze3d.vertex.PoseStack;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderDispatcher;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import renderer.client.cem.CemEntityHolder;
import renderer.seam.R2Abi;

/**
 * One thread's share of a frame's entity export (EntityFrameLanes): the
 * entities it is given, drawn in frame order through its own pose stack and
 * collector, each staged as a record of what drawing it into the frame's
 * packet does: the textures and materials it names, in the order it first
 * names them, its quads and its omissions. EntityFramePacket.merge replays
 * the records in the frame's entity order, so the packet is the one a single
 * thread would have made.
 *
 * <p>The lane's tables are its own, cleared every frame, and hold whatever
 * its entities name: the packet's caps are the frame's, applied at the
 * merge. Only an entity that alone exceeds a cap is settled here, as it would
 * overflow any packet. A lane stops once it holds a frame's quads; the
 * entities it did not reach are drawn at the merge (EntityFrameLanes.merge),
 * one at a time, and keep their quads here only if the packet takes them.
 */
final class EntityFrameLane {
    private static final int QUAD_WORDS = R2Abi.ENTITY_QUAD_BYTES / 4;
    private static final int OMITS = R2Abi.ENTITY_OMIT_COUNT;
    // A lane holding this many quads draws no more before the merge.
    private static final int STOP_QUADS = R2Abi.ENTITY_FRAME_MAX_QUADS;
    // A lane material's key holds its texture in 20 bits, its emission in
    // the 4 above.
    private static final int MAX_LANE_TEXTURES = 1 << 20;

    // A record's outcome.
    static final int DRAWN = 0;
    static final int THREW = 1;
    static final int OVERFLOWED = 2;

    // A record: its outcome; its first quad and quad count; where its named
    // textures and materials start in namedTextures and namedMaterials, and
    // how many; its first water mask box and their count.
    private static final int RECORD = 9;
    private static final int OUTCOME = 0;
    private static final int FIRST_QUAD = 1;
    private static final int QUADS = 2;
    private static final int FIRST_TEXTURE = 3;
    private static final int TEXTURES = 4;
    private static final int FIRST_MATERIAL = 5;
    private static final int MATERIALS = 6;
    private static final int FIRST_MASK = 7;
    private static final int MASKS = 8;
    // A water mask box's floats: its corner, then its three edges (R2EntityWaterMask).
    static final int MASK_FLOATS = R2Abi.ENTITY_WATER_MASK_BYTES / 4;

    final PoseStack pose = new PoseStack();
    final EntityFrameCollector collector = EntityFrameCollector.create(this);

    // The frame's entities this lane draws, by index in the frame, ascending.
    int[] work = new int[64];
    int workCount;
    // Set by the render thread to hand a worker its share, and whether the
    // worker sleeps (EntityFrameLanes).
    volatile int job;
    volatile boolean sleeping;
    // A worker's failure outside every entity's own: the frame cannot be
    // merged.
    Throwable failure;

    // Quads as the packet holds them, but for the material word: a lane
    // material until merge sets the packet's.
    int[] quadWords = new int[1024 * QUAD_WORDS];
    private int quadCount;

    // Water mask boxes as the packet holds them (EntityFrameCollector.waterMask).
    float[] maskFloats = new float[8 * MASK_FLOATS];
    private int maskCount;

    // Textures by file id, each with the packet's index merge gave it.
    private final HashMap<String, Integer> textureIndex = new HashMap<>();
    String[] textureIds = new String[64];
    byte[][] textureBytes = new byte[64][];
    int[] packetTexture = new int[64];
    private int[] textureEntity = new int[64];
    private int textureCount;

    // Materials: (color << 32 | alpha cutoff << 24 | lane texture), found
    // through open-addressed slots stamped with the frame, at most half full.
    long[] materialKeys = new long[256];
    int[] packetMaterial = new int[256];
    private int[] materialEntity = new int[256];
    private int materialCount;
    private int[] materialSlotIndex = new int[512];
    private int[] materialSlotFrame = new int[512];
    private int frameStamp;
    private int lastMaterial = -1;

    // The records, one an entity drawn, and the names each made first; the
    // first `planned` are of the lane's work, in its order.
    private int[] records = new int[64 * RECORD];
    int[] recordOmitted = new int[64 * OMITS];
    long[] recordNanos = new long[64];
    int recordCount;
    int planned;
    int[] namedTextures = new int[64];
    private int namedTextureCount;
    int[] namedMaterials = new int[256];
    private int namedMaterialCount;

    // The entity being drawn: its record, whether it alone exceeds a cap,
    // and its quads by their corners, in slots stamped with the entity (one
    // entity's quads are ever compared, so the table is sized to the entity,
    // at most half full, and doubles when its quads outgrow it).
    private int record;
    private boolean overflow;
    private int entityFirstQuad;
    private int entityStamp;
    private int[] quadSlotIndex = new int[1024];
    private int[] quadSlotEntity = new int[1024];

    void beginFrame() {
        workCount = 0;
        failure = null;
        quadCount = 0;
        maskCount = 0;
        recordCount = 0;
        planned = 0;
        namedTextureCount = 0;
        namedMaterialCount = 0;
        textureIndex.clear();
        textureCount = 0;
        materialCount = 0;
        lastMaterial = -1;
        if (++frameStamp == 0) {
            Arrays.fill(materialSlotFrame, 0);
            frameStamp = 1;
        }
    }

    void assign(int entity) {
        if (workCount == work.length) {
            work = Arrays.copyOf(work, workCount * 2);
        }
        work[workCount++] = entity;
    }

    // Draws the lane's entities in their order, until it holds a frame's
    // quads.
    void run(
        List<EntityRenderState> states,
        CameraRenderState camera,
        EntityRenderDispatcher dispatcher,
        int originX,
        int originY,
        int originZ) {
        long start = System.nanoTime();
        for (int w = 0; w < workCount && quadCount < STOP_QUADS; w++) {
            start = draw(states.get(work[w]), camera, dispatcher, originX, originY, originZ, start);
        }
        planned = recordCount;
    }

    // Draws the entity as the lane's next record, timed from `start`, and
    // returns when it ended. One that throws is unwound and recorded as
    // thrown; it is not drawn again. The collector lets go of the entity.
    long draw(
        EntityRenderState state,
        CameraRenderState camera,
        EntityRenderDispatcher dispatcher,
        int originX,
        int originY,
        int originZ,
        long start) {
        beginEntity();
        collector.reset(((CemEntityHolder) state).renderer$cemEntity());
        collector.feet((float) (state.x - originX), (float) (state.y - originY), (float) (state.z - originZ));
        int outcome;
        try {
            dispatcher.submit(state, camera, state.x - originX, state.y - originY, state.z - originZ,
                pose, collector);
            outcome = overflow ? OVERFLOWED : DRAWN;
        } catch (Throwable thrown) {
            // The dispatcher throws without popping its pose.
            while (!pose.isEmpty()) {
                pose.popPose();
            }
            pose.setIdentity();
            outcome = THREW;
        } finally {
            collector.reset(null);
        }
        long end = System.nanoTime();
        endEntity(outcome, end - start);
        return end;
    }

    // A block entity as the lane's next record, as LevelRenderer.submitBlockEntities does.
    void drawBlockEntity(
        BlockEntityRenderState state,
        CameraRenderState camera,
        BlockEntityRenderDispatcher dispatcher,
        int originX,
        int originY,
        int originZ) {
        long start = System.nanoTime();
        beginEntity();
        collector.reset(null);
        int outcome;
        try {
            pose.pushPose();
            pose.translate(state.blockPos.getX() - originX, state.blockPos.getY() - originY, state.blockPos.getZ() - originZ);
            dispatcher.submit(state, pose, collector, camera);
            pose.popPose();
            outcome = overflow ? OVERFLOWED : DRAWN;
        } catch (Throwable thrown) {
            while (!pose.isEmpty()) {
                pose.popPose();
            }
            pose.setIdentity();
            outcome = THREW;
        }
        endEntity(outcome, System.nanoTime() - start);
    }

    // One of the camera's hands as the lane's next record (EntityFrameHands),
    // begun and ended around vanilla's draw of it.
    void beginHand() {
        beginEntity();
        collector.reset(null);
    }

    void endHand(int outcome) {
        endEntity(outcome == DRAWN && overflow ? OVERFLOWED : outcome, 0L);
    }

    // The centre of the box about a record's corners, less the origin; false
    // for a record without quads.
    boolean centre(int record, double[] out) {
        int count = quads(record);
        if (count == 0) {
            return false;
        }
        float[] low = {Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE};
        float[] high = {-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE};
        for (int q = firstQuad(record), end = q + count; q < end; q++) {
            for (int i = 0; i < 12; i++) {
                float value = Float.intBitsToFloat(quadWords[q * QUAD_WORDS + i]);
                low[i % 3] = Math.min(low[i % 3], value);
                high[i % 3] = Math.max(high[i % 3], value);
            }
        }
        for (int axis = 0; axis < 3; axis++) {
            out[axis] = 0.5 * ((double) low[axis] + high[axis]);
        }
        return true;
    }

    // The last record, drawn at the merge and left out of the packet, gives
    // back its quads and names.
    void dropLast() {
        int at = --recordCount * RECORD;
        quadCount = records[at + FIRST_QUAD];
        maskCount = records[at + FIRST_MASK];
        namedTextureCount = records[at + FIRST_TEXTURE];
        namedMaterialCount = records[at + FIRST_MATERIAL];
    }

    private void beginEntity() {
        if (recordCount == recordNanos.length) {
            int capacity = recordCount * 2;
            records = Arrays.copyOf(records, capacity * RECORD);
            recordOmitted = Arrays.copyOf(recordOmitted, capacity * OMITS);
            recordNanos = Arrays.copyOf(recordNanos, capacity);
        }
        record = recordCount;
        Arrays.fill(recordOmitted, record * OMITS, (record + 1) * OMITS, 0);
        entityFirstQuad = quadCount;
        overflow = false;
        if (++entityStamp == 0) {
            Arrays.fill(quadSlotEntity, 0);
            Arrays.fill(textureEntity, 0);
            Arrays.fill(materialEntity, 0);
            entityStamp = 1;
        }
        int at = record * RECORD;
        records[at + FIRST_QUAD] = quadCount;
        records[at + FIRST_TEXTURE] = namedTextureCount;
        records[at + FIRST_MATERIAL] = namedMaterialCount;
        records[at + FIRST_MASK] = maskCount;
    }

    private void endEntity(int outcome, long nanos) {
        int at = record * RECORD;
        if (outcome != DRAWN) {
            // Nothing of it reaches the packet but its outcome.
            quadCount = entityFirstQuad;
            maskCount = records[at + FIRST_MASK];
            namedTextureCount = records[at + FIRST_TEXTURE];
            namedMaterialCount = records[at + FIRST_MATERIAL];
        }
        records[at + OUTCOME] = outcome;
        records[at + QUADS] = quadCount - entityFirstQuad;
        records[at + MASKS] = maskCount - records[at + FIRST_MASK];
        records[at + TEXTURES] = namedTextureCount - records[at + FIRST_TEXTURE];
        records[at + MATERIALS] = namedMaterialCount - records[at + FIRST_MATERIAL];
        recordNanos[record] = nanos;
        recordCount++;
    }

    int outcome(int record) {
        return records[record * RECORD + OUTCOME];
    }

    int firstQuad(int record) {
        return records[record * RECORD + FIRST_QUAD];
    }

    int quads(int record) {
        return records[record * RECORD + QUADS];
    }

    int firstTexture(int record) {
        return records[record * RECORD + FIRST_TEXTURE];
    }

    int textures(int record) {
        return records[record * RECORD + TEXTURES];
    }

    int firstMaterial(int record) {
        return records[record * RECORD + FIRST_MATERIAL];
    }

    int materials(int record) {
        return records[record * RECORD + MATERIALS];
    }

    int firstMask(int record) {
        return records[record * RECORD + FIRST_MASK];
    }

    int masks(int record) {
        return records[record * RECORD + MASKS];
    }

    // Adds a water mask box: its corner and three edges, less the origin.
    void waterMask(float[] box) {
        if (overflow) {
            return;
        }
        if ((maskCount + 1) * MASK_FLOATS > maskFloats.length) {
            maskFloats = Arrays.copyOf(maskFloats, maskFloats.length * 2);
        }
        System.arraycopy(box, 0, maskFloats, maskCount * MASK_FLOATS, MASK_FLOATS);
        maskCount++;
    }

    // The record's quads with the packet's materials merge gave their own.
    void remapMaterials(int record) {
        int end = (firstQuad(record) + quads(record)) * QUAD_WORDS;
        for (int at = firstQuad(record) * QUAD_WORDS + 16; at < end; at += QUAD_WORDS) {
            quadWords[at] = packetMaterial[quadWords[at]];
        }
    }

    void omit(int reason) {
        recordOmitted[record * OMITS + reason]++;
    }

    // The lane's index of the texture with this file id; -1 once the entity
    // names more textures than a generation holds, and for every name after:
    // nothing of it reaches the packet.
    int texture(String id, byte[] idBytes) {
        if (overflow) {
            return -1;
        }
        Integer known = textureIndex.get(id);
        int index;
        if (known != null) {
            index = known;
        } else {
            if (textureCount == MAX_LANE_TEXTURES) {
                overflow = true;
                return -1;
            }
            if (textureCount == textureIds.length) {
                int capacity = textureCount * 2;
                textureIds = Arrays.copyOf(textureIds, capacity);
                textureBytes = Arrays.copyOf(textureBytes, capacity);
                packetTexture = Arrays.copyOf(packetTexture, capacity);
                textureEntity = Arrays.copyOf(textureEntity, capacity);
            }
            index = textureCount++;
            textureIndex.put(id, index);
            textureIds[index] = id;
            textureBytes[index] = idBytes;
            textureEntity[index] = 0;
        }
        if (textureEntity[index] != entityStamp) {
            textureEntity[index] = entityStamp;
            if (namedTextureCount - records[record * RECORD + FIRST_TEXTURE] == R2Abi.ENTITY_TEXTURE_CAPACITY) {
                overflow = true;
                return -1;
            }
            if (namedTextureCount == namedTextures.length) {
                namedTextures = Arrays.copyOf(namedTextures, namedTextureCount * 2);
            }
            namedTextures[namedTextureCount++] = index;
        }
        return index;
    }

    // The lane's index of the material, glowing at the light level emission
    // (R2Abi.ENTITY_MATERIAL_EMISSION_MASK); -1 once the entity names more
    // materials than a frame holds, and for every name after.
    int material(int texture, int color, int alphaCutoff, int flags) {
        if (overflow) {
            return -1;
        }
        // Its colour's alpha, 255, gives way to the flags above its emission.
        long key = ((long) ((color & 0xFFFFFF) | (flags >>> 4) << 24) << 32) | ((long) alphaCutoff << 24)
            | ((long) (flags & R2Abi.ENTITY_MATERIAL_EMISSION_MASK) << 20) | texture;
        int index = lastMaterial >= 0 && materialKeys[lastMaterial] == key ? lastMaterial : findMaterial(key);
        lastMaterial = index;
        if (materialEntity[index] != entityStamp) {
            materialEntity[index] = entityStamp;
            if (namedMaterialCount - records[record * RECORD + FIRST_MATERIAL] == R2Abi.ENTITY_FRAME_MAX_MATERIALS) {
                overflow = true;
                return -1;
            }
            if (namedMaterialCount == namedMaterials.length) {
                namedMaterials = Arrays.copyOf(namedMaterials, namedMaterialCount * 2);
            }
            namedMaterials[namedMaterialCount++] = index;
        }
        return index;
    }

    private int findMaterial(long key) {
        int mask = materialSlotIndex.length - 1;
        int slot = mix(Long.hashCode(key)) & mask;
        while (materialSlotFrame[slot] == frameStamp) {
            int index = materialSlotIndex[slot];
            if (materialKeys[index] == key) {
                return index;
            }
            slot = (slot + 1) & mask;
        }
        if (materialCount == materialKeys.length) {
            int capacity = materialCount * 2;
            materialKeys = Arrays.copyOf(materialKeys, capacity);
            packetMaterial = Arrays.copyOf(packetMaterial, capacity);
            materialEntity = Arrays.copyOf(materialEntity, capacity);
        }
        int index = materialCount++;
        materialKeys[index] = key;
        materialEntity[index] = 0;
        materialSlotIndex[slot] = index;
        materialSlotFrame[slot] = frameStamp;
        if (materialCount * 2 > materialSlotIndex.length) {
            growMaterialSlots();
        }
        return index;
    }

    // Twice the slots, with the frame's materials placed again.
    private void growMaterialSlots() {
        materialSlotIndex = new int[materialSlotIndex.length * 2];
        materialSlotFrame = new int[materialSlotFrame.length * 2];
        int mask = materialSlotIndex.length - 1;
        for (int index = 0; index < materialCount; index++) {
            int slot = mix(Long.hashCode(materialKeys[index])) & mask;
            while (materialSlotFrame[slot] == frameStamp) {
                slot = (slot + 1) & mask;
            }
            materialSlotIndex[slot] = index;
            materialSlotFrame[slot] = frameStamp;
        }
    }

    // Adds the quad (12 corner floats, 4 packed UVs) unless an earlier quad of
    // the entity has exactly its corners: an overlay layer drawn over its base.
    // Its first and third corners tell an entity's quads apart; sameCorners
    // settles a collision.
    void quad(float[] corners, int[] uvs, int material) {
        if (overflow) {
            return;
        }
        if ((quadCount - entityFirstQuad + 1) * 2 > quadSlotIndex.length) {
            growQuadSlots();
        }
        int mask = quadSlotIndex.length - 1;
        int slot = quadSlot(Float.floatToRawIntBits(corners[0]), Float.floatToRawIntBits(corners[1]),
            Float.floatToRawIntBits(corners[2]), Float.floatToRawIntBits(corners[6]),
            Float.floatToRawIntBits(corners[7]), Float.floatToRawIntBits(corners[8])) & mask;
        while (quadSlotEntity[slot] == entityStamp) {
            int earlier = quadSlotIndex[slot];
            if (earlier >= entityFirstQuad && earlier < quadCount && sameCorners(earlier, corners)) {
                omit(R2Abi.ENTITY_OMIT_REPEATED_QUAD);
                return;
            }
            slot = (slot + 1) & mask;
        }
        if (quadCount - entityFirstQuad == R2Abi.ENTITY_FRAME_MAX_QUADS) {
            overflow = true;
            return;
        }
        if ((quadCount + 1) * QUAD_WORDS > quadWords.length) {
            quadWords = Arrays.copyOf(quadWords, quadWords.length * 2);
        }
        quadSlotIndex[slot] = quadCount;
        quadSlotEntity[slot] = entityStamp;
        int at = quadCount * QUAD_WORDS;
        for (int i = 0; i < 12; i++) {
            quadWords[at + i] = Float.floatToRawIntBits(corners[i]);
        }
        for (int i = 0; i < 4; i++) {
            quadWords[at + 12 + i] = uvs[i];
        }
        quadWords[at + 16] = material;
        quadCount++;
    }

    private boolean sameCorners(int quad, float[] corners) {
        int at = quad * QUAD_WORDS;
        for (int i = 0; i < 12; i++) {
            if (quadWords[at + i] != Float.floatToRawIntBits(corners[i])) {
                return false;
            }
        }
        return true;
    }

    // A quad's slot hash, from two opposite corners' bits.
    private static int quadSlot(int x0, int y0, int z0, int x2, int y2, int z2) {
        int hash = x0;
        hash = hash * 31 + y0;
        hash = hash * 31 + z0;
        hash = hash * 31 + x2;
        hash = hash * 31 + y2;
        hash = hash * 31 + z2;
        return mix(hash);
    }

    // Twice the slots, with the entity's quads so far placed again.
    private void growQuadSlots() {
        quadSlotIndex = new int[quadSlotIndex.length * 2];
        quadSlotEntity = new int[quadSlotEntity.length * 2];
        int mask = quadSlotIndex.length - 1;
        for (int quad = entityFirstQuad; quad < quadCount; quad++) {
            int at = quad * QUAD_WORDS;
            int slot = quadSlot(quadWords[at], quadWords[at + 1], quadWords[at + 2], quadWords[at + 6],
                quadWords[at + 7], quadWords[at + 8]) & mask;
            while (quadSlotEntity[slot] == entityStamp) {
                slot = (slot + 1) & mask;
            }
            quadSlotIndex[slot] = quad;
            quadSlotEntity[slot] = entityStamp;
        }
    }

    static int mix(int hash) {
        hash ^= hash >>> 16;
        hash *= 0x7feb352d;
        hash ^= hash >>> 15;
        hash *= 0x846ca68b;
        return hash ^ (hash >>> 16);
    }
}
