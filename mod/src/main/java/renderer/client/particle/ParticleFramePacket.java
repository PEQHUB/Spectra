package renderer.client.particle;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.HashMap;
import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;

/**
 * One camera frame's PARTICLE_FRAME packet (r2_packet.h), written into a
 * direct buffer made once for the caps. Quads are written to a staging region
 * past the largest texture and material tables and move down behind the real
 * ones in finish(). Every table is preallocated, so a frame allocates nothing;
 * a texture id costs one map entry when it is first registered.
 *
 * <p>Each particle is a transaction: beginParticle() marks every cursor and
 * table, rollbackParticle() returns them to the mark.
 */
final class ParticleFramePacket {
    // A sprite's file: its id, the id's bytes, and the grid of frames the
    // file holds, columns | rows << 16. NO_FILE has no id.
    record TextureFile(String id, byte[] bytes, int frames) {
    }

    static final TextureFile NO_FILE = new TextureFile(null, null, 0);

    private static final int MAX_QUADS = R2Abi.PARTICLE_FRAME_MAX_QUADS;
    private static final int MAX_MATERIALS = R2Abi.PARTICLE_FRAME_MAX_MATERIALS;
    private static final int MAX_NEW_TEXTURES = R2Abi.PARTICLE_FRAME_MAX_NEW_TEXTURES;
    private static final int FRAME = R2Abi.PACKET_HEADER_BYTES;
    private static final int TEXTURES = FRAME + R2Abi.PARTICLE_FRAME_BYTES;
    private static final int STAGED_QUADS = TEXTURES
        + MAX_NEW_TEXTURES * (R2Abi.PARTICLE_TEXTURE_BYTES + R2Abi.PARTICLE_TEXTURE_ID_MAX_BYTES)
        + MAX_MATERIALS * R2Abi.PARTICLE_MATERIAL_BYTES;
    private static final int QUAD = R2Abi.PARTICLE_QUAD_BYTES;
    // Open-addressed table at most half full.
    private static final int MATERIAL_SLOTS = MAX_MATERIALS * 2;

    private final ByteBuffer buffer =
        R2PacketWriter.allocatePacket(STAGED_QUADS - FRAME + MAX_QUADS * QUAD);
    private final ByteBuffer staged = buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN);
    private final int[] omitted = new int[R2Abi.PARTICLE_OMIT_COUNT];

    private int origin0;
    private int origin1;
    private int origin2;
    private int particleCount;
    private int quadCount;
    private boolean overflow;

    // Materials: (emission level << 32 | flags << 16 | texture) in index
    // order, found through slots stamped with the frame.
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
    private final TextureFile[] textures = new TextureFile[R2Abi.PARTICLE_TEXTURE_CAPACITY];
    private long textureGeneration;
    private int acceptedTextures;
    private int textureCount;

    private int markQuads;
    private int markMaterials;
    private int markTextures;
    private final int[] markOmitted = new int[R2Abi.PARTICLE_OMIT_COUNT];

    ByteBuffer buffer() {
        return buffer;
    }

    // The resource generation the packet's texture indices belong to.
    long generation() {
        return textureGeneration;
    }

    void begin(long resourceGeneration, int x, int y, int z) {
        if (resourceGeneration != textureGeneration) {
            // Native forgets every texture with the generation.
            textureIndex.clear();
            Arrays.fill(textures, null);
            textureGeneration = resourceGeneration;
            acceptedTextures = 0;
            textureCount = 0;
        } else {
            // A capture no render sent registered nothing.
            forgetTextures(acceptedTextures);
        }
        origin0 = x;
        origin1 = y;
        origin2 = z;
        particleCount = 0;
        quadCount = 0;
        materialCount = 0;
        lastMaterial = -1;
        overflow = false;
        Arrays.fill(omitted, 0);
        if (++frameStamp == 0) {
            Arrays.fill(materialSlotFrame, 0);
            frameStamp = 1;
        }
    }

    void omit(int reason) {
        omitted[reason]++;
    }

    void omit(int reason, int count) {
        omitted[reason] += count;
    }

    void beginParticle() {
        markQuads = quadCount;
        markMaterials = materialCount;
        markTextures = textureCount;
        System.arraycopy(omitted, 0, markOmitted, 0, omitted.length);
        overflow = false;
    }

    // A quad, material or texture did not fit: the particle is rolled back.
    boolean overflowed() {
        return overflow;
    }

    // Whether the particle kept a quad.
    boolean endParticle() {
        if (quadCount == markQuads) {
            return false;
        }
        particleCount++;
        return true;
    }

    void rollbackParticle() {
        quadCount = markQuads;
        for (int index = markMaterials; index < materialCount; index++) {
            materialSlotFrame[materialSlot[index]] = 0;
        }
        materialCount = markMaterials;
        lastMaterial = -1;
        forgetTextures(markTextures);
        System.arraycopy(markOmitted, 0, omitted, 0, omitted.length);
        overflow = false;
    }

    // The index of the texture with this file, registering it with this
    // packet; -1 when the generation's indices or the packet's new textures
    // are used up.
    int texture(TextureFile file) {
        Integer known = textureIndex.get(file.id());
        if (known != null) {
            return known;
        }
        if (textureCount == textures.length || textureCount - acceptedTextures == MAX_NEW_TEXTURES) {
            overflow = true;
            return -1;
        }
        int index = textureCount++;
        textureIndex.put(file.id(), index);
        textures[index] = file;
        return index;
    }

    // The index of the material, adding it; -1 when the frame has no room.
    int material(int texture, int flags, int emissionLevel) {
        long key = ((long) emissionLevel << 32) | ((long) flags << 16) | texture;
        if (lastMaterial >= 0 && materialKeys[lastMaterial] == key) {
            return lastMaterial;
        }
        int slot = mix(Long.hashCode(key)) & (MATERIAL_SLOTS - 1);
        while (materialSlotFrame[slot] == frameStamp) {
            int index = materialSlotIndex[slot];
            if (materialKeys[index] == key) {
                lastMaterial = index;
                return index;
            }
            slot = (slot + 1) & (MATERIAL_SLOTS - 1);
        }
        if (materialCount == MAX_MATERIALS) {
            overflow = true;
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

    // Adds the quad: 12 corner floats, its motion, emission scale, 4 packed
    // UVs, colour, light and material.
    void quad(
        float[] corners, float motionX, float motionY, float motionZ, float emissionScale, int[] uvs,
        int color, int light, int material) {
        if (overflow) {
            return;
        }
        if (quadCount == MAX_QUADS) {
            overflow = true;
            return;
        }
        int at = STAGED_QUADS + quadCount * QUAD;
        for (int i = 0; i < 12; i++) {
            buffer.putFloat(at + i * 4, corners[i]);
        }
        buffer.putFloat(at + 48, motionX);
        buffer.putFloat(at + 52, motionY);
        buffer.putFloat(at + 56, motionZ);
        buffer.putFloat(at + 60, emissionScale);
        for (int i = 0; i < 4; i++) {
            buffer.putInt(at + 64 + i * 4, uvs[i]);
        }
        buffer.putInt(at + 80, color);
        buffer.putInt(at + 84, light);
        buffer.putInt(at + 88, material);
        quadCount++;
    }

    // Lays out the packet and returns its bytes.
    int finish(long sequence, long frameId, long worldGeneration, long resourceGeneration) {
        int newTextures = textureCount - acceptedTextures;
        int ids = TEXTURES + newTextures * R2Abi.PARTICLE_TEXTURE_BYTES;
        int idBytes = 0;
        for (int i = 0; i < newTextures; i++) {
            int index = acceptedTextures + i;
            TextureFile file = textures[index];
            int entry = TEXTURES + i * R2Abi.PARTICLE_TEXTURE_BYTES;
            buffer.putInt(entry, idBytes);
            buffer.putInt(entry + 4, file.bytes().length);
            buffer.putInt(entry + 8, index);
            buffer.putInt(entry + 12, file.frames());
            buffer.put(ids + idBytes, file.bytes());
            idBytes += file.bytes().length;
        }
        int materials = ids + ((idBytes + 3) & ~3);
        for (int at = ids + idBytes; at < materials; at++) {
            buffer.put(at, (byte) 0);
        }
        for (int index = 0; index < materialCount; index++) {
            long key = materialKeys[index];
            int at = materials + index * R2Abi.PARTICLE_MATERIAL_BYTES;
            buffer.putInt(at, (int) (key & 0xFFFF));
            buffer.putInt(at + 4, (int) ((key >>> 16) & 0xFFFF));
            buffer.putFloat(at + 8, (float) (key >>> 32));
        }
        int quads = materials + materialCount * R2Abi.PARTICLE_MATERIAL_BYTES;
        if (quadCount > 0) {
            buffer.put(quads, staged, STAGED_QUADS, quadCount * QUAD);
        }
        buffer.putInt(FRAME, origin0);
        buffer.putInt(FRAME + 4, origin1);
        buffer.putInt(FRAME + 8, origin2);
        buffer.putInt(FRAME + 12, particleCount);
        buffer.putInt(FRAME + 16, quadCount);
        buffer.putInt(FRAME + 20, materialCount);
        buffer.putInt(FRAME + 24, newTextures);
        buffer.putInt(FRAME + 28, idBytes);
        for (int reason = 0; reason < omitted.length; reason++) {
            buffer.putInt(FRAME + 32 + reason * 4, omitted[reason]);
        }
        int payload = quads + quadCount * QUAD - FRAME;
        R2PacketWriter.writeHeader(buffer, R2Abi.SCHEMA_HASH_PARTICLE_FRAME, sequence, frameId,
            worldGeneration, resourceGeneration, R2Abi.PKT_PARTICLE_FRAME, payload);
        return FRAME + payload;
    }

    // Native kept the packet: its textures are registered.
    void accepted() {
        acceptedTextures = textureCount;
    }

    // Native refused the packet, or no render sent it: none of its textures
    // were registered, and the next packet registers them again.
    void refused() {
        forgetTextures(acceptedTextures);
    }

    private void forgetTextures(int count) {
        for (int index = count; index < textureCount; index++) {
            textureIndex.remove(textures[index].id());
            textures[index] = null;
        }
        textureCount = count;
    }

    private static int mix(int hash) {
        hash ^= hash >>> 16;
        hash *= 0x7feb352d;
        hash ^= hash >>> 15;
        hash *= 0x846ca68b;
        return hash ^ (hash >>> 16);
    }
}
