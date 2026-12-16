package renderer.client.particle;

import com.mojang.blaze3d.platform.NativeImage;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.IdentityHashMap;
import net.minecraft.client.Camera;
import net.minecraft.client.particle.Particle;
import net.minecraft.client.particle.SingleQuadParticle;
import net.minecraft.client.renderer.texture.MissingTextureAtlasSprite;
import net.minecraft.client.renderer.texture.SpriteContents;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.resources.Identifier;
import net.minecraft.util.LightCoordsUtil;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;
import org.joml.Quaternionf;
import org.joml.Vector3f;
import renderer.client.RendererClient;
import renderer.client.capture.section.ResourceSourceManifestCapture;
import renderer.client.nativebridge.RendererNative;
import renderer.client.spectra.SpectraSettings;
import renderer.mixin.SingleQuadParticleAccessor;
import renderer.mixin.SpriteContentsAccessor;
import renderer.seam.R2Abi;

/**
 * The camera frame's particles, sent to native once per rendered frame on the
 * render thread before beginFrame (R2_PKT_PARTICLE_FRAME). Vanilla extracts
 * them before GameRenderer.render stamps the frame: while the path tracer
 * draws the world, ParticleEngine.extract opens the packet at its camera
 * (ParticleEngineFrameMixin), each particle QuadParticleGroup extracts is one
 * transaction (QuadParticleGroupFrameMixin), and each quad
 * QuadParticleRenderState.add receives is posed as renderRotatedQuad draws it.
 * The render that follows claims the capture with its FRAME_SNAPSHOT, so
 * native traces it in that frame only. Nothing here throws: a particle that
 * does is left out and counted, and a frame whose capture fails sends no
 * packet.
 */
public final class ParticleFrameExport {
    private static final int CACHE_LIMIT = 4096;
    private static final int MAX_QUADS = R2Abi.PARTICLE_FRAME_MAX_QUADS;
    // renderRotatedQuad's corners in the order it emits them. Corners 0 and 1
    // take the particle's U1, 2 and 3 its U0; corners 0 and 3 take V1, 1 and
    // 2 V0.
    private static final float[] CORNER_X = {1.0f, 1.0f, -1.0f, -1.0f};
    private static final float[] CORNER_Y = {-1.0f, 1.0f, 1.0f, -1.0f};

    private static ParticleFramePacket packet;
    private static final IdentityHashMap<TextureAtlasSprite, ParticleFramePacket.TextureFile> files =
        new IdentityHashMap<>();
    private static final Quaternionf ROTATION = new Quaternionf();
    private static final Vector3f CORNER = new Vector3f();
    private static final float[] corners = new float[12];
    private static final int[] uvs = new int[4];

    // The capture vanilla's extraction is filling; one extracted since the
    // last render began; the one the current render may claim.
    private static boolean capturing;
    private static boolean extracted;
    private static boolean ready;
    private static double cameraX;
    private static double cameraY;
    private static double cameraZ;
    // The camera less the packet origin.
    private static double offsetX;
    private static double offsetY;
    private static double offsetZ;

    // The particle being extracted, its add() calls, and how it glows.
    private static SingleQuadParticle particle;
    private static boolean particleFailed;
    private static int particleQuads;
    private static int emissionLevel;
    private static int emissionFlags;
    private static float emissionScale;
    private static double centreX;
    private static double centreY;
    private static double centreZ;

    // The capture's particles and their centres, made with the packet: if
    // native keeps the frame, that is where each was in it.
    private static ParticleProvenance[] captured;
    private static double[] capturedCentres;
    private static int capturedCount;
    private static long lastSentFrame;

    private static Particle ticking;
    private static boolean ownLightOnly;
    // Set only around ClientLevel's weather particle call on the client thread.
    public static boolean weatherImpact;

    // The FRAME_SNAPSHOT this frame's camera went with; frame 0 for none.
    private static long frameId;
    private static long worldGeneration;
    private static long resourceGeneration;
    private static long sequence;
    private static boolean failureLogged;

    private ParticleFrameExport() {
    }

    public static void clearStamp() {
        frameId = 0L;
        // Only the capture extracted for this render can go with it.
        ready = extracted;
        extracted = false;
    }

    public static void stamp(long frame, long world, long resource) {
        frameId = ready ? frame : 0L;
        ready = false;
        worldGeneration = world;
        resourceGeneration = resource;
    }

    public static boolean capturing() {
        return capturing;
    }

    // True while ownLight reads a particle's light: Particle.getLightCoords
    // then gives 0 for the world's light at it.
    public static boolean ownLightOnly() {
        return ownLightOnly;
    }

    // The particle whose tick is running, null between ticks.
    public static void ticking(Particle parent) {
        ticking = parent;
    }

    // ParticleEngine.add: a particle made directly in another's tick, not by
    // type (a firework spark's trail), is of the type of the one that made it.
    public static void adopt(Particle made) {
        if (ticking != null && made instanceof ParticleProvenance child && child.renderer$type() == null) {
            child.renderer$setType(((ParticleProvenance) ticking).renderer$type());
        }
    }

    // ParticleEngine.extract, before its groups: the packet opens at the
    // camera vanilla extracts with, the one the frame's snapshot carries.
    // models counts the particles drawn as models.
    public static void beginExtraction(Camera camera, int models) {
        capturing = false;
        extracted = false;
        particle = null;
        try {
            if (packet == null) {
                // A particle in the packet has a quad in it.
                captured = new ParticleProvenance[MAX_QUADS];
                capturedCentres = new double[MAX_QUADS * 3];
                packet = new ParticleFramePacket();
            }
            Arrays.fill(captured, 0, capturedCount, null);
            capturedCount = 0;
            Vec3 position = camera.position();
            cameraX = position.x;
            cameraY = position.y;
            cameraZ = position.z;
            // Section-aligned, as ENTITY_FRAME's origin is.
            int originX = (int) Math.floor(cameraX / 16.0) * 16;
            int originY = (int) Math.floor(cameraY / 16.0) * 16;
            int originZ = (int) Math.floor(cameraZ / 16.0) * 16;
            offsetX = cameraX - originX;
            offsetY = cameraY - originY;
            offsetZ = cameraZ - originZ;
            long generation = ResourceSourceManifestCapture.currentGeneration();
            if (generation != packet.generation()) {
                files.clear();
            }
            packet.begin(generation, originX, originY, originZ);
            packet.omit(R2Abi.PARTICLE_OMIT_MODEL, models);
            capturing = true;
        } catch (Throwable failure) {
            fail(failure);
        }
    }

    public static void endExtraction() {
        particle = null;
        extracted = capturing;
        capturing = false;
    }

    public static void beginParticle(SingleQuadParticle extracting, float partialTick) {
        particle = extracting;
        particleFailed = false;
        particleQuads = 0;
        packet.beginParticle();
        try {
            ParticleProvenance provenance = (ParticleProvenance) extracting;
            BlockState block = provenance.renderer$blockState();
            int group;
            if (block != null) {
                // Its block's light already lights the scene; the debris
                // only glows where it is seen.
                emissionLevel = Math.clamp(block.getLightEmission(), 0, 15);
                group = emissionLevel > 0 ? ParticleEmission.blockGroup(block.getBlock()) : 0;
                emissionScale = 1.0f;
            } else {
                ParticleEmission.Profile profile = ParticleEmission.of(provenance.renderer$type());
                emissionLevel = profile.level();
                group = profile.group();
                emissionScale = profile.ramp() ? ownLight(provenance, partialTick) : 1.0f;
            }
            // A block's own sprite is matter, a shard that casts shadows,
            // however it glows.
            emissionFlags = group << R2Abi.PARTICLE_MATERIAL_BLACK_BODY_SHIFT
                | (block != null ? R2Abi.PARTICLE_MATERIAL_BLOCK : 0);
        } catch (Throwable thrown) {
            particleFailed = true;
        }
    }

    public static void particleThrew() {
        particleFailed = true;
    }

    public static void endParticle() {
        ParticleProvenance ended = (ParticleProvenance) particle;
        particle = null;
        if (particleFailed) {
            packet.rollbackParticle();
            packet.omit(R2Abi.PARTICLE_OMIT_EXCEPTION);
        } else if (packet.overflowed()) {
            packet.rollbackParticle();
            packet.omit(R2Abi.PARTICLE_OMIT_BUDGET, particleQuads);
        } else if (packet.endParticle()) {
            int at = capturedCount * 3;
            capturedCentres[at] = centreX;
            capturedCentres[at + 1] = centreY;
            capturedCentres[at + 2] = centreZ;
            captured[capturedCount++] = ended;
        }
    }

    // QuadParticleRenderState.add: x, y, z are the particle's position less
    // the camera, the quaternion faces it, and u0..v1 are its atlas UVs.
    public static void quad(
        SingleQuadParticle.Layer layer, float x, float y, float z, float qx, float qy, float qz, float qw,
        float scale, float u0, float u1, float v0, float v1, int color, int light) {
        if (!capturing) {
            return;
        }
        if (particle == null) {
            // A quad no particle extracted: its sprite, so its file, is unknown.
            packet.omit(R2Abi.PARTICLE_OMIT_TEXTURE);
            return;
        }
        particleQuads++;
        if (particleFailed || packet.overflowed()) {
            return;
        }
        try {
            // ProjectRain renders weather impacts with their falling drop and
            // surface response. Reference mode keeps Minecraft's sprite.
            if (((ParticleProvenance) particle).renderer$weatherImpact() && SpectraSettings.PATH_TRACER.value() == 0) {
                return;
            }
            TextureAtlasSprite sprite = ((SingleQuadParticleAccessor) particle).renderer$sprite();
            ParticleFramePacket.TextureFile file = sprite == null ? ParticleFramePacket.NO_FILE : file(sprite);
            if (file.id() == null) {
                packet.omit(R2Abi.PARTICLE_OMIT_TEXTURE);
                return;
            }
            int texture = packet.texture(file);
            int flags = emissionFlags | (layer.translucent() ? R2Abi.PARTICLE_MATERIAL_TRANSLUCENT : 0);
            int material = texture < 0 ? -1 : packet.material(texture, flags, emissionLevel);
            if (material < 0) {
                return;
            }
            // QuadParticleRenderState.renderVertex, in the same JOML calls.
            ROTATION.set(qx, qy, qz, qw);
            for (int i = 0; i < 4; i++) {
                CORNER.set(CORNER_X[i], CORNER_Y[i], 0.0f).rotate(ROTATION).mul(scale).add(x, y, z);
                corners[i * 3] = (float) (offsetX + CORNER.x);
                corners[i * 3 + 1] = (float) (offsetY + CORNER.y);
                corners[i * 3 + 2] = (float) (offsetZ + CORNER.z);
            }
            // The atlas UVs within the sprite's frame.
            float spriteU0 = sprite.getU0();
            float spriteV0 = sprite.getV0();
            float width = sprite.getU1() - spriteU0;
            float height = sprite.getV1() - spriteV0;
            int atU0 = unorm16((u0 - spriteU0) / width);
            int atU1 = unorm16((u1 - spriteU0) / width);
            int atV0 = unorm16((v0 - spriteV0) / height) << 16;
            int atV1 = unorm16((v1 - spriteV0) / height) << 16;
            uvs[0] = atU1 | atV1;
            uvs[1] = atU1 | atV0;
            uvs[2] = atU0 | atV0;
            uvs[3] = atU0 | atV1;
            ParticleProvenance provenance = (ParticleProvenance) particle;
            double worldX = cameraX + x;
            double worldY = cameraY + y;
            double worldZ = cameraZ + z;
            float motionX = 0.0f;
            float motionY = 0.0f;
            float motionZ = 0.0f;
            if (lastSentFrame != 0L && provenance.renderer$sentFrame() == lastSentFrame) {
                motionX = (float) (provenance.renderer$sentX() - worldX);
                motionY = (float) (provenance.renderer$sentY() - worldY);
                motionZ = (float) (provenance.renderer$sentZ() - worldZ);
            }
            centreX = worldX;
            centreY = worldY;
            centreZ = worldZ;
            packet.quad(corners, motionX, motionY, motionZ, emissionScale, uvs, color, light, material);
        } catch (Throwable thrown) {
            particleFailed = true;
        }
    }

    public static void submit() {
        long frame = frameId;
        frameId = 0L;
        if (frame == 0L) {
            return;
        }
        try {
            if (packet.generation() != resourceGeneration) {
                // Its texture indices belong to another resource generation.
                packet.refused();
                return;
            }
            int bytes = packet.finish(++sequence, frame, worldGeneration, resourceGeneration);
            if (RendererNative.submitParticleFramePacket(packet.buffer(), bytes) == R2Abi.REJECT_NONE) {
                packet.accepted();
                for (int i = 0; i < capturedCount; i++) {
                    int at = i * 3;
                    captured[i].renderer$sent(frame, capturedCentres[at], capturedCentres[at + 1],
                        capturedCentres[at + 2]);
                }
                lastSentFrame = frame;
            } else {
                packet.refused();
            }
        } catch (Throwable failure) {
            if (packet != null) {
                packet.refused();
            }
            fail(failure);
        }
    }

    // The block light the particle gives itself now, 0-1: vanilla ramps it
    // from the world's light at the particle, which reads as 0 here.
    private static float ownLight(ParticleProvenance provenance, float partialTick) {
        ownLightOnly = true;
        try {
            return LightCoordsUtil.block(provenance.renderer$lightCoords(partialTick)) / 15.0f;
        } catch (Throwable thrown) {
            return 1.0f;
        } finally {
            ownLightOnly = false;
        }
    }

    private static ParticleFramePacket.TextureFile file(TextureAtlasSprite sprite) {
        ParticleFramePacket.TextureFile file = files.get(sprite);
        if (file == null) {
            if (files.size() >= CACHE_LIMIT) {
                files.clear();
            }
            file = fileOf(sprite);
            files.put(sprite, file);
        }
        return file;
    }

    // "namespace:textures/<path>.png", the file the sprite was stitched from,
    // and the frames it holds across and down. The missing sprite has none. A
    // particle's own sprite is named without its directory (atlases/particles.json).
    private static ParticleFramePacket.TextureFile fileOf(TextureAtlasSprite sprite) {
        SpriteContents contents = sprite.contents();
        Identifier name = contents.name();
        if (name.equals(MissingTextureAtlasSprite.getLocation())
            || !Identifier.isValidNamespace(name.getNamespace())
            || !Identifier.isValidPath(name.getPath())) {
            return ParticleFramePacket.NO_FILE;
        }
        String directory = sprite.atlasLocation().equals(TextureAtlas.LOCATION_PARTICLES)
            ? ":textures/particle/"
            : ":textures/";
        String id = name.getNamespace() + directory + name.getPath() + ".png";
        byte[] bytes = id.getBytes(StandardCharsets.US_ASCII);
        if (bytes.length > R2Abi.PARTICLE_TEXTURE_ID_MAX_BYTES) {
            return ParticleFramePacket.NO_FILE;
        }
        NativeImage image = ((SpriteContentsAccessor) contents).renderer$originalImage();
        int columns = image == null ? 1 : frames(image.getWidth(), contents.width());
        int rows = image == null ? 1 : frames(image.getHeight(), contents.height());
        return new ParticleFramePacket.TextureFile(id, bytes, columns | rows << 16);
    }

    private static int frames(int imageSize, int frameSize) {
        return frameSize <= 0 ? 1 : Math.clamp(imageSize / frameSize, 1, 0xFFFF);
    }

    private static int unorm16(float value) {
        return (int) (Math.clamp(value, 0.0f, 1.0f) * 65535.0f + 0.5f);
    }

    private static void fail(Throwable failure) {
        capturing = false;
        if (!failureLogged) {
            failureLogged = true;
            RendererClient.LOGGER.error("Particle frame capture failed; such frames trace no particles", failure);
        }
    }
}
