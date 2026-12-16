package renderer.client.entity;

import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.QuadInstance;
import com.mojang.blaze3d.vertex.VertexConsumer;
import com.mojang.renderpearl.api.pipeline.PrimitiveTopology;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import com.mojang.blaze3d.platform.NativeImage;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.minecraft.client.color.block.BlockTintSource;
import net.minecraft.client.gui.Font;
import net.minecraft.client.model.Model;
import net.minecraft.client.model.geom.ModelPart;
import net.minecraft.client.model.geom.builders.UVPair;
import net.minecraft.client.renderer.OrderedSubmitNodeCollector;
import net.minecraft.client.renderer.ShaderDefines;
import net.minecraft.client.renderer.SubmitNodeCollector;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.block.MovingBlockRenderState;
import net.minecraft.client.renderer.block.dispatch.BlockStateModel;
import net.minecraft.client.renderer.block.dispatch.BlockStateModelPart;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.client.renderer.feature.ModelFeatureRenderer;
import net.minecraft.client.renderer.gizmos.DrawableGizmoPrimitives;
import net.minecraft.client.renderer.rendertype.RenderTypes;
import net.minecraft.client.renderer.item.ItemStackRenderState;
import net.minecraft.client.renderer.rendertype.RenderType;
import net.minecraft.client.renderer.rendertype.TextureTransform;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.QuadParticleRenderState;
import net.minecraft.client.renderer.texture.OverlayTexture;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.client.renderer.texture.UvMapping;
import net.minecraft.client.resources.model.geometry.BakedQuad;
import net.minecraft.client.resources.model.geometry.ItemQuads;
import net.minecraft.core.Direction;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.util.ARGB;
import net.minecraft.util.FormattedCharSequence;
import net.minecraft.util.RandomSource;
import net.minecraft.world.item.ItemDisplayContext;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.phys.shapes.VoxelShape;
import org.joml.Matrix4f;
import org.joml.Matrix4fc;
import org.joml.Quaternionf;
import org.joml.Vector3f;
import renderer.client.cem.CemContext;
import renderer.client.cem.CemModels;
import renderer.mixin.ModelPartAccessor;
import renderer.mixin.RenderSetupStateAccessor;
import renderer.mixin.RenderTypeStateAccessor;
import renderer.mixin.SpriteContentsAccessor;
import renderer.mixin.TextureBindingAccessor;
import renderer.seam.R2Abi;

/**
 * Takes the place of Minecraft's submit queue for one entity at a time: the
 * models an entity renderer submits are posed and tessellated at once, by
 * Minecraft's own ModelPart code, into its lane (EntityFrameLane), one
 * collector a lane, with the lane's own custom entity model context; items and
 * blocks from their baked quads. A layer is traced when it is a textured entity
 * or item draw whose texture is a file of the packs. What is no surface to
 * trace, or has no such texture, goes to vanilla's own renderers, which draw it
 * over the traced image (VanillaOverPass). Shadows are not drawn: the renderer
 * traces its own.
 */
public class EntityFrameCollector implements SubmitNodeCollector, VertexConsumer {
    private static final int CACHE_LIMIT = 4096;
    private static final Set<String> TRACED_DEFINES = Set.of(
        "ALPHA_CUTOUT", "NO_OVERLAY", "PER_FACE_LIGHTING", "NO_CARDINAL_LIGHTING", "GLINT", "GLINT_SPECIAL", "EMISSIVE");
    // A layer draws its model again, over the layers before it in the same planes
    // (a collar, a villager's clothes, a horse's armour, an EMISSIVE layer), and
    // shows where vanilla's depth test lets the later draw win: its quads stand this
    // far out along their normals (a block's 1/1024, as the mesher lifts a
    // connected-texture overlay), in front of those and so not repeats of their quads.
    private static final float LAYER_LIFT = 1.0f / 1024.0f;
    // An EMISSIVE layer is drawn at full brightness (block light 15).
    static final int EMISSIVE_LEVEL = 15;
    private static final TextureFile NO_FILE = new TextureFile(null, null);
    private static final Direction[] FACES_AND_NONE = {
        Direction.DOWN, Direction.UP, Direction.NORTH, Direction.SOUTH, Direction.WEST, Direction.EAST, null};

    private record TextureFile(String id, byte[] bytes) {
    }

    // A baked quad's sprite: its file, and how much of the file one frame is.
    private record SpriteFrame(TextureFile file, float u, float v) {
    }

    // How a RenderType is traced: omit >= 0 is the reason it is not.
    private record Layer(int omit, int alphaCutoff, boolean blended, boolean glint, boolean emissive,
        boolean overlay, TextureFile texture) {
        private static final Layer[] OMITTED = new Layer[R2Abi.ENTITY_OMIT_COUNT];

        static {
            for (int reason = 0; reason < OMITTED.length; reason++) {
                OMITTED[reason] = new Layer(reason, 0, false, false, false, false, NO_FILE);
            }
        }

        static Layer omitted(int reason) {
            return OMITTED[reason];
        }
    }

    final EntityFrameLane lane;
    private final CemContext cem = new CemContext();
    private final IdentityHashMap<RenderType, Layer> layers = new IdentityHashMap<>();
    private final IdentityHashMap<TextureAtlasSprite, TextureFile> sprites = new IdentityHashMap<>();
    private final IdentityHashMap<TextureAtlasSprite, SpriteFrame> spriteFrames = new IdentityHashMap<>();
    private final HashMap<String, TextureFile> variants = new HashMap<>();
    private final float[] corners = new float[12];
    private final int[] uvs = new int[4];
    // A cube's corners, posed (cube).
    private final float[] posed = new float[3 * CubeCorners.MAX_CORNERS];
    final Vector3f vertex = new Vector3f();
    // The parts' poses down the tree being drawn (part), and the rotation
    // each is turned by.
    private Matrix4f[] poses = new Matrix4f[16];
    private int depth;
    private final Quaternionf rotation = new Quaternionf();
    private int corner;
    int quadColor;
    private int drawTexture;
    private int drawAlphaCutoff;
    // R2EntityMaterial.flags of the draw: the light level it glows at, vanilla's
    // overlay on it, whether it blends; and how many layers of its entity came before.
    private int drawFlags;
    // While one of the camera's hands is drawn (EntityFrameHands): the light
    // level of the glowing block it holds, at which that block's item glows,
    // and whether a hand draw fell back to vanilla (leaving hands to vanilla's
    // own pass instead of drawing a 0.1x hand in VanillaOverPass).
    int heldEmission;
    boolean handCapture;
    boolean handVanillaFallback;
    int drawOverlay;
    private boolean drawGlint;
    private int drawLift;
    private int layersOverBase;
    // The sprite of a baked quad, and its atlas UVs to its file's.
    private float spriteU0;
    private float spriteV0;
    private float spriteUScale;
    private float spriteVScale;
    // A vertex of the chained form, finished by the next.
    private boolean vertexOpen;
    private float openX;
    private float openY;
    private float openZ;
    private int openColor;
    private float openU;
    private float openV;
    // A moving block's parts and tints, kept for the next.
    private final List<BlockStateModelPart> blockParts = new ArrayList<>();
    private final RandomSource blockRandom = RandomSource.create();
    // What goes to vanilla, one storage a lane, as a lane draws on one thread at a
    // time. Vanilla's poses are from the camera, the lane's from the packet's origin.
    // First-person hand glints go into handVanilla so they can be discarded without
    // touching world entities if the hands fall back to vanilla's hand pass.
    private final SubmitNodeStorage vanilla = new SubmitNodeStorage();
    private boolean vanillaSubmits;
    private SubmitNodeStorage handVanilla = new SubmitNodeStorage();
    private boolean handVanillaSubmits;
    // What glows: of this only the outline is drawn, by vanilla's outline chain.
    private final SubmitNodeStorage vanillaOutlines = new SubmitNodeStorage();
    private boolean outlineSubmits;
    // A custom geometry draw being looked at before it is drawn.
    private boolean probing;
    private boolean probeOpaqueAndOneColor;
    private int probeColor;
    private boolean probeFirst;
    private int vanillaOrder;
    private float toCameraX;
    private float toCameraY;
    private float toCameraZ;
    // The entity being drawn, whose random texture variant its layers show.
    private Entity entity;
    // Where it stands, less the origin, which its water mask reaches down to
    // (maskCube); unknown for a block entity or a hand.
    private boolean feetKnown;
    private float feetX;
    private float feetY;
    private float feetZ;
    // A water mask box being made: its corner, then its three edges.
    private final float[] maskBox = new float[EntityFrameLane.MASK_FLOATS];

    EntityFrameCollector(EntityFrameLane lane) {
        this.lane = lane;
    }

    // With Fabric's renderer API loaded (a player's full Fabric API), block
    // models and some items come as its meshes, which FabricMeshFrameCollector
    // takes; without it no class of that API is loaded. Its factory returns this
    // type, so verifying this method loads no class of that API either: a `new`
    // here would have the verifier load FabricMeshFrameCollector to check the
    // return, and fail without the API.
    static EntityFrameCollector create(EntityFrameLane lane) {
        return FabricLoader.getInstance().isModLoaded("fabric-renderer-api-v1")
            ? FabricMeshFrameCollector.create(lane)
            : new EntityFrameCollector(lane);
    }

    void beginFrame(float x, float y, float z) {
        toCameraX = x;
        toCameraY = y;
        toCameraZ = z;
    }

    // The entity's position, less the origin: the bottom of its box.
    void feet(float x, float y, float z) {
        feetKnown = true;
        feetX = x;
        feetY = y;
        feetZ = z;
    }

    // A new entity, or the unwind after a throw: no draw is open.
    void reset(Entity drawn) {
        corner = 0;
        vertexOpen = false;
        layersOverBase = 0;
        vanillaOrder = 0;
        entity = drawn;
        feetKnown = false;
    }

    boolean hasVanillaSubmits() {
        return vanillaSubmits;
    }

    boolean hasHandVanillaSubmits() {
        return handVanillaSubmits;
    }

    // The storage, if anything went to it since the last time.
    SubmitNodeStorage takeVanillaSubmits() {
        if (!vanillaSubmits) {
            return null;
        }
        vanillaSubmits = false;
        return vanilla;
    }

    SubmitNodeStorage takeHandVanillaSubmits() {
        if (!handVanillaSubmits) {
            return null;
        }
        handVanillaSubmits = false;
        return handVanilla;
    }

    void discardHandVanillaSubmits() {
        if (handVanillaSubmits) {
            handVanillaSubmits = false;
            handVanilla = new SubmitNodeStorage();
        }
    }

    SubmitNodeStorage takeOutlineSubmits() {
        if (!outlineSubmits) {
            return null;
        }
        outlineSubmits = false;
        return vanillaOutlines;
    }

    // As toVanilla, for what glows.
    OrderedSubmitNodeCollector toOutlines(PoseStack pose) {
        outlineSubmits = true;
        pose.pushPose();
        pose.last().pose().translateLocal(toCameraX, toCameraY, toCameraZ);
        return vanillaOutlines.order(0);
    }

    // The collector to hand a draw to, with the pose shifted for it: popPose after.
    OrderedSubmitNodeCollector toVanilla(PoseStack pose) {
        pose.pushPose();
        pose.last().pose().translateLocal(toCameraX, toCameraY, toCameraZ);
        if (handCapture) {
            handVanillaSubmits = true;
            return handVanilla.order(vanillaOrder);
        }
        vanillaSubmits = true;
        return vanilla.order(vanillaOrder);
    }

    @Override
    public <S> void submitModel(
        Model<? super S> model,
        S state,
        PoseStack pose,
        RenderType type,
        int light,
        int overlay,
        int tint,
        UvMapping uvMapping,
        int outline) {
        if (type == RenderTypes.waterMask()) {
            model.setupAnim(state);
            waterMask(model.root(), pose.last().pose());
            return;
        }
        if (outline != 0) {
            OrderedSubmitNodeCollector to = toOutlines(pose);
            to.submitModel(model, state, pose, type, light, overlay, tint, uvMapping, outline);
            pose.popPose();
        }
        if (ARGB.alpha(tint) == 0xFF && beginDraw(type, uvMapping, overlay)) {
            model.setupAnim(state);
            CemModels.animate(model, state, cem);
            model.renderToBuffer(pose, this, light, overlay, tint);
            endDraw();
            if (drawGlint) {
                OrderedSubmitNodeCollector to = toVanilla(pose);
                to.submitModel(model, state, pose, GlintOver.of(type), light, OverlayTexture.NO_OVERLAY, tint, uvMapping, 0);
                pose.popPose();
            }
        } else {
            if (handCapture && !glintPass(type)) {
                handVanillaFallback = true;
                return;
            }
            OrderedSubmitNodeCollector to = toVanilla(pose);
            to.submitModel(model, state, pose, glintPass(type) ? GlintOver.of(type) : type, light, overlay, tint, uvMapping, 0);
            pose.popPose();
        }
    }

    // In place of the default, which wraps the part in a new Model.Simple.
    @Override
    public void submitModelPart(
        ModelPart part,
        PoseStack pose,
        RenderType type,
        int light,
        int overlay,
        UvMapping uvMapping,
        int tint,
        int outline) {
        if (type == RenderTypes.waterMask()) {
            waterMask(part, pose.last().pose());
            return;
        }
        if (outline != 0) {
            OrderedSubmitNodeCollector to = toOutlines(pose);
            to.submitModelPart(part, pose, type, light, overlay, uvMapping, tint, outline);
            pose.popPose();
        }
        if (ARGB.alpha(tint) == 0xFF && beginDraw(type, uvMapping, overlay)) {
            part.render(pose, this, light, overlay, tint);
            endDraw();
            if (drawGlint) {
                OrderedSubmitNodeCollector to = toVanilla(pose);
                to.submitModelPart(part, pose, GlintOver.of(type), light, OverlayTexture.NO_OVERLAY, uvMapping, tint, 0);
                pose.popPose();
            }
        } else {
            if (handCapture && !glintPass(type)) {
                handVanillaFallback = true;
                return;
            }
            OrderedSubmitNodeCollector to = toVanilla(pose);
            to.submitModelPart(part, pose, glintPass(type) ? GlintOver.of(type) : type, light, overlay, uvMapping, tint, 0);
            pose.popPose();
        }
    }

    // A model vanilla draws into its water mask (RenderTypes.waterMask(): a
    // boat's water patch, BoatRenderer), whose depth keeps the water's surface
    // out of the boat (LevelRenderer.executeWaterMask). Each of its cubes goes
    // to the lane as a box (R2EntityWaterMask), its parts posed as part()
    // poses them; the trace leaves out the water's surface inside the box.
    private void waterMask(ModelPart part, Matrix4fc parent) {
        if (!part.visible) {
            return;
        }
        List<ModelPart.Cube> cubes = ((ModelPartAccessor) (Object) part).renderer$cubes();
        ModelPart[] children = ((EntityFramePart) (Object) part).renderer$childParts();
        if (cubes.isEmpty() && children.length == 0) {
            return;
        }
        Matrix4f pose = pushPart(part, parent);
        try {
            if (!part.skipDraw) {
                for (int c = 0; c < cubes.size(); c++) {
                    maskCube(pose, cubes.get(c));
                }
            }
            for (ModelPart child : children) {
                waterMask(child, pose);
            }
        } finally {
            depth--;
        }
    }

    // The box about a cube's vertices, posed: its corner and the three edges
    // from it. Vanilla's boat patch is the top 3/16 of the hull's inside, and
    // the water's surface lies just under it, where the patch's depth hides
    // it from above; so the box is stretched along its most upright edge to
    // the entity's feet, the bottom of the hull. A box with an edge of no
    // length, or farther out than a quad may be (quad), is left out and
    // counted.
    private void maskCube(Matrix4fc pose, ModelPart.Cube cube) {
        float lowX = Float.MAX_VALUE;
        float lowY = Float.MAX_VALUE;
        float lowZ = Float.MAX_VALUE;
        float highX = -Float.MAX_VALUE;
        float highY = -Float.MAX_VALUE;
        float highZ = -Float.MAX_VALUE;
        for (ModelPart.Polygon polygon : cube.polygons) {
            for (ModelPart.Vertex point : polygon.vertices()) {
                lowX = Math.min(lowX, point.worldX());
                lowY = Math.min(lowY, point.worldY());
                lowZ = Math.min(lowZ, point.worldZ());
                highX = Math.max(highX, point.worldX());
                highY = Math.max(highY, point.worldY());
                highZ = Math.max(highZ, point.worldZ());
            }
        }
        float[] box = maskBox;
        pose.transformPosition(lowX, lowY, lowZ, vertex);
        box[0] = vertex.x;
        box[1] = vertex.y;
        box[2] = vertex.z;
        maskEdge(pose, highX, lowY, lowZ, 3);
        maskEdge(pose, lowX, highY, lowZ, 6);
        maskEdge(pose, lowX, lowY, highZ, 9);
        int upright = 3;
        float uprightShare = -1.0f;
        for (int at = 3; at < 12; at += 3) {
            float length = box[at] * box[at] + box[at + 1] * box[at + 1] + box[at + 2] * box[at + 2];
            if (!(length > 1.0e-12f)) {
                lane.omit(R2Abi.ENTITY_OMIT_WATER_MASK);
                return;
            }
            float share = box[at + 1] * box[at + 1] / length;
            if (share > uprightShare) {
                uprightShare = share;
                upright = at;
            }
        }
        if (feetKnown) {
            float ex = box[upright];
            float ey = box[upright + 1];
            float ez = box[upright + 2];
            float along = ((feetX - box[0]) * ex + (feetY - box[1]) * ey + (feetZ - box[2]) * ez)
                / (ex * ex + ey * ey + ez * ez);
            if (along < 0.0f) {
                box[0] += along * ex;
                box[1] += along * ey;
                box[2] += along * ez;
                along = 1.0f - along;
            }
            if (along > 1.0f) {
                box[upright] = along * ex;
                box[upright + 1] = along * ey;
                box[upright + 2] = along * ez;
            }
        }
        for (float value : box) {
            if (!(Math.abs(value) <= 1.0e4f)) {
                lane.omit(R2Abi.ENTITY_OMIT_WATER_MASK);
                return;
            }
        }
        lane.waterMask(box);
    }

    private void maskEdge(Matrix4fc pose, float x, float y, float z, int at) {
        pose.transformPosition(x, y, z, vertex);
        maskBox[at] = vertex.x - maskBox[0];
        maskBox[at + 1] = vertex.y - maskBox[1];
        maskBox[at + 2] = vertex.z - maskBox[2];
    }

    private Layer layer(RenderType type) {
        Layer layer = layers.get(type);
        if (layer == null) {
            if (layers.size() >= CACHE_LIMIT) {
                layers.clear();
            }
            layer = classify(type);
            // Animated omitted layers (e.g. energy swirl) can create a new
            // RenderType every frame. Retain only layers that are traced.
            if (layer.omit() < 0) layers.put(type, layer);
        }
        return layer;
    }

    // A draw of a glint alone, over a surface drawn before it (a shield's pattern, an
    // armour's trim): vanilla's waits for the depth of that very surface, which the trace's
    // is not, so it goes over the trace as a combined draw's term does (GlintOver).
    private boolean glintPass(RenderType type) {
        return layer(type).omit() == R2Abi.ENTITY_OMIT_GLINT;
    }

    // False when the trace does not draw this layer: vanilla does.
    private boolean beginDraw(RenderType type, UvMapping uvMapping, int overlay) {
        Layer layer = layer(type);
        if (layer.omit() >= 0) {
            return false;
        }
        TextureFile file = uvMapping == null ? variantFile(layer.texture()) : spriteFile(uvMapping);
        if (file.id() == null) {
            return false;
        }
        drawGlint = layer.glint();
        drawTexture = lane.texture(file.id(), file.bytes());
        drawAlphaCutoff = layer.alphaCutoff();
        drawFlags = (layer.emissive() ? EMISSIVE_LEVEL : layer.blended() ? R2Abi.ENTITY_MATERIAL_TRANSLUCENT : 0)
            | (layer.overlay() ? overlayFlags(overlay) : 0);
        drawLift = layersOverBase++;
        corner = 0;
        vertexOpen = false;
        return true;
    }

    private void endDraw() {
        closeVertex();
        corner = 0;
    }

    // What OverlayTexture shows at these coordinates: its red row, or its white one
    // at a progress across, which at 0 is nothing.
    static int overlayFlags(int overlay) {
        return overlay >>> 16 < 8
            ? R2Abi.ENTITY_MATERIAL_RED
            : Math.clamp(overlay & 0xFFFF, 0, 15) << R2Abi.ENTITY_MATERIAL_WHITE_SHIFT;
    }

    // A baked quad, posed: an item's or a block's. Its colour is its tint, its
    // light its own, its UVs unmapped from the atlas onto the sprite's file.
    private void bakedQuad(Matrix4fc pose, BakedQuad quad, int[] tints) {
        BakedQuad.MaterialInfo info = quad.materialInfo();
        if (!beginSpriteQuad(info.sprite(), info.itemRenderType(), info.lightEmission())) {
            return;
        }
        for (int k = 0; k < 4; k++) {
            pose.transformPosition(quad.position(k), vertex);
            long uv = quad.packedUV(k);
            spriteCorner(k, UVPair.unpackU(uv), UVPair.unpackV(uv));
        }
        int tint = info.tintIndex();
        quadColor = tint >= 0 && tint < tints.length ? ARGB.opaque(tints[tint]) : -1;
        quad();
    }

    // False, counted, for a sprite that is no file of the packs.
    boolean beginSpriteQuad(TextureAtlasSprite sprite, RenderType type, int emission) {
        SpriteFrame frame = spriteFrame(sprite);
        if (frame.file().id() == null) {
            lane.omit(R2Abi.ENTITY_OMIT_TEXTURE);
            return false;
        }
        Layer layer = layer(type);
        drawTexture = lane.texture(frame.file().id(), frame.file().bytes());
        drawAlphaCutoff = layer.omit() >= 0 ? 1 : layer.alphaCutoff();
        drawFlags = Math.clamp(Math.max(emission, heldEmission), 0, EMISSIVE_LEVEL) | (layer.overlay() ? drawOverlay : 0);
        drawLift = 0;
        spriteU0 = sprite.getU0();
        spriteV0 = sprite.getV0();
        spriteUScale = frame.u() / (sprite.getU1() - spriteU0);
        spriteVScale = frame.v() / (sprite.getV1() - spriteV0);
        return true;
    }

    // The posed corner in vertex, and its atlas UV on the sprite's file.
    void spriteCorner(int k, float u, float v) {
        corners[3 * k] = vertex.x;
        corners[3 * k + 1] = vertex.y;
        corners[3 * k + 2] = vertex.z;
        uvs[k] = packUv((u - spriteU0) * spriteUScale, (v - spriteV0) * spriteVScale);
    }

    private SpriteFrame spriteFrame(TextureAtlasSprite sprite) {
        SpriteFrame frame = spriteFrames.get(sprite);
        if (frame == null) {
            if (spriteFrames.size() >= CACHE_LIMIT) {
                spriteFrames.clear();
            }
            Identifier name = sprite.contents().name();
            NativeImage image = ((SpriteContentsAccessor) sprite.contents()).renderer$originalImage();
            frame = new SpriteFrame(
                fileOf(name.getNamespace() + ":textures/" + name.getPath() + ".png"),
                sprite.contents().width() / (float) image.getWidth(),
                sprite.contents().height() / (float) image.getHeight());
            spriteFrames.put(sprite, frame);
        }
        return frame;
    }

    // ModelPart.Cube.compile: one corner of a quad, posed.
    @Override
    public void addVertex(
        float x, float y, float z, int color, float u, float v, int overlay, int light,
        float normalX, float normalY, float normalZ) {
        if (probing) {
            probeOpaqueAndOneColor &= (color >>> 24) == 0xFF && (probeFirst || color == probeColor);
            probeColor = color;
            probeFirst = false;
            return;
        }
        int at = corner * 3;
        corners[at] = x;
        corners[at + 1] = y;
        corners[at + 2] = z;
        uvs[corner] = packUv(u, v);
        if (corner == 0) {
            quadColor = color;
        }
        if (++corner == 4) {
            corner = 0;
            quad();
        }
    }

    // ModelPart.render for the trace (ModelPartEntityFrameMixin): the part
    // and its children posed with vanilla's Matrix4f operations in vanilla's
    // order (translateAndRotate), so every corner is the same float, without
    // the normal matrix vanilla keeps beside each pose and the pose stack's
    // copies, which the trace does not read. A cube that is not a box is
    // compiled as vanilla compiles it, normals left out.
    public void part(ModelPart part, Matrix4fc parent, int color) {
        if (!part.visible) {
            return;
        }
        // Indexed, over the part's children as an array: an iterator a level
        // was most of the render thread's garbage (EntityFramePart).
        List<ModelPart.Cube> cubes = ((ModelPartAccessor) (Object) part).renderer$cubes();
        ModelPart[] children = ((EntityFramePart) (Object) part).renderer$childParts();
        int cubeCount = cubes.size();
        if (cubeCount == 0 && children.length == 0) {
            return;
        }
        Matrix4f pose = pushPart(part, parent);
        try {
            if (!part.skipDraw) {
                for (int c = 0; c < cubeCount; c++) {
                    ModelPart.Cube cube = cubes.get(c);
                    CubeCorners corners = ((CubeCornersSource) cube).renderer$corners();
                    if (corners == CubeCorners.NONE || !cube(pose, corners, color)) {
                        for (ModelPart.Polygon polygon : cube.polygons) {
                            for (ModelPart.Vertex point : polygon.vertices()) {
                                pose.transformPosition(point.worldX(), point.worldY(), point.worldZ(), vertex);
                                addVertex(vertex.x, vertex.y, vertex.z, color, point.u(), point.v(), 0, 0,
                                    0.0F, 0.0F, 0.0F);
                            }
                        }
                    }
                }
            }
            for (ModelPart child : children) {
                part(child, pose, color);
            }
        } finally {
            depth--;
        }
    }

    // The part's pose under its parent's, as translateAndRotate makes it, on
    // the parts' stack; the caller pops it (depth--).
    private Matrix4f pushPart(ModelPart part, Matrix4fc parent) {
        if (depth == poses.length) {
            poses = Arrays.copyOf(poses, depth * 2);
        }
        Matrix4f pose = poses[depth];
        if (pose == null) {
            pose = new Matrix4f();
            poses[depth] = pose;
        }
        depth++;
        pose.set(parent);
        pose.translate(part.x / 16.0F, part.y / 16.0F, part.z / 16.0F);
        if (part.xRot != 0.0F || part.yRot != 0.0F || part.zRot != 0.0F) {
            pose.rotate(rotation.rotationZYX(part.zRot, part.yRot, part.xRot));
        }
        if (part.xScale != 1.0F || part.yScale != 1.0F || part.zScale != 1.0F) {
            pose.scale(part.xScale, part.yScale, part.zScale);
        }
        return pose;
    }

    // ModelPart.Cube.compile for the trace (ModelPartCubeEntityFrameMixin):
    // each distinct corner posed once by vanilla's own transform, then the
    // cube's quads exactly as addVertex would have made them. False, with
    // nothing drawn, while a quad from addVertex is half made.
    public boolean cube(Matrix4fc pose, CubeCorners cube, int color) {
        if (corner != 0) {
            return false;
        }
        float[] positions = cube.positions;
        for (int at = 0; at < 3 * cube.count; at += 3) {
            pose.transformPosition(positions[at], positions[at + 1], positions[at + 2], vertex);
            posed[at] = vertex.x;
            posed[at + 1] = vertex.y;
            posed[at + 2] = vertex.z;
        }
        quadColor = color;
        for (int quad = 0, v = 0; quad < cube.quads; quad++) {
            for (int k = 0; k < 4; k++, v++) {
                int at = 3 * cube.corner[v];
                corners[3 * k] = posed[at];
                corners[3 * k + 1] = posed[at + 1];
                corners[3 * k + 2] = posed[at + 2];
                uvs[k] = cube.uv[v];
            }
            quad();
        }
        return true;
    }

    void quad() {
        // A pose a model's animations drove past any sense (a custom entity
        // model's sx = pow(10, 38)) gives corners that are not finite, or far
        // beyond the render distance; native refuses a packet holding one,
        // with every other entity in it, and one huge quad would stretch the
        // frame's entity BLAS. The quad is left out, counted.
        for (float value : corners) {
            if (!(Math.abs(value) <= 1.0e4f)) {
                lane.omit(R2Abi.ENTITY_OMIT_SUBMIT);
                return;
            }
        }
        if (drawTexture < 0) {
            lane.omit(R2Abi.ENTITY_OMIT_TEXTURE);
        } else if ((quadColor >>> 24) != 0xFF) {
            lane.omit(R2Abi.ENTITY_OMIT_VERTEX_ALPHA);
        } else {
            int material = lane.material(drawTexture, quadColor, drawAlphaCutoff, drawFlags);
            if (material >= 0) {
                if (drawLift != 0) {
                    lift();
                }
                lane.quad(corners, uvs, material);
            }
        }
    }

    // Moves the quad LAYER_LIFT out along its normal: to the side its
    // corners wind counter-clockwise from, its front, as the tracer takes it.
    private void lift() {
        float ax = corners[3] - corners[0];
        float ay = corners[4] - corners[1];
        float az = corners[5] - corners[2];
        float bx = corners[6] - corners[0];
        float by = corners[7] - corners[1];
        float bz = corners[8] - corners[2];
        float nx = ay * bz - az * by;
        float ny = az * bx - ax * bz;
        float nz = ax * by - ay * bx;
        float length = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (!(length > 0.0f)) {
            return;
        }
        float scale = drawLift * LAYER_LIFT / length;
        for (int at = 0; at < 12; at += 3) {
            corners[at] += nx * scale;
            corners[at + 1] += ny * scale;
            corners[at + 2] += nz * scale;
        }
    }

    static int packUv(float u, float v) {
        return unorm16(u) | unorm16(v) << 16;
    }

    private static int unorm16(float value) {
        return (int) (Math.clamp(value, 0.0f, 1.0f) * 65535.0f + 0.5f);
    }

    private static Layer classify(RenderType type) {
        try {
            RenderPipeline pipeline = ((RenderTypeStateAccessor) (Object) type).renderer$pipeline();
            if (pipeline.getPrimitiveTopology() != PrimitiveTopology.QUADS) {
                return Layer.omitted(R2Abi.ENTITY_OMIT_SUBMIT);
            }
            Identifier vertexShader = pipeline.getShaders().get(ShaderType.VERTEX);
            String shader = vertexShader == null ? "" : vertexShader.getPath();
            if (shader.equals("core/glint")) {
                return Layer.omitted(R2Abi.ENTITY_OMIT_GLINT);
            }
            if (!shader.equals("core/entity") && !shader.equals("core/item")) {
                return Layer.omitted(R2Abi.ENTITY_OMIT_SUBMIT);
            }
            ShaderDefines defines = pipeline.getShaderDefines();
            RenderSetupStateAccessor setup =
                (RenderSetupStateAccessor) (Object) ((RenderTypeStateAccessor) (Object) type).renderer$state();
            // A combined draw is its base and a glint term from GlintSampler:
            // the base is traced, the term dropped. It is recognised before
            // the define whitelist, which would refuse the whole draw.
            boolean glint = defined(defines, "GLINT") || defined(defines, "GLINT_SPECIAL");
            // An EMISSIVE layer (a spider's eyes, a warden's heart) is drawn at
            // full brightness over its base, blended: it glows, where its
            // texels show.
            boolean emissive = defined(defines, "EMISSIVE");
            if (defined(defines, "DISSOLVE")) {
                return Layer.omitted(R2Abi.ENTITY_OMIT_DISSOLVE);
            }
            if (defined(defines, "APPLY_TEXTURE_MATRIX")
                || (!glint && setup.renderer$textureTransform() != TextureTransform.DEFAULT_TEXTURING)) {
                return Layer.omitted(R2Abi.ENTITY_OMIT_TEXTURE_MATRIX);
            }
            for (String flag : defines.flags()) {
                if (!TRACED_DEFINES.contains(flag)) {
                    return Layer.omitted(R2Abi.ENTITY_OMIT_SUBMIT);
                }
            }
            for (String name : defines.values().keySet()) {
                if (!TRACED_DEFINES.contains(name)) {
                    return Layer.omitted(R2Abi.ENTITY_OMIT_SUBMIT);
                }
            }
            String cutout = defines.values().get("ALPHA_CUTOUT");
            int alphaCutoff = cutout == null ? 0 : Math.clamp(Math.round(Float.parseFloat(cutout) * 255.0f), 0, 255);
            if (emissive || type.hasBlending()) {
                // Its blend draws a clear texel as nothing; the trace cuts it.
                alphaCutoff = Math.max(alphaCutoff, 1);
            }
            Object binding = setup.renderer$textures().get("Sampler0");
            TextureFile texture = binding == null
                ? NO_FILE
                : textureFile(((TextureBindingAccessor) binding).renderer$location());
            return new Layer(-1, alphaCutoff, type.hasBlending(), glint, emissive, !defined(defines, "NO_OVERLAY"), texture);
        } catch (RuntimeException failure) {
            return Layer.omitted(R2Abi.ENTITY_OMIT_SUBMIT);
        }
    }

    private static boolean defined(ShaderDefines defines, String name) {
        return defines.flags().contains(name) || defines.values().containsKey(name);
    }

    // "namespace:textures/<path>.png", a file of the resource packs; atlases
    // and textures made at runtime (skins, maps) have none.
    private static TextureFile textureFile(Identifier location) {
        String path = location.getPath();
        if (!path.startsWith("textures/") || path.startsWith("textures/atlas/") || !path.endsWith(".png")) {
            return NO_FILE;
        }
        return fileOf(location.toString());
    }

    // A sprite's own file; its UVs are the model's, unmapped. An animated
    // sprite's file holds every frame, so its UVs would not match.
    private TextureFile spriteFile(UvMapping uvMapping) {
        if (!(uvMapping instanceof TextureAtlasSprite sprite)) {
            return NO_FILE;
        }
        TextureFile file = sprites.get(sprite);
        if (file == null) {
            if (sprites.size() >= CACHE_LIMIT) {
                sprites.clear();
            }
            Identifier name = sprite.contents().name();
            file = sprite.contents().isAnimated()
                ? NO_FILE
                : fileOf(name.getNamespace() + ":textures/" + name.getPath() + ".png");
            sprites.put(sprite, file);
        }
        return file;
    }

    // The entity's random variant of an entity texture (RandomEntityTextures).
    private TextureFile variantFile(TextureFile file) {
        if (file.id() == null || entity == null) {
            return file;
        }
        String id = RandomEntityTextures.select(file.id(), entity);
        if (id.equals(file.id())) {
            return file;
        }
        TextureFile variant = variants.get(id);
        if (variant == null) {
            if (variants.size() >= CACHE_LIMIT) {
                variants.clear();
            }
            variant = fileOf(id);
            variants.put(id, variant);
        }
        return variant;
    }

    private static TextureFile fileOf(String id) {
        byte[] bytes = id.getBytes(StandardCharsets.US_ASCII);
        return bytes.length > R2Abi.ENTITY_TEXTURE_ID_MAX_BYTES ? NO_FILE : new TextureFile(id, bytes);
    }

    // Vanilla's order goes with what is handed to it; the trace needs none.
    @Override
    public OrderedSubmitNodeCollector order(int order) {
        vanillaOrder = order;
        return this;
    }

    @Override
    public void submitShadow(PoseStack pose, float radius, List<EntityRenderState.ShadowPiece> pieces) {
    }

    @Override
    public void submitNameTag(
        PoseStack pose, Vec3 attachment, int offset, Component name, boolean seeThrough, int light,
        CameraRenderState camera) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitNameTag(pose, attachment, offset, name, seeThrough, light, camera);
        pose.popPose();
    }

    @Override
    public void submitText(
        PoseStack pose, float x, float y, FormattedCharSequence text, boolean shadow, Font.DisplayMode mode,
        int light, int color, int background, int outline) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitText(pose, x, y, text, shadow, mode, light, color, background, outline);
        pose.popPose();
    }

    @Override
    public void submitTextBackground(
        PoseStack pose, float x0, float y0, float x1, float y1, int color, Font.DisplayMode mode, int light) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitTextBackground(pose, x0, y0, x1, y1, color, mode, light);
        pose.popPose();
    }

    @Override
    public void submitFlame(PoseStack pose, EntityRenderState state, Quaternionf rotation) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitFlame(pose, state, rotation);
        pose.popPose();
    }

    @Override
    public void submitLeash(PoseStack pose, EntityRenderState.LeashState leash) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitLeash(pose, leash);
        pose.popPose();
    }

    @Override
    public <S> void submitCrumblingOverlay(
        Model<? super S> model, S state, PoseStack pose, RenderType type, int light, int overlay, int tint,
        ModelFeatureRenderer.CrumblingOverlay crumbling) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitCrumblingOverlay(model, state, pose, type, light, overlay, tint, crumbling);
        pose.popPose();
    }

    // MovingBlockFeatureRenderer's parts and tints, from the state it was extracted
    // with; the trace needs no light or shade.
    @Override
    public void submitMovingBlock(PoseStack pose, MovingBlockRenderState block, int outline) {
        if (outline != 0) {
            OrderedSubmitNodeCollector to = toOutlines(pose);
            to.submitMovingBlock(pose, block, outline);
            pose.popPose();
        }
        BlockState state = block.blockState;
        Minecraft client = Minecraft.getInstance();
        BlockStateModel model = client.getModelManager().getBlockStateModelSet().get(state);
        blockRandom.setSeed(state.getSeed(block.randomSeedPos));
        model.collectParts(blockRandom, blockParts);
        List<BlockTintSource> sources = client.getBlockColors().getTintSources(state);
        int[] tints = new int[sources.size()];
        for (int i = 0; i < tints.length; i++) {
            BlockTintSource source = sources.get(i);
            tints[i] = source == null ? -1 : source.colorInWorld(state, block, block.blockPos);
        }
        pose.pushPose();
        pose.translate(state.getOffset(block.blockPos));
        drawOverlay = 0;
        submitParts(pose.last().pose(), blockParts, tints);
        pose.popPose();
        blockParts.clear();
    }

    void submitParts(Matrix4fc pose, List<BlockStateModelPart> parts, int[] tints) {
        for (BlockStateModelPart part : parts) {
            for (Direction face : FACES_AND_NONE) {
                for (BakedQuad quad : part.getQuads(face)) {
                    bakedQuad(pose, quad, tints);
                }
            }
        }
    }

    @Override
    public void submitBlockModel(
        PoseStack pose, RenderType type, List<BlockStateModelPart> parts, int[] tints, int light, int overlay,
        int outline) {
        if (outline != 0) {
            OrderedSubmitNodeCollector to = toOutlines(pose);
            to.submitBlockModel(pose, type, parts, tints, light, overlay, outline);
            pose.popPose();
        }
        // Of a draw in an outline type only the outline shows (SubmitNodeCollection):
        // an invisible mooshroom's mushrooms, or snow golem's head, while it glows.
        if (type.isOutline()) {
            return;
        }
        if (type.hasBlending()) {
            if (handCapture) {
                handVanillaFallback = true;
                return;
            }
            OrderedSubmitNodeCollector to = toVanilla(pose);
            to.submitBlockModel(pose, type, parts, tints, light, overlay, 0);
            pose.popPose();
            return;
        }
        drawOverlay = overlayFlags(overlay);
        submitParts(pose.last().pose(), parts, tints);
    }

    @Override
    public void submitBreakingBlockModel(
        PoseStack pose, List<BlockStateModelPart> parts, int progress, boolean ambientOcclusion) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitBreakingBlockModel(pose, parts, progress, ambientOcclusion);
        pose.popPose();
    }

    @Override
    public void submitShapeOutline(
        PoseStack pose, VoxelShape shape, RenderType type, int color, float width, boolean translucent) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        to.submitShapeOutline(pose, shape, type, color, width, translucent);
        pose.popPose();
    }

    // What blends goes to vanilla with its glint; what does not is traced, and its
    // glint goes over the trace (GlintOver).
    @Override
    public void submitItem(
        PoseStack pose, ItemDisplayContext context, int light, int overlay, int outline, int[] tints,
        ItemQuads quads, ItemStackRenderState.FoilType foil) {
        if (outline != 0) {
            OrderedSubmitNodeCollector to = toOutlines(pose);
            to.submitItem(pose, context, light, overlay, outline, tints, quads, foil);
            pose.popPose();
        }
        if (!quads.translucent().isEmpty()) {
            if (handCapture) {
                handVanillaFallback = true;
            } else {
                OrderedSubmitNodeCollector to = toVanilla(pose);
                to.submitItem(pose, context, light, overlay, 0, tints,
                    new ItemQuads(quads.translucent(), List.of(), quads.translucent()), foil);
                pose.popPose();
            }
        }
        drawOverlay = overlayFlags(overlay);
        Matrix4fc posed = pose.last().pose();
        for (BakedQuad quad : quads.solid()) {
            bakedQuad(posed, quad, tints);
        }
        if (foil != ItemStackRenderState.FoilType.NONE) {
            submitItemGlint(pose, quads.solid());
        }
    }

    // The term of the quads' glint draws, run by run of one render type. The special foil of a
    // compass or a clock, which follows the frame and not the item, follows the item here.
    private void submitItemGlint(PoseStack pose, List<BakedQuad> quads) {
        for (int from = 0, to = 1; to <= quads.size(); to++) {
            RenderType type = quads.get(from).materialInfo().itemGlintRenderType();
            if (to == quads.size() || quads.get(to).materialInfo().itemGlintRenderType() != type) {
                List<BakedQuad> run = quads.subList(from, to);
                OrderedSubmitNodeCollector collector = toVanilla(pose);
                collector.submitCustomGeometry(pose, GlintOver.of(type), (posed, vertices) -> {
                    QuadInstance instance = new QuadInstance();
                    for (BakedQuad quad : run) {
                        vertices.putBakedQuad(posed, quad, instance);
                    }
                });
                pose.popPose();
                from = to;
            }
        }
    }

    @Override
    public void submitCustomGeometry(
        PoseStack pose, RenderType type, SubmitNodeCollector.CustomGeometryRenderer renderer) {
        // Vanilla's lightning bolt: left out, as Spectra draws its own (native
        // frame/world_rt_lightning.h).
        if (type == RenderTypes.lightning()) {
            return;
        }
        // An arrow, a beam; a painting's atlas, a line, what blends or fades along
        // its length (a crystal's beam) are vanilla's: a quad here has one colour.
        if (!type.hasBlending() && oneOpaqueColor(pose, renderer) && beginDraw(type, null, OverlayTexture.NO_OVERLAY)) {
            renderer.render(pose.last(), this);
            endDraw();
        } else {
            if (handCapture && !glintPass(type)) {
                handVanillaFallback = true;
                return;
            }
            OrderedSubmitNodeCollector to = toVanilla(pose);
            to.submitCustomGeometry(pose, glintPass(type) ? GlintOver.of(type) : type, renderer);
            pose.popPose();
        }
    }

    private boolean oneOpaqueColor(PoseStack pose, SubmitNodeCollector.CustomGeometryRenderer renderer) {
        probing = true;
        probeOpaqueAndOneColor = true;
        probeFirst = true;
        vertexOpen = false;
        try {
            renderer.render(pose.last(), this);
            closeVertex();
        } finally {
            probing = false;
        }
        return probeOpaqueAndOneColor;
    }

    // Quads the particle pipeline takes itself (ParticleFrameExport).
    @Override
    public void submitQuadParticleGroup(QuadParticleRenderState particles) {
        lane.omit(R2Abi.ENTITY_OMIT_SUBMIT);
    }

    @Override
    public void submitGizmoPrimitives(
        DrawableGizmoPrimitives.Group group, CameraRenderState camera, boolean onTop) {
        vanillaSubmits = true;
        vanilla.order(vanillaOrder).submitGizmoPrimitives(group, camera, onTop);
    }

    // The chained vertex form, as custom geometry draws: the vertex is whole when
    // the next begins.
    @Override
    public VertexConsumer addVertex(float x, float y, float z) {
        closeVertex();
        vertexOpen = true;
        openX = x;
        openY = y;
        openZ = z;
        openColor = -1;
        openU = 0.0f;
        openV = 0.0f;
        return this;
    }

    private void closeVertex() {
        if (vertexOpen) {
            vertexOpen = false;
            addVertex(openX, openY, openZ, openColor, openU, openV, 0, 0, 0.0f, 0.0f, 0.0f);
        }
    }

    @Override
    public VertexConsumer setColor(int red, int green, int blue, int alpha) {
        openColor = ARGB.color(alpha, red, green, blue);
        return this;
    }

    @Override
    public VertexConsumer setColor(int color) {
        openColor = color;
        return this;
    }

    @Override
    public VertexConsumer setUv(float u, float v) {
        openU = u;
        openV = v;
        return this;
    }

    @Override
    public VertexConsumer setUv1(int u, int v) {
        return this;
    }

    @Override
    public VertexConsumer setUv2(int u, int v) {
        return this;
    }

    @Override
    public VertexConsumer setUv3(float u, float v) {
        return this;
    }

    @Override
    public VertexConsumer setNormal(float x, float y, float z) {
        return this;
    }

    @Override
    public VertexConsumer setLineWidth(float width) {
        return this;
    }
}
