package renderer.client.entity;

import com.mojang.blaze3d.vertex.PoseStack;
import java.util.List;
import java.util.function.Function;
import net.fabricmc.fabric.api.client.renderer.v1.mesh.Mesh;
import net.fabricmc.fabric.api.client.renderer.v1.mesh.QuadView;
import net.fabricmc.fabric.api.client.renderer.v1.render.FabricOrderedSubmitNodeCollector;
import net.fabricmc.fabric.api.client.renderer.v1.sprite.FabricTextureAtlas;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.OrderedSubmitNodeCollector;
import net.minecraft.client.renderer.block.dispatch.BlockStateModelPart;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.client.renderer.item.ItemStackRenderState;
import net.minecraft.client.renderer.rendertype.RenderType;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.client.resources.model.geometry.ItemQuads;
import net.minecraft.util.ARGB;
import net.minecraft.util.LightCoordsUtil;
import net.minecraft.world.item.ItemDisplayContext;
import org.joml.Matrix4fc;
import renderer.seam.R2Abi;

// The collector with the mesh forms of Fabric's renderer API, made only when that
// API is loaded (EntityFrameCollector.create). The API adds its interface to
// vanilla's collectors by mixin, so what goes to vanilla is cast to it. With it, BlockStateModelWrapper
// gives a block model's quads to a mesh and none to its parts, so a held or placed
// block item, a block in a frame or a minecart and every block a mod draws through
// the API come only by these; the API's defaults hand the parts alone to the
// vanilla form, and the block would not be drawn.
final class FabricMeshFrameCollector extends EntityFrameCollector implements FabricOrderedSubmitNodeCollector {
    private static final ItemQuads NO_ITEM_QUADS = new ItemQuads(List.of(), List.of(), List.of());
    private boolean meshBlends;

    private FabricMeshFrameCollector(EntityFrameLane lane) {
        super(lane);
    }

    // EntityFrameCollector.create's way in, typed as the base class.
    static EntityFrameCollector create(EntityFrameLane lane) {
        return new FabricMeshFrameCollector(lane);
    }

    // A quad of a mesh, as a baked quad: which sprite it shows is found from its
    // atlas UVs, as the mesh keeps none.
    private void meshQuad(Matrix4fc pose, QuadView quad, RenderType type, int[] tints) {
        TextureAtlasSprite sprite = ((FabricTextureAtlas) Minecraft.getInstance().getAtlasManager()
            .getAtlasOrThrow(quad.atlas().getId()))
            .spriteFinder()
            .find(quad);
        int emission = quad.emissive() ? EMISSIVE_LEVEL : LightCoordsUtil.block(quad.lightmap(0));
        if (!beginSpriteQuad(sprite, type, emission)) {
            return;
        }
        for (int k = 0; k < 4; k++) {
            pose.transformPosition(quad.x(k), quad.y(k), quad.z(k), vertex);
            spriteCorner(k, quad.u(k), quad.v(k));
        }
        int tint = quad.tintIndex();
        int color = quad.color(0);
        quadColor = tint >= 0 && tint < tints.length ? ARGB.multiply(color, ARGB.opaque(tints[tint])) : color;
        quad();
    }

    @Override
    public void submitBlockModel(
        PoseStack pose, Function<ChunkSectionLayer, RenderType> types, boolean translucent,
        List<BlockStateModelPart> parts, Mesh mesh, int[] tints, int light, int overlay, int outline) {
        if (outline != 0) {
            OrderedSubmitNodeCollector to = toOutlines(pose);
            ((FabricOrderedSubmitNodeCollector) to).submitBlockModel(
                pose, types, translucent, parts, mesh, tints, light, overlay, outline);
            pose.popPose();
        }
        if (outlineOnly(types)) {
            return;
        }
        if (translucent) {
            if (handCapture) {
                handVanillaFallback = true;
                return;
            }
            OrderedSubmitNodeCollector to = toVanilla(pose);
            ((FabricOrderedSubmitNodeCollector) to).submitBlockModel(pose, types, true, parts, mesh, tints, light, overlay, 0);
            pose.popPose();
            return;
        }
        drawOverlay = overlayFlags(overlay);
        Matrix4fc posed = pose.last().pose();
        submitParts(posed, parts, tints);
        if (mesh != null) {
            mesh.forEach(quad -> meshQuad(posed, quad, types.apply(quad.chunkLayer()), tints));
        }
    }

    // A draw whose every layer is an outline type shows only its outline, as in
    // the vanilla form: the API's own (BlockModelRenderState.submitOnlyOutline)
    // maps every layer to one type.
    private static boolean outlineOnly(Function<ChunkSectionLayer, RenderType> types) {
        for (ChunkSectionLayer layer : ChunkSectionLayer.values()) {
            RenderType type = types.apply(layer);
            if (type == null || !type.isOutline()) {
                return false;
            }
        }
        return true;
    }

    @Override
    public void submitBreakingBlockModel(
        PoseStack pose, List<BlockStateModelPart> parts, Mesh mesh, int progress, boolean translucent) {
        OrderedSubmitNodeCollector to = toVanilla(pose);
        ((FabricOrderedSubmitNodeCollector) to).submitBreakingBlockModel(pose, parts, mesh, progress, translucent);
        pose.popPose();
    }

    // An item with a mesh: a mesh that blends goes to vanilla whole, as the vanilla
    // form sends its translucent quads; the rest is traced. The glint of a traced
    // mesh is counted, not drawn: GlintOver takes baked quads.
    @Override
    public void submitItem(
        PoseStack pose, ItemDisplayContext context, int light, int overlay, int outline, int[] tints,
        ItemQuads quads, Mesh mesh, ItemStackRenderState.FoilType foil) {
        // A mod's call without a mesh is the vanilla form's.
        if (mesh == null) {
            submitItem(pose, context, light, overlay, outline, tints, quads, foil);
            return;
        }
        if (outline != 0) {
            OrderedSubmitNodeCollector to = toOutlines(pose);
            ((FabricOrderedSubmitNodeCollector) to).submitItem(pose, context, light, overlay, outline, tints, quads, mesh, foil);
            pose.popPose();
        }
        submitItem(pose, context, light, overlay, 0, tints, quads, foil);
        meshBlends = false;
        mesh.forEach(quad -> meshBlends |= quad.itemRenderType().hasBlending());
        if (meshBlends) {
            if (handCapture) {
                handVanillaFallback = true;
                return;
            }
            OrderedSubmitNodeCollector to = toVanilla(pose);
            ((FabricOrderedSubmitNodeCollector) to).submitItem(pose, context, light, overlay, 0, tints, NO_ITEM_QUADS, mesh, foil);
            pose.popPose();
            return;
        }
        drawOverlay = overlayFlags(overlay);
        Matrix4fc posed = pose.last().pose();
        mesh.forEach(quad -> meshQuad(posed, quad, quad.itemRenderType(), tints));
        if (mesh.size() > 0 && foil != ItemStackRenderState.FoilType.NONE) {
            lane.omit(R2Abi.ENTITY_OMIT_GLINT);
        }
    }
}
