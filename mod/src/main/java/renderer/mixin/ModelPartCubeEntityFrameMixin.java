package renderer.mixin;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.minecraft.client.model.geom.ModelPart;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.entity.CubeCorners;
import renderer.client.entity.CubeCornersSource;
import renderer.client.entity.EntityFrameCollector;

// A cube compiled into the entity export skips vanilla's per-vertex compile:
// its corners are posed once each and its quads go straight to the frame's
// packet (EntityFrameCollector.cube), the quads addVertex would have made.
// The export was 60% of the render thread's frame (cavern, RD 32), most of
// it per vertex.
@Mixin(ModelPart.Cube.class)
public abstract class ModelPartCubeEntityFrameMixin implements CubeCornersSource {
    @Shadow @Final public ModelPart.Polygon[] polygons;
    @Unique private CubeCorners renderer$corners;

    @Override
    public CubeCorners renderer$corners() {
        CubeCorners corners = renderer$corners;
        if (corners == null) {
            corners = CubeCorners.of(polygons);
            renderer$corners = corners;
        }
        return corners;
    }

    @Inject(method = "compile", at = @At("HEAD"), cancellable = true)
    private void renderer$compileTraced(
        PoseStack.Pose pose, VertexConsumer buffer, int light, int overlay, int color, CallbackInfo ci) {
        if (!(buffer instanceof EntityFrameCollector collector)) return;
        CubeCorners corners = renderer$corners();
        if (corners != CubeCorners.NONE && collector.cube(pose.pose(), corners, color)) ci.cancel();
    }
}
