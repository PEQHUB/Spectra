package renderer.mixin;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import java.util.Map;
import net.minecraft.client.model.geom.ModelPart;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.entity.EntityFrameCollector;
import renderer.client.entity.EntityFramePart;

// A part rendered into the entity export is posed by the collector
// (EntityFrameCollector.part), with vanilla's own matrix operations and
// without the normal matrix and pose stack copies the trace does not read,
// over its children as an array (EntityFramePart).
@Mixin(ModelPart.class)
public abstract class ModelPartEntityFrameMixin implements EntityFramePart {
    @Shadow
    @Final
    private Map<String, ModelPart> children;

    // Made by whichever thread first draws the part; two making it at once
    // make the same array.
    @Unique
    private ModelPart[] renderer$childParts;

    @Inject(method = "render(Lcom/mojang/blaze3d/vertex/PoseStack;Lcom/mojang/blaze3d/vertex/VertexConsumer;III)V",
        at = @At("HEAD"), cancellable = true)
    private void renderer$renderTraced(
        PoseStack pose, VertexConsumer buffer, int light, int overlay, int color, CallbackInfo ci) {
        if (buffer instanceof EntityFrameCollector collector) {
            collector.part((ModelPart) (Object) this, pose.last().pose(), color);
            ci.cancel();
        }
    }

    @Override
    public ModelPart[] renderer$childParts() {
        ModelPart[] parts = renderer$childParts;
        if (parts == null) {
            parts = children.values().toArray(new ModelPart[0]);
            renderer$childParts = parts;
        }
        return parts;
    }
}
