package renderer.mixin;

import net.minecraft.client.model.geom.ModelPart;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import renderer.client.cem.CemAnimatedPart;

@Mixin(ModelPart.class)
public abstract class ModelPartCemMixin implements CemAnimatedPart {
    @Unique
    private Object renderer$cemAnimation;

    @Override
    public Object renderer$cemAnimation() {
        return renderer$cemAnimation;
    }

    @Override
    public void renderer$setCemAnimation(Object animation) {
        renderer$cemAnimation = animation;
    }
}
