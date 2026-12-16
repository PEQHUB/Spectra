package renderer.mixin;

import java.util.List;
import java.util.Map;
import net.minecraft.client.model.geom.ModelPart;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

// A baked part's own boxes and named children, which custom entity models
// rebuild (renderer.client.cem.CemModels).
@Mixin(ModelPart.class)
public interface ModelPartAccessor {
    @Accessor("cubes")
    List<ModelPart.Cube> renderer$cubes();

    @Accessor("children")
    Map<String, ModelPart> renderer$children();
}
