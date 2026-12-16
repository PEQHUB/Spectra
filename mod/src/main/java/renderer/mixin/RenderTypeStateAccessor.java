package renderer.mixin;

import com.mojang.blaze3d.pipeline.RenderPipeline;
import net.minecraft.client.renderer.rendertype.RenderSetup;
import net.minecraft.client.renderer.rendertype.RenderType;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;
import org.spongepowered.asm.mixin.gen.Invoker;

// The entity frame capture reads a layer's textures and transforms from it.
@Mixin(RenderType.class)
public interface RenderTypeStateAccessor {
    @Accessor("state")
    RenderSetup renderer$state();
    // 26.4-snapshot-5 removed RenderType.pipeline(); this field is the
    // pipeline it returned, the one drawn without order-independent transparency.
    @Accessor("nonOitPipeline")
    RenderPipeline renderer$pipeline();

    // Package-private in vanilla; only Fabric API's transitive access wideners,
    // which a player need not have, make it public.
    @Invoker("create")
    static RenderType renderer$create(String name, RenderSetup setup) {
        throw new AssertionError();
    }
}
