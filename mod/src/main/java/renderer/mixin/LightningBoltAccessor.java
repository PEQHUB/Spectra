package renderer.mixin;

import net.minecraft.world.entity.LightningBolt;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

// A bolt flashes on the ticks that leave its life at 0 or more
// (WeatherFrameExport).
@Mixin(LightningBolt.class)
public interface LightningBoltAccessor {
    @Accessor("life")
    int renderer$life();
}
