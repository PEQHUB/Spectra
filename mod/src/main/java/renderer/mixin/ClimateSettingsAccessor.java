package renderer.mixin;

import net.minecraft.world.level.biome.Biome;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

// Biome.ClimateSettings, a package-private record (BiomeClimateMixin).
@Mixin(targets = "net.minecraft.world.level.biome.Biome$ClimateSettings")
public interface ClimateSettingsAccessor {
    @Accessor("downfall")
    float renderer$downfall();

    @Accessor("temperatureModifier")
    Biome.TemperatureModifier renderer$temperatureModifier();
}
