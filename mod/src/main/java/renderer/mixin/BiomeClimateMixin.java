package renderer.mixin;

import net.minecraft.world.attribute.EnvironmentAttributeMap;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeGenerationSettings;
import net.minecraft.world.level.biome.BiomeSpecialEffects;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Coerce;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.weather.BiomeClimate;

// Every biome keeps its downfall and temperature modifier (BiomeClimate), read
// from the climate it is made with: Biome.ClimateSettings is package-private,
// so it comes in coerced.
@Mixin(Biome.class)
public abstract class BiomeClimateMixin implements BiomeClimate {
    @Unique private float renderer$downfall;
    @Unique private boolean renderer$frozen;

    @Inject(method = "<init>", at = @At("RETURN"))
    private void renderer$keepClimate(
        @Coerce Object climate,
        EnvironmentAttributeMap attributes,
        BiomeSpecialEffects effects,
        BiomeGenerationSettings generation,
        CallbackInfo ci) {
        ClimateSettingsAccessor settings = (ClimateSettingsAccessor) climate;
        renderer$downfall = settings.renderer$downfall();
        renderer$frozen = settings.renderer$temperatureModifier() == Biome.TemperatureModifier.FROZEN;
    }

    @Override
    public float renderer$downfall() {
        return renderer$downfall;
    }

    @Override
    public boolean renderer$frozen() {
        return renderer$frozen;
    }
}
