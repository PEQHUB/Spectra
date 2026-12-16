package renderer.client.weather;

/**
 * A biome's climate as vanilla holds it only in Biome.ClimateSettings, a
 * package-private record Biome has no accessor for, kept on the biome itself
 * (BiomeClimateMixin: every Biome is one): its downfall, and whether its
 * temperature modifier is FROZEN.
 */
public interface BiomeClimate {
    float renderer$downfall();

    boolean renderer$frozen();
}
