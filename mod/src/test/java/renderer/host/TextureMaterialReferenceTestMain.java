package renderer.host;

import com.google.gson.JsonParser;
import com.mojang.serialization.JsonOps;
import net.minecraft.client.resources.model.sprite.Material;
import net.minecraft.client.resources.model.sprite.TextureSlots;

/** Offline independent engine oracle; never participates in product rendering. */
public final class TextureMaterialReferenceTestMain {
    public static void main(String[] args) {
        for (String value : new String[]{"\"minecraft:block/glass\"",
                "{\"sprite\":\"minecraft:block/glass\"}",
                "{\"sprite\":\"minecraft:block/glass\",\"force_translucent\":true}"}) {
            Material material = Material.CODEC.parse(JsonOps.INSTANCE,
                JsonParser.parseString(value)).getOrThrow();
            check(material.sprite().toString().equals("minecraft:block/glass"), "sprite");
            check(material.forceTranslucent() == value.contains("true"), "force default");
        }
        var parent = TextureSlots.parseTextureMap(JsonParser.parseString(
            "{\"all\":{\"sprite\":\"minecraft:block/glass\",\"force_translucent\":true},"
            + "\"south\":\"#all\",\"face\":\"#south\"}").getAsJsonObject());
        var inherited = new TextureSlots.Resolver().addLast(parent).resolve(() -> "oracle");
        check(inherited.getMaterial("#face").forceTranslucent(), "alias material inheritance");
        for (String value : new String[]{"\"minecraft:block/stone\"",
                "{\"sprite\":\"minecraft:block/stone\"}"}) {
            var child = TextureSlots.parseTextureMap(JsonParser.parseString(
                "{\"all\":" + value + "}").getAsJsonObject());
            var resolved = new TextureSlots.Resolver().addLast(child).addLast(parent)
                .resolve(() -> "oracle");
            Material material = resolved.getMaterial("#face");
            check(material.sprite().toString().equals("minecraft:block/stone")
                && !material.forceTranslucent(), "child replaces entire material");
        }
        for (String value : new String[]{"{\"sprite\":\"minecraft:block/glass\",\"force_translucent\":1}",
                "{\"force_translucent\":true}", "{\"sprite\":\"#all\"}", "42", "null"}) {
            check(Material.CODEC.parse(JsonOps.INSTANCE, JsonParser.parseString(value))
                .error().isPresent(), "invalid material rejected: " + value);
        }
        System.out.println("Minecraft 26.2 texture material oracle passed");
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
