package renderer.client.bench;

import com.mojang.blaze3d.platform.InputConstants;
import java.util.ArrayList;
import java.util.List;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;
import renderer.client.nativebridge.RendererNative;

/**
 * A preview for judging cloud looks in play, for the dev client only: with RADSER2_CLOUD_LOOKS set to
 * "name=folder;name=folder" (folders tools/swap.py made; an empty one is the build's shaders), F9 steps
 * through them on the same sky. Without it, nothing is registered. Removed once a look is chosen.
 */
public final class CloudLooks {
    private static final List<String> names = new ArrayList<>();
    private static final List<String> folders = new ArrayList<>();
    private static KeyMapping next;
    private static int look;
    private static boolean pending;
    private static boolean warmed;

    private CloudLooks() {
    }

    public static void register() {
        String looks = System.getenv("RADSER2_CLOUD_LOOKS");
        if (looks == null || looks.isBlank()) {
            return;
        }
        for (String entry : looks.split(";")) {
            int at = entry.indexOf('=');
            if (at > 0) {
                names.add(entry.substring(0, at));
                folders.add(entry.substring(at + 1));
            }
        }
        if (names.size() < 2) {
            return;
        }
        next = KeyMappingHelper.registerKeyMapping(
            new KeyMapping("key.radser2.cloud_look", InputConstants.KEY_F9, KeyMapping.Category.MISC));
        ClientTickEvents.END_CLIENT_TICK.register(CloudLooks::tick);
    }

    private static void tick(Minecraft minecraft) {
        if (minecraft.level == null || minecraft.player == null) {
            return;
        }
        // Their pipelines built ahead, off the frame thread, so that a step takes a second or so.
        if (!warmed) {
            warmed = RendererNative.warmShaderVariants(folders.stream().filter(f -> !f.isEmpty())
                .toArray(String[]::new)) == 0;
        }
        while (next.consumeClick()) {
            look = (look + 1) % names.size();
            pending = true;
            say(minecraft, "Clouds " + (look + 1) + "/" + names.size() + ": loading " + names.get(look) + "…");
        }
        if (pending) {
            int used = RendererNative.useShaderVariant(folders.get(look));
            if (used != 0) {
                pending = false;
                say(minecraft, "Clouds " + (look + 1) + "/" + names.size() + ": " + names.get(look)
                    + (used < 0 ? " failed to load" : ""));
            }
        }
    }

    private static void say(Minecraft minecraft, String message) {
        minecraft.player.sendOverlayMessage(Component.literal(message));
    }
}
