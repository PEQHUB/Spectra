package renderer.client.spectra;

import com.mojang.blaze3d.platform.InputConstants;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.input.KeyEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import renderer.client.RendererClient;

// Entry points: the "Open Spectra" key mapping, its key interception, the
// flashlight key and the client tick that flushes and saves settings.
public final class Spectra {
    private static final double FLASHLIGHT_ANGLE_STEP = 8; // degrees per wheel notch, fractional scrolling included
    private static final double FLASHLIGHT_LUMENS_STEP = Math.sqrt(2); // half a stop per click

    private static KeyMapping open;
    private static KeyMapping flashlight;
    // The flashlight key toggles on release unless the wheel or a mouse button
    // adjusted the beam while it was held.
    private static boolean flashlightHeld, flashlightAdjusted;

    private Spectra() { }

    public static void register() {
        try {
            ClientTickEvents.END_CLIENT_TICK.register(Spectra::tick);
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not register the Spectra tick");
        }
        try {
            KeyMapping.Category category = KeyMapping.Category.register(Identifier.fromNamespaceAndPath("radser2", "spectra"));
            // Keys no vanilla mapping takes in 26.4, F3's combinations included
            // (Options: O is Friends, G Quick Actions).
            open = KeyMappingHelper.registerKeyMapping(
                new KeyMapping("key.radser2.open_spectra", InputConstants.KEY_K, category));
            flashlight = KeyMappingHelper.registerKeyMapping(
                new KeyMapping("key.radser2.flashlight", InputConstants.KEY_Z, category));
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not register the Open Spectra key");
        }
    }

    public static void open(Screen parent) {
        try {
            Minecraft.getInstance().gui.setScreen(new SpectraScreen(parent));
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not open Spectra");
        }
    }

    static KeyMapping mapping() { return open; }

    public static String keyName() {
        if (open == null) return "Unavailable";
        if (open.isUnbound()) return "Not bound";
        return open.getTranslatedKeyMessage().getString();
    }

    // From KeyboardHandler.keyPress, ahead of Minecraft's global keys, on a
    // press only. True consumes the press.
    public static boolean handleKey(KeyEvent event) {
        try {
            if (open == null || event == null || !open.matches(event)) return false;
            Minecraft minecraft = Minecraft.getInstance();
            if (minecraft.options.keyDebugModifier.isDown() || minecraft.gui.overlay() != null) return false;
            Screen screen = minecraft.gui.screen();
            if (screen == null) {
                if (minecraft.level == null || minecraft.player == null) return false;
                open(null);
                return true;
            }
            return screen instanceof SpectraScreen spectra && spectra.closeFromKey();
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Open Spectra key handling failed");
            return false;
        }
    }

    // A keyboard binding is handled by handleKey; this covers mouse bindings.
    private static void tick(Minecraft minecraft) {
        try {
            if (open != null) {
                while (open.consumeClick()) {
                    if (minecraft.gui.screen() == null && minecraft.gui.overlay() == null
                            && minecraft.level != null && minecraft.player != null && boundToMouse()) {
                        open(null);
                    }
                }
            }
            if (flashlight != null) {
                boolean pressed = false;
                while (flashlight.consumeClick()) pressed = true;
                if (!inGame(minecraft)) {
                    flashlightHeld = false;
                } else {
                    if (pressed && !flashlightHeld) {
                        flashlightHeld = true;
                        flashlightAdjusted = false;
                    }
                    if (flashlightHeld && !flashlight.isDown()) {
                        flashlightHeld = false;
                        if (!flashlightAdjusted) {
                            SpectraSettings.set(SpectraSettings.FLASHLIGHT, SpectraSettings.FLASHLIGHT.on() ? 0 : 1);
                        }
                    }
                }
            }
            SpectraSettings.tick();
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra tick failed");
        }
    }

    // From MouseHandler.onScroll: while the flashlight key is held the wheel
    // sets the beam angle, up to widen. True consumes the scroll.
    public static boolean handleScroll(double vertical) {
        try {
            if (!adjustingFlashlight()) return false;
            if (Double.isFinite(vertical) && vertical != 0) {
                SpectraSettings.Slider angle = SpectraSettings.FLASHLIGHT_ANGLE;
                adjustFlashlight(angle, angle.value() + vertical * FLASHLIGHT_ANGLE_STEP);
            }
            return true;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Flashlight scroll handling failed");
            return false;
        }
    }

    // From MouseHandler.onButton, on a press only: while the flashlight key is
    // held, left click brightens and right click dims. True consumes the press.
    public static boolean handleMouseButton(int button) {
        try {
            if ((button != InputConstants.MOUSE_BUTTON_LEFT && button != InputConstants.MOUSE_BUTTON_RIGHT)
                    || !adjustingFlashlight()) return false;
            SpectraSettings.Slider lumens = SpectraSettings.FLASHLIGHT_LUMENS;
            double next = lumens.value() * (button == InputConstants.MOUSE_BUTTON_LEFT
                ? FLASHLIGHT_LUMENS_STEP : 1 / FLASHLIGHT_LUMENS_STEP);
            adjustFlashlight(lumens, next);
            return true;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Flashlight click handling failed");
            return false;
        }
    }

    // Not while Minecraft draws the world itself: there is no beam to adjust.
    private static boolean adjustingFlashlight() {
        return flashlight != null && flashlight.isDown() && inGame(Minecraft.getInstance())
            && RendererClient.hostCompositeActive();
    }

    // Adjusting turns the light on, and the action bar shows the beam.
    private static void adjustFlashlight(SpectraSettings.Slider slider, double value) {
        flashlightHeld = true;
        flashlightAdjusted = true;
        SpectraSettings.set(SpectraSettings.FLASHLIGHT, 1);
        SpectraSettings.set(slider, value);
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft.player != null) {
            minecraft.player.sendOverlayMessage(Component.literal("Flashlight · "
                + SpectraSettings.FLASHLIGHT_ANGLE.format(SpectraSettings.FLASHLIGHT_ANGLE.value()) + " · "
                + SpectraSettings.FLASHLIGHT_LUMENS.format(SpectraSettings.FLASHLIGHT_LUMENS.value())));
        }
    }

    private static boolean inGame(Minecraft minecraft) {
        return minecraft.gui.screen() == null && minecraft.gui.overlay() == null
            && minecraft.level != null && minecraft.player != null;
    }

    private static boolean boundToMouse() {
        return KeyMappingHelper.getBoundKeyOf(open).getType() == InputConstants.Type.MOUSE;
    }
}
