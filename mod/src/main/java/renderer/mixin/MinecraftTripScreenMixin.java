package renderer.mixin;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.Screen;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.lifecycle.WorldLoader;

// A trip to another dimension opens the level loading screen without the frame of it
// Minecraft would show at once: the window stays on the last one (WorldLoader.tripOpens).
@Mixin(Minecraft.class)
public abstract class MinecraftTripScreenMixin {
    @Inject(method = "setScreenAndShow", at = @At("HEAD"), cancellable = true)
    private void renderer$noFrameOfItOnATrip(Screen screen, CallbackInfo ci) {
        Minecraft client = (Minecraft) (Object) this;
        if (WorldLoader.tripOpens(client, screen)) {
            client.gui.setScreen(screen);
            ci.cancel();
        }
    }
}
