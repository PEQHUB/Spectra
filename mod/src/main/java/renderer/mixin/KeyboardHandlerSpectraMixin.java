package renderer.mixin;

import net.minecraft.client.KeyboardHandler;
import net.minecraft.client.input.KeyEvent;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.spectra.Spectra;

// The Open Spectra key is checked ahead of Minecraft's global keys, on a
// press only, so it closes Spectra when no text field has focus. Its default,
// K, is no vanilla key's; bound to one, it takes that key's press in game, as
// Controls shows in red.
@Mixin(KeyboardHandler.class)
public abstract class KeyboardHandlerSpectraMixin {
    @Inject(method = "keyPress", cancellable = true, at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/Minecraft;handleGlobalKeyPress(Lcom/mojang/blaze3d/platform/InputConstants$Key;Z)Z"))
    private void renderer$openSpectra(long handle, int action, KeyEvent event, CallbackInfo callback) {
        if (Spectra.handleKey(event)) callback.cancel();
    }
}
