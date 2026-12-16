package renderer.mixin;

import net.minecraft.client.Options;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import net.minecraft.client.gui.screens.options.VideoSettingsScreen;
import net.minecraft.network.chat.Component;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.spectra.Spectra;
import renderer.client.spectra.SpectraSettings;

@Mixin(VideoSettingsScreen.class)
public abstract class VideoSettingsScreenMixin extends OptionsSubScreen {
    private VideoSettingsScreenMixin(Screen parent, Options options, Component title) { super(parent, options, title); }

    @Inject(method = "addOptions()V", at = @At("RETURN"))
    private void renderer$spectra(CallbackInfo callback) {
        try {
            list.addBig(Button.builder(Component.literal("Spectra…"), button -> Spectra.open(this)).build());
        } catch (Throwable failure) { SpectraSettings.warnOnce("Could not add the Spectra button"); }
    }
}
