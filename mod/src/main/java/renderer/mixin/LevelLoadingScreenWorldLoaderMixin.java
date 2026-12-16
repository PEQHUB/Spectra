package renderer.mixin;

import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.narration.NarratedElementType;
import net.minecraft.client.gui.narration.NarrationElementOutput;
import net.minecraft.client.gui.screens.LevelLoadingScreen;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.multiplayer.LevelLoadTracker;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Mth;
import net.minecraft.util.Util;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.lifecycle.WorldLoader;

// The one loading screen, in place of vanilla's view of the chunks and its bar:
// what the world loader is doing, how far along, and the way past it. Its
// background stays vanilla's. Only on a load the loader holds
// (WorldLoader.screenHeld); otherwise the screen is vanilla's.
@Mixin(LevelLoadingScreen.class)
public abstract class LevelLoadingScreenWorldLoaderMixin extends Screen {
    @Unique private static final int RENDERER_BAR_WIDTH = 320;

    @Shadow private LevelLoadTracker loadTracker;
    @Shadow private long lastNarration;

    @Unique private Button renderer$enterNow;

    protected LevelLoadingScreenWorldLoaderMixin(Component title) {
        super(title);
    }

    @Override
    protected void init() {
        super.init();
        renderer$enterNow = addRenderableWidget(Button.builder(Component.literal("Enter now"), button -> WorldLoader.enterNow())
            .bounds(this.width / 2 - 60, this.height / 2 + 24, 120, 20)
            .build());
        renderer$enterNow.setVisible(WorldLoader.holding());
    }

    @Inject(method = "extractRenderState", at = @At("HEAD"), cancellable = true)
    private void renderer$showTheLoader(GuiGraphicsExtractor graphics, CallbackInfo ci) {
        if (renderer$enterNow != null) {
            renderer$enterNow.setVisible(WorldLoader.holding());
        }
        if (!WorldLoader.screenHeld(this.minecraft)) {
            return;
        }
        super.extractRenderState(graphics);
        int left = (this.width - RENDERER_BAR_WIDTH) / 2;
        int top = this.height / 2;
        String status = WorldLoader.holding() ? WorldLoader.status() : "Starting the world";
        float progress = WorldLoader.holding() ? WorldLoader.progress() : WorldLoader.startingProgress(this.loadTracker.serverProgress());
        graphics.centeredText(this.font, Component.literal(status), this.width / 2, top - 14, -1);
        graphics.fill(left, top, left + RENDERER_BAR_WIDTH, top + 3, 0xFF202020);
        graphics.fill(left, top, left + Math.round(progress * RENDERER_BAR_WIDTH), top + 3, 0xFFFFFFFF);
        // Vanilla's narration of the screen, every two seconds.
        long now = Util.getMillis();
        if (now - this.lastNarration > 2000L) {
            this.lastNarration = now;
            this.triggerImmediateNarration(true);
        }
        ci.cancel();
    }

    // What the narrator reads while the loader holds the screen: its progress, in
    // vanilla's words.
    @Inject(method = "updateNarratedWidget", at = @At("HEAD"), cancellable = true)
    private void renderer$narrateTheLoader(NarrationElementOutput output, CallbackInfo ci) {
        if (WorldLoader.holding()) {
            output.add(NarratedElementType.TITLE,
                Component.translatable("loading.progress", Mth.floor(WorldLoader.progress() * 100.0F)));
            ci.cancel();
        }
    }
}
