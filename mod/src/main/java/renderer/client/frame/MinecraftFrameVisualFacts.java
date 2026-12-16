package renderer.client.frame;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Gui;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.effect.MobEffects;
import renderer.seam.R2Abi;

/**
 * Captures the small, fixed visual-state portion of a Minecraft frame.
 *
 * <p>This is deliberately not a UI draw list.  The UI flags identify the host
 * composition state while native UI command/resource capture remains a
 * separate product seam.  A failed capture reports unavailable rather than
 * inventing a default visual state.
 */
public record MinecraftFrameVisualFacts(
    boolean playerFactsAvailable,
    int playerVisualEffectsMask,
    boolean uiStateAvailable,
    int uiCompositionFlags) {

    public static MinecraftFrameVisualFacts capture(Minecraft client) {
        int playerFlags = 0;
        boolean playerAvailable = false;
        try {
            LocalPlayer player = client.player;
            if (player != null) {
                playerAvailable = true;
                if (player.hasEffect(MobEffects.BLINDNESS)) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_BLINDNESS;
                }
                if (player.hasEffect(MobEffects.DARKNESS)) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_DARKNESS;
                }
                if (player.hasEffect(MobEffects.NIGHT_VISION)) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_NIGHT_VISION;
                }
                if (player.hasEffect(MobEffects.NAUSEA)) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_NAUSEA;
                }
                if (player.isOnFire()) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_FIRE_OVERLAY;
                }
                if (player.isUnderWater()) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_WATER_OVERLAY;
                }
                if (player.isInLava()) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_LAVA_OVERLAY;
                }
                if (player.isFreezing()) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_POWDER_SNOW;
                }
                if (player.portalEffectIntensity > 0.0f || player.oPortalEffectIntensity > 0.0f) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_PORTAL_OVERLAY;
                }
                if (player.hurtTime > 0) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_HURT_TILT;
                }
                if (player.isInvisible()) {
                    playerFlags |= R2Abi.MC_PLAYER_VISUAL_INVISIBILITY;
                }
            }
        } catch (Throwable ignored) {
            playerAvailable = false;
            playerFlags = 0;
        }

        int uiFlags = 0;
        boolean uiAvailable = false;
        try {
            Gui gui = client.gui;
            if (gui != null) {
                uiAvailable = true;
                uiFlags |= R2Abi.MC_UI_COMPOSITION_GUI_PRESENT;
                if (gui.hud != null && !gui.hud.isHidden()) {
                    uiFlags |= R2Abi.MC_UI_COMPOSITION_HUD_VISIBLE;
                } else {
                    uiFlags |= R2Abi.MC_UI_COMPOSITION_HUD_HIDDEN;
                }
                if (gui.screen() != null) {
                    uiFlags |= R2Abi.MC_UI_COMPOSITION_SCREEN;
                    Screen screen = gui.screen();
                    if (screen.isInGameUi()) {
                        uiFlags |= R2Abi.MC_UI_COMPOSITION_IN_GAME_SCREEN;
                    }
                    if (screen.isPauseScreen()) {
                        uiFlags |= R2Abi.MC_UI_COMPOSITION_PAUSED;
                    }
                }
                if (gui.overlay() != null) {
                    uiFlags |= R2Abi.MC_UI_COMPOSITION_OVERLAY;
                }
            }
        } catch (Throwable ignored) {
            uiAvailable = false;
            uiFlags = 0;
        }

        return new MinecraftFrameVisualFacts(
            playerAvailable,
            playerFlags,
            uiAvailable,
            uiFlags);
    }
}
