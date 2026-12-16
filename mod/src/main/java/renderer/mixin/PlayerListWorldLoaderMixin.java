package renderer.mixin;

import net.minecraft.network.Connection;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.network.CommonListenerCookie;
import net.minecraft.server.players.PlayerList;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.lifecycle.WorldLoader;

// This game's own server freezes its world as its player joins, before the level
// info that carries the freeze to the client (PlayerList.sendLevelInfo,
// ServerTickRateManager.updateJoiningPlayer): WorldLoader.playerJoins.
@Mixin(PlayerList.class)
public abstract class PlayerListWorldLoaderMixin {
    @Shadow @Final private MinecraftServer server;

    @Inject(method = "placeNewPlayer", at = @At("HEAD"))
    private void renderer$freezeUnderTheScreen(Connection connection, ServerPlayer player, CommonListenerCookie cookie,
        CallbackInfo ci) {
        WorldLoader.playerJoins(this.server, player);
    }
}
