package renderer.mixin;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.damagesource.DamageSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.lifecycle.WorldLoader;

// This game's own server goes on while the world loader holds its screen, as it
// must to send the chunks. Its world stands still, but the player's own ticks go on
// (fire, air, effects), and vanilla looks after a joining player for only 3
// seconds. The player of this game, who cannot yet see the world, takes no harm
// in it; a LAN guest's game looks after its own. A world open to LAN is not held
// (WorldLoader), and its host is looked after as vanilla's are.
@Mixin(ServerPlayer.class)
public abstract class ServerPlayerWorldLoaderMixin {
    @Inject(method = "isInvulnerableTo", at = @At("HEAD"), cancellable = true)
    private void renderer$safeWhileHeld(ServerLevel level, DamageSource source, CallbackInfoReturnable<Boolean> invulnerable) {
        if (WorldLoader.holding() && !level.getServer().isPublished()) {
            ServerPlayer player = (ServerPlayer) (Object) this;
            if (level.getServer().isSingleplayerOwner(player.nameAndId())) {
                invulnerable.setReturnValue(true);
            }
        }
    }
}
