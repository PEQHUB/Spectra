package renderer.mixin;

import net.minecraft.client.GameLoadCookie;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;

@Mixin(Minecraft.class)
public abstract class MinecraftHdrMixin {
    // javap, 26.4-snapshot-2: vanilla's failure callback rolls packs back but
    // never completes the public reload future. Observe failure here so an
    // explicit retry cannot stay locked out after resource-pack recovery.
    // Optional (require = 0), the target being a synthetic lambda: without
    // it HDR still works, as the recovery reload's ShaderManager.apply
    // re-prepares it (finishOutputReload); only a failed recovery leaves a
    // retry locked out. It runs only on a failed reload, so a missed hook
    // shows in tools/mixin-check.py, not in the log.
    @Inject(method = "lambda$reloadResourcePacks$1(ZLnet/minecraft/client/GameLoadCookie;Ljava/lang/Throwable;)V",
        at = @At("HEAD"), require = 0)
    private void renderer$failedReload(boolean recovery, GameLoadCookie cookie, Throwable failure, CallbackInfo callback) {
        RendererClient.failOutputReload(failure);
    }
}
