package renderer.mixin;

import java.util.Optional;
import net.minecraft.client.Minecraft;
import net.minecraft.server.WorldStem;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.world.level.gamerules.GameRules;
import net.minecraft.world.level.storage.LevelStorageSource;
import org.objectweb.asm.Opcodes;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.lifecycle.RegionRead;
import renderer.client.lifecycle.WorldLoader;

// A world's region files read from the moment its server is made, before the server
// has started or the client connected (RegionRead.open).
@Mixin(Minecraft.class)
public abstract class MinecraftRegionReadMixin {
    @Inject(method = "doWorldLoad", at = @At(value = "FIELD",
        target = "Lnet/minecraft/client/Minecraft;singleplayerServer:Lnet/minecraft/client/server/IntegratedServer;",
        opcode = Opcodes.PUTFIELD, shift = At.Shift.AFTER))
    private void renderer$readAhead(LevelStorageSource.LevelStorageAccess access, PackRepository packs,
        WorldStem stem, Optional<GameRules> gameRules, boolean newWorld, CallbackInfo ci) {
        Minecraft client = (Minecraft) (Object) this;
        WorldLoader.opening(client.getSingleplayerServer(), newWorld);
        RegionRead.open(client, access, stem, newWorld);
    }
}
