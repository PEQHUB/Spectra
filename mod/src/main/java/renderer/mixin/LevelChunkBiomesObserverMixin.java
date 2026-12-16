package renderer.mixin;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.world.level.chunk.LevelChunk;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.capture.terrain.ColumnCapture;

// A client chunk's biomes replaced in place (ClientboundChunksBiomesPacket,
// after the server's /fillbiome), which fires no chunk load: its column is
// re-sent at the end of the tick, with its tints' and precipitation's
// biomes.
@Mixin(LevelChunk.class)
public abstract class LevelChunkBiomesObserverMixin {
    @Inject(method = "replaceBiomes", at = @At("RETURN"))
    private void renderer$recordBiomesReplaced(FriendlyByteBuf buffer, CallbackInfo ci) {
        LevelChunk chunk = (LevelChunk) (Object) this;
        if (chunk.getLevel() instanceof ClientLevel level) {
            ColumnCapture.biomesReplaced(level, chunk);
        }
    }
}
