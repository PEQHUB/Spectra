package renderer.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.capture.terrain.ColumnCapture;

// Where each section of a chunk packet lies in the packet's bytes, as the
// client reads it: ColumnCapture sends those bytes on to native.
@Mixin(LevelChunk.class)
public abstract class LevelChunkPacketSectionsMixin {
    @Inject(method = "replaceWithPacketData", at = @At("HEAD"))
    private void renderer$packetReadBegins(CallbackInfo ci) {
        final LevelChunk chunk = (LevelChunk) (Object) this;
        ColumnCapture.packetReadBegins(chunk, chunk.getSections().length);
    }

    @WrapOperation(method = "replaceWithPacketData", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/world/level/chunk/LevelChunkSection;read(Lnet/minecraft/network/FriendlyByteBuf;)V"))
    private void renderer$sectionRead(LevelChunkSection section, FriendlyByteBuf buffer, Operation<Void> original) {
        final int start = buffer.readerIndex();
        original.call(section, buffer);
        ColumnCapture.packetSectionRead((LevelChunk) (Object) this, buffer, start, buffer.readerIndex());
    }
}
