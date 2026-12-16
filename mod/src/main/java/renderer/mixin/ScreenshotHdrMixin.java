package renderer.mixin;

import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.logging.LogUtils;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.textures.GpuTexture;
import java.nio.ByteBuffer;
import java.io.File;
import java.util.function.Consumer;
import net.minecraft.client.Screenshot;
import net.minecraft.network.chat.Component;
import com.mojang.blaze3d.pipeline.RenderTarget;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;
import renderer.client.presentation.HdrScreenshot;
import renderer.client.presentation.PreviewPixels;

@Mixin(Screenshot.class)
public abstract class ScreenshotHdrMixin {
    @Unique private static boolean renderer$previewHookLogged;

    @Inject(method = "grab(Ljava/io/File;Ljava/lang/String;Lcom/mojang/blaze3d/pipeline/RenderTarget;ILjava/util/function/Consumer;)V",
        at = @At("HEAD"), cancellable = true)
    private static void renderer$hdrScreenshot(File gameDir, String name, RenderTarget target,
            int scale, Consumer<Component> result, CallbackInfo ci) {
        if (scale == 1 && RendererClient.hdrOutputActive()) {
            HdrScreenshot.grab(gameDir, name, result);
            ci.cancel();
        }
    }

    // Both the full-size and downscaled reads use format.blockSize for offsets.
    // Preserve Minecraft's fence, buffer/image lifetime, Y flip and PNG callback.
    // Optional (require = 0, no allow): the target is a synthetic lambda, so a
    // renumbered lambda or a changed read count leaves previews as vanilla
    // reads them instead of stopping the game. Logs once when it first runs.
    @Redirect(method = "lambda$takeScreenshot$1(Lcom/mojang/renderpearl/api/buffers/GpuBuffer;IIILcom/mojang/renderpearl/api/textures/GpuTexture;Ljava/util/function/Consumer;)V",
        at = @At(value = "INVOKE", target = "Ljava/nio/ByteBuffer;getInt(I)I"), require = 0)
    private static int renderer$preview(ByteBuffer bytes, int offset, GpuBuffer buffer,
            int height, int scale, int width, GpuTexture texture, Consumer<NativeImage> consumer) {
        if (!renderer$previewHookLogged) {
            renderer$previewHookLogged = true;
            LogUtils.getLogger().info("RADSER2_SOFT_HOOK screenshot-preview active");
        }
        return PreviewPixels.abgr(bytes, offset, texture.getFormat());
    }
}
