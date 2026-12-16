package renderer.mixin;

import com.mojang.logging.LogUtils;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanUtils;
import java.util.concurrent.atomic.AtomicBoolean;
import org.slf4j.Logger;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;

// Minecraft finds a lost device in its own waits and submits, and ends the game
// with a crash report that cannot say which work was lost. The renderer shares
// that device: it is told first, and writes the driver's fault record and the
// pass the GPU had reached (renderer_runtime.cpp, report_host_device_loss).
@Mixin(VulkanUtils.class)
public abstract class VulkanUtilsDeviceLossMixin {
    private static final Logger RENDERER_LOGGER = LogUtils.getLogger();
    private static final int VK_ERROR_DEVICE_LOST = -4;
    private static final AtomicBoolean RENDERER_REPORTED = new AtomicBoolean(false);

    @Inject(
        method = "crashIfFailure(Lcom/mojang/renderpearl/backend/vulkan/VulkanDevice;ILjava/lang/String;)V",
        at = @At("HEAD"))
    private static void renderer$reportDeviceLoss(VulkanDevice device, int result, String message, CallbackInfo ci) {
        if (result != VK_ERROR_DEVICE_LOST || !RendererClient.nativeLoaded()
                || !RENDERER_REPORTED.compareAndSet(false, true)) {
            return;
        }
        try {
            RendererNative.reportHostDeviceLoss(message == null ? "" : message);
        } catch (Throwable failure) {
            RENDERER_LOGGER.error("HOST_DEVICE_LOSS_REPORT_FAILED", failure);
        }
    }
}
