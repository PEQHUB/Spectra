package renderer.mixin;

import com.mojang.renderpearl.backend.vulkan.VulkanGpuSurface;
import org.lwjgl.vulkan.KHRSwapchain;
import org.lwjgl.vulkan.VkPresentInfoKHR;
import org.lwjgl.vulkan.VkQueue;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;

// Vanilla's Vulkan present (the fallback under Spectra's DXGI surface,
// VulkanDeviceSurfaceMixin), on the queue it submits on, under the renderer's
// queue-submit mutex as its submits are (VulkanQueueSubmissionLockMixin).
// 26.4 and 26.4-snapshot-7 javap: present() is renderpearl's one
// vkQueuePresentKHR.
@Mixin(VulkanGpuSurface.class)
public abstract class VulkanGpuSurfaceLockMixin {
    @Redirect(
        method = "present()V",
        at = @At(
            value = "INVOKE",
            target = "Lorg/lwjgl/vulkan/KHRSwapchain;vkQueuePresentKHR(Lorg/lwjgl/vulkan/VkQueue;Lorg/lwjgl/vulkan/VkPresentInfoKHR;)I"))
    private int renderer$presentLocked(VkQueue queue, VkPresentInfoKHR presentInfo) {
        boolean locked = RendererClient.nativeLoaded() && RendererNative.lockHostQueue();
        try {
            return KHRSwapchain.vkQueuePresentKHR(queue, presentInfo);
        } finally {
            if (locked) {
                RendererNative.unlockHostQueue();
            }
        }
    }
}
