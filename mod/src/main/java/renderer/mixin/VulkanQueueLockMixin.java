package renderer.mixin;

import com.mojang.renderpearl.backend.vulkan.VulkanQueue;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkQueue;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;

// Minecraft's queue idle, under the renderer's queue-submit mutex as its
// submits are (VulkanQueueSubmissionLockMixin). 26.4 and 26.4-snapshot-7
// javap: waitIdle() is renderpearl's one vkQueueWaitIdle.
@Mixin(VulkanQueue.class)
public abstract class VulkanQueueLockMixin {
    @Redirect(
        method = "waitIdle()V",
        at = @At(value = "INVOKE", target = "Lorg/lwjgl/vulkan/VK12;vkQueueWaitIdle(Lorg/lwjgl/vulkan/VkQueue;)I"))
    private int renderer$waitIdleLocked(VkQueue queue) {
        boolean locked = RendererClient.nativeLoaded() && RendererNative.lockHostQueue();
        try {
            return VK12.vkQueueWaitIdle(queue);
        } finally {
            if (locked) {
                RendererNative.unlockHostQueue();
            }
        }
    }
}
