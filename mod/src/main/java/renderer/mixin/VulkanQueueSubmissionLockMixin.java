package renderer.mixin;

import com.mojang.renderpearl.backend.vulkan.VulkanQueue;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VkQueue;
import org.lwjgl.vulkan.VkSubmitInfo2;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;

// The renderer's bake and frame go on Minecraft's graphics queue, so that
// they and Minecraft's composite of the frame run in plain order; without a
// spare queue in that family the section builds do too, from worker threads
// (native/src/device/device_context.h). Vulkan wants every submit, present
// and idle on a queue externally synchronized with the others: Minecraft's
// hold the renderer's queue-submit mutex, as the renderer's own do. 26.4 and
// 26.4-snapshot-7 javap: renderpearl calls vkQueueSubmit2KHR only here; its
// idles and its present are VulkanQueueLockMixin's, D3D12GpuSurfaceLockMixin's
// and VulkanGpuSurfaceLockMixin's.
@Mixin(VulkanQueue.Submission.class)
public abstract class VulkanQueueSubmissionLockMixin {
    @Redirect(
        method = "close()V",
        at = @At(
            value = "INVOKE",
            target = "Lorg/lwjgl/vulkan/KHRSynchronization2;vkQueueSubmit2KHR(Lorg/lwjgl/vulkan/VkQueue;Lorg/lwjgl/vulkan/VkSubmitInfo2$Buffer;J)I"))
    private int renderer$submitLocked(VkQueue queue, VkSubmitInfo2.Buffer submits, long fence) {
        boolean locked = RendererClient.nativeLoaded() && RendererNative.lockHostQueue();
        try {
            return KHRSynchronization2.vkQueueSubmit2KHR(queue, submits, fence);
        } finally {
            if (locked) {
                RendererNative.unlockHostQueue();
            }
        }
    }
}
