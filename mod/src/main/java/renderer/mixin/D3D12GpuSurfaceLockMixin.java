package renderer.mixin;

import com.mojang.renderpearl.backend.vulkan.D3D12GpuSurface;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkDevice;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;

// Vanilla's DXGI surface (with -Dradser2.present=vanilla, VulkanDeviceSurfaceMixin)
// idles the whole device, which wants every queue externally synchronized:
// Minecraft's, which the renderer's bake and frame share, and the renderer's
// own. Under the renderer's queue-submit mutex, as Minecraft's submits are
// (VulkanQueueSubmissionLockMixin). 26.4 and 26.4-snapshot-7 javap:
// destroySwapchain() is renderpearl's one vkDeviceWaitIdle.
@Mixin(D3D12GpuSurface.class)
public abstract class D3D12GpuSurfaceLockMixin {
    @Redirect(
        method = "destroySwapchain()V",
        at = @At(value = "INVOKE", target = "Lorg/lwjgl/vulkan/VK12;vkDeviceWaitIdle(Lorg/lwjgl/vulkan/VkDevice;)I"))
    private int renderer$deviceWaitIdleLocked(VkDevice device) {
        boolean locked = RendererClient.nativeLoaded() && RendererNative.lockHostQueue();
        try {
            return VK12.vkDeviceWaitIdle(device);
        } finally {
            if (locked) {
                RendererNative.unlockHostQueue();
            }
        }
    }
}
