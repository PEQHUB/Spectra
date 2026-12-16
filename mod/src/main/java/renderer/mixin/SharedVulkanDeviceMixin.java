package renderer.mixin;

import com.mojang.logging.LogUtils;
import com.mojang.renderpearl.backend.vulkan.VulkanBackend;
import org.lwjgl.PointerBuffer;
import org.lwjgl.vulkan.VkAllocationCallbacks;
import org.lwjgl.vulkan.VkDeviceCreateInfo;
import org.lwjgl.vulkan.VkPhysicalDevice;
import org.slf4j.Logger;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;

// Shared VkDevice (GOAL.md): Minecraft creates the only VkDevice. The
// renderer merges in its ray tracing extensions/features and reserves a queue
// of its own, for its section builds, in Minecraft's graphics family; its
// frames go on Minecraft's queue (VulkanQueueSubmissionLockMixin). A device
// that cannot host the renderer is created as Minecraft asked: the game runs
// as vanilla on it.
@Mixin(VulkanBackend.class)
public abstract class SharedVulkanDeviceMixin {
    private static final Logger RENDERER_LOGGER = LogUtils.getLogger();

    @Redirect(
        method = "createDevice(Lcom/mojang/renderpearl/backend/vulkan/init/FeatureSet;Lcom/mojang/renderpearl/backend/vulkan/VulkanPhysicalDevice;)Lorg/lwjgl/vulkan/VkDevice;",
        at = @At(
            value = "INVOKE",
            target = "Lorg/lwjgl/vulkan/VK12;vkCreateDevice(Lorg/lwjgl/vulkan/VkPhysicalDevice;Lorg/lwjgl/vulkan/VkDeviceCreateInfo;Lorg/lwjgl/vulkan/VkAllocationCallbacks;Lorg/lwjgl/PointerBuffer;)I"))
    private static int renderer$createSharedDevice(
        VkPhysicalDevice physicalDevice,
        VkDeviceCreateInfo createInfo,
        VkAllocationCallbacks allocator,
        PointerBuffer device) {
        int result = RendererNative.createSharedDevice(
            physicalDevice.address(),
            createInfo.address(),
            allocator == null ? 0L : allocator.address(),
            device.address());
        if (result == 0 && !RendererNative.sharedDeviceError().isEmpty()) {
            RENDERER_LOGGER.warn("SHARED_VULKAN_DEVICE_DECLINED reason={}; vanilla draws the world",
                RendererNative.sharedDeviceError());
        } else if (result == 0) {
            RendererClient.sharedDeviceReady();
            RENDERER_LOGGER.info("SHARED_VULKAN_DEVICE_OK");
        } else {
            RENDERER_LOGGER.error(
                "SHARED_VULKAN_DEVICE_FAILED VkResult={} reason={}",
                result,
                RendererNative.sharedDeviceError());
        }
        return result;
    }
}
