package renderer.mixin;

import com.mojang.renderpearl.backend.vulkan.VulkanInstance;
import org.lwjgl.PointerBuffer;
import org.lwjgl.vulkan.VkAllocationCallbacks;
import org.lwjgl.vulkan.VkInstanceCreateInfo;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.nativebridge.RendererNative;

// Shared VkDevice (GOAL.md): the renderer merges its instance requirements
// (API 1.3) into Minecraft's instance creation.
@Mixin(VulkanInstance.class)
public abstract class SharedVulkanInstanceMixin {
    @Redirect(
        method = "<init>",
        at = @At(
            value = "INVOKE",
            target = "Lorg/lwjgl/vulkan/VK12;vkCreateInstance(Lorg/lwjgl/vulkan/VkInstanceCreateInfo;Lorg/lwjgl/vulkan/VkAllocationCallbacks;Lorg/lwjgl/PointerBuffer;)I"))
    private int renderer$createSharedInstance(
        VkInstanceCreateInfo createInfo,
        VkAllocationCallbacks allocator,
        PointerBuffer instance) {
        return RendererNative.createSharedInstance(
            createInfo.address(),
            allocator == null ? 0L : allocator.address(),
            instance.address());
    }
}
