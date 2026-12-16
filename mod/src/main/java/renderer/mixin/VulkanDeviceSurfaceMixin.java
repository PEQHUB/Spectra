package renderer.mixin;

import com.mojang.renderpearl.backend.api.GpuSurfaceBackend;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import java.util.function.BooleanSupplier;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.ModifyVariable;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.RendererClient;
import renderer.client.presentation.FlipGpuSurface;
import renderer.client.presentation.NativeHostGraphicsBackendPolicy;

// DXGI flip-model presentation (GOAL.md "Host composite", C7): Minecraft's
// window surface is wrapped so it presents through the renderer's DXGI
// swapchain; the vanilla surface it created stays as the fallback. Without
// Spectra's renderer (RendererClient.rendererRuns) the surface is vanilla's
// alone, as its options make it.
@Mixin(VulkanDevice.class)
public abstract class VulkanDeviceSurfaceMixin {
    private static final String CREATE_SURFACE =
        "createSurface(JLjava/util/function/BooleanSupplier;Z)Lcom/mojang/renderpearl/backend/api/GpuSurfaceBackend;";

    // 26.4-snapshot-5 javap: the flag (option "Prefer DXGI Present" and device
    // support) makes vanilla's surface a D3D12GpuSurface, a second DXGI
    // swapchain on the window. Under ours the fallback stays a Vulkan surface.
    @ModifyVariable(method = CREATE_SURFACE, at = @At("HEAD"), argsOnly = true)
    private boolean renderer$vulkanFallback(boolean dxgi) {
        return dxgi && (NativeHostGraphicsBackendPolicy.Startup.VANILLA_PRESENT || !RendererClient.rendererRuns());
    }

    @Inject(method = CREATE_SURFACE, at = @At("RETURN"), cancellable = true)
    private void renderer$wrapFlipSurface(
        long windowHandle,
        BooleanSupplier isIconified,
        boolean dxgi,
        CallbackInfoReturnable<GpuSurfaceBackend> callback) {
        callback.setReturnValue(
            FlipGpuSurface.wrap((VulkanDevice) (Object) this, callback.getReturnValue(), windowHandle));
    }
}
