package renderer.mixin;

import com.mojang.blaze3d.pipeline.MainTarget;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import org.spongepowered.asm.mixin.Mixin;
import renderer.client.RendererClient;

@Mixin(MainTarget.class)
public abstract class MainTargetHdrMixin extends RenderTarget implements RendererClient.OutputTarget {
    private MainTargetHdrMixin(String label, GpuFormat color, GpuFormat depth) { super(label, color, depth); }

    // Drained surface transaction only. Allocate before retiring the old colour;
    // the original D32 attachment is retained. Resize uses the updated format.
    @Override public boolean renderer$setHdr(boolean hdr) {
        GpuFormat format = hdr ? GpuFormat.RGBA16_FLOAT : GpuFormat.RGBA8_UNORM;
        if (colorTexture != null && colorTexture.getFormat() == format) return true;
        GpuTexture next = null;
        GpuTextureView view = null;
        try {
            var device = RenderSystem.getDevice();
            next = device.createTexture(() -> "Main / Color", GpuTexture.USAGE_COPY_SRC | GpuTexture.USAGE_COPY_DST
                | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_RENDER_ATTACHMENT, format, width, height, 1, 1);
            view = device.createTextureView(next);
            var oldView = colorTextureView;
            var oldTexture = colorTexture;
            ((RenderTargetHdrMixin) this).renderer$setColorFormat(format);
            colorTexture = next;
            colorTextureView = view;
            next = null;
            view = null; // ownership transferred before retiring either old handle
            try {
                if (oldView != null) oldView.close();
            } finally {
                if (oldTexture != null) oldTexture.close();
            }
            return true;
        } catch (Throwable failure) {
            RendererClient.failHdr("Main target allocation: " + failure);
            return false;
        } finally {
            try { if (view != null) view.close(); }
            catch (Throwable failure) { RendererClient.outputSkippedDraws++; }
            try { if (next != null) next.close(); }
            catch (Throwable failure) { RendererClient.outputSkippedDraws++; }
        }
    }
}
