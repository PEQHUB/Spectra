package renderer.client.presentation;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import renderer.client.RendererClient;

// The last frame, which the window goes on showing in place of the main target
// while a player travels between dimensions: the frames behind it get the
// destination ready, and no screen comes up. It lasts only while renewed each
// frame, so nothing can leave it up. Render thread; never throws.
public final class FrozenFrame {
    private FrozenFrame() {}

    private static GpuTexture texture;
    private static GpuTextureView view;
    private static boolean renewed;

    // Before this frame draws on the main target, which still holds the last one.
    public static void freeze(RenderTarget main) {
        release();
        try {
            GpuTexture color = main.getColorTexture();
            if (color == null) {
                return;
            }
            var device = RenderSystem.getDevice();
            int width = color.getWidth(0);
            int height = color.getHeight(0);
            texture = device.createTexture(() -> "Frozen frame", GpuTexture.USAGE_COPY_DST | GpuTexture.USAGE_TEXTURE_BINDING,
                color.getFormat(), width, height, 1, 1);
            view = device.createTextureView(texture);
            device.createCommandEncoder().copyTextureToTexture(color, texture, 0, 0, 0, 0, 0, width, height);
            renewed = true;
        } catch (Throwable failure) {
            RendererClient.outputSkippedDraws++;
            release();
        }
    }

    // It stays up for this frame too, if it is up.
    public static void renew() {
        renewed = view != null;
    }

    public static void release() {
        renewed = false;
        try {
            if (view != null) {
                view.close();
            }
            if (texture != null) {
                texture.close();
            }
        } catch (Throwable failure) {
            RendererClient.outputSkippedDraws++;
        }
        view = null;
        texture = null;
    }

    // What the window shows this frame.
    public static GpuTextureView source(GpuTextureView main) {
        if (view == null) {
            return main;
        }
        if (!renewed) {
            release();
            return main;
        }
        renewed = false;
        return view;
    }
}
