package renderer.client.bench;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.logging.LogUtils;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.textures.GpuTexture;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;
import net.minecraft.util.Util;
import org.lwjgl.system.MemoryUtil;
import org.slf4j.Logger;
import renderer.client.presentation.PreviewPixels;

// A waypoint PNG, read back as vanilla's Screenshot.takeScreenshot does, but
// the render thread only copies the mapped pixels out. Vanilla converts every
// pixel in its fenced task, which took 11-17 ms of a frame per waypoint, and
// the PNG encode took 230-320 ms; both run on Minecraft's IO pool here.
final class BenchScreenshot {
    private static final Logger LOGGER = LogUtils.getLogger();

    private BenchScreenshot() {
    }

    // Completes with the file name, or null when the capture failed.
    static CompletableFuture<String> capture(RenderTarget target, Path path) {
        CompletableFuture<String> result = new CompletableFuture<>();
        GpuTexture texture = target.getColorTexture();
        if (texture == null) {
            result.complete(null);
            return result;
        }
        int width = target.width;
        int height = target.height;
        GpuFormat format = texture.getFormat();
        int pixelBytes = format.blockSize();
        GpuDevice device = RenderSystem.getDevice();
        GpuBuffer buffer = device.createBuffer(() -> "Bench screenshot",
            GpuBuffer.USAGE_MAP_READ | GpuBuffer.USAGE_COPY_DST, (long) width * height * pixelBytes);
        try {
            device.createCommandEncoder().copyTextureToBuffer(texture, buffer, 0L, 0);
            RenderSystem.queueFencedTask(() -> {
                ByteBuffer pixels = null;
                try (buffer; GpuBufferSlice.MappedView view = buffer.map(true, false)) {
                    pixels = MemoryUtil.memAlloc(view.data().remaining());
                    MemoryUtil.memCopy(view.data(), pixels);
                } catch (Throwable failure) {
                    MemoryUtil.memFree(pixels);
                    LOGGER.warn("RADSER2_BENCH screenshot {} failed", path, failure);
                    result.complete(null);
                    return;
                }
                ByteBuffer copied = pixels;
                try {
                    Util.ioPool().execute(() -> result.complete(write(copied, width, height, format, path)));
                } catch (Throwable failure) {
                    MemoryUtil.memFree(copied);
                    result.complete(null);
                }
            });
        } catch (Throwable failure) {
            buffer.close();
            throw failure;
        }
        return result;
    }

    // Vanilla's conversion: rows flipped, alpha opaque.
    private static String write(ByteBuffer pixels, int width, int height, GpuFormat format, Path path) {
        int pixelBytes = format.blockSize();
        try (NativeImage image = new NativeImage(width, height, false)) {
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    int abgr = PreviewPixels.abgr(pixels, (x + y * width) * pixelBytes, format);
                    image.setPixelABGR(x, height - y - 1, abgr | 0xFF000000);
                }
            }
            image.writeToFile(path);
            return path.getFileName().toString();
        } catch (Throwable failure) {
            LOGGER.warn("RADSER2_BENCH screenshot {} failed", path, failure);
            return null;
        } finally {
            MemoryUtil.memFree(pixels);
        }
    }
}
