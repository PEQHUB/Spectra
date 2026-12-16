package renderer.host;

import com.mojang.blaze3d.platform.NativeImage;
import java.nio.file.Files;
import java.nio.file.Path;

/** Actual engine image transparency oracle. CPU only; no render device/world. */
public final class TextureAlphaReferenceTestMain {
    public static void main(String[] args) throws Exception {
        try (NativeImage image = NativeImage.read(Files.readAllBytes(
                Path.of(System.getProperty("radser2.alphaReference"))))) {
            if (image.getWidth() != 16 || image.getHeight() != 16)
                throw new AssertionError("alpha fixture dimensions");
            for (int alpha = 0; alpha < 256; ++alpha) {
                int x = alpha % 16, y = alpha / 16;
                var actual = image.computeTransparency(x,y,x+1,y+1);
                if ((image.getPixel(x,y) >>> 24) != alpha
                    || actual.hasTransparent() != (alpha == 0)
                    || actual.hasTranslucent() != (alpha > 0 && alpha < 255))
                    throw new AssertionError("engine alpha classification: " + alpha);
            }
            var all = image.computeTransparency();
            if (!all.hasTransparent() || !all.hasTranslucent())
                throw new AssertionError("combined binary/fractional alpha coverage");
        }
        System.out.println("Minecraft 26.2 alpha coverage oracle passed");
    }
}
