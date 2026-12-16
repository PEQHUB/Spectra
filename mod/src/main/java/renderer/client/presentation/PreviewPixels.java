package renderer.client.presentation;

import com.mojang.renderpearl.api.GpuFormat;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

// One main-target pixel as the int NativeImage.setPixelABGR takes, for PNG
// previews of either main format. The HDR main already holds extended sRGB,
// so its preview only clamps and packs: no second transfer function or tone
// map.
public final class PreviewPixels {
    private PreviewPixels() {
    }

    public static int abgr(ByteBuffer bytes, int offset, GpuFormat format) {
        if (format != GpuFormat.RGBA16_FLOAT) return bytes.getInt(offset);
        bytes.order(ByteOrder.LITTLE_ENDIAN); // Vulkan R16G16B16A16_SFLOAT component order
        return 0xff000000 | unorm8(bytes.getShort(offset))
            | unorm8(bytes.getShort(offset + 2)) << 8
            | unorm8(bytes.getShort(offset + 4)) << 16;
    }

    // NaN maps to black.
    private static int unorm8(short half) {
        float encoded = Float.float16ToFloat(half);
        return !(encoded > 0) ? 0 : encoded >= 1 ? 255 : Math.round(encoded * 255);
    }
}
