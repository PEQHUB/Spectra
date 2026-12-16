package renderer.client.presentation;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.UUID;
import java.util.function.Consumer;
import java.util.zip.CRC32;
import java.util.zip.Deflater;
import java.util.zip.DeflaterOutputStream;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Util;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;

// F2 captures the final presented HDR10 frame, including Minecraft's GUI.
// Only the completed readback is copied on the render thread; PNG and file IO
// run on Minecraft's IO pool. One outstanding request owns the native readback.
public final class HdrScreenshot {
    private static Path pending;
    private static Consumer<Component> callback;
    private static boolean requested;
    private static long deadline;

    private HdrScreenshot() { }

    public static void grab(File gameDir, String name, Consumer<Component> result) {
        if (pending != null) {
            result.accept(Component.literal("An HDR screenshot is already being captured."));
            return;
        }
        String filename = name == null
            ? Util.getFilenameFormattedDateTime() + "-" + UUID.randomUUID().toString().substring(0, 8) + "-hdr.png"
            : name.replaceFirst("(?i)\\.png$", "") + "-hdr.png";
        pending = gameDir.toPath().resolve("screenshots").resolve(filename).toAbsolutePath();
        callback = result;
        requested = false;
        deadline = System.nanoTime() + 15_000_000_000L;
    }

    public static void capturePresentedFrame() {
        if (pending == null || requested) return;
        try {
            if (!RendererClient.hdrOutputActive() || !RendererNative.dxgiRequestCapture()) {
                fail("HDR screenshot capture is unavailable or busy.");
                return;
            }
            requested = true;
        } catch (Throwable failure) {
            fail("HDR screenshot capture failed.");
        }
    }

    public static void finishPresentedCapture() {
        if (pending == null) return;
        if (System.nanoTime() > deadline) {
            fail("HDR screenshot capture timed out.");
            return;
        }
        if (!requested) return;
        try {
            byte[] pixels = RendererNative.dxgiReadCapture();
            if (pixels == null) return; // No CPU fence wait.
            if (pixels.length == 0) {
                fail("HDR screenshot capture was interrupted.");
                return;
            }
            Path path = pending;
            Consumer<Component> result = callback;
            Util.ioPool().execute(() -> {
                Component message;
                boolean created = false;
                try {
                    Files.createDirectories(path.getParent());
                    try (var file = Files.newOutputStream(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
                        created = true;
                        file.write(encodePng(pixels));
                    }
                    Component link = Component.literal(path.getFileName().toString()).withStyle(style ->
                        style.withUnderlined(true).withClickEvent(new ClickEvent.OpenFile(path.toFile())));
                    message = Component.translatable("screenshot.success", link);
                } catch (Throwable failure) {
                    if (created) {
                        try { Files.deleteIfExists(path); } catch (IOException ignored) { }
                    }
                    RendererClient.LOGGER.warn("HDR screenshot {} failed", path, failure);
                    message = Component.literal("HDR screenshot could not be saved: " + failure.getMessage());
                }
                Component completed = message;
                Minecraft.getInstance().execute(() -> result.accept(completed));
            });
            pending = null;
            callback = null;
            requested = false;
        } catch (Throwable failure) {
            fail("HDR screenshot capture failed.");
        }
    }

    private static void fail(String reason) {
        Consumer<Component> result = callback;
        pending = null;
        callback = null;
        requested = false;
        RendererClient.outputSkippedDraws++;
        if (result != null) result.accept(Component.literal(reason));
    }

    // PNG Third Edition: https://www.w3.org/TR/png-3/#cICP-chunk
    // cICP {9,16,0,1} identifies full-range BT.2020 RGB with ST2084 (PQ).
    // Expand each RGB10 UNORM sample to RGB16 UNORM by nearest rounding;
    // this preserves every source code value, with no tone mapping or Y flip.
    public static byte[] encodePng(byte[] dds) throws IOException {
        if (dds.length < 148) throw new IOException("Incomplete HDR readback");
        ByteBuffer source = ByteBuffer.wrap(dds).order(ByteOrder.LITTLE_ENDIAN);
        int height = source.getInt(12);
        int width = source.getInt(16);
        if (source.getInt(0) != 0x20534444 || source.getInt(128) != 24
                || width <= 0 || height <= 0 || 148L + (long) width * height * 4 != dds.length)
            throw new IOException("Invalid RGB10A2 HDR readback");
        ByteArrayOutputStream png = new ByteArrayOutputStream();
        DataOutputStream output = new DataOutputStream(png);
        output.writeLong(0x89504e470d0a1a0aL);
        ByteBuffer ihdr = ByteBuffer.allocate(13);
        ihdr.putInt(width).putInt(height).put((byte) 16).put((byte) 2).put((byte) 0).put((byte) 0).put((byte) 0);
        chunk(output, "IHDR", ihdr.array());
        chunk(output, "cICP", new byte[]{9, 16, 0, 1});
        ByteArrayOutputStream compressed = new ByteArrayOutputStream();
        Deflater deflater = new Deflater(3);
        try (DeflaterOutputStream zlib = new DeflaterOutputStream(compressed, deflater)) {
            byte[] row = new byte[Math.addExact(1, Math.multiplyExact(width, 6))];
            source.position(148);
            for (int y = 0; y < height; ++y) {
                int offset = 1; // PNG filter type 0.
                for (int x = 0; x < width; ++x) {
                    int packed = source.getInt();
                    for (int channel = 0; channel < 3; ++channel) {
                        int sample = ((packed >>> (channel * 10)) & 1023);
                        int expanded = (sample * 65535 + 511) / 1023;
                        row[offset++] = (byte) (expanded >>> 8);
                        row[offset++] = (byte) expanded;
                    }
                }
                zlib.write(row);
            }
        } finally {
            deflater.end();
        }
        chunk(output, "IDAT", compressed.toByteArray());
        chunk(output, "IEND", new byte[0]);
        return png.toByteArray();
    }

    private static void chunk(DataOutputStream output, String type, byte[] data) throws IOException {
        byte[] tag = type.getBytes(StandardCharsets.US_ASCII);
        CRC32 crc = new CRC32();
        crc.update(tag);
        crc.update(data);
        output.writeInt(data.length);
        output.write(tag);
        output.write(data);
        output.writeInt((int) crc.getValue());
    }
}
