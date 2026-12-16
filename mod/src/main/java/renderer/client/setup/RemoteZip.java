package renderer.client.setup;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.function.LongConsumer;
import java.util.zip.CRC32;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

// Reads named entries out of a zip on a web server. With HTTP range requests
// only the central directory and those entries are fetched (Streamline's SDK
// zip is 276 MB; its six runtime DLLs about 5 MB compressed); a server that ignores
// ranges is read through once instead. Worker thread.
final class RemoteZip {
    private static final int EOCD = 0x06054b50;
    private static final int CENTRAL = 0x02014b50;
    private static final int LOCAL = 0x04034b50;
    private static final int TAIL = 65557; // the end record and the longest comment

    private RemoteZip() {}

    // Entry name to its bytes, for every name in `wanted`; IOException when one
    // is absent or corrupt. `progress` receives the compressed bytes fetched of
    // those entries' total, and a total of -1 while the directory is read.
    static Map<String, byte[]> read(HttpClient http, String url, Set<String> wanted, RuntimeFiles.Progress progress)
        throws IOException, InterruptedException {
        // The size first: some servers refuse suffix ranges ("bytes=-N").
        HttpResponse<InputStream> probe = http.send(ranged(url, "bytes=0-0"), HttpResponse.BodyHandlers.ofInputStream());
        long size;
        try (InputStream in = probe.body()) {
            if (probe.statusCode() == 200) return readThrough(in, wanted, progress);
            if (probe.statusCode() != 206) throw new IOException("HTTP " + probe.statusCode());
            size = probe.headers().firstValue("Content-Range")
                .map(range -> Long.parseLong(range.substring(range.lastIndexOf('/') + 1).trim()))
                .orElseThrow(() -> new IOException("no Content-Range"));
        }
        long tailLength = Math.min(TAIL, size);
        ByteBuffer end = little(fetch(http, url, size - tailLength, tailLength, done -> progress.bytes(0, -1)));
        int at = end.limit() - 22;
        while (at >= 0 && end.getInt(at) != EOCD) at--;
        if (at < 0) throw new IOException("not a zip");
        long directorySize = Integer.toUnsignedLong(end.getInt(at + 12));
        long directoryOffset = Integer.toUnsignedLong(end.getInt(at + 16));
        if (directoryOffset == 0xFFFFFFFFL || directoryOffset + directorySize > size)
            throw new IOException("unsupported zip (zip64)");
        ByteBuffer directory = little(fetch(http, url, directoryOffset, directorySize, done -> progress.bytes(0, -1)));

        record Entry(int method, long crc, long compressed, long uncompressed, long offset) {}
        Map<String, Entry> entries = new HashMap<>();
        for (int p = 0; p + 46 <= directory.limit() && directory.getInt(p) == CENTRAL; ) {
            int nameLength = Short.toUnsignedInt(directory.getShort(p + 28));
            int extraLength = Short.toUnsignedInt(directory.getShort(p + 30));
            int commentLength = Short.toUnsignedInt(directory.getShort(p + 32));
            byte[] name = new byte[nameLength];
            directory.get(p + 46, name);
            String entryName = new String(name, StandardCharsets.UTF_8);
            if (wanted.contains(entryName)) {
                entries.put(entryName, new Entry(Short.toUnsignedInt(directory.getShort(p + 10)),
                    Integer.toUnsignedLong(directory.getInt(p + 16)),
                    Integer.toUnsignedLong(directory.getInt(p + 20)),
                    Integer.toUnsignedLong(directory.getInt(p + 24)),
                    Integer.toUnsignedLong(directory.getInt(p + 42))));
            }
            p += 46 + nameLength + extraLength + commentLength;
        }

        long total = 0;
        for (String name : wanted) {
            Entry entry = entries.get(name);
            if (entry == null) throw new IOException(name + " is not in the archive");
            total += entry.compressed();
        }
        Map<String, byte[]> out = new HashMap<>();
        long fetched = 0;
        for (String name : wanted) {
            Entry entry = entries.get(name);
            // The local header's name and extra field may differ from the
            // central directory's; 30 bytes say how long they are.
            long before = fetched;
            long whole = total;
            ByteBuffer local = little(fetch(http, url, entry.offset(), 30, done -> progress.bytes(before, whole)));
            if (local.getInt(0) != LOCAL) throw new IOException("bad local header for " + name);
            long dataOffset = entry.offset() + 30
                + Short.toUnsignedInt(local.getShort(26)) + Short.toUnsignedInt(local.getShort(28));
            byte[] data = fetch(http, url, dataOffset, entry.compressed(), done -> progress.bytes(before + done, whole));
            out.put(name, unpack(name, entry.method(), data, entry.uncompressed(), entry.crc()));
            fetched += data.length;
        }
        return out;
    }

    private static Map<String, byte[]> readThrough(InputStream whole, Set<String> wanted, RuntimeFiles.Progress progress)
        throws IOException {
        Map<String, byte[]> out = new HashMap<>();
        progress.bytes(0, -1);
        ZipInputStream zip = new ZipInputStream(whole);
        for (ZipEntry entry; out.size() < wanted.size() && (entry = zip.getNextEntry()) != null; ) {
            if (wanted.contains(entry.getName())) {
                out.put(entry.getName(), zip.readAllBytes());
            }
        }
        for (String name : wanted) if (!out.containsKey(name)) throw new IOException(name + " is not in the archive");
        return out;
    }

    private static byte[] unpack(String name, int method, byte[] data, long size, long crc) throws IOException {
        if (size > Integer.MAX_VALUE) throw new IOException(name + " is too large");
        byte[] bytes;
        if (method == 0) {
            bytes = data;
        } else if (method == 8) {
            Inflater inflater = new Inflater(true);
            try {
                inflater.setInput(data);
                bytes = new byte[(int) size];
                int done = 0;
                while (done < bytes.length) {
                    int n = inflater.inflate(bytes, done, bytes.length - done);
                    if (n == 0 && (inflater.finished() || inflater.needsInput())) break;
                    done += n;
                }
                if (done != bytes.length) throw new IOException(name + " is truncated");
            } catch (DataFormatException failure) {
                throw new IOException(name + " is corrupt", failure);
            } finally {
                inflater.end();
            }
        } else {
            throw new IOException(name + " uses compression method " + method);
        }
        CRC32 check = new CRC32();
        check.update(bytes);
        if (check.getValue() != crc) throw new IOException(name + " failed its checksum");
        return bytes;
    }

    // `done` receives the bytes read so far.
    private static byte[] fetch(HttpClient http, String url, long offset, long length, LongConsumer done)
        throws IOException, InterruptedException {
        if (length == 0) return new byte[0];
        HttpResponse<InputStream> response = http.send(
            ranged(url, "bytes=" + offset + "-" + (offset + length - 1)), HttpResponse.BodyHandlers.ofInputStream());
        try (InputStream in = response.body()) {
            if (response.statusCode() != 206) throw new IOException("HTTP " + response.statusCode());
            ByteArrayOutputStream out = new ByteArrayOutputStream((int) Math.min(length, Integer.MAX_VALUE));
            byte[] buffer = new byte[1 << 16];
            for (int read; (read = in.read(buffer)) >= 0; ) {
                if (Thread.interrupted()) throw new InterruptedException();
                out.write(buffer, 0, read);
                done.accept(out.size());
            }
            if (out.size() != length) throw new IOException("short read");
            return out.toByteArray();
        }
    }

    private static HttpRequest ranged(String url, String range) {
        return HttpRequest.newBuilder(URI.create(url)).header("Range", range).timeout(RuntimeFiles.ANSWER).build();
    }

    private static ByteBuffer little(byte[] bytes) {
        return ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    }
}
