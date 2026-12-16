package renderer.host;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import renderer.seam.R2Abi;
import renderer.seam.R2PacketWriter;

/**
 * Host-observer encoder for R2_PKT_SOURCE_MANIFEST. The capture side translates
 * Minecraft's selected resource packs into plain source/layer/filter records; this
 * class only writes the byte-exact binary contract.
 */
public final class ResourceSourceManifestExport {
    private ResourceSourceManifestExport() {}

    public record Layer(String rootPath, String prefix, int kind, int flags) {}

    public record Filter(String namespacePattern, String pathPattern, int flags) {}

    public record Source(
        String packId,
        int kind,
        int priorityIndex,
        Layer[] layers,
        Filter[] filters,
        int flags) {}

    private record SourceLayout(Source source, int firstLayer, int layerCount, int firstFilter, int filterCount) {}

    public static ByteBuffer encode(
        long sequenceId,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        Source[] sources) {

        Source[] sourceList = sources == null ? new Source[0] : sources;
        int layerCount = 0;
        int filterCount = 0;
        SourceLayout[] layouts = new SourceLayout[sourceList.length];

        ByteArrayOutputStream blob = new ByteArrayOutputStream();
        Map<String, int[]> slices = new HashMap<>();

        for (int i = 0; i < sourceList.length; i++) {
            Source source = sourceList[i];
            if (source == null) {
                throw new IllegalArgumentException("null source-manifest source");
            }
            Layer[] layers = source.layers() == null ? new Layer[0] : source.layers();
            Filter[] filters = source.filters() == null ? new Filter[0] : source.filters();
            intern(blob, slices, safe(source.packId()));
            int firstLayer = layerCount;
            int firstFilter = filterCount;
            for (Layer layer : layers) {
                if (layer == null) {
                    throw new IllegalArgumentException("null source-manifest layer");
                }
                intern(blob, slices, safe(layer.rootPath()));
                intern(blob, slices, safe(layer.prefix()));
                layerCount++;
            }
            for (Filter filter : filters) {
                if (filter == null) {
                    throw new IllegalArgumentException("null source-manifest filter");
                }
                intern(blob, slices, safe(filter.namespacePattern()));
                intern(blob, slices, safe(filter.pathPattern()));
                filterCount++;
            }
            layouts[i] = new SourceLayout(source, firstLayer, layers.length, firstFilter, filters.length);
        }

        byte[] stringBytes = blob.toByteArray();
        int sourceTableOffset = R2Abi.SOURCE_MANIFEST_BYTES;
        int sourceBytes = Math.multiplyExact(sourceList.length, R2Abi.SOURCE_MANIFEST_SOURCE_BYTES);
        int layerTableOffset = Math.addExact(sourceTableOffset, sourceBytes);
        int layerBytes = Math.multiplyExact(layerCount, R2Abi.SOURCE_MANIFEST_LAYER_BYTES);
        int filterTableOffset = Math.addExact(layerTableOffset, layerBytes);
        int filterBytes = Math.multiplyExact(filterCount, R2Abi.SOURCE_MANIFEST_FILTER_BYTES);
        int stringBlobOffset = Math.addExact(filterTableOffset, filterBytes);
        int payloadBytes = Math.addExact(stringBlobOffset, stringBytes.length);

        ByteBuffer buffer = R2PacketWriter.allocatePacket(payloadBytes);
        R2PacketWriter.writeHeader(
            buffer,
            R2Abi.SCHEMA_HASH_SOURCE_MANIFEST,
            sequenceId,
            frameId,
            worldGeneration,
            resourceGeneration,
            R2Abi.PKT_SOURCE_MANIFEST,
            payloadBytes);

        int base = R2Abi.PACKET_HEADER_BYTES;
        buffer.putLong(base, resourceGeneration);
        R2PacketWriter.writeBlobRef(buffer, base + 8, sourceTableOffset, sourceList.length, R2Abi.SOURCE_MANIFEST_SOURCE_BYTES, 0);
        R2PacketWriter.writeBlobRef(buffer, base + 24, layerTableOffset, layerCount, R2Abi.SOURCE_MANIFEST_LAYER_BYTES, 0);
        R2PacketWriter.writeBlobRef(buffer, base + 40, filterTableOffset, filterCount, R2Abi.SOURCE_MANIFEST_FILTER_BYTES, 0);
        R2PacketWriter.writeBlobRef(buffer, base + 56, stringBlobOffset, stringBytes.length, 1, 0);
        buffer.putInt(base + 72, sourceList.length);
        buffer.putInt(base + 76, layerCount);
        buffer.putInt(base + 80, filterCount);
        buffer.putInt(base + 84, 0);  // flags
        buffer.putInt(base + 88, 0);  // pad
        buffer.putInt(base + 92, 0);  // pad2

        int layerAt = 0;
        int filterAt = 0;
        for (int i = 0; i < layouts.length; i++) {
            SourceLayout layout = layouts[i];
            Source source = layout.source();
            int[] packId = slices.get(safe(source.packId()));
            int at = base + sourceTableOffset + (i * R2Abi.SOURCE_MANIFEST_SOURCE_BYTES);
            putSlice(buffer, at, packId);
            buffer.putInt(at + 8, source.kind());
            buffer.putInt(at + 12, source.priorityIndex());
            buffer.putInt(at + 16, layout.firstLayer());
            buffer.putInt(at + 20, layout.layerCount());
            buffer.putInt(at + 24, layout.firstFilter());
            buffer.putInt(at + 28, layout.filterCount());
            buffer.putInt(at + 32, source.flags());
            buffer.putInt(at + 36, 0);

            Layer[] layers = source.layers() == null ? new Layer[0] : source.layers();
            for (Layer layer : layers) {
                int layerOffset = base + layerTableOffset + (layerAt++ * R2Abi.SOURCE_MANIFEST_LAYER_BYTES);
                putSlice(buffer, layerOffset, slices.get(safe(layer.rootPath())));
                putSlice(buffer, layerOffset + 8, slices.get(safe(layer.prefix())));
                buffer.putInt(layerOffset + 16, layer.kind());
                buffer.putInt(layerOffset + 20, layer.flags());
            }

            Filter[] filters = source.filters() == null ? new Filter[0] : source.filters();
            for (Filter filter : filters) {
                int filterOffset = base + filterTableOffset + (filterAt++ * R2Abi.SOURCE_MANIFEST_FILTER_BYTES);
                putSlice(buffer, filterOffset, slices.get(safe(filter.namespacePattern())));
                putSlice(buffer, filterOffset + 8, slices.get(safe(filter.pathPattern())));
                buffer.putInt(filterOffset + 16, filter.flags());
                buffer.putInt(filterOffset + 20, 0);
            }
        }

        buffer.position(base + stringBlobOffset);
        buffer.put(stringBytes);
        R2PacketWriter.finish(buffer);
        return buffer;
    }

    private static void putSlice(ByteBuffer buffer, int offset, int[] slice) {
        buffer.putInt(offset, slice[0]);
        buffer.putInt(offset + 4, slice[1]);
    }

    private static void intern(ByteArrayOutputStream blob, Map<String, int[]> slices, String value) {
        if (slices.containsKey(value)) {
            return;
        }
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        int offset = blob.size();
        blob.writeBytes(bytes);
        slices.put(value, new int[] {offset, bytes.length});
    }

    private static String safe(String value) {
        return value == null ? "" : value;
    }
}
