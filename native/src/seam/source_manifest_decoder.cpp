#include "source_manifest_decoder.h"

#include <cstring>
#include <utility>

namespace renderer::seam {
namespace {

constexpr std::uint32_t kMaxSourceCount = 1u << 16;
constexpr std::uint32_t kMaxLayerCount = 1u << 18;
constexpr std::uint32_t kMaxFilterCount = 1u << 18;

SourceManifestDecodeResult fail(R2RejectReason reason, std::string error) {
    SourceManifestDecodeResult r;
    r.reason = reason;
    r.error = std::move(error);
    return r;
}

bool multiply_overflows(std::uint32_t a, std::uint32_t b, std::uint64_t& product) {
    product = static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
    return product > 0xFFFFFFFFull;
}

bool blob_inside_payload(const R2BlobRef& ref, std::uint32_t expected_stride, std::size_t payload_size) {
    if (ref.stride != expected_stride) {
        return false;
    }
    std::uint64_t bytes = 0;
    if (multiply_overflows(ref.count, ref.stride, bytes)) {
        return false;
    }
    return static_cast<std::uint64_t>(ref.offset) + bytes <= payload_size;
}

bool slice_in_blob(const R2StringSlice& slice, std::uint32_t blob_bytes) {
    return static_cast<std::uint64_t>(slice.offset) + slice.length <= blob_bytes;
}

std::string slice_text(const std::uint8_t* string_base, const R2StringSlice& slice) {
    return std::string(
        reinterpret_cast<const char*>(string_base + slice.offset),
        slice.length);
}

bool source_kind_valid(std::uint32_t kind) {
    return kind == R2_SOURCE_KIND_DIRECTORY ||
           kind == R2_SOURCE_KIND_ZIP ||
           kind == R2_SOURCE_KIND_FORWARDED;
}

}  // namespace

std::size_t DecodedSourceManifest::layer_count() const {
    std::size_t count = 0;
    for (const DecodedSourceManifestSource& source : sources) {
        count += source.layers.size();
    }
    return count;
}

std::size_t DecodedSourceManifest::filter_count() const {
    std::size_t count = 0;
    for (const DecodedSourceManifestSource& source : sources) {
        count += source.filters.size();
    }
    return count;
}

SourceManifestDecodeResult decode_source_manifest(const std::uint8_t* payload,
                                                  std::size_t payload_size) {
    if (payload == nullptr || payload_size < sizeof(R2SourceManifest)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "payload smaller than R2SourceManifest");
    }

    R2SourceManifest meta{};
    std::memcpy(&meta, payload, sizeof(meta));

    if (meta.sourceCount > kMaxSourceCount ||
        meta.layerCount > kMaxLayerCount ||
        meta.filterCount > kMaxFilterCount) {
        return fail(R2_REJECT_BAD_INDEX_BOUNDS, "source manifest counts out of range");
    }
    if (meta.sourceTable.count != meta.sourceCount ||
        meta.layerTable.count != meta.layerCount ||
        meta.filterTable.count != meta.filterCount) {
        return fail(R2_REJECT_SCHEMA_MISMATCH, "manifest table counts disagree with metadata");
    }
    if (!blob_inside_payload(meta.sourceTable, sizeof(R2SourceManifestSource), payload_size) ||
        !blob_inside_payload(meta.layerTable, sizeof(R2SourceManifestLayer), payload_size) ||
        !blob_inside_payload(meta.filterTable, sizeof(R2SourceManifestFilter), payload_size)) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, "manifest table blob escapes payload or has wrong stride");
    }
    if (meta.stringBlob.stride != 1 ||
        static_cast<std::uint64_t>(meta.stringBlob.offset) + meta.stringBlob.count > payload_size) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, "manifest string blob escapes payload");
    }

    const std::uint8_t* string_base = payload + meta.stringBlob.offset;
    const std::uint32_t string_bytes = meta.stringBlob.count;

    std::vector<R2SourceManifestLayer> raw_layers(meta.layerCount);
    for (std::uint32_t i = 0; i < meta.layerCount; ++i) {
        std::memcpy(
            &raw_layers[i],
            payload + meta.layerTable.offset + static_cast<std::uint64_t>(i) * sizeof(R2SourceManifestLayer),
            sizeof(R2SourceManifestLayer));
        if (!source_kind_valid(raw_layers[i].kind) ||
            !slice_in_blob(raw_layers[i].rootPath, string_bytes) ||
            !slice_in_blob(raw_layers[i].prefix, string_bytes)) {
            return fail(R2_REJECT_BAD_BLOB_BOUNDS, "manifest layer is invalid");
        }
    }

    std::vector<R2SourceManifestFilter> raw_filters(meta.filterCount);
    for (std::uint32_t i = 0; i < meta.filterCount; ++i) {
        std::memcpy(
            &raw_filters[i],
            payload + meta.filterTable.offset + static_cast<std::uint64_t>(i) * sizeof(R2SourceManifestFilter),
            sizeof(R2SourceManifestFilter));
        if (!slice_in_blob(raw_filters[i].namespacePattern, string_bytes) ||
            !slice_in_blob(raw_filters[i].pathPattern, string_bytes)) {
            return fail(R2_REJECT_BAD_BLOB_BOUNDS, "manifest filter is invalid");
        }
    }

    DecodedSourceManifest manifest;
    manifest.resource_generation = meta.resourceGeneration;
    manifest.sources.reserve(meta.sourceCount);

    for (std::uint32_t i = 0; i < meta.sourceCount; ++i) {
        R2SourceManifestSource raw{};
        std::memcpy(
            &raw,
            payload + meta.sourceTable.offset + static_cast<std::uint64_t>(i) * sizeof(raw),
            sizeof(raw));
        if (!source_kind_valid(raw.kind) || !slice_in_blob(raw.packId, string_bytes)) {
            return fail(R2_REJECT_BAD_BLOB_BOUNDS, "manifest source is invalid");
        }
        if (static_cast<std::uint64_t>(raw.firstLayer) + raw.layerCount > meta.layerCount ||
            static_cast<std::uint64_t>(raw.firstFilter) + raw.filterCount > meta.filterCount) {
            return fail(R2_REJECT_BAD_INDEX_BOUNDS, "manifest source layer/filter range escapes table");
        }

        DecodedSourceManifestSource source;
        source.pack_id = slice_text(string_base, raw.packId);
        source.kind = raw.kind;
        source.priority_index = raw.priorityIndex;
        source.flags = raw.flags;
        source.layers.reserve(raw.layerCount);
        for (std::uint32_t layer_index = 0; layer_index < raw.layerCount; ++layer_index) {
            const R2SourceManifestLayer& layer = raw_layers[raw.firstLayer + layer_index];
            source.layers.push_back(DecodedSourceManifestLayer{
                layer.kind,
                layer.flags,
                slice_text(string_base, layer.rootPath),
                slice_text(string_base, layer.prefix),
            });
        }
        source.filters.reserve(raw.filterCount);
        for (std::uint32_t filter_index = 0; filter_index < raw.filterCount; ++filter_index) {
            const R2SourceManifestFilter& filter = raw_filters[raw.firstFilter + filter_index];
            source.filters.push_back(DecodedSourceManifestFilter{
                filter.flags,
                slice_text(string_base, filter.namespacePattern),
                slice_text(string_base, filter.pathPattern),
            });
        }
        manifest.sources.push_back(std::move(source));
    }

    SourceManifestDecodeResult result;
    result.ok = true;
    result.manifest = std::move(manifest);
    return result;
}

}  // namespace renderer::seam
