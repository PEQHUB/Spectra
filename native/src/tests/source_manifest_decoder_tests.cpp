#include "seam/source_manifest_decoder.h"

#include "r2/r2_packet.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace renderer::seam;

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

struct LayerSpec {
    std::string root;
    std::string prefix;
    std::uint32_t kind = R2_SOURCE_KIND_DIRECTORY;
    std::uint32_t flags = 0;
};

struct FilterSpec {
    std::string name_space;
    std::string path;
    std::uint32_t flags = 0;
};

struct SourceSpec {
    std::string pack_id;
    std::uint32_t kind = R2_SOURCE_KIND_DIRECTORY;
    std::uint32_t priority = 0;
    std::vector<LayerSpec> layers;
    std::vector<FilterSpec> filters;
};

std::vector<std::uint8_t> build(const std::vector<SourceSpec>& sources) {
    std::vector<std::uint8_t> strings;
    std::map<std::string, R2StringSlice> interned;
    auto intern = [&](const std::string& s) -> R2StringSlice {
        const auto it = interned.find(s);
        if (it != interned.end()) {
            return it->second;
        }
        R2StringSlice slice{static_cast<std::uint32_t>(strings.size()), static_cast<std::uint32_t>(s.size())};
        strings.insert(strings.end(), s.begin(), s.end());
        interned.emplace(s, slice);
        return slice;
    };

    std::vector<R2SourceManifestSource> source_table;
    std::vector<R2SourceManifestLayer> layer_table;
    std::vector<R2SourceManifestFilter> filter_table;

    for (const SourceSpec& sp : sources) {
        R2SourceManifestSource source{};
        source.packId = intern(sp.pack_id);
        source.kind = sp.kind;
        source.priorityIndex = sp.priority;
        source.firstLayer = static_cast<std::uint32_t>(layer_table.size());
        source.layerCount = static_cast<std::uint32_t>(sp.layers.size());
        source.firstFilter = static_cast<std::uint32_t>(filter_table.size());
        source.filterCount = static_cast<std::uint32_t>(sp.filters.size());
        source_table.push_back(source);

        for (const LayerSpec& lp : sp.layers) {
            R2SourceManifestLayer layer{};
            layer.rootPath = intern(lp.root);
            layer.prefix = intern(lp.prefix);
            layer.kind = lp.kind;
            layer.flags = lp.flags;
            layer_table.push_back(layer);
        }
        for (const FilterSpec& fp : sp.filters) {
            R2SourceManifestFilter filter{};
            filter.namespacePattern = intern(fp.name_space);
            filter.pathPattern = intern(fp.path);
            filter.flags = fp.flags;
            filter_table.push_back(filter);
        }
    }

    R2SourceManifest meta{};
    meta.resourceGeneration = 42;
    meta.sourceCount = static_cast<std::uint32_t>(source_table.size());
    meta.layerCount = static_cast<std::uint32_t>(layer_table.size());
    meta.filterCount = static_cast<std::uint32_t>(filter_table.size());

    std::uint32_t off = static_cast<std::uint32_t>(sizeof(R2SourceManifest));
    meta.sourceTable = R2BlobRef{off, meta.sourceCount, static_cast<std::uint32_t>(sizeof(R2SourceManifestSource)), 0};
    off += static_cast<std::uint32_t>(source_table.size() * sizeof(R2SourceManifestSource));
    meta.layerTable = R2BlobRef{off, meta.layerCount, static_cast<std::uint32_t>(sizeof(R2SourceManifestLayer)), 0};
    off += static_cast<std::uint32_t>(layer_table.size() * sizeof(R2SourceManifestLayer));
    meta.filterTable = R2BlobRef{off, meta.filterCount, static_cast<std::uint32_t>(sizeof(R2SourceManifestFilter)), 0};
    off += static_cast<std::uint32_t>(filter_table.size() * sizeof(R2SourceManifestFilter));
    meta.stringBlob = R2BlobRef{off, static_cast<std::uint32_t>(strings.size()), 1, 0};

    std::vector<std::uint8_t> buf(sizeof(meta), 0);
    std::memcpy(buf.data(), &meta, sizeof(meta));
    const auto* source_bytes = reinterpret_cast<const std::uint8_t*>(source_table.data());
    buf.insert(buf.end(), source_bytes, source_bytes + source_table.size() * sizeof(R2SourceManifestSource));
    const auto* layer_bytes = reinterpret_cast<const std::uint8_t*>(layer_table.data());
    buf.insert(buf.end(), layer_bytes, layer_bytes + layer_table.size() * sizeof(R2SourceManifestLayer));
    const auto* filter_bytes = reinterpret_cast<const std::uint8_t*>(filter_table.data());
    buf.insert(buf.end(), filter_bytes, filter_bytes + filter_table.size() * sizeof(R2SourceManifestFilter));
    buf.insert(buf.end(), strings.begin(), strings.end());
    return buf;
}

}  // namespace

int main() {
    {
        const std::vector<std::uint8_t> buf = build({
            SourceSpec{"vanilla", R2_SOURCE_KIND_DIRECTORY, 0, {LayerSpec{"C:/mc", ""}}, {}},
            SourceSpec{
                "pack",
                R2_SOURCE_KIND_DIRECTORY,
                1,
                {LayerSpec{"C:/pack", ""}, LayerSpec{"C:/pack", "overlays/lab"}},
                {FilterSpec{"minecraft", R"(models/block/blocked\.json)"}}},
        });
        const SourceManifestDecodeResult res = decode_source_manifest(buf.data(), buf.size());
        check(res.ok, "happy: decode ok");
        if (res.ok) {
            check(res.manifest.resource_generation == 42, "happy: generation");
            check(res.manifest.sources.size() == 2, "happy: source count");
            check(res.manifest.layer_count() == 3, "happy: layer count");
            check(res.manifest.filter_count() == 1, "happy: filter count");
            check(res.manifest.sources[1].pack_id == "pack", "happy: pack id");
            check(res.manifest.sources[1].priority_index == 1, "happy: priority");
            check(res.manifest.sources[1].layers[1].prefix == "overlays/lab", "happy: overlay prefix");
            check(res.manifest.sources[1].filters[0].path_pattern == R"(models/block/blocked\.json)",
                  "happy: filter path");
        }
    }

    {
        const SourceManifestDecodeResult res = decode_source_manifest(nullptr, 0);
        check(!res.ok && res.reason == R2_REJECT_BAD_PACKET_SIZE, "null payload rejected");
    }

    {
        std::vector<std::uint8_t> buf = build({SourceSpec{"pack", R2_SOURCE_KIND_DIRECTORY, 0, {}, {}}});
        R2SourceManifest meta{};
        std::memcpy(&meta, buf.data(), sizeof(meta));
        meta.sourceTable.stride = 4;
        std::memcpy(buf.data(), &meta, sizeof(meta));
        const SourceManifestDecodeResult res = decode_source_manifest(buf.data(), buf.size());
        check(!res.ok && res.reason == R2_REJECT_BAD_BLOB_BOUNDS, "bad source stride rejected");
    }

    {
        std::vector<std::uint8_t> buf = build({SourceSpec{"pack", R2_SOURCE_KIND_DIRECTORY, 0, {}, {}}});
        R2SourceManifestSource raw{};
        R2SourceManifest meta{};
        std::memcpy(&meta, buf.data(), sizeof(meta));
        std::memcpy(&raw, buf.data() + meta.sourceTable.offset, sizeof(raw));
        raw.kind = 99;
        std::memcpy(buf.data() + meta.sourceTable.offset, &raw, sizeof(raw));
        const SourceManifestDecodeResult res = decode_source_manifest(buf.data(), buf.size());
        check(!res.ok && res.reason == R2_REJECT_BAD_BLOB_BOUNDS, "bad source kind rejected");
    }

    {
        std::vector<std::uint8_t> buf = build({
            SourceSpec{"pack", R2_SOURCE_KIND_DIRECTORY, 0, {LayerSpec{"C:/pack", ""}}, {}},
        });
        R2SourceManifestSource raw{};
        R2SourceManifest meta{};
        std::memcpy(&meta, buf.data(), sizeof(meta));
        std::memcpy(&raw, buf.data() + meta.sourceTable.offset, sizeof(raw));
        raw.firstLayer = 2;
        raw.layerCount = 1;
        std::memcpy(buf.data() + meta.sourceTable.offset, &raw, sizeof(raw));
        const SourceManifestDecodeResult res = decode_source_manifest(buf.data(), buf.size());
        check(!res.ok && res.reason == R2_REJECT_BAD_INDEX_BOUNDS, "source layer range rejected");
    }

    if (g_failures == 0) {
        std::printf("native_source_manifest_decoder_tests: all passed\n");
        return 0;
    }
    std::printf("native_source_manifest_decoder_tests: %d failure(s)\n", g_failures);
    return 1;
}
