#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "r2/r2_packet.h"

namespace renderer::seam {

struct DecodedSourceManifestLayer {
    std::uint32_t kind = R2_SOURCE_KIND_FORWARDED;
    std::uint32_t flags = 0;
    std::string root_path;
    std::string prefix;
};

struct DecodedSourceManifestFilter {
    std::uint32_t flags = 0;
    std::string namespace_pattern;
    std::string path_pattern;
};

struct DecodedSourceManifestSource {
    std::string pack_id;
    std::uint32_t kind = R2_SOURCE_KIND_FORWARDED;
    std::uint32_t priority_index = 0;
    std::uint32_t flags = 0;
    std::vector<DecodedSourceManifestLayer> layers;
    std::vector<DecodedSourceManifestFilter> filters;
};

struct DecodedSourceManifest {
    std::uint64_t resource_generation = 0;
    std::vector<DecodedSourceManifestSource> sources;

    std::size_t layer_count() const;
    std::size_t filter_count() const;
};

struct SourceManifestDecodeResult {
    bool ok = false;
    R2RejectReason reason = R2_REJECT_NONE;
    std::string error;
    DecodedSourceManifest manifest;
};

SourceManifestDecodeResult decode_source_manifest(const std::uint8_t* payload,
                                                  std::size_t payload_size);

}  // namespace renderer::seam
