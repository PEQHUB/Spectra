#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Packs native cannot open itself (R2_SOURCE_KIND_FORWARDED): their files are
// read and listed through Java (renderer.client.capture.section.ForwardedPacks).
// The JNI binding installs the reader once at startup; until then, and in the
// tests, forwarded layers have no files.

namespace renderer::asset {

struct ForwardedPackReader {
    // `handle` is the layer's root path, "epoch:index".
    std::optional<std::vector<std::uint8_t>> (*read)(std::string_view handle, const std::string& relative) = nullptr;
    // False when the call failed, as against a directory with no files.
    bool (*list)(std::string_view handle, const std::string& relative_directory,
                 std::vector<std::string>& out) = nullptr;
};

void set_forwarded_pack_reader(ForwardedPackReader reader);
ForwardedPackReader forwarded_pack_reader();

}  // namespace renderer::asset
