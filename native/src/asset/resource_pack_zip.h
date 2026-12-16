#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace renderer::asset::detail {

// One zip archive (a resource pack, or a mod or Minecraft jar), mapped
// read-only and indexed once. Immutable after open, so any number of threads
// read it without locks. Archives are shared by every pack stack whose
// manifest names them and are unmapped when the last stack lets go, so a pack
// the user deselects stops holding memory and its file.
//
// Format: PKWARE APPNOTE.TXT 6.3.10, sections 4.3.12 (central directory),
// 4.3.14-4.3.16 (end of central directory, ZIP64 locator and record) and
// 4.5.3 (the ZIP64 extended information extra field). Entries are stored or
// deflated (method 0 or 8), as Java's ZipFile, which Minecraft reads packs
// with, requires. Every read of the mapping is guarded, so an archive on a
// share that goes away reads as missing instead of ending the process.
class ZipArchive {
public:
    // Null when the file is missing or is not a readable zip.
    static std::shared_ptr<const ZipArchive> open(const std::filesystem::path& path);

    ~ZipArchive();
    ZipArchive(const ZipArchive&) = delete;
    ZipArchive& operator=(const ZipArchive&) = delete;

    // The entry's bytes, or nullopt when there is no such file or it does not
    // decode. Names are exact and case-sensitive; a name listed twice reads
    // as its last entry, as in Java's ZipFile.
    std::optional<std::vector<std::uint8_t>> read(std::string_view name) const;
    // Appends every file name that starts with `prefix`, in byte order.
    void list(std::string_view prefix, std::vector<std::string>& out) const;

private:
    struct Entry {
        std::string name;
        std::uint64_t local_offset = 0;
        std::uint64_t compressed_size = 0;
        std::uint64_t uncompressed_size = 0;
        std::uint16_t method = 0;
    };
    struct Mapping;

    ZipArchive() = default;
    const Entry* find(std::string_view name) const;

    std::unique_ptr<Mapping> mapping_;
    const std::uint8_t* data_ = nullptr;
    std::uint64_t size_ = 0;
    std::vector<Entry> entries_;  // sorted by name
};

}  // namespace renderer::asset::detail
