#include "resource_pack_zip.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "stb_image.h"  // stbi_zlib_decode_noheader_buffer for deflated entries.
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace renderer::asset::detail {
namespace {

constexpr std::uint32_t kLocalSignature = 0x04034b50u;
constexpr std::uint32_t kCentralSignature = 0x02014b50u;
constexpr std::uint32_t kEndSignature = 0x06054b50u;
constexpr std::uint32_t kZip64LocatorSignature = 0x07064b50u;
constexpr std::uint32_t kZip64EndSignature = 0x06064b50u;
constexpr std::uint16_t kZip64ExtraId = 0x0001u;
constexpr std::uint16_t kStored = 0u;
constexpr std::uint16_t kDeflated = 8u;
constexpr std::size_t kEndBytes = 22u;
constexpr std::size_t kZip64LocatorBytes = 20u;
constexpr std::size_t kZip64EndBytes = 56u;
constexpr std::size_t kCentralBytes = 46u;
constexpr std::size_t kLocalBytes = 30u;
constexpr std::size_t kMaxCommentBytes = 0xFFFFu;

std::uint16_t u16le(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8u));
}

std::uint32_t u32le(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8u)
        | (static_cast<std::uint32_t>(p[2]) << 16u) | (static_cast<std::uint32_t>(p[3]) << 24u);
}

std::uint64_t u64le(const std::uint8_t* p) {
    return static_cast<std::uint64_t>(u32le(p)) | (static_cast<std::uint64_t>(u32le(p + 4)) << 32u);
}

// A view of a file on a share that goes away raises EXCEPTION_IN_PAGE_ERROR
// on access (Microsoft, "Reading and Writing From a File View"): every read
// of the mapping copies through here, which turns that into a failed read.
// No C++ object lives in this frame, as structured exception handling needs.
bool guarded_copy(void* const destination, const void* const source, const std::size_t bytes) noexcept {
    __try {
        std::memcpy(destination, source, bytes);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ? EXCEPTION_EXECUTE_HANDLER
                                                                : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

bool in_range(const std::uint64_t offset, const std::uint64_t length, const std::uint64_t size) {
    return offset <= size && length <= size - offset;
}

// Archives open now, keyed by the file's identity, size and write time, so
// a pack replaced on disk is indexed again.
std::mutex g_open_mutex;
std::unordered_map<std::wstring, std::weak_ptr<const ZipArchive>> g_open_archives;

}  // namespace

struct ZipArchive::Mapping {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
    const void* view = nullptr;

    ~Mapping() {
        if (view != nullptr) {
            UnmapViewOfFile(view);
        }
        if (mapping != nullptr) {
            CloseHandle(mapping);
        }
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
        }
    }
};

ZipArchive::~ZipArchive() = default;

std::shared_ptr<const ZipArchive> ZipArchive::open(const std::filesystem::path& path) {
    // Java's ZipFile opens a pack sharing read, write and delete, so a pack
    // an editor holds open still loads, and the user can still replace it.
    auto mapping = std::make_unique<Mapping>();
    mapping->file = CreateFileW(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (mapping->file == INVALID_HANDLE_VALUE) {
        return {};
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(mapping->file, &info)) {
        return {};
    }
    const std::uint64_t size =
        (static_cast<std::uint64_t>(info.nFileSizeHigh) << 32u) | info.nFileSizeLow;
    const std::wstring key = std::to_wstring(info.dwVolumeSerialNumber) + L':'
        + std::to_wstring(info.nFileIndexHigh) + L':' + std::to_wstring(info.nFileIndexLow) + L'|'
        + std::to_wstring(size) + L'|' + std::to_wstring(info.ftLastWriteTime.dwHighDateTime) + L':'
        + std::to_wstring(info.ftLastWriteTime.dwLowDateTime);

    std::lock_guard<std::mutex> lock(g_open_mutex);
    if (const auto it = g_open_archives.find(key); it != g_open_archives.end()) {
        if (std::shared_ptr<const ZipArchive> open_archive = it->second.lock()) {
            return open_archive;
        }
    }
    for (auto it = g_open_archives.begin(); it != g_open_archives.end();) {
        it = it->second.expired() ? g_open_archives.erase(it) : std::next(it);
    }
    if (size < kEndBytes || size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return {};
    }
    mapping->mapping = CreateFileMappingW(mapping->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping->mapping == nullptr) {
        return {};
    }
    mapping->view = MapViewOfFile(mapping->mapping, FILE_MAP_READ, 0, 0, 0);
    if (mapping->view == nullptr) {
        return {};
    }
    const auto* const data = static_cast<const std::uint8_t*>(mapping->view);

    // APPNOTE 4.3.16: the end record is the last 22 bytes before a comment
    // of up to 65535, which can hold the signature itself. As OpenJDK's
    // ZipFile.Source.findEND does, a record counts where its comment runs to
    // the end of the file, or else where the central directory and the first
    // local header it implies carry their signatures (bytes padded after the
    // archive).
    const std::size_t tail_size =
        static_cast<std::size_t>(std::min<std::uint64_t>(size, kEndBytes + kMaxCommentBytes));
    const std::uint64_t tail_start = size - tail_size;
    std::vector<std::uint8_t> tail(tail_size);
    if (!guarded_copy(tail.data(), data + tail_start, tail_size)) {
        return {};
    }
    const auto signature_at = [&](const std::uint64_t offset, const std::uint32_t signature) {
        std::uint8_t bytes[4];
        return in_range(offset, 4u, size) && guarded_copy(bytes, data + offset, 4u) && u32le(bytes) == signature;
    };
    std::optional<std::size_t> end;
    for (std::size_t offset = tail_size - kEndBytes + 1u; offset-- > 0;) {
        const std::uint8_t* const candidate = tail.data() + offset;
        if (u32le(candidate) != kEndSignature) {
            continue;
        }
        if (offset + kEndBytes + u16le(candidate + 20u) != tail_size) {
            const std::uint64_t end_position = tail_start + offset;
            const std::uint64_t central_length = u32le(candidate + 12u);
            const std::uint64_t central_start = u32le(candidate + 16u);
            if (central_length > end_position || central_start > end_position - central_length
                || !signature_at(end_position - central_length, kCentralSignature)
                || !signature_at(end_position - central_length - central_start, kLocalSignature)) {
                continue;
            }
        }
        end = offset;
        break;
    }
    if (!end) {
        return {};
    }
    const std::uint8_t* const end_record = tail.data() + *end;
    std::uint64_t entry_count = u16le(end_record + 10u);
    std::uint64_t central_size = u32le(end_record + 12u);
    std::uint64_t central_offset = u32le(end_record + 16u);
    // APPNOTE 4.3.15: the ZIP64 locator sits right before the end record
    // when any of its fields overflowed, and points at the ZIP64 record.
    if (*end >= kZip64LocatorBytes && u32le(end_record - kZip64LocatorBytes) == kZip64LocatorSignature) {
        const std::uint64_t record = u64le(end_record - kZip64LocatorBytes + 8u);
        std::uint8_t zip64[kZip64EndBytes];
        if (!in_range(record, kZip64EndBytes, size) || !guarded_copy(zip64, data + record, sizeof(zip64))
            || u32le(zip64) != kZip64EndSignature) {
            return {};
        }
        entry_count = u64le(zip64 + 32u);
        central_size = u64le(zip64 + 40u);
        central_offset = u64le(zip64 + 48u);
    }
    if (!in_range(central_offset, central_size, size) || entry_count > central_size / kCentralBytes) {
        return {};
    }
    std::vector<std::uint8_t> central(static_cast<std::size_t>(central_size));
    if (!guarded_copy(central.data(), data + central_offset, central.size())) {
        return {};
    }

    std::shared_ptr<ZipArchive> archive(new ZipArchive());
    archive->entries_.reserve(static_cast<std::size_t>(entry_count));
    std::size_t cursor = 0;
    for (std::uint64_t index = 0; index < entry_count; ++index) {
        if (!in_range(cursor, kCentralBytes, central.size()) || u32le(central.data() + cursor) != kCentralSignature) {
            return {};
        }
        const std::uint8_t* const header = central.data() + cursor;
        const std::uint16_t name_length = u16le(header + 28u);
        const std::uint16_t extra_length = u16le(header + 30u);
        const std::uint16_t comment_length = u16le(header + 32u);
        const std::size_t record_bytes = kCentralBytes + name_length + extra_length + comment_length;
        if (!in_range(cursor, record_bytes, central.size())) {
            return {};
        }
        Entry entry;
        entry.name.assign(reinterpret_cast<const char*>(header + kCentralBytes), name_length);
        entry.method = u16le(header + 10u);
        entry.compressed_size = u32le(header + 20u);
        entry.uncompressed_size = u32le(header + 24u);
        entry.local_offset = u32le(header + 42u);
        // APPNOTE 4.5.3: the ZIP64 extra field holds, in this order, only the
        // fields whose 32-bit value is 0xFFFFFFFF.
        const std::uint8_t* extra = header + kCentralBytes + name_length;
        const std::uint8_t* const extra_end = extra + extra_length;
        while (extra_end - extra >= 4) {
            const std::uint16_t id = u16le(extra);
            const std::uint16_t length = u16le(extra + 2);
            const std::uint8_t* field = extra + 4;
            if (length > extra_end - field) {
                break;
            }
            if (id == kZip64ExtraId) {
                const std::uint8_t* const field_end = field + length;
                const auto widen = [&](std::uint64_t& value) {
                    if (value == 0xFFFFFFFFu && field_end - field >= 8) {
                        value = u64le(field);
                        field += 8;
                    }
                };
                widen(entry.uncompressed_size);
                widen(entry.compressed_size);
                widen(entry.local_offset);
                break;
            }
            extra = field + length;
        }
        cursor += record_bytes;
        if (!entry.name.empty() && entry.name.back() != '/') {
            archive->entries_.push_back(std::move(entry));
        }
    }
    // A name listed twice reads as its last entry, as OpenJDK's ZipFile
    // resolves it: sorted stably, the last of each run stays.
    std::stable_sort(archive->entries_.begin(), archive->entries_.end(),
        [](const Entry& a, const Entry& b) { return a.name < b.name; });
    std::vector<Entry> unique;
    unique.reserve(archive->entries_.size());
    for (std::size_t i = 0; i < archive->entries_.size(); ++i) {
        if (i + 1 == archive->entries_.size() || archive->entries_[i + 1].name != archive->entries_[i].name) {
            unique.push_back(std::move(archive->entries_[i]));
        }
    }
    archive->entries_ = std::move(unique);
    archive->data_ = data;
    archive->size_ = size;
    archive->mapping_ = std::move(mapping);

    std::shared_ptr<const ZipArchive> shared = std::move(archive);
    g_open_archives[key] = shared;
    return shared;
}

const ZipArchive::Entry* ZipArchive::find(const std::string_view name) const {
    const auto it = std::lower_bound(entries_.begin(), entries_.end(), name,
        [](const Entry& entry, std::string_view value) { return entry.name < value; });
    return it != entries_.end() && it->name == name ? &*it : nullptr;
}

void ZipArchive::list(const std::string_view prefix, std::vector<std::string>& out) const {
    auto it = std::lower_bound(entries_.begin(), entries_.end(), prefix,
        [](const Entry& entry, std::string_view value) { return entry.name < value; });
    for (; it != entries_.end() && it->name.starts_with(prefix); ++it) {
        out.push_back(it->name);
    }
}

std::optional<std::vector<std::uint8_t>> ZipArchive::read(const std::string_view name) const {
    const Entry* const entry = find(name);
    std::uint8_t local[kLocalBytes];
    if (entry == nullptr || !in_range(entry->local_offset, kLocalBytes, size_)
        || !guarded_copy(local, data_ + entry->local_offset, sizeof(local)) || u32le(local) != kLocalSignature) {
        return std::nullopt;
    }
    // APPNOTE 4.3.7: the local header repeats the name and has its own extra
    // field, so the data starts after both.
    const std::uint64_t data_offset = entry->local_offset + kLocalBytes + u16le(local + 26u) + u16le(local + 28u);
    if (!in_range(data_offset, entry->compressed_size, size_)) {
        return std::nullopt;
    }
    if (entry->method == kStored) {
        if (entry->compressed_size != entry->uncompressed_size) {
            return std::nullopt;
        }
        std::vector<std::uint8_t> out(static_cast<std::size_t>(entry->compressed_size));
        if (!guarded_copy(out.data(), data_ + data_offset, out.size())) {
            return std::nullopt;
        }
        return out;
    }
    constexpr std::uint64_t kIntMax = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (entry->method != kDeflated || entry->compressed_size > kIntMax || entry->uncompressed_size > kIntMax) {
        return std::nullopt;
    }
    std::vector<std::uint8_t> compressed(static_cast<std::size_t>(entry->compressed_size));
    if (!guarded_copy(compressed.data(), data_ + data_offset, compressed.size())) {
        return std::nullopt;
    }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(entry->uncompressed_size));
    if (out.empty()) {
        return out;
    }
    const int decoded = stbi_zlib_decode_noheader_buffer(
        reinterpret_cast<char*>(out.data()), static_cast<int>(out.size()),
        reinterpret_cast<const char*>(compressed.data()), static_cast<int>(compressed.size()));
    if (decoded < 0 || static_cast<std::uint64_t>(decoded) != entry->uncompressed_size) {
        return std::nullopt;
    }
    return out;
}

}  // namespace renderer::asset::detail
