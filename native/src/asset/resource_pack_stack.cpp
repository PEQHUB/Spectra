#include "resource_pack_stack.h"

#include "forwarded_pack_reader.h"
#include "resource_pack_zip.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <regex>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace renderer::asset {
namespace {

constexpr std::uint32_t kLayerRootIsAssetsRoot = 1u << 0;
constexpr std::uint32_t kSourceRadser2Materials = 1u << 0;  // R2_SOURCE_RADSER2_MATERIALS

// Split "namespace:path" -> (namespace, path); bare id assumes "minecraft".
std::pair<std::string, std::string> split_namespace(const std::string& resource_id) {
    const std::size_t colon = resource_id.find(':');
    if (colon == std::string::npos) {
        return {"minecraft", resource_id};
    }
    return {resource_id.substr(0, colon), resource_id.substr(colon + 1)};
}

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.size() >= prefix.size() && value.substr(0, prefix.size()) == prefix;
}

bool is_plain_regex_literal(std::string_view pattern) {
    return pattern.find_first_of("\\.^$|?*+()[]{}") == std::string_view::npos;
}

std::string normalize_prefix(const std::string& prefix) {
    std::string out = prefix;
    std::replace(out.begin(), out.end(), '\\', '/');
    while (!out.empty() && out.front() == '/') {
        out.erase(out.begin());
    }
    while (!out.empty() && out.back() == '/') {
        out.pop_back();
    }
    return out;
}

// Manifest strings are UTF-8 (ResourceSourceManifestExport); a path built
// from a narrow string would read them in the Windows code page.
std::filesystem::path utf8_path(const std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

std::string join_zip_path(const std::string& prefix, std::string relative) {
    std::replace(relative.begin(), relative.end(), '\\', '/');
    while (!relative.empty() && relative.front() == '/') {
        relative.erase(relative.begin());
    }
    if (prefix.empty()) {
        return relative;
    }
    if (relative.empty()) {
        return prefix;
    }
    return prefix + "/" + relative;
}

std::optional<std::vector<std::uint8_t>> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return std::nullopt;
    }
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)),
                                    std::istreambuf_iterator<char>());
}

// Older names of 26.x textures, proven by identical images across Mojang's
// client jars (tools/legacy-texture-names.py). A pack made for an older
// version supplies a texture under its old name, as it would have had it been
// updated; Minecraft itself would ignore the file.
struct LegacyTextureName {
    std::string_view now;
    std::string_view old;
};

constexpr LegacyTextureName kLegacyTextureNames[] = {
#include "legacy_texture_names.inl"
};

static_assert(std::ranges::is_sorted(kLegacyTextureNames, {}, &LegacyTextureName::now));

// Older paths of "assets/minecraft/textures/<name><suffix><extension>", newest
// first: a texture, its LabPBR maps or emissive layer, and their .mcmeta.
std::vector<std::string> legacy_texture_relatives(const std::string_view relative) {
    constexpr std::string_view kTextures = "assets/minecraft/textures/";
    constexpr std::string_view kSuffixes[] = {"", "_n", "_s", "_e", "_emissive"};
    constexpr std::string_view kExtensions[] = {".png", ".png.mcmeta"};
    std::vector<std::string> out;
    if (!relative.starts_with(kTextures)) {
        return out;
    }
    const std::string_view file = relative.substr(kTextures.size());
    for (const std::string_view extension : kExtensions) {
        if (!file.ends_with(extension)) {
            continue;
        }
        const std::string_view stem = file.substr(0, file.size() - extension.size());
        for (const std::string_view suffix : kSuffixes) {
            if (!stem.ends_with(suffix)) {
                continue;
            }
            const std::string_view name = stem.substr(0, stem.size() - suffix.size());
            const auto [first, last] = std::equal_range(
                std::begin(kLegacyTextureNames), std::end(kLegacyTextureNames), LegacyTextureName{name, {}},
                [](const LegacyTextureName& a, const LegacyTextureName& b) { return a.now < b.now; });
            for (auto it = first; it != last; ++it) {
                out.push_back(std::string(kTextures) + std::string(it->old) + std::string(suffix)
                    + std::string(extension));
            }
            if (first != last) {
                return out;
            }
        }
    }
    return out;
}

std::atomic<decltype(ForwardedPackReader::read)> g_forwarded_read{nullptr};
std::atomic<decltype(ForwardedPackReader::list)> g_forwarded_list{nullptr};

}  // namespace

void set_forwarded_pack_reader(const ForwardedPackReader reader) {
    g_forwarded_read.store(reader.read, std::memory_order_release);
    g_forwarded_list.store(reader.list, std::memory_order_release);
}

ForwardedPackReader forwarded_pack_reader() {
    return ForwardedPackReader{
        g_forwarded_read.load(std::memory_order_acquire),
        g_forwarded_list.load(std::memory_order_acquire),
    };
}

enum class FilterPatternKind {
    Wildcard,
    Literal,
    Regex,
};

struct CompiledFilterPattern {
    std::string pattern;
    FilterPatternKind kind = FilterPatternKind::Wildcard;
    std::shared_ptr<const std::regex> regex;
};

struct CompiledResourcePackFilter {
    std::shared_ptr<const CompiledFilterPattern> namespace_pattern;
    std::shared_ptr<const CompiledFilterPattern> path_pattern;
};

struct ResourcePackStack::CompiledResourcePackLayer {
    ResourceSourceKind kind = ResourceSourceKind::Forwarded;
    // A forwarded layer's handle for Java ("epoch:index").
    std::string forwarded_handle;
    std::filesystem::path root;
    std::filesystem::path directory_base;
    std::string zip_prefix;
    // The opened archive of a zip-backed layer; null for a directory layer,
    // or for an archive that is missing or unreadable.
    std::shared_ptr<const detail::ZipArchive> archive;
    bool zip_backed = false;
    bool strips_assets_prefix = false;
};

struct ResourcePackStack::CompiledResourcePackSource {
    std::vector<CompiledResourcePackLayer> layers;
    std::vector<CompiledResourcePackFilter> filters;
    bool radser2_materials = false;
};

struct ResourcePackStack::Lookup {
    std::vector<CompiledResourcePackSource> sources;
    std::size_t layer_count = 0;
    std::size_t filter_count = 0;
};

struct ResourcePackStack::Cache {
    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    std::unordered_map<std::string, LocatedAsset> bytes_by_relative;
    std::unordered_map<std::string, std::shared_ptr<const std::string>> text_by_relative;
    std::unordered_set<std::string> missing_relative;
    std::unordered_set<std::string> loading_relative;
    std::unordered_set<std::string> loading_text_relative;
    ResourcePackCacheStats stats;
};

namespace {

std::shared_ptr<const CompiledFilterPattern> compile_filter_pattern(
    const std::string& pattern,
    std::unordered_map<std::string, std::shared_ptr<const CompiledFilterPattern>>& cache,
    ResourcePackCacheStats& stats) {

    if (pattern.empty()) {
        return {};
    }

    const auto cached = cache.find(pattern);
    if (cached != cache.end()) {
        return cached->second;
    }

    auto compiled = std::make_shared<CompiledFilterPattern>();
    compiled->pattern = pattern;
    // Java's leading inline flag (?i) is ECMAScript's icase.
    std::string_view source = pattern;
    auto syntax = std::regex::ECMAScript;
    if (source.starts_with("(?i)")) {
        source.remove_prefix(4);
        syntax |= std::regex::icase;
    }
    if (is_plain_regex_literal(pattern)) {
        compiled->kind = FilterPatternKind::Literal;
        ++stats.filter_pattern_plain_literal_count;
    } else {
        try {
            compiled->regex = std::make_shared<std::regex>(std::string(source), syntax);
            compiled->kind = FilterPatternKind::Regex;
            ++stats.filter_pattern_compile_count;
        } catch (const std::regex_error&) {
            compiled->kind = FilterPatternKind::Literal;
            ++stats.filter_pattern_literal_fallback_count;
        }
    }
    ++stats.cached_filter_pattern_count;
    cache.emplace(pattern, compiled);
    return compiled;
}

bool compiled_filter_pattern_matches(
    const std::shared_ptr<const CompiledFilterPattern>& pattern,
    const std::string& value) {

    if (!pattern) {
        return true;
    }
    if (pattern->kind == FilterPatternKind::Literal) {
        return pattern->pattern == value;
    }
    if (pattern->kind == FilterPatternKind::Regex) {
        return pattern->regex && std::regex_match(value, *pattern->regex);
    }
    return true;
}

}  // namespace

ResourcePackStack::CompiledResourcePackLayer ResourcePackStack::compile_layer(
    const ResourcePackLayer& layer) {
    ResourcePackStack::CompiledResourcePackLayer compiled;
    compiled.kind = layer.kind;
    if (layer.kind == ResourceSourceKind::Forwarded) {
        compiled.forwarded_handle = layer.root_path;
        return compiled;
    }
    compiled.root = utf8_path(layer.root_path);
    compiled.strips_assets_prefix = (layer.flags & kLayerRootIsAssetsRoot) != 0;

    const std::string normalized_prefix = normalize_prefix(layer.prefix);
    compiled.zip_backed = layer.kind == ResourceSourceKind::Zip;
    if (compiled.zip_backed) {
        compiled.zip_prefix = normalized_prefix;
        compiled.archive = detail::ZipArchive::open(compiled.root);
    } else {
        compiled.directory_base = compiled.root;
        if (!normalized_prefix.empty()) {
            compiled.directory_base /= utf8_path(normalized_prefix);
        }
    }
    return compiled;
}

std::shared_ptr<const ResourcePackStack::Lookup> ResourcePackStack::compile_lookup(
    std::vector<ResourcePackSource> sources,
    ResourcePackCacheStats& initial_stats) {
    std::stable_sort(
        sources.begin(),
        sources.end(),
        [](const ResourcePackSource& a, const ResourcePackSource& b) {
            return a.priority_index < b.priority_index;
        });

    ResourcePackStack::Lookup lookup;
    lookup.sources.reserve(sources.size());
    std::unordered_map<std::string, std::shared_ptr<const CompiledFilterPattern>> pattern_cache;
    for (const ResourcePackSource& source : sources) {
        ResourcePackStack::CompiledResourcePackSource compiled_source;
        compiled_source.radser2_materials = (source.flags & kSourceRadser2Materials) != 0;
        compiled_source.layers.reserve(source.layers.size());
        compiled_source.filters.reserve(source.filters.size());
        for (const ResourcePackLayer& layer : source.layers) {
            compiled_source.layers.push_back(compile_layer(layer));
        }
        for (const ResourcePackFilter& filter : source.filters) {
            compiled_source.filters.push_back(CompiledResourcePackFilter{
                compile_filter_pattern(filter.namespace_pattern, pattern_cache, initial_stats),
                compile_filter_pattern(filter.path_pattern, pattern_cache, initial_stats),
            });
        }
        lookup.layer_count += compiled_source.layers.size();
        lookup.filter_count += compiled_source.filters.size();
        lookup.sources.push_back(std::move(compiled_source));
    }
    return std::make_shared<const ResourcePackStack::Lookup>(std::move(lookup));
}

ResourcePackStack::ResourcePackStack()
    : cache_(std::make_shared<Cache>()) {}

std::string resource_relative_path(const std::string& category, const std::string& resource_id,
                                   const std::string& extension) {
    const auto [ns, path] = split_namespace(resource_id);
    return "assets/" + ns + "/" + category + "/" + path + "." + extension;
}

void ResourcePackStack::set_sources(std::vector<ResourcePackSource> sources) {
    auto next_cache = std::make_shared<Cache>();
    ResourcePackCacheStats initial_stats{};
    std::shared_ptr<const Lookup> next_lookup =
        compile_lookup(std::move(sources), initial_stats);
    next_cache->stats.cached_filter_pattern_count = initial_stats.cached_filter_pattern_count;
    next_cache->stats.filter_pattern_compile_count = initial_stats.filter_pattern_compile_count;
    next_cache->stats.filter_pattern_plain_literal_count =
        initial_stats.filter_pattern_plain_literal_count;
    next_cache->stats.filter_pattern_literal_fallback_count =
        initial_stats.filter_pattern_literal_fallback_count;
    lookup_ = std::move(next_lookup);
    cache_ = std::move(next_cache);
}

bool ResourcePackStack::empty() const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    return !lookup || lookup->sources.empty();
}

std::size_t ResourcePackStack::source_count() const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    return lookup ? lookup->sources.size() : 0u;
}

std::size_t ResourcePackStack::layer_count() const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    return lookup ? lookup->layer_count : 0u;
}

std::size_t ResourcePackStack::filter_count() const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    return lookup ? lookup->filter_count : 0u;
}

std::size_t ResourcePackStack::unreadable_layer_count() const {
    std::size_t unreadable = 0;
    const std::shared_ptr<const Lookup> lookup = lookup_;
    if (!lookup) {
        return 0;
    }
    for (const CompiledResourcePackSource& source : lookup->sources) {
        for (const CompiledResourcePackLayer& layer : source.layers) {
            unreadable += (layer.zip_backed && !layer.archive)
                || (layer.kind == ResourceSourceKind::Forwarded && forwarded_pack_reader().read == nullptr)
                || (layer.kind == ResourceSourceKind::Directory && !layer.zip_backed
                    && !std::filesystem::is_directory(layer.directory_base));
        }
    }
    return unreadable;
}

ResourcePackCacheStats ResourcePackStack::cache_stats() const {
    std::shared_ptr<Cache> cache = cache_;
    if (!cache) {
        return {};
    }
    std::lock_guard<std::mutex> lock(cache->mutex);
    ResourcePackCacheStats stats = cache->stats;
    stats.cached_byte_entry_count = cache->bytes_by_relative.size();
    stats.cached_missing_entry_count = cache->missing_relative.size();
    stats.cached_text_entry_count = cache->text_by_relative.size();
    stats.cached_byte_total = 0;
    for (const auto& entry : cache->bytes_by_relative) {
        if (entry.second.bytes) {
            stats.cached_byte_total += entry.second.bytes->size();
        }
    }
    stats.cached_text_total = 0;
    for (const auto& entry : cache->text_by_relative) {
        if (entry.second) {
            stats.cached_text_total += entry.second->size();
        }
    }
    return stats;
}

std::optional<std::vector<std::uint8_t>> ResourcePackStack::read_bytes(const std::string& relative) const {
    std::shared_ptr<const std::vector<std::uint8_t>> shared = read_bytes_shared(relative);
    if (!shared) {
        return std::nullopt;
    }
    return *shared;
}

#include "resource_pack_stack_cached_loads.inl"

LocatedAsset ResourcePackStack::read_bytes_uncached(const std::string& relative) const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    if (!lookup) {
        return {};
    }
    const ResourceIdentifier id = identifier_for_relative(relative);
    const std::vector<std::string> legacy = legacy_texture_relatives(relative);
    for (auto source_it = lookup->sources.rbegin(); source_it != lookup->sources.rend(); ++source_it) {
        const CompiledResourcePackSource& source = *source_it;
        // The current name first in every layer, then each older name.
        for (std::size_t name = 0; name <= legacy.size(); ++name) {
            const std::string& path = name == 0 ? relative : legacy[name - 1];
            for (auto layer_it = source.layers.rbegin(); layer_it != source.layers.rend(); ++layer_it) {
                std::optional<std::vector<std::uint8_t>> bytes = read_layer_bytes(*layer_it, path);
                if (bytes.has_value()) {
                    return LocatedAsset{
                        std::make_shared<const std::vector<std::uint8_t>>(std::move(*bytes)),
                        static_cast<std::uint32_t>(lookup->sources.rend() - source_it - 1),
                        source.radser2_materials};
                }
            }
        }
        if (filter_matches(source, id)) {
            return {};
        }
    }
    return {};
}

std::optional<std::vector<std::uint8_t>> ResourcePackStack::read_pack_asset(
    const std::uint32_t pack_rank,
    const std::string& relative) const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    if (!lookup || pack_rank >= lookup->sources.size()) {
        return std::nullopt;
    }
    const CompiledResourcePackSource& source = lookup->sources[pack_rank];
    const std::vector<std::string> legacy = legacy_texture_relatives(relative);
    for (std::size_t name = 0; name <= legacy.size(); ++name) {
        const std::string& path = name == 0 ? relative : legacy[name - 1];
        for (auto layer_it = source.layers.rbegin(); layer_it != source.layers.rend(); ++layer_it) {
            std::optional<std::vector<std::uint8_t>> bytes = read_layer_bytes(*layer_it, path);
            if (bytes.has_value()) {
                return bytes;
            }
        }
    }
    return std::nullopt;
}

bool ResourcePackStack::pack_is_radser2_materials(const std::uint32_t pack_rank) const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    return lookup && pack_rank < lookup->sources.size() && lookup->sources[pack_rank].radser2_materials;
}

std::uint32_t ResourcePackStack::pack_count() const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    return lookup ? static_cast<std::uint32_t>(lookup->sources.size()) : 0u;
}

std::optional<std::vector<std::uint8_t>> ResourcePackStack::read_layer_bytes(
    const CompiledResourcePackLayer& layer,
    const std::string& relative) const {

    // A layer rooted at an assets folder (vanilla's) holds the namespaces
    // themselves.
    std::string_view effective_relative = relative;
    if (layer.strips_assets_prefix && starts_with(effective_relative, "assets/")) {
        effective_relative.remove_prefix(std::string_view("assets/").size());
    }
    if (layer.zip_backed) {
        if (!layer.archive) {
            return std::nullopt;
        }
        return layer.archive->read(join_zip_path(layer.zip_prefix, std::string(effective_relative)));
    }

    if (layer.kind == ResourceSourceKind::Directory) {
        std::error_code ec;
        const std::filesystem::path full = layer.directory_base / utf8_path(effective_relative);
        if (!std::filesystem::is_regular_file(full, ec)) {
            return std::nullopt;
        }
        return read_file_bytes(full);
    }

    const ForwardedPackReader reader = forwarded_pack_reader();
    if (layer.kind == ResourceSourceKind::Forwarded && reader.read != nullptr) {
        return reader.read(layer.forwarded_handle, relative);
    }
    return std::nullopt;
}

namespace {

// Whether every character of a listed path can be in an identifier
// (Identifier.isValidPath): Minecraft's listings skip any other file.
bool valid_listed_path(const std::string_view relative) {
    return std::all_of(relative.begin(), relative.end(), [](const char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == '/';
    });
}

}  // namespace

bool ResourcePackStack::list_layer_files(
    const CompiledResourcePackLayer& layer,
    const std::string_view relative_directory,
    std::vector<std::string>& out) {

    std::string_view effective = relative_directory;
    std::string_view stripped;
    if (layer.strips_assets_prefix && starts_with(effective, "assets/")) {
        stripped = "assets/";
        effective.remove_prefix(stripped.size());
    }
    if (layer.zip_backed) {
        if (!layer.archive) {
            return false;
        }
        const std::size_t first = out.size();
        const std::string prefix = join_zip_path(layer.zip_prefix, std::string(effective));
        layer.archive->list(prefix, out);
        const std::size_t cut = layer.zip_prefix.empty() ? 0u : layer.zip_prefix.size() + 1u;
        for (std::size_t i = first; i < out.size(); ++i) {
            out[i] = std::string(stripped) + out[i].substr(cut);
        }
        return true;
    }
    if (layer.kind == ResourceSourceKind::Forwarded) {
        const ForwardedPackReader reader = forwarded_pack_reader();
        return reader.list != nullptr && reader.list(layer.forwarded_handle, std::string(relative_directory), out);
    }
    if (layer.kind != ResourceSourceKind::Directory) {
        return false;
    }
    // PathPackResources.listResources walks without following links.
    const std::filesystem::path base = layer.directory_base;
    const std::filesystem::path directory = base / utf8_path(effective);
    std::error_code ec;
    if (!std::filesystem::is_directory(std::filesystem::symlink_status(directory, ec))) {
        return true;
    }
    std::filesystem::recursive_directory_iterator it(directory, ec);
    for (; !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        std::error_code status_error;
        if (!std::filesystem::is_regular_file(it->symlink_status(status_error))) {
            continue;
        }
        const std::u8string relative = it->path().lexically_relative(base).generic_u8string();
        out.push_back(std::string(stripped) + std::string(relative.begin(), relative.end()));
    }
    return !ec;
}

std::vector<std::string> ResourcePackStack::list_files(const std::string_view relative_directory) const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    if (!lookup) {
        return {};
    }
    // A directory, never a file name's prefix ("textures" is not
    // "textures_extra").
    std::string directory(relative_directory);
    if (!directory.empty() && directory.back() != '/') {
        directory += '/';
    }
    // FallbackResourceManager.listResources walks packs from lowest to
    // highest: each pack's filter first drops what lower packs listed, then
    // its own files are added.
    std::unordered_set<std::string> listed;
    std::vector<std::string> layer_files;
    std::uint64_t failed = 0;
    for (const CompiledResourcePackSource& source : lookup->sources) {
        if (!source.filters.empty()) {
            for (auto it = listed.begin(); it != listed.end();) {
                it = filter_matches(source, identifier_for_relative(*it)) ? listed.erase(it) : std::next(it);
            }
        }
        for (const CompiledResourcePackLayer& layer : source.layers) {
            layer_files.clear();
            failed += !list_layer_files(layer, directory, layer_files);
            for (std::string& file : layer_files) {
                if (file.starts_with(directory) && valid_listed_path(file)) {
                    listed.insert(std::move(file));
                }
            }
        }
    }
    if (const std::shared_ptr<Cache> cache = cache_; failed > 0 && cache) {
        std::lock_guard<std::mutex> lock(cache->mutex);
        cache->stats.listing_failure_count += failed;
    }
    std::vector<std::string> sorted(listed.begin(), listed.end());
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

std::vector<std::string> ResourcePackStack::list_pack_files(
    const std::uint32_t pack_rank,
    const std::string_view namespace_directory,
    std::uint64_t* failures) const {
    const std::shared_ptr<const Lookup> lookup = lookup_;
    if (!lookup || pack_rank >= lookup->sources.size()) {
        return {};
    }
    std::string directory(namespace_directory);
    if (!directory.empty() && directory.back() != '/') {
        directory += '/';
    }
    std::unordered_set<std::string> listed;
    std::vector<std::string> layer_files;
    for (const CompiledResourcePackLayer& layer : lookup->sources[pack_rank].layers) {
        layer_files.clear();
        // An archive that could not be opened reads nothing, so it lists
        // nothing (counted as an unreadable layer when the stack was made).
        if (layer.zip_backed && !layer.archive) {
            continue;
        }
        // Java lists a forwarded pack one namespace at a time; "*" asks it
        // for every namespace the pack has (ForwardedPacks.list).
        const bool forwarded = !layer.zip_backed && layer.kind == ResourceSourceKind::Forwarded;
        if (!list_layer_files(layer, forwarded ? "assets/*/" + directory : std::string("assets/"), layer_files)
            && failures != nullptr) {
            ++*failures;
        }
        for (std::string& file : layer_files) {
            const std::size_t slash = file.find('/', 7);
            if (starts_with(file, "assets/") && slash != std::string::npos && slash > 7
                && starts_with(std::string_view(file).substr(slash + 1), directory) && valid_listed_path(file)) {
                listed.insert(std::move(file));
            }
        }
    }
    std::vector<std::string> sorted(listed.begin(), listed.end());
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

std::shared_ptr<const std::vector<std::uint8_t>> ResourcePackStack::read_asset_shared(
    const std::string& relative) const {
    return read_bytes_shared(relative);
}

LocatedAsset ResourcePackStack::locate_asset(const std::string& relative) const {
    return locate_cached(relative);
}

std::optional<std::string> ResourcePackStack::read_text(const std::string& relative) const {
    std::shared_ptr<const std::string> text = read_text_shared(relative);
    if (!text) {
        return std::nullopt;
    }
    return *text;
}

#include "resource_pack_stack_cold_assets.inl"

bool ResourcePackStack::filter_matches(
    const CompiledResourcePackSource& source,
    const ResourceIdentifier& id) const {

    if (id.name_space.empty()) {
        return false;
    }
    // MultiPackResourceManager: a pack's filter covers a namespace when any
    // entry's namespace pattern matches it, and a path within it when any
    // entry's path pattern matches; an absent pattern matches everything.
    const auto any = [&](auto pattern_of, const std::string& value) {
        return std::any_of(source.filters.begin(), source.filters.end(),
            [&](const CompiledResourcePackFilter& filter) {
                return compiled_filter_pattern_matches(pattern_of(filter), value);
            });
    };
    return any([](const CompiledResourcePackFilter& f) { return f.namespace_pattern; }, id.name_space)
        && any([](const CompiledResourcePackFilter& f) { return f.path_pattern; }, id.path);
}

ResourcePackStack::ResourceIdentifier ResourcePackStack::identifier_for_relative(
    const std::string& relative) {

    constexpr std::string_view kAssets = "assets/";
    if (!starts_with(relative, kAssets)) {
        return {"", relative};
    }
    const std::string rest = relative.substr(kAssets.size());
    const std::size_t slash = rest.find('/');
    if (slash == std::string::npos || slash + 1 >= rest.size()) {
        return {"", relative};
    }
    return {rest.substr(0, slash), rest.substr(slash + 1)};
}

}  // namespace renderer::asset
