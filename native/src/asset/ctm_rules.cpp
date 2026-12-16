#include "asset/ctm_rules.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <optional>

#include "asset/properties_file.h"
#include "asset/resource_pack_stack.h"

namespace renderer::asset {
namespace {

// java.lang.String.trim: every char up to U+0020 off both ends.
std::string_view java_trim(std::string_view s) {
    while (!s.empty() && static_cast<unsigned char>(s.front()) <= 0x20) {
        s.remove_prefix(1);
    }
    while (!s.empty() && static_cast<unsigned char>(s.back()) <= 0x20) {
        s.remove_suffix(1);
    }
    return s;
}

// String.split on any of `delimiters`, limit 0: a string without one is
// itself; otherwise trailing empty parts are dropped.
std::vector<std::string_view> java_split(std::string_view s, std::string_view delimiters) {
    std::vector<std::string_view> parts;
    std::size_t start = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (delimiters.find(s[i]) != std::string_view::npos) {
            parts.push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    if (parts.empty()) {
        return {s};
    }
    parts.push_back(s.substr(start));
    while (!parts.empty() && parts.back().empty()) {
        parts.pop_back();
    }
    return parts;
}

// String.split(delimiter, 2): the part before the first delimiter and all
// after it, or the string itself.
std::vector<std::string_view> java_split2(std::string_view s, std::string_view delimiter) {
    const std::size_t at = s.find(delimiter);
    if (at == std::string_view::npos) {
        return {s};
    }
    return {s.substr(0, at), s.substr(at + delimiter.size())};
}

// Integer.parseInt.
std::optional<std::int32_t> java_parse_int(std::string_view s) {
    if (s.empty()) {
        return std::nullopt;
    }
    std::size_t i = 0;
    const bool negative = s[0] == '-';
    if (s[0] == '-' || s[0] == '+') {
        if (s.size() == 1) {
            return std::nullopt;
        }
        i = 1;
    }
    std::int64_t value = 0;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return std::nullopt;
        }
        value = value * 10 + (s[i] - '0');
        if (value > 2147483648LL) {
            return std::nullopt;
        }
    }
    value = negative ? -value : value;
    if (value > std::numeric_limits<std::int32_t>::max()) {
        return std::nullopt;
    }
    return static_cast<std::int32_t>(value);
}

std::string ascii_upper(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'a' && c <= 'z') {
            c = static_cast<char>(c - 'a' + 'A');
        }
    }
    return out;
}

// Boolean.parseBoolean.
bool java_parse_boolean(std::string_view s) {
    return ascii_upper(s) == "TRUE";
}

// Identifier: namespace [a-z0-9_.-], path [a-z0-9_.-/].
bool valid_namespace(std::string_view s) {
    return std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
    });
}

bool valid_path(std::string_view s) {
    return std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-' || c == '/';
    });
}

// Identifier.parse: "namespace:path", or a path in minecraft.
std::optional<std::string> parse_identifier(std::string_view s) {
    const std::size_t colon = s.find(':');
    const std::string_view name_space = colon == std::string_view::npos ? std::string_view("minecraft") : s.substr(0, colon);
    const std::string_view path = colon == std::string_view::npos ? s : s.substr(colon + 1);
    if (!valid_namespace(name_space) || !valid_path(path)) {
        return std::nullopt;
    }
    return std::string(name_space) + ":" + std::string(path);
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

constexpr std::string_view kSpritePathStart = "continuity_reserved/";

// What a rule's file sees of the packs: where tiles are.
struct TileLookup {
    const ResourcePackStack* packs = nullptr;
    // Every pack's assets/<namespace>/optifine/ files.
    const std::unordered_set<std::string>* optifine_files = nullptr;
    std::unordered_map<std::string, bool>* texture_exists = nullptr;
    std::uint64_t* missing = nullptr;

    // Whether the sprite's PNG is in some pack (CtmResourceReloader: a
    // sprite the atlas lacks is the missing sprite).
    bool exists(const std::string& name_space, const std::string& path) const {
        if (starts_with(path, kSpritePathStart)) {
            return optifine_files->contains(
                "assets/" + name_space + "/optifine/" + path.substr(kSpritePathStart.size()) + ".png");
        }
        const std::string relative = "assets/" + name_space + "/textures/" + path + ".png";
        const auto [found, inserted] = texture_exists->try_emplace(relative, false);
        if (inserted) {
            found->second = packs->locate_asset(relative).bytes != nullptr;
        }
        return found->second;
    }
};

// PropertiesParsingHelper.parseMatchTiles. `base_path` is the file's
// directory ("optifine/ctm/glass/").
std::optional<std::vector<TextureHandle>> parse_match_tiles(
    std::string_view value, const std::string& file_namespace, const std::string& base_path) {
    std::vector<TextureHandle> tiles;
    for (const std::string_view token : java_split(java_trim(value), " ")) {
        if (token.empty()) {
            continue;
        }
        const std::vector<std::string_view> parts = java_split2(token, ":");
        std::optional<std::string> name_space;
        std::string path(parts.size() > 1 ? parts[1] : parts[0]);
        if (parts.size() > 1) {
            name_space = std::string(parts[0]);
        }
        if (ends_with(path, ".png")) {
            path.resize(path.size() - 4);
        }
        if (!name_space) {
            if (starts_with(path, "assets/minecraft/")) {
                path = path.substr(17);
            } else if (starts_with(path, "./")) {
                path = base_path + path.substr(2);
            } else if (starts_with(path, "~/")) {
                path = "optifine/" + path.substr(2);
            } else if (starts_with(path, "/")) {
                path = "optifine/" + path.substr(1);
            }
        }
        if (starts_with(path, "textures/")) {
            path = path.substr(9);
        } else if (starts_with(path, "optifine/")) {
            path = std::string(kSpritePathStart) + path.substr(9);
            if (!name_space) {
                name_space = file_namespace;
            }
        } else if (path.find('/') == std::string::npos) {
            path = "block/" + path;
        }
        const std::string ns = name_space.value_or("minecraft");
        if (!valid_namespace(ns) || !valid_path(path)) {
            continue;
        }
        tiles.push_back(intern_texture(ns + ":" + path));
    }
    std::sort(tiles.begin(), tiles.end());
    tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
    return tiles;
}

// PropertiesParsingHelper.parseBlockStates, but for its registry checks:
// those need the block's states (CtmBlockDomains) and are made per state.
std::vector<CtmBlockToken> parse_match_blocks(std::string_view value) {
    std::vector<CtmBlockToken> tokens;
    for (const std::string_view raw : java_split(java_trim(value), " ")) {
        const std::string_view token = java_trim(raw);
        if (token.empty()) {
            continue;
        }
        const std::vector<std::string_view> parts = java_split(token, ":");
        if (parts.empty()) {
            continue;
        }
        std::string_view name_space = "minecraft";
        std::string_view path = parts[0];
        std::size_t start = 1;
        if (parts.size() > 1 && parts[1].find('=') == std::string_view::npos) {
            name_space = parts[0];
            path = parts[1];
            start = 2;
        }
        if (!valid_namespace(name_space) || !valid_path(path)) {
            continue;
        }
        CtmBlockToken parsed;
        parsed.block = std::string(name_space) + ":" + std::string(path);
        bool malformed = false;
        for (std::size_t j = start; j < parts.size() && !malformed; ++j) {
            if (parts[j].empty()) {
                continue;
            }
            const std::vector<std::string_view> property = java_split2(parts[j], "=");
            if (property.size() != 2) {
                malformed = true;
                break;
            }
            std::vector<std::string> values;
            for (const std::string_view v : java_split(property[1], ",")) {
                values.emplace_back(v);
            }
            if (values.empty()) {
                malformed = true;
                break;
            }
            parsed.properties.emplace_back(std::string(property[0]), std::move(values));
        }
        if (!malformed) {
            tokens.push_back(std::move(parsed));
        }
    }
    return tokens;
}

// BaseCtmProperties.parseTiles. `base_path` is the file's directory.
std::vector<CtmTile> parse_tiles(
    std::string_view value, const std::string& file_namespace, const std::string& base_path,
    const TileLookup& lookup) {
    std::vector<CtmTile> tiles;
    std::optional<std::string> sprite_base_path;
    if (starts_with(base_path, "textures/")) {
        sprite_base_path = base_path.substr(9);
    } else if (starts_with(base_path, "optifine/")) {
        sprite_base_path = std::string(kSpritePathStart) + base_path.substr(9);
    }
    const auto add = [&](const std::string& ns, const std::string& path) {
        CtmTile tile;
        if (lookup.exists(ns, path)) {
            tile.kind = CtmTile::Kind::Texture;
            tile.texture = intern_texture(ns + ":" + path);
        } else {
            ++*lookup.missing;
        }
        tiles.push_back(tile);
    };
    const auto add_missing = [&] { tiles.push_back(CtmTile{}); };
    for (const std::string_view token : java_split(java_trim(value), " ,")) {
        if (token.empty()) {
            continue;
        }
        if (ends_with(token, "<skip>") || ends_with(token, "<skip>.png")) {
            tiles.push_back(CtmTile{CtmTile::Kind::Skip, kNoTexture});
            continue;
        }
        if (ends_with(token, "<default>") || ends_with(token, "<default>.png")) {
            tiles.push_back(CtmTile{CtmTile::Kind::Default, kNoTexture});
            continue;
        }
        const std::vector<std::string_view> range = java_split2(token, "-");
        if (range.size() == 2) {
            const std::optional<std::int32_t> min = java_parse_int(range[0]);
            const std::optional<std::int32_t> max = java_parse_int(range[1]);
            if (min && max) {
                if (*min <= *max) {
                    for (std::int64_t tile = *min; tile <= *max; ++tile) {
                        if (sprite_base_path) {
                            const std::string path = *sprite_base_path + std::to_string(tile);
                            if (valid_path(path)) {
                                add(file_namespace, path);
                            }
                        } else {
                            add_missing();
                        }
                    }
                }
                continue;
            }
        }
        const std::vector<std::string_view> parts = java_split2(token, ":");
        std::optional<std::string> name_space;
        std::string path(parts.size() > 1 ? parts[1] : parts[0]);
        if (parts.size() > 1) {
            name_space = std::string(parts[0]);
        }
        if (ends_with(path, ".png")) {
            path.resize(path.size() - 4);
        }
        if (!name_space) {
            if (starts_with(path, "assets/minecraft/")) {
                path = path.substr(17);
            } else if (starts_with(path, "./")) {
                path = base_path + path.substr(2);
            } else if (starts_with(path, "~/")) {
                path = "optifine/" + path.substr(2);
            } else if (starts_with(path, "/")) {
                path = "optifine/" + path.substr(1);
            }
            if (!starts_with(path, "textures/") && !starts_with(path, "optifine/")) {
                path = base_path + path;
            }
            if (starts_with(path, "optifine/")) {
                name_space = file_namespace;
            }
        } else if (path.find('/') == std::string::npos) {
            path = "textures/block/" + path;
        } else if (!starts_with(path, "textures/") && !starts_with(path, "optifine/")) {
            path = "textures/" + path;
        }
        if (starts_with(path, "textures/")) {
            path = path.substr(9);
        } else if (starts_with(path, "optifine/")) {
            path = std::string(kSpritePathStart) + path.substr(9);
        } else {
            add_missing();
            continue;
        }
        const std::string ns = name_space.value_or("minecraft");
        if (!valid_namespace(ns) || !valid_path(path)) {
            continue;
        }
        add(ns, path);
    }
    return tiles;
}

// BaseCtmProperties.parseFaces: the faces mask, 0 when the file is invalid.
std::uint8_t parse_faces(std::string_view value) {
    std::uint8_t faces = 0;
    for (const std::string_view token : java_split(java_trim(value), " ,")) {
        if (token.empty()) {
            continue;
        }
        const std::string face = ascii_upper(token);
        if (face == "BOTTOM" || face == "DOWN") {
            faces |= 1u << 0;
        } else if (face == "TOP" || face == "UP") {
            faces |= 1u << 1;
        } else if (face == "SIDES") {
            faces |= 0x3Cu;
        } else if (face == "ALL") {
            return 0x3F;
        } else if (face == "NORTH") {
            faces |= 1u << 2;
        } else if (face == "SOUTH") {
            faces |= 1u << 3;
        } else if (face == "WEST") {
            faces |= 1u << 4;
        } else if (face == "EAST") {
            faces |= 1u << 5;
        }
    }
    return faces;
}

void add_range(std::vector<std::pair<std::int32_t, std::int32_t>>& heights, std::int32_t a, std::int32_t b) {
    heights.emplace_back(std::min(a, b), std::max(a, b));
}

// BaseCtmProperties.parseHeights; false when the file is invalid.
bool parse_heights(std::string_view value, std::vector<std::pair<std::int32_t, std::int32_t>>& heights) {
    constexpr std::int32_t kMin = std::numeric_limits<std::int32_t>::min();
    constexpr std::int32_t kMax = std::numeric_limits<std::int32_t>::max();
    for (const std::string_view token : java_split(java_trim(value), " ,")) {
        if (token.empty()) {
            continue;
        }
        const std::vector<std::string_view> parts = java_split2(token, "..");
        if (parts.size() == 2) {
            if (parts[1].empty()) {
                if (const auto min = java_parse_int(parts[0])) {
                    add_range(heights, *min, kMax);
                }
            } else if (parts[0].empty()) {
                if (const auto max = java_parse_int(parts[1])) {
                    add_range(heights, kMin, *max);
                }
            } else {
                const auto min = java_parse_int(parts[0]);
                const auto max = java_parse_int(parts[1]);
                if (min && max) {
                    add_range(heights, *min, *max);
                }
            }
            continue;
        }
        std::string legacy;
        for (const char c : token) {
            if (c != '(' && c != ')') {
                legacy += c;
            }
        }
        if (legacy.empty()) {
            continue;
        }
        const std::size_t separator = legacy.find('-', legacy[0] == '-' ? 1 : 0);
        if (separator == std::string::npos) {
            if (const auto height = java_parse_int(legacy)) {
                add_range(heights, *height, *height);
            }
        } else {
            const auto min = java_parse_int(std::string_view(legacy).substr(0, separator));
            const auto max = java_parse_int(std::string_view(legacy).substr(separator + 1));
            if (min && max) {
                add_range(heights, *min, *max);
            }
        }
    }
    return !heights.empty();
}

// BaseCtmProperties.parseLegacyHeights, read only without heights.
void parse_legacy_heights(const PropertiesFile& file, std::vector<std::pair<std::int32_t, std::int32_t>>& heights) {
    const auto min_text = file.get("minHeight");
    const auto max_text = file.get("maxHeight");
    std::optional<std::int32_t> min = min_text ? java_parse_int(java_trim(*min_text)) : std::nullopt;
    std::optional<std::int32_t> max = max_text ? java_parse_int(java_trim(*max_text)) : std::nullopt;
    if (min && max) {
        add_range(heights, *min, *max);
    } else if (min) {
        add_range(heights, *min, std::numeric_limits<std::int32_t>::max());
    } else if (max) {
        add_range(heights, std::numeric_limits<std::int32_t>::min(), *max);
    }
}

// RandomCtmProperties.parseWeights: a range a-b adds a, a+1, ..., b.
std::vector<std::uint32_t> parse_weights(std::string_view value) {
    std::vector<std::uint32_t> weights;
    for (const std::string_view token : java_split(java_trim(value), " ,")) {
        if (token.empty()) {
            continue;
        }
        const std::vector<std::string_view> parts = java_split2(token, "-");
        if (parts.size() == 2) {
            const auto min = java_parse_int(parts[0]);
            const auto max = java_parse_int(parts[1]);
            if (min && max && *min > 0 && *max > 0 && *max >= *min) {
                for (std::int64_t w = *min; w <= *max; ++w) {
                    weights.push_back(static_cast<std::uint32_t>(w));
                }
            }
        } else if (const auto weight = java_parse_int(parts[0]); weight && *weight > 0) {
            weights.push_back(static_cast<std::uint32_t>(*weight));
        }
    }
    return weights;
}

// A method's loader (ContinuityClient.onInitializeClient): its processor,
// whether it lays overlays, and whether it is Continuity's own, which does
// not read optifineOnly.
struct MethodInfo {
    bool known = false;
    CtmMethod method = CtmMethod::Unsupported;
    bool overlay = false;
    bool custom = false;
};

MethodInfo method_info(std::string_view method) {
    struct Entry {
        std::string_view name;
        CtmMethod method;
        bool overlay;
        bool custom;
    };
    static constexpr Entry kMethods[] = {
        {"ctm", CtmMethod::Ctm, false, false},
        {"glass", CtmMethod::Ctm, false, false},
        {"ctm_compact", CtmMethod::Compact, false, false},
        {"horizontal", CtmMethod::Horizontal, false, false},
        {"bookshelf", CtmMethod::Horizontal, false, false},
        {"vertical", CtmMethod::Vertical, false, false},
        {"horizontal+vertical", CtmMethod::HorizontalVertical, false, false},
        {"h+v", CtmMethod::HorizontalVertical, false, false},
        {"vertical+horizontal", CtmMethod::VerticalHorizontal, false, false},
        {"v+h", CtmMethod::VerticalHorizontal, false, false},
        {"top", CtmMethod::Top, false, false},
        {"random", CtmMethod::Random, false, false},
        {"repeat", CtmMethod::Repeat, false, false},
        {"fixed", CtmMethod::Fixed, false, false},
        {"overlay", CtmMethod::Overlay, true, false},
        {"overlay_ctm", CtmMethod::Ctm, true, false},
        {"overlay_random", CtmMethod::Random, true, false},
        {"overlay_repeat", CtmMethod::Repeat, true, false},
        {"overlay_fixed", CtmMethod::Fixed, true, false},
        {"overlay_horizontal", CtmMethod::Horizontal, true, true},
        {"overlay_vertical", CtmMethod::Vertical, true, true},
        {"overlay_horizontal+vertical", CtmMethod::HorizontalVertical, true, true},
        {"overlay_h+v", CtmMethod::HorizontalVertical, true, true},
        {"overlay_vertical+horizontal", CtmMethod::VerticalHorizontal, true, true},
        {"overlay_v+h", CtmMethod::VerticalHorizontal, true, true},
    };
    for (const Entry& entry : kMethods) {
        if (entry.name == method) {
            return MethodInfo{true, entry.method, entry.overlay, entry.custom};
        }
    }
    return MethodInfo{};
}

// PropertiesParsingHelper.parseOrientationMode; unknown values keep `orient`.
void parse_orient(const PropertiesFile& file, CtmOrient& orient) {
    if (const auto value = file.get("orient")) {
        const std::string mode = ascii_upper(java_trim(*value));
        if (mode == "NONE") orient = CtmOrient::None;
        if (mode == "STATE_AXIS") orient = CtmOrient::StateAxis;
        if (mode == "TEXTURE") orient = CtmOrient::Texture;
    }
}

// OverlayPropertiesSection.parseTintBlock: the block of "<block>",
// "<namespace>:<block>" or either with properties after another colon;
// empty when the value names no block.
std::string parse_tint_block(std::string_view value) {
    // String.split(":", 3): at most three parts, empty ones kept.
    std::vector<std::string_view> parts;
    std::string_view rest = java_trim(value);
    while (parts.size() < 2) {
        const std::size_t colon = rest.find(':');
        if (colon == std::string_view::npos) {
            break;
        }
        parts.push_back(rest.substr(0, colon));
        rest.remove_prefix(colon + 1);
    }
    parts.push_back(rest);
    const bool default_namespace = parts.size() == 1 || parts[1].find('=') != std::string_view::npos;
    const std::string_view name_space = default_namespace ? std::string_view("minecraft") : parts[0];
    const std::string_view block = default_namespace ? parts[0] : parts[1];
    if (!valid_namespace(name_space) || !valid_path(block)) {
        return {};
    }
    return std::string(name_space) + ":" + std::string(block);
}

enum class Parsed { Rule, Unsupported, Ignored };

// One properties file as ContinuityClient's loader takes it: the rule, or
// why it does not apply.
Parsed parse_rule(
    const PropertiesFile& file, const std::string& name_space, const std::string& path,
    const TileLookup& lookup, CtmRule& rule, bool& prioritized) {
    const std::string method(java_trim(file.get("method").value_or("ctm")));
    const MethodInfo info = method_info(method);
    if (!info.known) {
        return Parsed::Ignored;
    }
    if (!info.custom && name_space == "minecraft") {
        if (const auto only = file.get("optifineOnly"); only && java_parse_boolean(java_trim(*only))) {
            return Parsed::Ignored;
        }
    }
    rule.overlay = info.overlay;
    bool valid = true;
    bool unsupported = false;
    const std::size_t slash = path.rfind('/');
    const std::string base_path = slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
    std::string base_name = path.substr(slash == std::string::npos ? 0 : slash + 1);
    if (const std::size_t dot = base_name.rfind('.'); dot != std::string::npos) {
        base_name.resize(dot);
    }

    if (const auto value = file.get("matchTiles")) {
        rule.has_match_tiles = true;
        rule.match_tiles = *parse_match_tiles(*value, name_space, base_path);
        valid &= !rule.match_tiles.empty();
    }
    if (const auto value = file.get("matchBlocks")) {
        rule.has_match_blocks = true;
        rule.match_blocks = parse_match_blocks(*value);
        valid &= !rule.match_blocks.empty();
    } else if (starts_with(base_name, "block_")) {
        if (const auto id = parse_identifier(std::string_view(base_name).substr(6))) {
            rule.inferred_block = *id;
        }
    }
    if (!rule.has_match_tiles && !rule.has_match_blocks && rule.inferred_block.empty()) {
        valid = false;
    }
    if (const auto value = file.get("tiles")) {
        rule.tiles = parse_tiles(*value, name_space, base_path, lookup);
    } else {
        valid = false;
    }
    if (const auto value = file.get("faces")) {
        rule.faces = parse_faces(*value);
        valid &= rule.faces != 0;
    }
    if (const auto value = file.get("biomes")) {
        std::string_view biomes = java_trim(*value);
        if (biomes.empty()) {
            valid = false;
        } else {
            const bool negate = biomes.front() == '!';
            if (negate) {
                biomes.remove_prefix(1);
            }
            bool any = false;
            for (const std::string_view biome : java_split(biomes, " ")) {
                if (!biome.empty()) {
                    std::string lower(biome);
                    for (char& c : lower) {
                        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                    }
                    any |= parse_identifier(lower).has_value();
                }
            }
            if (any) {
                unsupported = true;
            } else if (!negate) {
                valid = false;
            }
        }
    }
    if (const auto value = file.get("heights")) {
        valid &= parse_heights(*value, rule.heights);
    } else {
        parse_legacy_heights(file, rule.heights);
    }
    if (file.get("name")) {
        unsupported = true;
    }
    if (const auto value = file.get("prioritize")) {
        prioritized = java_parse_boolean(java_trim(*value));
    } else {
        prioritized = rule.has_match_tiles;
    }
    if (const auto value = file.get("resourceCondition"); value && !java_trim(*value).empty()) {
        unsupported = true;
    }
    if (rule.overlay) {
        // OverlayPropertiesSection: a tint index below 0 or not a number,
        // or a tint block that is not an identifier, is none.
        if (const auto value = file.get("tintIndex")) {
            if (const auto index = java_parse_int(java_trim(*value)); index && *index >= 0) {
                rule.tint_index = *index;
            }
        }
        if (const auto value = file.get("tintBlock")) {
            rule.tint_block = parse_tint_block(*value);
        }
        // An overlay in the translucent layer blends over its face, which
        // the tracer does not draw (a translucent quad there is glass): only
        // the cutout layer, the default, applies.
        if (const auto value = file.get("layer"); value && ascii_upper(java_trim(*value)) == "TRANSLUCENT") {
            unsupported = true;
        }
    }
    // The connecting methods' connect (BasicConnectingCtmProperties): the
    // one given, else by block where blocks are matched, else by tile.
    const auto parse_connect = [&] {
        bool connect_known = false;
        if (const auto value = file.get("connect")) {
            const std::string connect = ascii_upper(java_trim(*value));
            connect_known = connect == "BLOCK" || connect == "TILE" || connect == "STATE";
            rule.connect = connect == "BLOCK" ? CtmConnect::Block
                : connect == "STATE"          ? CtmConnect::State
                                              : CtmConnect::Tile;
        }
        if (!connect_known) {
            if (rule.has_match_blocks || !rule.inferred_block.empty()) {
                rule.connect = CtmConnect::Block;
            } else if (rule.has_match_tiles) {
                rule.connect = CtmConnect::Tile;
            } else {
                valid = false;
            }
        }
    };
    // ConnectingCtmProperties.
    const auto parse_inner_seams = [&] {
        if (const auto value = file.get("innerSeams")) {
            rule.inner_seams = java_parse_boolean(java_trim(*value));
        }
    };
    // TileAmountValidator.AtLeast, then the factory's tile array: tiles
    // past the method's count are never shown.
    const auto at_least = [&](std::size_t count) {
        valid &= rule.tiles.size() >= count;
        if (valid) {
            rule.tiles.resize(count);
        }
    };

    rule.method = info.method;
    if (info.method == CtmMethod::Random) {
        if (const auto value = file.get("weights")) {
            rule.weights = parse_weights(*value);
        }
        if (const auto value = file.get("randomLoops")) {
            if (const auto loops = java_parse_int(java_trim(*value)); loops && *loops >= 0 && *loops <= 9) {
                rule.random_loops = *loops;
            }
        }
        if (const auto value = file.get("symmetry")) {
            const std::string symmetry = ascii_upper(java_trim(*value));
            if (symmetry == "NONE") rule.symmetry = CtmSymmetry::None;
            if (symmetry == "OPPOSITE") rule.symmetry = CtmSymmetry::Opposite;
            if (symmetry == "ALL") rule.symmetry = CtmSymmetry::All;
        }
        if (const auto value = file.get("linked")) {
            rule.linked = java_parse_boolean(java_trim(*value));
        }
        // Continuity has no tile count check here and divides by zero.
        valid &= !rule.tiles.empty();
        if (valid && !rule.weights.empty()) {
            // RandomIndexProvider.WeightedFactory.
            const std::size_t copied = std::min(rule.weights.size(), rule.tiles.size());
            std::uint64_t sum = 0;
            for (std::size_t i = 0; i < copied; ++i) {
                sum += rule.weights[i];
            }
            const std::uint32_t average = static_cast<std::uint32_t>(sum / copied);
            rule.weights.resize(rule.tiles.size(), average);
            rule.weight_sum = sum + static_cast<std::uint64_t>(average) * (rule.tiles.size() - copied);
            valid &= rule.weight_sum > 0 && rule.weight_sum <= 0x7FFFFFFFu;
        }
    } else if (info.method == CtmMethod::Repeat) {
        const auto dimension = [&](const char* key) {
            const auto value = file.get(key);
            const std::optional<std::int32_t> n = value ? java_parse_int(java_trim(*value)) : std::nullopt;
            return n && *n > 0 ? *n : 0;
        };
        rule.width = dimension("width");
        rule.height = dimension("height");
        valid &= rule.width > 0 && rule.height > 0;
        if (const auto value = file.get("symmetry")) {
            const std::string symmetry = ascii_upper(java_trim(*value));
            if (symmetry == "NONE") rule.symmetry = CtmSymmetry::None;
            if (symmetry == "OPPOSITE") rule.symmetry = CtmSymmetry::Opposite;
            if (symmetry == "ALL") rule.symmetry = CtmSymmetry::All;
        }
        parse_orient(file, rule.orient);
        valid &= static_cast<std::int64_t>(rule.tiles.size())
            == static_cast<std::int64_t>(rule.width) * rule.height;
    } else if (info.method == CtmMethod::Fixed) {
        valid &= rule.tiles.size() == 1;
    } else if (info.method == CtmMethod::Top) {
        // ConnectingCtmProperties: one tile.
        parse_connect();
        parse_inner_seams();
        valid &= rule.tiles.size() == 1;
    } else if (info.method == CtmMethod::Overlay) {
        // StandardOverlayCtmProperties: connect, then connectTiles and
        // connectBlocks, parsed as matchTiles and matchBlocks are; at least
        // 17 tiles.
        parse_connect();
        if (const auto value = file.get("connectTiles")) {
            rule.has_connect_tiles = true;
            rule.connect_tiles = *parse_match_tiles(*value, name_space, base_path);
        }
        if (const auto value = file.get("connectBlocks")) {
            rule.has_connect_blocks = true;
            rule.connect_blocks = parse_match_blocks(*value);
        }
        at_least(17);
    } else {
        // OrientedConnectingCtmProperties, oriented by the texture unless
        // orient says otherwise; OrientedConnectingOverlayCtmProperties,
        // the overlays', unoriented by default.
        rule.orient = rule.overlay ? CtmOrient::None : CtmOrient::Texture;
        parse_orient(file, rule.orient);
        parse_connect();
        parse_inner_seams();
        switch (info.method) {
            case CtmMethod::Horizontal:
            case CtmMethod::Vertical:
                valid &= rule.tiles.size() == 4;
                break;
            case CtmMethod::HorizontalVertical:
            case CtmMethod::VerticalHorizontal:
                valid &= rule.tiles.size() == 7;
                break;
            case CtmMethod::Ctm:
                at_least(47);
                break;
            case CtmMethod::Compact:
                // CompactConnectingCtmProperties.parseTileReplacements, then
                // CompactCtmQuadProcessor.Factory: ctm.<n> for n below 47,
                // naming a tile among all given, before the five are kept.
                valid &= rule.tiles.size() >= 5;
                if (valid) {
                    for (const auto& [key, unused] : file.entries()) {
                        if (!starts_with(key, "ctm.")) {
                            continue;
                        }
                        const std::optional<std::int32_t> index = java_parse_int(std::string_view(key).substr(4));
                        const std::optional<std::int32_t> tile =
                            java_parse_int(java_trim(file.get(key).value_or(std::string_view())));
                        if (!index || *index < 0 || *index >= 47 || !tile || *tile < 0
                            || static_cast<std::size_t>(*tile) >= rule.tiles.size()) {
                            continue;
                        }
                        CtmTile replacement = rule.tiles[static_cast<std::size_t>(*tile)];
                        if (replacement.kind != CtmTile::Kind::Texture) {
                            replacement = CtmTile{};
                        }
                        const auto slot = std::find_if(rule.replacements.begin(), rule.replacements.end(),
                            [&](const auto& entry) { return entry.first == *index; });
                        if (slot != rule.replacements.end()) {
                            slot->second = replacement;
                        } else {
                            rule.replacements.emplace_back(static_cast<std::uint8_t>(*index), replacement);
                        }
                    }
                    std::sort(rule.replacements.begin(), rule.replacements.end(),
                        [](const auto& a, const auto& b) { return a.first < b.first; });
                    rule.tiles.resize(5);
                }
                break;
            default:
                break;
        }
    }
    if (!valid) {
        return Parsed::Ignored;
    }
    if (unsupported) {
        rule.method = CtmMethod::Unsupported;
        return Parsed::Unsupported;
    }
    return Parsed::Rule;
}

// The face's direction ordinal (Direction: down, up, north, south, west,
// east, as CubeFace).
int ordinal(CubeFace face) {
    return static_cast<int>(face);
}

// Symmetry.apply.
int apply_symmetry(CtmSymmetry symmetry, int face) {
    if (symmetry == CtmSymmetry::Opposite) {
        // Up, south and east are the positive faces: odd ordinals.
        return (face & 1) != 0 ? face - 1 : face;
    }
    if (symmetry == CtmSymmetry::All) {
        return 0;
    }
    return face;
}

// BaseProcessingPredicate: an axis-rotated block's faces filter turns
// with it (x: Direction.getClockWise(Z); z: getCounterClockWise(X)).
int faces_filter_face(int face, std::uint8_t axis) {
    constexpr int kDown = 0, kUp = 1, kNorth = 2, kSouth = 3, kWest = 4, kEast = 5;
    if (axis == 0) {
        switch (face) {
            case kDown: return kWest;
            case kUp: return kEast;
            case kWest: return kUp;
            case kEast: return kDown;
            default: return face;
        }
    }
    if (axis == 2) {
        switch (face) {
            case kDown: return kNorth;
            case kUp: return kSouth;
            case kNorth: return kUp;
            case kSouth: return kDown;
            default: return face;
        }
    }
    return face;
}

// QuadUtil.getTextureOrientation, on the quad's own UVs: the sprite-local
// UVs are the atlas UVs scaled and shifted, which keeps the result.
int texture_orientation(const BakedQuad& quad, int face) {
    const auto& v = quad.vertices;
    const float tm00 = v[3].uv[0] - v[1].uv[0];
    const float tm01 = v[3].uv[1] - v[1].uv[1];
    const float tm10 = v[2].uv[0] - v[0].uv[0];
    const float tm11 = v[2].uv[1] - v[0].uv[1];
    const float determinant = tm00 * tm11 - tm10 * tm01;
    if (determinant == 0.0f) {
        return 0;
    }
    const float s = 1.0f / determinant;
    const float itm10 = -tm10 * s;
    const float itm11 = tm00 * s;
    int x_axis = 0;
    int x_sign = 1;
    int y_axis = 1;
    int y_sign = 1;
    switch (face) {
        case 0: x_axis = 0; x_sign = 1; y_axis = 2; y_sign = 1; break;
        case 1: x_axis = 0; x_sign = 1; y_axis = 2; y_sign = -1; break;
        case 2: x_axis = 0; x_sign = -1; y_axis = 1; y_sign = 1; break;
        case 3: x_axis = 0; x_sign = 1; y_axis = 1; y_sign = 1; break;
        case 4: x_axis = 2; x_sign = 1; y_axis = 1; y_sign = 1; break;
        case 5: x_axis = 2; x_sign = -1; y_axis = 1; y_sign = 1; break;
        default: return 0;
    }
    const float pm00 = v[3].position[x_axis] - v[1].position[x_axis];
    const float pm01 = v[3].position[y_axis] - v[1].position[y_axis];
    const float pm10 = v[2].position[x_axis] - v[0].position[x_axis];
    const float pm11 = v[2].position[y_axis] - v[0].position[y_axis];
    const float x = -(pm00 * itm10 + pm10 * itm11) * static_cast<float>(x_sign);
    const float y = -(pm01 * itm10 + pm11 * itm11) * static_cast<float>(y_sign);
    return (std::abs(y) >= std::abs(x) ? (y > 0.0f ? 0 : 2) : (x > 0.0f ? 3 : 1)) + (determinant < 0.0f ? 4 : 0);
}

// QuadUtil.isQuadUnitSquare: each corner of the quad lies on an edge of its
// light face's square, its two coordinates in the face's plane 0 or a full
// block (16 sixteenths), whatever its depth. A face's axis: y for down and
// up, z for north and south, x for west and east.
bool quad_unit_square(const BakedQuad& quad, int face) {
    static constexpr int kInPlane[6][2] = {{0, 2}, {0, 2}, {1, 0}, {1, 0}, {1, 2}, {1, 2}};
    const auto on_edge = [](float v) {
        return std::abs(v) < 16.0f * 1.0e-4f || std::abs(v - 16.0f) < 16.0f * 1.0e-4f;
    };
    for (const BakedVertex& vertex : quad.vertices) {
        if (!on_edge(vertex.position[kInPlane[face][0]]) || !on_edge(vertex.position[kInPlane[face][1]])) {
            return false;
        }
    }
    return true;
}

// OrientationMode.getOrientation for a rule.
int rule_orientation(const CtmRule& rule, const CtmStateRules& state, const BakedQuad& quad, int face) {
    if (rule.orient == CtmOrient::Texture) {
        return texture_orientation(quad, face);
    }
    if (rule.orient == CtmOrient::StateAxis && state.has_axis) {
        static constexpr int kAxisOrientations[3][6] = {
            {3, 3, 1, 3, 0, 2}, {0, 0, 0, 0, 0, 0}, {2, 0, 2, 0, 1, 3}};
        return kAxisOrientations[state.axis][face];
    }
    return 0;
}

// DirectionMaps: a face's neighbours left, down, right and up of it as its
// texture shows them unturned. Up is north on the top face, south on the
// bottom one and up on the sides; left is up turned about the face's axis,
// clockwise on the negative faces and anticlockwise on the positive ones.
constexpr int kDirectionOffsets[6][3] = {{0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {-1, 0, 0}, {1, 0, 0}};
constexpr int kFaceNeighbours[6][4] = {
    {4, 2, 5, 3},  // down: west, north, east, south
    {4, 3, 5, 2},  // up: west, south, east, north
    {5, 0, 4, 1},  // north: east, down, west, up
    {4, 0, 5, 1},  // south: west, down, east, up
    {2, 0, 3, 1},  // west: north, down, south, up
    {3, 0, 2, 1},  // east: south, down, north, up
};

// The direction in `slot` (0 left, 1 down, 2 right, 3 up) of the map for an
// orientation: 0-3 turn the four by that many places, 4-7 turn them by
// orientation - 4 and swap left and right.
int map_direction(int face, int orientation, int slot) {
    const int picked = orientation >= 4 && (slot & 1) == 0 ? 2 - slot : slot;
    return kFaceNeighbours[face][(picked + (orientation & 3)) & 3];
}

using Offset = std::array<std::int32_t, 3>;

// The offset one step from the block toward `direction`, or from `from`.
Offset step_toward(int direction) {
    return {kDirectionOffsets[direction][0], kDirectionOffsets[direction][1], kDirectionOffsets[direction][2]};
}

Offset step_toward(Offset from, int direction) {
    for (int axis = 0; axis < 3; ++axis) {
        from[static_cast<std::size_t>(axis)] += kDirectionOffsets[direction][axis];
    }
    return from;
}

// The block at `offset` from the quad's: air where the mesher has no view.
CtmNeighbour neighbour_at(const CtmQuadPlace& place, const Offset& offset) {
    CtmNeighbour neighbour;
    if (place.neighbour != nullptr) {
        place.neighbour(place.context, offset.data(), neighbour);
    }
    return neighbour;
}

// Whether SpriteCalculator.getSprites(state, face) holds any of `sprites`.
bool neighbour_shows(const CtmQuadPlace& place, const CtmNeighbour& neighbour, int face,
    const TextureHandle* sprites, std::size_t count) {
    return neighbour.seen && place.shows != nullptr && count != 0
        && place.shows(place.context, neighbour, face, sprites, count);
}

// BasicConnectingCtmProperties.ConnectionType.shouldConnect: the same
// block; the same state; or the same state, or one showing the quad's
// texture on the face.
bool connection(const CtmQuadPlace& place, CtmConnect connect, const CtmNeighbour& other, int face,
    TextureHandle sprite) {
    if (!other.seen) {
        return false;
    }
    switch (connect) {
        case CtmConnect::Block:
            return other.block != nullptr && place.block != nullptr && *other.block == *place.block;
        case CtmConnect::State:
            return other.state == place.state;
        case CtmConnect::Tile:
            return other.state == place.state || neighbour_shows(place, other, face, &sprite, 1);
    }
    return false;
}

// ConnectionPredicate.shouldConnect, with innerSeams: the block at `offset`
// connects unless, with inner seams, the block in front of it connects too.
bool should_connect(const CtmQuadPlace& place, const CtmRule& rule, const Offset& offset, int face,
    TextureHandle sprite) {
    if (!connection(place, rule.connect, neighbour_at(place, offset), face, sprite)) {
        return false;
    }
    if (!rule.inner_seams) {
        return true;
    }
    return !connection(place, rule.connect, neighbour_at(place, step_toward(offset, face)), face, sprite);
}

// CtmSpriteProvider.getConnections: bit 2i, the neighbour toward
// directions[i]; bit 2i + 1, the one past it and directions[i + 1], asked
// only where both connect.
int ctm_connections(const CtmQuadPlace& place, const CtmRule& rule, const int directions[4], int face,
    TextureHandle sprite) {
    int connections = 0;
    for (int i = 0; i < 4; ++i) {
        if (should_connect(place, rule, step_toward(directions[i]), face, sprite)) {
            connections |= 1 << (i * 2);
        }
    }
    for (int i = 0; i < 4; ++i) {
        const int next = (i + 1) % 4;
        if (((connections >> (i * 2)) & 1) != 0 && ((connections >> (next * 2)) & 1) != 0
            && should_connect(place, rule, step_toward(step_toward(directions[i]), directions[next]), face, sprite)) {
            connections |= 1 << (i * 2 + 1);
        }
    }
    return connections;
}

// CtmSpriteProvider.SPRITE_INDEX_MAP: the tile by connections, whose bits
// lie around the face as
// 128 64  32
// 1   *   16
// 2   4   8
constexpr std::uint8_t kCtmTileByConnections[256] = {
    0, 3, 0, 3, 12, 5, 12, 15, 0, 3, 0, 3, 12, 5, 12, 15,
    1, 2, 1, 2, 4, 7, 4, 29, 1, 2, 1, 2, 13, 31, 13, 14,
    0, 3, 0, 3, 12, 5, 12, 15, 0, 3, 0, 3, 12, 5, 12, 15,
    1, 2, 1, 2, 4, 7, 4, 29, 1, 2, 1, 2, 13, 31, 13, 14,
    36, 17, 36, 17, 24, 19, 24, 43, 36, 17, 36, 17, 24, 19, 24, 43,
    16, 18, 16, 18, 6, 46, 6, 21, 16, 18, 16, 18, 28, 9, 28, 22,
    36, 17, 36, 17, 24, 19, 24, 43, 36, 17, 36, 17, 24, 19, 24, 43,
    37, 40, 37, 40, 30, 8, 30, 34, 37, 40, 37, 40, 25, 23, 25, 45,
    0, 3, 0, 3, 12, 5, 12, 15, 0, 3, 0, 3, 12, 5, 12, 15,
    1, 2, 1, 2, 4, 7, 4, 29, 1, 2, 1, 2, 13, 31, 13, 14,
    0, 3, 0, 3, 12, 5, 12, 15, 0, 3, 0, 3, 12, 5, 12, 15,
    1, 2, 1, 2, 4, 7, 4, 29, 1, 2, 1, 2, 13, 31, 13, 14,
    36, 39, 36, 39, 24, 41, 24, 27, 36, 39, 36, 39, 24, 41, 24, 27,
    16, 42, 16, 42, 6, 20, 6, 10, 16, 42, 16, 42, 28, 35, 28, 44,
    36, 39, 36, 39, 24, 41, 24, 27, 36, 39, 36, 39, 24, 41, 24, 27,
    37, 38, 37, 38, 30, 11, 30, 32, 37, 38, 37, 38, 25, 33, 25, 26,
};

// Horizontal/VerticalSpriteProvider.SPRITE_INDEX_MAP: with neighbours on
// both sides the middle tile (1), with only the second the first end (0),
// with only the first the second end (2), alone tile 3.
constexpr std::uint8_t kLineTileByConnections[4] = {3, 2, 0, 1};

// HorizontalVerticalSpriteProvider.SECONDARY_SPRITE_INDEX_MAP, its bits
// 32  16  8
//     *
// 1   2   4
constexpr std::uint8_t kHorizontalVerticalSecondary[64] = {
    3, 3, 6, 3, 3, 3, 3, 3, 3, 3, 6, 3, 3, 3, 3, 3,
    4, 4, 5, 4, 4, 4, 4, 4, 3, 3, 6, 3, 3, 3, 3, 3,
    3, 3, 6, 3, 3, 3, 3, 3, 3, 3, 6, 3, 3, 3, 3, 3,
    3, 3, 6, 3, 3, 3, 3, 3, 3, 3, 6, 3, 3, 3, 3, 3,
};

// VerticalHorizontalSpriteProvider.SECONDARY_SPRITE_INDEX_MAP, its bits
// 32     16
// 1   *   8
// 2       4
constexpr std::uint8_t kVerticalHorizontalSecondary[64] = {
    3, 6, 3, 3, 3, 6, 3, 3, 4, 5, 4, 4, 3, 6, 3, 3,
    3, 6, 3, 3, 3, 6, 3, 3, 3, 6, 3, 3, 3, 6, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
};

// The tile a connecting sprite provider picks (Horizontal, Vertical,
// HorizontalVertical, VerticalHorizontal and CtmSpriteProvider).
std::size_t connected_tile(const CtmRule& rule, const CtmQuadPlace& place, const int directions[4], int face,
    TextureHandle sprite) {
    const auto connects = [&](const Offset& offset) { return should_connect(place, rule, offset, face, sprite); };
    // The line along directions 0 and 2 (horizontal) or 1 and 3 (vertical).
    const auto line = [&](int first) {
        int connections = 0;
        for (int i = 0; i < 2; ++i) {
            if (connects(step_toward(directions[first + 2 * i]))) {
                connections |= 1 << i;
            }
        }
        return connections;
    };
    switch (rule.method) {
        case CtmMethod::Horizontal:
            return kLineTileByConnections[line(0)];
        case CtmMethod::Vertical:
            return kLineTileByConnections[line(1)];
        case CtmMethod::HorizontalVertical: {
            if (const int connections = line(0); connections != 0) {
                return kLineTileByConnections[connections];
            }
            int secondary = 0;
            for (int i = 0; i < 2; ++i) {
                const Offset toward = step_toward(directions[i * 2 + 1]);
                if (connects(toward)) {
                    secondary |= 1 << (i * 3 + 1);
                    for (int j = 0; j < 2; ++j) {
                        if (connects(step_toward(toward, directions[((i + j) % 2) * 2]))) {
                            secondary |= 1 << (i * 3 + j * 2);
                        }
                    }
                }
            }
            return kHorizontalVerticalSecondary[secondary];
        }
        case CtmMethod::VerticalHorizontal: {
            if (const int connections = line(1); connections != 0) {
                return kLineTileByConnections[connections];
            }
            int secondary = 0;
            for (int i = 0; i < 2; ++i) {
                const Offset toward = step_toward(directions[i * 2]);
                if (connects(toward)) {
                    secondary |= 1 << (i * 3);
                    for (int j = 0; j < 2; ++j) {
                        if (connects(step_toward(toward, directions[((i + j) % 2) * 2 + 1]))) {
                            secondary |= 1 << ((i * 3 + j * 2 + 5) % 6);
                        }
                    }
                }
            }
            return kVerticalHorizontalSecondary[secondary];
        }
        default:
            return kCtmTileByConnections[ctm_connections(place, rule, directions, face, sprite)];
    }
}

// What a quad processor tells CtmBlockStateModel's passes
// (QuadProcessor.ProcessingResult).
enum class Step { NextProcessor, NextPass, Stop, Discard };

// SimpleQuadProcessor.process: <default> stops, a tile no pack has (or
// <skip>) passes to the next rule, any other becomes the quad's texture.
Step take_tile(const CtmTile& tile, CtmApplied& applied) {
    if (tile.kind == CtmTile::Kind::Default) {
        return Step::Stop;
    }
    if (tile.kind == CtmTile::Kind::Skip) {
        return Step::NextProcessor;
    }
    applied.texture = tile.texture;
    return Step::NextPass;
}

// CompactCtmQuadProcessor.QUADRANT_INDEX_MAPS: the quadrant each corner
// lies in, by orientation.
constexpr int kQuadrantByCorner[8][4] = {
    {0, 1, 2, 3}, {3, 0, 1, 2}, {2, 3, 0, 1}, {1, 2, 3, 0},
    {3, 2, 1, 0}, {0, 3, 2, 1}, {1, 0, 3, 2}, {2, 1, 0, 3},
};

// CompactCtmQuadProcessor.getSpriteIndex: a quadrant's tile, 0 unconnected,
// 1 connected all round, 2 up and down, 3 left and right, 4 connected but
// for the corner.
int compact_tile(int quadrant, int connections) {
    const int side = quadrant;
    const int other = (quadrant + 3) % 4;
    const bool connected = ((connections >> (side * 2)) & 1) != 0;
    const bool other_connected = ((connections >> (other * 2)) & 1) != 0;
    if (connected && other_connected) {
        return ((connections >> (other * 2 + 1)) & 1) != 0 ? 1 : 4;
    }
    if (connected) {
        return 3 - quadrant % 2;
    }
    if (other_connected) {
        return 2 + quadrant % 2;
    }
    return 0;
}

// Math.signum, as an int.
int signum(float value) {
    return value > 0.0f ? 1 : (value < 0.0f ? -1 : 0);
}

// CompactCtmQuadProcessor.shouldSplitUV: one side 1, the other -1.
bool splits(int a, int b) {
    return (a ^ b) == -2;
}

// Mth.inverseLerp and Mth.lerp.
float inverse_lerp(float value, float start, float end) {
    return (value - start) / (end - start);
}

float lerp(float delta, float start, float end) {
    return start + delta * (end - start);
}

// CompactCtmQuadProcessor.Vertex.setLerped, of what a BakedVertex holds.
BakedVertex lerp_vertex(float delta, const BakedVertex& a, const BakedVertex& b) {
    BakedVertex vertex{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        vertex.position[axis] = lerp(delta, a.position[axis], b.position[axis]);
    }
    vertex.uv[0] = lerp(delta, a.uv[0], b.uv[0]);
    vertex.uv[1] = lerp(delta, a.uv[1], b.uv[1]);
    return vertex;
}

// CompactCtmQuadProcessor.processQuadInner: the quadrants' five tiles from
// the full method's connections, the quad cut where its quadrants' tiles
// differ. Its UVs, sprite-local, are centred on the sprite's middle.
Step apply_compact(const CtmRule& rule, const CtmStateRules& state, const BakedQuad& quad, const CtmQuadPlace& place,
    int face, CtmApplied& applied) {
    const TextureHandle sprite = applied.texture;
    const int orientation = rule_orientation(rule, state, quad, face);
    int directions[4];
    for (int slot = 0; slot < 4; ++slot) {
        directions[slot] = map_direction(face, orientation, slot);
    }
    const int connections = ctm_connections(place, rule, directions, face, sprite);
    if (!rule.replacements.empty()) {
        const int full = kCtmTileByConnections[connections];
        const auto replacement = std::find_if(rule.replacements.begin(), rule.replacements.end(),
            [&](const auto& entry) { return entry.first == full; });
        if (replacement != rule.replacements.end()) {
            if (replacement->second.kind == CtmTile::Kind::Texture) {
                applied.texture = replacement->second.texture;
            }
            return Step::NextPass;
        }
    }
    // tryInterpolate: a tile no pack has leaves the texture.
    const auto tile_texture = [&](int tile) {
        const CtmTile& chosen = rule.tiles[static_cast<std::size_t>(tile)];
        return chosen.kind == CtmTile::Kind::Texture ? chosen.texture : sprite;
    };
    const auto& v = quad.vertices;
    float un[4];
    float vn[4];
    int us[4];
    int vs[4];
    for (std::size_t k = 0; k < 4; ++k) {
        un[k] = v[k].uv[0] - 0.5f;
        vn[k] = v[k].uv[1] - 0.5f;
        us[k] = signum(un[k]);
        vs[k] = signum(vn[k]);
    }
    const bool u01 = splits(us[0], us[1]);
    const bool v01 = splits(vs[0], vs[1]);
    const bool u12 = splits(us[1], us[2]);
    const bool v12 = splits(vs[1], vs[2]);
    const bool u23 = splits(us[2], us[3]);
    const bool v23 = splits(vs[2], vs[3]);
    const bool u30 = splits(us[3], us[0]);
    const bool v30 = splits(vs[3], vs[0]);
    // Not across u and v at once, nor across either twice in a row.
    if ((u01 && v01) || (u12 && v12) || (u23 && v23) || (u30 && v30)) {
        return Step::NextProcessor;
    }
    if ((u01 && u12) || (u12 && u23) || (u23 && u30) || (u30 && u01)) {
        return Step::NextProcessor;
    }
    if ((v01 && v12) || (v12 && v23) || (v23 && v30) || (v30 && v01)) {
        return Step::NextProcessor;
    }
    const bool u_split = (u01 && u23) || (u12 && u30);
    const bool v_split = (v01 && v23) || (v12 && v30);
    const int u_sum = us[0] + us[1] + us[2] + us[3];
    const int v_sum = vs[0] + vs[1] + vs[2] + vs[3];

    // VertexContainer: the edges' cut points 01, 12, 23, 30 and the middle.
    std::array<BakedVertex, 4> cut{};
    BakedVertex middle{};
    const auto cut_edge = [&](int edge, float delta) {
        cut[static_cast<std::size_t>(edge)] =
            lerp_vertex(delta, v[static_cast<std::size_t>(edge)], v[static_cast<std::size_t>((edge + 1) % 4)]);
    };
    const auto emit = [&](const std::array<BakedVertex, 4>& vertices, int tile) {
        BakedQuad piece = quad;
        piece.vertices = vertices;
        piece.texture = tile_texture(tile);
        applied.pieces.push_back(piece);
    };
    // splitHalf: the half on corner id's side of the cut through edges
    // id + 1 and id + 3.
    const auto half = [&](int id, int tile) {
        std::array<BakedVertex, 4> vertices = v;
        vertices[static_cast<std::size_t>((id + 2) % 4)] = cut[static_cast<std::size_t>((id + 1) % 4)];
        vertices[static_cast<std::size_t>((id + 3) % 4)] = cut[static_cast<std::size_t>((id + 3) % 4)];
        emit(vertices, tile);
    };
    // splitQuadrant: the quarter at corner id.
    const auto quarter = [&](int id, int tile) {
        std::array<BakedVertex, 4> vertices = v;
        vertices[static_cast<std::size_t>((id + 1) % 4)] = cut[static_cast<std::size_t>(id)];
        vertices[static_cast<std::size_t>((id + 2) % 4)] = middle;
        vertices[static_cast<std::size_t>((id + 3) % 4)] = cut[static_cast<std::size_t>((id + 3) % 4)];
        emit(vertices, tile);
    };
    // Where u (or v) crosses the middle along an edge from corner a to b.
    const auto across = [](const float* n, int a, int b) { return inverse_lerp(0.0f, n[a], n[b]); };

    if (u_split && v_split) {
        const int* quadrants = kQuadrantByCorner[orientation];
        const int s0 = compact_tile(quadrants[0], connections);
        const int s1 = compact_tile(quadrants[1], connections);
        const int s2 = compact_tile(quadrants[2], connections);
        const int s3 = compact_tile(quadrants[3], connections);
        bool split01 = s0 != s1;
        bool split12 = s1 != s2;
        bool split23 = s2 != s3;
        bool split30 = s3 != s0;
        if (!(split01 || split12 || split23 || split30)) {
            applied.texture = tile_texture(s0);
            return Step::Stop;
        }
        // Edges 01 and 23 cross u where u01 does, else v; 12 and 30 the
        // other.
        const float* along01 = u01 ? un : vn;
        const float* along12 = u01 ? vn : un;
        if (split01 && split12 && split23 && split30) {
            const float d01 = across(along01, 0, 1);
            const float d23 = across(along01, 2, 3);
            cut_edge(0, d01);
            cut_edge(1, across(along12, 1, 2));
            cut_edge(2, d23);
            cut_edge(3, across(along12, 3, 0));
            middle = lerp_vertex(
                inverse_lerp(0.0f, lerp(d01, along12[0], along12[1]), lerp(d23, along12[2], along12[3])), cut[0], cut[2]);
            quarter(0, s0);
            quarter(1, s1);
            quarter(2, s2);
            quarter(3, s3);
            return Step::Discard;
        }
        if (!(split01 || split12)) {
            split12 = true;
        } else if (!(split12 || split23)) {
            split23 = true;
        } else if (!(split23 || split30)) {
            split30 = true;
        } else if (!(split30 || split01)) {
            split01 = true;
        }
        const int count = (split01 ? 1 : 0) + (split12 ? 1 : 0) + (split23 ? 1 : 0) + (split30 ? 1 : 0);
        if (count == 2) {
            if (split01) {
                cut_edge(0, across(along01, 0, 1));
                cut_edge(2, across(along01, 2, 3));
                half(1, s1);
                half(3, s3);
            } else {
                cut_edge(1, across(along12, 1, 2));
                cut_edge(3, across(along12, 3, 0));
                half(0, s0);
                half(2, s2);
            }
            return Step::Discard;
        }
        if (!split01) {
            const float d12 = across(along12, 1, 2);
            const float d30 = across(along12, 3, 0);
            cut_edge(2, across(along01, 2, 3));
            cut_edge(1, d12);
            cut_edge(3, d30);
            middle = lerp_vertex(
                inverse_lerp(0.0f, lerp(d12, along01[1], along01[2]), lerp(d30, along01[3], along01[0])), cut[1], cut[3]);
            half(0, s0);
            quarter(2, s2);
            quarter(3, s3);
        } else if (!split12) {
            const float d01 = across(along01, 0, 1);
            const float d23 = across(along01, 2, 3);
            cut_edge(0, d01);
            cut_edge(2, d23);
            cut_edge(3, across(along12, 3, 0));
            middle = lerp_vertex(
                inverse_lerp(0.0f, lerp(d01, along12[0], along12[1]), lerp(d23, along12[2], along12[3])), cut[0], cut[2]);
            quarter(0, s0);
            half(1, s1);
            quarter(3, s3);
        } else if (!split23) {
            const float d12 = across(along12, 1, 2);
            const float d30 = across(along12, 3, 0);
            cut_edge(0, across(along01, 0, 1));
            cut_edge(1, d12);
            cut_edge(3, d30);
            middle = lerp_vertex(
                inverse_lerp(0.0f, lerp(d12, along01[1], along01[2]), lerp(d30, along01[3], along01[0])), cut[1], cut[3]);
            quarter(0, s0);
            quarter(1, s1);
            half(2, s2);
        } else {
            const float d01 = across(along01, 0, 1);
            const float d23 = across(along01, 2, 3);
            cut_edge(0, d01);
            cut_edge(1, across(along12, 1, 2));
            cut_edge(2, d23);
            middle = lerp_vertex(
                inverse_lerp(0.0f, lerp(d01, along12[0], along12[1]), lerp(d23, along12[2], along12[3])), cut[0], cut[2]);
            half(3, s3);
            quarter(1, s1);
            quarter(2, s2);
        }
        return Step::Discard;
    }
    if (u_split || v_split) {
        int a = 0;
        int b = 0;
        bool swap = false;
        if (u_split) {
            swap = orientation == 2 || orientation == 3 || orientation == 4 || orientation == 5;
            a = compact_tile(v_sum <= 0 ? 0 : 1, connections);
            b = compact_tile(v_sum <= 0 ? 3 : 2, connections);
        } else {
            swap = orientation == 1 || orientation == 2 || orientation == 5 || orientation == 6;
            a = compact_tile(u_sum <= 0 ? 1 : 2, connections);
            b = compact_tile(u_sum <= 0 ? 0 : 3, connections);
        }
        if (a == b) {
            applied.texture = tile_texture(a);
            return Step::Stop;
        }
        if (swap) {
            std::swap(a, b);
        }
        const float* along = u_split ? un : vn;
        if (u_split ? u01 : v01) {
            cut_edge(0, across(along, 0, 1));
            cut_edge(2, across(along, 2, 3));
            half(1, a);
            half(3, b);
        } else {
            cut_edge(1, across(along, 1, 2));
            cut_edge(3, across(along, 3, 0));
            half(0, a);
            half(2, b);
        }
        return Step::Discard;
    }
    const int quadrant = u_sum <= 0 ? (v_sum <= 0 ? 0 : 1) : (v_sum <= 0 ? 3 : 2);
    applied.texture = tile_texture(compact_tile(quadrant, connections));
    return Step::Stop;
}

// StandardOverlayQuadProcessor.getSprites: the tiles the neighbours beside
// the face lay over it, in the order Continuity emits them.
void standard_overlay(const CtmRule& rule, std::uint32_t index, const CtmQuadPlace& place, int face,
    TextureHandle sprite, std::vector<TextureHandle>& tiles) {
    const auto has = [index](const std::vector<std::uint32_t>& rules) {
        return std::binary_search(rules.begin(), rules.end(), index);
    };
    // appliesOverlay: a full block, of connectBlocks, showing one of
    // connectTiles on the face, that does not connect to the quad.
    const auto applies = [&](const CtmNeighbour& other) {
        if (!other.seen || !other.full_collision) {
            return false;
        }
        if (rule.has_connect_blocks && (other.matches == nullptr || !has(other.matches->connect_blocks))) {
            return false;
        }
        if (rule.has_connect_tiles
            && !neighbour_shows(place, other, face, rule.connect_tiles.data(), rule.connect_tiles.size())) {
            return false;
        }
        return !connection(place, rule.connect, other, face, sprite);
    };
    // hasSameOverlay: of matchBlocks and showing one of matchTiles; none
    // where the block in front of it is solid.
    const auto same = [&](const std::optional<CtmNeighbour>& other) {
        if (!other.has_value()) {
            return false;
        }
        if ((rule.has_match_blocks || !rule.inferred_block.empty())
            && (other->matches == nullptr || !has(other->matches->match_blocks))) {
            return false;
        }
        return !rule.has_match_tiles
            || neighbour_shows(place, *other, face, rule.match_tiles.data(), rule.match_tiles.size());
    };
    // appliesOverlayCorner: the block diagonal to the face lays its overlay
    // where the block in front of it is not solid.
    const auto corner = [&](int first, int second) {
        const Offset offset = step_toward(step_toward(first), second);
        return applies(neighbour_at(place, offset)) && !neighbour_at(place, step_toward(offset, face)).solid_render;
    };
    const auto add = [&](int tile) {
        const CtmTile& chosen = rule.tiles[static_cast<std::size_t>(tile)];
        if (chosen.kind == CtmTile::Kind::Texture) {
            tiles.push_back(chosen.texture);
        }
    };
    int d[4];
    for (int slot = 0; slot < 4; ++slot) {
        d[slot] = map_direction(face, 0, slot);
    }
    // Bit i: the neighbour toward d[i] (left, down, right, up) lays it.
    std::optional<CtmNeighbour> beside[4];
    int applications = 0;
    for (int i = 0; i < 4; ++i) {
        if (!neighbour_at(place, step_toward(step_toward(d[i]), face)).solid_render) {
            beside[i] = neighbour_at(place, step_toward(d[i]));
            if (applies(*beside[i])) {
                applications |= 1 << i;
            }
        }
    }
    // fromTwoSidesAdj and fromOneSide.
    const auto two_sides = [&](int a, int b, int tile, int corner_tile) {
        add(tile);
        if ((same(beside[a]) || same(beside[b])) && corner(d[a], d[b])) {
            add(corner_tile);
        }
    };
    const auto one_side = [&](int a, int b, int c, int tile, int corner_ab, int corner_bc) {
        bool ab = true;
        bool bc = true;
        if (!same(beside[b])) {
            ab = same(beside[a]);
            bc = same(beside[c]);
        }
        add(tile);
        if (ab && corner(d[a], d[b])) {
            add(corner_ab);
        }
        if (bc && corner(d[b], d[c])) {
            add(corner_bc);
        }
    };
    switch (applications) {
        case 0b1111: add(8); break;
        case 0b0111: add(5); break;
        case 0b1011: add(6); break;
        case 0b1101: add(13); break;
        case 0b1110: add(12); break;
        case 0b0101: add(9); add(7); break;
        case 0b1010: add(1); add(15); break;
        case 0b0011: two_sides(2, 3, 4, 14); break;
        case 0b0110: two_sides(3, 0, 3, 16); break;
        case 0b1100: two_sides(0, 1, 10, 2); break;
        case 0b1001: two_sides(1, 2, 11, 0); break;
        case 0b0001: one_side(1, 2, 3, 9, 0, 14); break;
        case 0b0010: one_side(2, 3, 0, 1, 14, 16); break;
        case 0b0100: one_side(3, 0, 1, 7, 16, 2); break;
        case 0b1000: one_side(0, 1, 2, 15, 2, 0); break;
        default: {
            const bool s0 = same(beside[0]);
            const bool s1 = same(beside[1]);
            const bool s2 = same(beside[2]);
            const bool s3 = same(beside[3]);
            const bool c01 = (s0 || s1) && corner(d[0], d[1]);
            const bool c12 = (s1 || s2) && corner(d[1], d[2]);
            const bool c23 = (s2 || s3) && corner(d[2], d[3]);
            const bool c30 = (s3 || s0) && corner(d[3], d[0]);
            if (c01) add(2);
            if (c12) add(0);
            if (c23) add(14);
            if (c30) add(16);
            break;
        }
    }
}

// PropertiesParsingHelper.parseBlockStates' predicate, made for one state:
// whether the tokens take a state of `block` with `properties`. A token
// naming a property or value its block lacks is dropped, as Continuity drops
// it; a token without properties takes every state of its block.
bool block_tokens_take(const std::vector<CtmBlockToken>& tokens, const std::string& block,
    const std::map<std::string, std::string>& properties, const CtmBlockDomains& domains) {
    bool unconditional = false;
    bool any = false;
    std::map<std::string, std::unordered_set<std::string>> allowed;
    for (const CtmBlockToken& token : tokens) {
        if (token.block != block) {
            continue;
        }
        // Property.getValue: an enum or boolean by its exact name, an
        // integer as Integer.parseInt reads it.
        const auto value_of = [&](const std::string& name, const std::string& value) -> std::optional<std::string> {
            if (domains.has_value(block, name, value)) {
                return value;
            }
            if (const std::optional<std::int32_t> number = java_parse_int(value)) {
                const std::string canonical = std::to_string(*number);
                if (domains.has_value(block, name, canonical) && domains.integer_property(block, name)) {
                    return canonical;
                }
            }
            return std::nullopt;
        };
        bool token_valid = true;
        std::vector<std::pair<const std::string*, std::string>> parsed;
        for (const auto& [name, values] : token.properties) {
            if (!domains.has_property(block, name)) {
                token_valid = false;
                break;
            }
            for (const std::string& value : values) {
                const std::optional<std::string> canonical = value_of(name, value);
                if (!canonical) {
                    token_valid = false;
                    break;
                }
                parsed.emplace_back(&name, *canonical);
            }
            if (!token_valid) {
                break;
            }
        }
        if (!token_valid) {
            continue;
        }
        any = true;
        if (token.properties.empty()) {
            unconditional = true;
        }
        for (const auto& [name, value] : parsed) {
            allowed[*name].insert(value);
        }
    }
    if (!any || unconditional) {
        return any;
    }
    for (const auto& [name, values] : allowed) {
        const auto value = properties.find(name);
        if (value != properties.end() && !values.contains(value->second)) {
            return false;
        }
    }
    return true;
}

// Whether the rule's block filter takes a state: its matchBlocks, else a
// block_<id> file's block where the registry has it
// (BaseCtmProperties.detectMatches); true where it has none.
bool match_blocks_take(const CtmRule& rule, const std::string& block,
    const std::map<std::string, std::string>& properties, const CtmBlockDomains& domains) {
    if (rule.has_match_blocks) {
        return block_tokens_take(rule.match_blocks, block, properties, domains);
    }
    if (!rule.inferred_block.empty() && domains.has_block(rule.inferred_block)) {
        return rule.inferred_block == block;
    }
    return true;
}

std::int32_t floor_mod(std::int64_t a, std::int32_t b) {
    std::int64_t r = a % b;
    return static_cast<std::int32_t>(r < 0 ? r + b : r);
}

std::uint64_t mix64(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

std::int32_t mix32(std::uint64_t z) {
    z = (z ^ (z >> 33)) * 0x62A9D9ED799705F5ull;
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(((z ^ (z >> 28)) * 0xCB24D0A5C88C35B3ull) >> 32));
}

// Mth.getSeed(x, y, z), with Java's wrapping int and long arithmetic.
std::int64_t minecraft_seed(std::int32_t x, std::int32_t y, std::int32_t z) {
    const std::int32_t xm = static_cast<std::int32_t>(static_cast<std::uint32_t>(x) * 3129871u);
    const std::uint64_t zm = static_cast<std::uint64_t>(static_cast<std::int64_t>(z)) * 116129781ull;
    const std::uint64_t l = static_cast<std::uint64_t>(static_cast<std::int64_t>(xm)) ^ zm
        ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(y));
    const std::uint64_t mixed = l * l * 42317861ull + l * 11ull;
    return static_cast<std::int64_t>(mixed) >> 16;
}

}  // namespace

void CtmBlockDomains::add_state(const std::string& block, const std::map<std::string, std::string>& properties) {
    auto& domain = blocks_[block];
    for (const auto& [name, value] : properties) {
        domain[name].insert(value);
    }
}

bool CtmBlockDomains::has_block(std::string_view block) const {
    return blocks_.contains(std::string(block));
}

bool CtmBlockDomains::has_property(std::string_view block, std::string_view property) const {
    const auto found = blocks_.find(std::string(block));
    return found != blocks_.end() && found->second.contains(std::string(property));
}

bool CtmBlockDomains::has_value(std::string_view block, std::string_view property, std::string_view value) const {
    const auto found = blocks_.find(std::string(block));
    if (found == blocks_.end()) {
        return false;
    }
    const auto values = found->second.find(std::string(property));
    return values != found->second.end() && values->second.contains(std::string(value));
}

const CtmRule* CtmRules::find_repeat_sheet(const TextureHandle handle) const {
    const auto it = repeat_sheets_.find(handle);
    return it == repeat_sheets_.end() ? nullptr : &rules_[it->second];
}

CtmCounters CtmRules::counters() const {
    CtmCounters counters = counters_;
    counters.tiled_quads = tiled_quads_.load(std::memory_order_relaxed);
    counters.unsupported_quads = unsupported_quads_.load(std::memory_order_relaxed);
    counters.linked_cut_quads = linked_cut_quads_.load(std::memory_order_relaxed);
    counters.failed_states = failed_states_.load(std::memory_order_relaxed);
    return counters;
}

void CtmRules::add_quad_counts(std::uint64_t tiled, std::uint64_t unsupported, std::uint64_t linked_cut) const noexcept {
    if (tiled != 0) {
        tiled_quads_.fetch_add(tiled, std::memory_order_relaxed);
    }
    if (unsupported != 0) {
        unsupported_quads_.fetch_add(unsupported, std::memory_order_relaxed);
    }
    if (linked_cut != 0) {
        linked_cut_quads_.fetch_add(linked_cut, std::memory_order_relaxed);
    }
}

bool CtmBlockDomains::integer_property(std::string_view block, std::string_view property) const {
    const auto found = blocks_.find(std::string(block));
    if (found == blocks_.end()) {
        return false;
    }
    const auto values = found->second.find(std::string(property));
    return values != found->second.end() && !values->second.empty()
        && std::all_of(values->second.begin(), values->second.end(), [](const std::string& value) {
               return java_parse_int(value).has_value() && std::to_string(*java_parse_int(value)) == value;
           });
}

const CtmStateRules::Sprite* CtmStateRules::find(TextureHandle sprite) const {
    const auto found = std::lower_bound(sprites.begin(), sprites.end(), sprite,
        [](const Sprite& entry, TextureHandle value) { return entry.sprite < value; });
    return found != sprites.end() && found->sprite == sprite ? &*found : nullptr;
}

std::int32_t ctm_random_seed(std::int32_t x, std::int32_t y, std::int32_t z, int face, int loops) {
    constexpr std::uint64_t kGoldenGamma = 0x9E3779B97F4A7C15ull;
    const std::uint64_t seed = static_cast<std::uint64_t>(minecraft_seed(x, y, z))
        ^ mix64(kGoldenGamma * static_cast<std::uint64_t>(1 + face));
    return mix32(seed + kGoldenGamma * static_cast<std::uint64_t>(1 + loops));
}

CubeFace ctm_light_face(const BakedQuad& quad) {
    const auto& p = quad.vertices;
    // NormalHelper.computeFaceNormal: a quad lying in its own face's plane
    // (GeometryHelper.isQuadParallelToFace, Mth.equal's 1e-5 of a block)
    // takes that face's normal, even with no area. The baked face is the
    // rotated one (model_application_transform.h).
    // CubeFace pairs run down/up, north/south, west/east: y, z, x.
    constexpr int kAxisOfFacePair[3] = {1, 2, 0};
    const int face_axis = kAxisOfFacePair[ordinal(quad.face) / 2];
    const float plane = p[0].position[face_axis];
    constexpr float kEqual = 1.0e-5f * 16.0f;
    if (std::abs(p[1].position[face_axis] - plane) < kEqual && std::abs(p[2].position[face_axis] - plane) < kEqual
        && std::abs(p[3].position[face_axis] - plane) < kEqual) {
        return quad.face;
    }
    const float ax = p[2].position[0] - p[0].position[0];
    const float ay = p[2].position[1] - p[0].position[1];
    const float az = p[2].position[2] - p[0].position[2];
    const float bx = p[3].position[0] - p[1].position[0];
    const float by = p[3].position[1] - p[1].position[1];
    const float bz = p[3].position[2] - p[1].position[2];
    const float nx = ay * bz - az * by;
    const float ny = az * bx - ax * bz;
    const float nz = ax * by - ay * bx;
    const float along[3] = {std::abs(nx), std::abs(ny), std::abs(nz)};
    // GeometryHelper.longestAxis: y, then x if longer, then z if longer.
    int axis = 1;
    float longest = along[1];
    if (along[0] > longest) {
        axis = 0;
        longest = along[0];
    }
    if (along[2] > longest) {
        axis = 2;
    }
    const float signed_normal[3] = {nx, ny, nz};
    switch (axis) {
        case 0: return signed_normal[0] > 0.0f ? CubeFace::East : CubeFace::West;
        case 2: return signed_normal[2] > 0.0f ? CubeFace::South : CubeFace::North;
        default: return signed_normal[1] > 0.0f ? CubeFace::Up : CubeFace::Down;
    }
}

std::shared_ptr<const CtmRules> CtmRules::load(const ResourcePackStack& packs) {
    {
        auto loaded = std::make_shared<CtmRules>();
        struct File {
            std::uint32_t pack = 0;
            std::string relative;
        };
        // Each pack's own files (Continuity lists pack by pack, so a higher
        // pack's file does not hide a lower pack's at the same path), and
        // every optifine file of any pack for the tiles.
        std::vector<File> files;
        std::unordered_set<std::string> namespaces;
        // A pack that cannot be listed, or a file that cannot be read, is
        // left out and counted; the others' rules stand.
        for (std::uint32_t pack = 0; pack < packs.pack_count(); ++pack) {
            std::uint64_t failures = 0;
            std::vector<std::string> listed;
            try {
                listed = packs.list_pack_files(pack, "optifine/", &failures);
            } catch (...) {
                ++failures;
            }
            for (std::string& relative : listed) {
                // assets/<namespace>/optifine/ctm/...properties
                const std::size_t slash = relative.find('/', 7);
                if (std::string_view(relative).substr(slash + 1).starts_with("optifine/ctm/")
                    && relative.ends_with(".properties")) {
                    files.push_back(File{pack, relative});
                }
                namespaces.insert(relative.substr(7, slash - 7));
            }
            loaded->counters_.unreadable_files += failures;
        }
        // The tiles: what the resource manager, its filters applied, lists
        // under each namespace's optifine/.
        std::unordered_set<std::string> optifine_files;
        for (const std::string& name_space : namespaces) {
            try {
                for (std::string& relative : packs.list_files("assets/" + name_space + "/optifine/")) {
                    optifine_files.insert(std::move(relative));
                }
            } catch (...) {
                ++loaded->counters_.unreadable_files;
            }
        }

        struct Candidate {
            CtmRule rule;
            bool prioritized = false;
            std::uint32_t pack = 0;
            std::string name_space;
            std::string path;
        };
        std::vector<Candidate> candidates;
        std::unordered_map<std::string, bool> texture_exists;
        std::uint64_t missing_tiles = 0;
        const TileLookup lookup{&packs, &optifine_files, &texture_exists, &missing_tiles};
        for (const File& file : files) {
            Candidate candidate;
            Parsed parsed = Parsed::Ignored;
            try {
                const std::optional<std::vector<std::uint8_t>> bytes = packs.read_pack_asset(file.pack, file.relative);
                if (!bytes) {
                    ++loaded->counters_.unreadable_files;
                    continue;
                }
                const PropertiesFile properties = PropertiesFile::parse(
                    std::string_view(reinterpret_cast<const char*>(bytes->data()), bytes->size()));
                if (properties.malformed()) {
                    ++loaded->counters_.files;
                    ++loaded->counters_.ignored_files;
                    continue;
                }
                const std::size_t slash = file.relative.find('/', 7);
                candidate.pack = file.pack;
                candidate.name_space = file.relative.substr(7, slash - 7);
                candidate.path = file.relative.substr(slash + 1);
                candidate.rule.id = candidate.name_space + ":" + candidate.path;
                parsed = parse_rule(properties, candidate.name_space, candidate.path, lookup, candidate.rule,
                    candidate.prioritized);
            } catch (...) {
                ++loaded->counters_.unreadable_files;
                continue;
            }
            ++loaded->counters_.files;
            switch (parsed) {
                case Parsed::Rule:
                    ++loaded->counters_.rules;
                    break;
                case Parsed::Unsupported:
                    ++loaded->counters_.unsupported_rules;
                    break;
                case Parsed::Ignored:
                    ++loaded->counters_.ignored_files;
                    continue;
            }
            candidates.push_back(std::move(candidate));
        }

        loaded->counters_.missing_tiles = missing_tiles;
        // BaseCtmProperties.compareTo, highest first: prioritized rules,
        // then higher packs, then by file id, path before namespace.
        std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.prioritized != b.prioritized) {
                return a.prioritized;
            }
            if (a.pack != b.pack) {
                return a.pack > b.pack;
            }
            if (a.path != b.path) {
                return a.path < b.path;
            }
            return a.name_space < b.name_space;
        });
        loaded->rules_.reserve(candidates.size());
        for (Candidate& candidate : candidates) {
            const std::uint32_t index = static_cast<std::uint32_t>(loaded->rules_.size());
            CtmRule& rule = loaded->rules_.emplace_back(std::move(candidate.rule));
            if (!rule.overlay && rule.method == CtmMethod::Repeat && rule.symmetry == CtmSymmetry::None
                && (rule.width > 1 || rule.height > 1)
                && static_cast<std::int64_t>(rule.width) * rule.height <= 64
                && rule.tiles.size() == static_cast<std::size_t>(rule.width) * static_cast<std::size_t>(rule.height)
                && std::all_of(rule.tiles.begin(), rule.tiles.end(),
                       [](const CtmTile& t) { return t.kind == CtmTile::Kind::Texture && t.texture != kNoTexture; })) {
                rule.repeat_sheet = intern_texture("radser2:ctm_sheet/" + std::to_string(index) + "/" + rule.id);
                loaded->repeat_sheets_[rule.repeat_sheet] = index;
            }
            if (rule.method == CtmMethod::Overlay
                && (rule.has_match_blocks || !rule.inferred_block.empty() || rule.has_connect_blocks)) {
                loaded->neighbour_rules_.push_back(index);
            }
            if (rule.has_match_tiles) {
                for (const TextureHandle tile : rule.match_tiles) {
                    loaded->by_tile_[tile].push_back(index);
                }
                continue;
            }
            if (rule.has_match_blocks) {
                std::vector<std::string> named;
                for (const CtmBlockToken& token : rule.match_blocks) {
                    named.push_back(token.block);
                }
                std::sort(named.begin(), named.end());
                named.erase(std::unique(named.begin(), named.end()), named.end());
                for (const std::string& block : named) {
                    loaded->by_block_[block].push_back(index);
                }
            } else if (!rule.inferred_block.empty()) {
                loaded->by_block_[rule.inferred_block].push_back(index);
            }
        }
        return loaded;
    }
}

std::shared_ptr<const CtmStateRules> CtmRules::for_state(
    const std::string& block,
    const std::map<std::string, std::string>& properties,
    const std::vector<TextureHandle>& model_sprites,
    const CtmBlockDomains& domains) const {
    if (rules_.empty()) {
        return nullptr;
    }
    std::unordered_map<std::uint32_t, bool> takes;
    const auto block_filter = [&](std::uint32_t index) {
        const auto [found, inserted] = takes.try_emplace(index, false);
        if (inserted) {
            found->second = match_blocks_take(rules_[index], block, properties, domains);
        }
        return found->second;
    };

    const auto by_block = by_block_.find(block);
    std::vector<std::uint32_t> block_rules;
    if (by_block != by_block_.end()) {
        for (const std::uint32_t index : by_block->second) {
            if (block_filter(index)) {
                block_rules.push_back(index);
            }
        }
    }

    auto state = std::make_shared<CtmStateRules>();
    // BlockStateProperties.AXIS takes x, y and z; a block whose "axis" has
    // no y (a nether portal's HORIZONTAL_AXIS) has another property.
    if (const auto axis = properties.find("axis");
        axis != properties.end() && domains.has_value(block, "axis", "y")) {
        state->has_axis = true;
        state->axis = axis->second == "x" ? 0 : axis->second == "z" ? 2 : 1;
    }
    // Every texture a quad can come to show: its model's, then each
    // candidate's tiles, as later passes see them.
    std::vector<TextureHandle> pending(model_sprites.begin(), model_sprites.end());
    std::unordered_set<TextureHandle> seen(pending.begin(), pending.end());
    std::vector<std::uint32_t> tile_rules;
    std::vector<std::uint32_t> later;
    std::vector<std::uint32_t> all;
    bool any_candidate = false;
    while (!pending.empty()) {
        const TextureHandle sprite = pending.back();
        pending.pop_back();
        tile_rules.clear();
        later.clear();
        if (const auto by_tile = by_tile_.find(sprite); by_tile != by_tile_.end()) {
            for (const std::uint32_t index : by_tile->second) {
                if (block_filter(index)) {
                    tile_rules.push_back(index);
                    // BaseCachingPredicates.isValidForMultipass: every
                    // loader's but ctm_compact's.
                    if (rules_[index].method != CtmMethod::Compact) {
                        later.push_back(index);
                    }
                }
            }
        }
        all.clear();
        std::merge(tile_rules.begin(), tile_rules.end(), block_rules.begin(), block_rules.end(),
            std::back_inserter(all));
        if (all.empty()) {
            continue;
        }
        any_candidate = true;
        CtmStateRules::Sprite entry;
        entry.sprite = sprite;
        entry.first = static_cast<std::uint32_t>(state->rules.size());
        entry.count = static_cast<std::uint32_t>(all.size());
        state->rules.insert(state->rules.end(), all.begin(), all.end());
        entry.later_first = static_cast<std::uint32_t>(state->rules.size());
        entry.later_count = static_cast<std::uint32_t>(later.size());
        state->rules.insert(state->rules.end(), later.begin(), later.end());
        state->sprites.push_back(entry);
        const auto add_tile = [&](const CtmTile& tile) {
            if (tile.kind == CtmTile::Kind::Texture && seen.insert(tile.texture).second) {
                pending.push_back(tile.texture);
                state->tiles.push_back(tile.texture);
            }
        };
        for (const std::uint32_t index : all) {
            const CtmRule& rule = rules_[index];
            for (const CtmTile& tile : rule.tiles) {
                add_tile(tile);
            }
            for (const auto& [unused, tile] : rule.replacements) {
                add_tile(tile);
            }
            if (rule.overlay && rule.tint_index >= 0 && !rule.tint_block.empty()
                && domains.has_block(rule.tint_block)) {
                state->tinted.push_back(index);
            }
        }
    }
    if (!any_candidate) {
        return nullptr;
    }
    std::sort(state->sprites.begin(), state->sprites.end(),
        [](const CtmStateRules::Sprite& a, const CtmStateRules::Sprite& b) { return a.sprite < b.sprite; });
    std::sort(state->tinted.begin(), state->tinted.end());
    state->tinted.erase(std::unique(state->tinted.begin(), state->tinted.end()), state->tinted.end());
    return state;
}

std::shared_ptr<const CtmNeighbourMatches> CtmRules::for_neighbour(
    const std::string& block,
    const std::map<std::string, std::string>& properties,
    const CtmBlockDomains& domains) const {
    CtmNeighbourMatches matches;
    for (const std::uint32_t index : neighbour_rules_) {
        const CtmRule& rule = rules_[index];
        if ((rule.has_match_blocks || !rule.inferred_block.empty())
            && match_blocks_take(rule, block, properties, domains)) {
            matches.match_blocks.push_back(index);
        }
        if (rule.has_connect_blocks && block_tokens_take(rule.connect_blocks, block, properties, domains)) {
            matches.connect_blocks.push_back(index);
        }
    }
    if (matches.match_blocks.empty() && matches.connect_blocks.empty()) {
        return nullptr;
    }
    return std::make_shared<const CtmNeighbourMatches>(std::move(matches));
}

CtmApplied CtmRules::apply(const CtmStateRules& state, const BakedQuad& quad, const CtmQuadPlace& place) const {
    CtmApplied applied;
    applied.texture = quad.texture;
    const int light_face = ordinal(ctm_light_face(quad));
    const int filter_face = state.has_axis ? faces_filter_face(light_face, state.axis) : light_face;
    std::optional<CtmBelow> below;
    const CtmRule* matched_repeat = nullptr;
    std::int32_t matched_rx = 0;
    std::int32_t matched_ry = 0;
    int matched_repeat_orientation = 0;
    std::optional<bool> unit_square;
    std::vector<TextureHandle> laid;
    Step step = Step::NextProcessor;
    for (int pass = 0; pass < 4; ++pass) {
        const CtmStateRules::Sprite* sprite = state.find(applied.texture);
        if (sprite == nullptr) {
            break;
        }
        const std::uint32_t first = pass == 0 ? sprite->first : sprite->later_first;
        const std::uint32_t count = pass == 0 ? sprite->count : sprite->later_count;
        step = Step::NextProcessor;
        for (std::uint32_t i = first; i < first + count && step == Step::NextProcessor; ++i) {
            const std::uint32_t rule_index = state.rules[i];
            const CtmRule& rule = rules_[rule_index];
            if (rule.method == CtmMethod::Unsupported) {
                applied.met_unsupported = true;
                continue;
            }
            // BaseProcessingPredicate: heights, then faces; an overlay's
            // (OverlayProcessingPredicate) a full face too.
            if (!rule.heights.empty()
                && std::none_of(rule.heights.begin(), rule.heights.end(), [&](const auto& range) {
                       return place.y >= range.first && place.y <= range.second;
                   })) {
                continue;
            }
            if (((rule.faces >> filter_face) & 1u) == 0) {
                continue;
            }
            if (rule.overlay) {
                if (!unit_square.has_value()) {
                    unit_square = quad_unit_square(quad, light_face);
                }
                if (!*unit_square) {
                    continue;
                }
            }
            const TextureHandle current = applied.texture;
            // The overlays' tint (RenderUtil.getTintColor).
            const std::string* tint_block =
                std::binary_search(state.tinted.begin(), state.tinted.end(), rule_index) ? &rule.tint_block : nullptr;
            if (rule.method == CtmMethod::Overlay) {
                laid.clear();
                standard_overlay(rule, rule_index, place, light_face, current, laid);
                for (const TextureHandle tile : laid) {
                    applied.overlays.push_back(CtmOverlay{tile, tint_block});
                }
                continue;
            }
            if (rule.method == CtmMethod::Compact) {
                step = apply_compact(rule, state, quad, place, light_face, applied);
                if (applied.texture != current) {
                    matched_repeat = nullptr;
                }
                continue;
            }
            if (rule.method == CtmMethod::Top) {
                // TopQuadProcessor: off the block's axis (its axis
                // property, else y), tile 0 where the block next along the
                // axis connects.
                static constexpr int kFaceAxis[6] = {1, 1, 2, 2, 0, 0};
                static constexpr int kPositiveFace[3] = {5, 1, 3};
                if (kFaceAxis[light_face] != state.axis
                    && should_connect(place, rule, step_toward(kPositiveFace[state.axis]), light_face, current)) {
                    step = take_tile(rule.tiles[0], applied);
                    if (applied.texture != current) {
                        matched_repeat = nullptr;
                    }
                }
                continue;
            }
            std::size_t index = 0;
            std::int32_t rx = 0;
            std::int32_t ry = 0;
            int repeat_orient = 0;
            if (rule.method == CtmMethod::Random) {
                // RandomSpriteProvider; with one tile, that tile.
                if (rule.tiles.size() > 1) {
                    std::int32_t y = place.y;
                    if (rule.linked) {
                        if (!below) {
                            below = place.below != nullptr ? place.below(place.context) : CtmBelow{0, true};
                        }
                        applied.linked_cut |= below->cut;
                        y -= below->same;
                    }
                    const std::int32_t seed = ctm_random_seed(
                        place.x, y, place.z, apply_symmetry(rule.symmetry, light_face), rule.random_loops);
                    const std::uint32_t random = static_cast<std::uint32_t>(seed) & 0x7FFFFFFFu;
                    if (rule.weights.empty()) {
                        index = random % rule.tiles.size();
                    } else {
                        std::uint64_t remaining = random % rule.weight_sum;
                        while (index + 1 < rule.weights.size() && remaining >= rule.weights[index]) {
                            remaining -= rule.weights[index];
                            ++index;
                        }
                    }
                }
            } else if (rule.method == CtmMethod::Repeat) {
                const std::int64_t x = place.x;
                const std::int64_t y = place.y;
                const std::int64_t z = place.z;
                std::int64_t sx = 0;
                std::int64_t sy = 0;
                switch (apply_symmetry(rule.symmetry, light_face)) {
                    case 0: sx = x; sy = -z - 1; break;
                    case 1: sx = x; sy = z; break;
                    case 2: sx = -x - 1; sy = -y; break;
                    case 3: sx = x; sy = -y; break;
                    case 4: sx = z; sy = -y; break;
                    case 5: sx = -z - 1; sy = -y; break;
                    default: break;
                }
                repeat_orient = rule_orientation(rule, state, quad, light_face);
                const std::int64_t tx = sx;
                const std::int64_t ty = sy;
                switch (repeat_orient) {
                    case 1: sx = -ty - 1; sy = tx; break;
                    case 2: sx = -tx - 1; sy = -ty - 1; break;
                    case 3: sx = ty; sy = -tx - 1; break;
                    case 4: sx = -tx - 1; break;
                    case 5: sx = ty; sy = tx; break;
                    case 6: sy = -ty - 1; break;
                    case 7: sx = -ty - 1; sy = -tx - 1; break;
                    default: break;
                }
                rx = static_cast<std::int32_t>(floor_mod(sx, rule.width));
                ry = static_cast<std::int32_t>(floor_mod(sy, rule.height));
                index = static_cast<std::size_t>(rule.width) * static_cast<std::size_t>(ry)
                    + static_cast<std::size_t>(rx);
            } else if (rule.method != CtmMethod::Fixed) {
                // The connecting sprite providers, their neighbours in the
                // face's directions as the rule orients them (DirectionMaps).
                const int orientation = rule_orientation(rule, state, quad, light_face);
                int directions[4];
                for (int slot = 0; slot < 4; ++slot) {
                    directions[slot] = map_direction(light_face, orientation, slot);
                }
                index = connected_tile(rule, place, directions, light_face, current);
            }
            const CtmTile& tile = rule.tiles[index];
            if (rule.overlay) {
                // SimpleOverlayQuadProcessor: the tile laid over the face;
                // the quad keeps its texture and the next rule runs.
                if (tile.kind == CtmTile::Kind::Texture) {
                    applied.overlays.push_back(CtmOverlay{tile.texture, tint_block});
                }
                continue;
            }
            step = take_tile(tile, applied);
            if (step == Step::NextPass) {
                if (rule.method == CtmMethod::Repeat && rule.repeat_sheet != kNoTexture) {
                    matched_repeat = &rule;
                    matched_rx = rx;
                    matched_ry = ry;
                    matched_repeat_orientation = repeat_orient;
                } else {
                    matched_repeat = nullptr;
                }
            }
        }
        if (step != Step::NextPass) {
            break;
        }
    }
    if (step == Step::Discard) {
        return applied;
    }
    if (matched_repeat != nullptr && matched_repeat_orientation == 0
        && quad_unit_square(quad, light_face) && texture_orientation(quad, light_face) == 0) {
        applied.repeat_sheet = matched_repeat->repeat_sheet;
        applied.repeat_width = matched_repeat->width;
        applied.repeat_height = matched_repeat->height;
        applied.repeat_x = matched_rx;
        applied.repeat_y = matched_ry;
    }
    return applied;
}

}  // namespace renderer::asset
