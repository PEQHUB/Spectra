#include "properties_file.h"

#include <cstdint>

namespace renderer::asset {
namespace {

// Properties.load: whitespace is space, tab and form feed; a line ends at
// \n, \r or \r\n.
bool blank(const char c) {
    return c == ' ' || c == '\t' || c == '\f';
}

void append_utf8(std::string& out, const std::uint32_t code) {
    if (code < 0x80u) {
        out += static_cast<char>(code);
    } else if (code < 0x800u) {
        out += static_cast<char>(0xC0u | (code >> 6u));
        out += static_cast<char>(0x80u | (code & 0x3Fu));
    } else {
        out += static_cast<char>(0xE0u | (code >> 12u));
        out += static_cast<char>(0x80u | ((code >> 6u) & 0x3Fu));
        out += static_cast<char>(0x80u | (code & 0x3Fu));
    }
}

// Properties.loadConvert: a backslash escapes the next character; \t, \n,
// \r and \f are controls, \uXXXX a code unit, and any other is itself.
std::string unescape(const std::string_view text, bool& malformed) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c != '\\' || i + 1 >= text.size()) {
            out += c;
            continue;
        }
        const char escaped = text[++i];
        switch (escaped) {
            case 't': out += '\t'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 'f': out += '\f'; break;
            case 'u': {
                std::uint32_t code = 0;
                std::size_t digits = 0;
                for (; digits < 4 && i + 1 < text.size(); ++digits) {
                    const char h = text[i + 1];
                    const int value = h >= '0' && h <= '9' ? h - '0'
                        : h >= 'a' && h <= 'f' ? h - 'a' + 10
                        : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
                    if (value < 0) {
                        break;
                    }
                    code = code * 16u + static_cast<std::uint32_t>(value);
                    ++i;
                }
                // Java rejects a short \u escape, and the file with it.
                malformed |= digits != 4;
                if (digits == 4) {
                    if (code <= 0xFFu) {
                        out += static_cast<char>(code);
                    } else {
                        append_utf8(out, code);
                    }
                }
                break;
            }
            default: out += escaped; break;
        }
    }
    return out;
}

}  // namespace

PropertiesFile PropertiesFile::parse(const std::string_view text) {
    PropertiesFile file;
    std::size_t at = 0;
    while (at < text.size()) {
        // One logical line: natural lines joined where one ends in an odd
        // number of backslashes, the next one's leading whitespace dropped.
        std::string line;
        bool first = true;
        for (;;) {
            if (!first) {
                while (at < text.size() && blank(text[at])) {
                    ++at;
                }
            }
            const std::size_t start = at;
            while (at < text.size() && text[at] != '\n' && text[at] != '\r') {
                ++at;
            }
            std::string_view natural = text.substr(start, at - start);
            if (at < text.size() && text[at] == '\r') {
                ++at;
            }
            if (at < text.size() && text[at] == '\n') {
                ++at;
            }
            if (first) {
                std::size_t lead = 0;
                while (lead < natural.size() && blank(natural[lead])) {
                    ++lead;
                }
                natural.remove_prefix(lead);
                if (natural.empty() || natural.front() == '#' || natural.front() == '!') {
                    break;
                }
            }
            std::size_t slashes = 0;
            while (slashes < natural.size() && natural[natural.size() - 1 - slashes] == '\\') {
                ++slashes;
            }
            const bool continues = slashes % 2 == 1;
            line.append(natural.substr(0, continues ? natural.size() - 1 : natural.size()));
            first = false;
            if (!continues || at >= text.size()) {
                break;
            }
        }
        if (line.empty()) {
            continue;
        }
        // The key runs to the first unescaped '=', ':' or whitespace; the
        // value starts after whitespace and at most one '=' or ':'.
        std::size_t key_end = 0;
        bool escaped = false;
        for (; key_end < line.size(); ++key_end) {
            const char c = line[key_end];
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '=' || c == ':' || blank(c)) {
                break;
            }
        }
        std::size_t value_start = key_end;
        while (value_start < line.size() && blank(line[value_start])) {
            ++value_start;
        }
        if (value_start < line.size() && (line[value_start] == '=' || line[value_start] == ':')) {
            ++value_start;
            while (value_start < line.size() && blank(line[value_start])) {
                ++value_start;
            }
        }
        file.entries_.emplace_back(
            unescape(std::string_view(line).substr(0, key_end), file.malformed_),
            unescape(std::string_view(line).substr(value_start), file.malformed_));
    }
    return file;
}

std::optional<std::string_view> PropertiesFile::get(const std::string_view key) const {
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (it->first == key) {
            return it->second;
        }
    }
    return std::nullopt;
}

}  // namespace renderer::asset
