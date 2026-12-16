#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// A .properties file as java.util.Properties.load(InputStream) reads it,
// which is how OptiFine and Continuity read their resource pack files
// (optifine/ctm/*.properties, texture.properties, emissive.properties,
// random entity rules). Bytes are ISO 8859-1, kept as they are; \uXXXX
// escapes above 0xFF become UTF-8.

namespace renderer::asset {

class PropertiesFile {
public:
    static PropertiesFile parse(std::string_view text);

    // The value of the last line that set `key`, as Properties keeps it.
    std::optional<std::string_view> get(std::string_view key) const;
    // Every key and value in file order, a key set twice listed twice.
    const std::vector<std::pair<std::string, std::string>>& entries() const { return entries_; }
    // A \u escape without four hex digits: Properties.load throws on it
    // ("Malformed \uxxxx encoding"), so Java reads no part of the file.
    bool malformed() const { return malformed_; }

private:
    std::vector<std::pair<std::string, std::string>> entries_;
    bool malformed_ = false;
};

}  // namespace renderer::asset
