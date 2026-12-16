#include "section_key.h"

#include <cstdlib>
#include <limits>
#include <string>

namespace renderer::scene {

bool parse_section_key(std::string_view section_key, int& section_x, int& section_y, int& section_z) {
    std::string text(section_key);
    const char* cursor = text.c_str();
    char* end = nullptr;
    const long x = std::strtol(cursor, &end, 10);
    if (end == cursor || *end != ',') {
        return false;
    }
    cursor = end + 1;
    const long y = std::strtol(cursor, &end, 10);
    if (end == cursor || *end != ',') {
        return false;
    }
    cursor = end + 1;
    const long z = std::strtol(cursor, &end, 10);
    if (end == cursor || *end != '\0') {
        return false;
    }
    if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max()
        || y < std::numeric_limits<int>::min() || y > std::numeric_limits<int>::max()
        || z < std::numeric_limits<int>::min() || z > std::numeric_limits<int>::max()) {
        return false;
    }
    section_x = static_cast<int>(x);
    section_y = static_cast<int>(y);
    section_z = static_cast<int>(z);
    return true;
}

}  // namespace renderer::scene
