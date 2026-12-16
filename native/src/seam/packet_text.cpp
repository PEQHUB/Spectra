#include "packet_text.h"

#include <iomanip>
#include <sstream>

namespace renderer::seam {

std::string packet_section_key_text(const R2SectionKey& key) {
    return std::to_string(key.sectionX) + "," + std::to_string(key.sectionY) + "," + std::to_string(key.sectionZ);
}

std::string packet_dimension_hash_text(std::uint64_t dimension_hash) {
    std::ostringstream out;
    out << "hash:" << std::hex << std::setw(16) << std::setfill('0') << dimension_hash;
    return out.str();
}

}  // namespace renderer::seam
