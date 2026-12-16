#ifndef NATIVE_RENDERER_SEAM_PACKET_TEXT_H
#define NATIVE_RENDERER_SEAM_PACKET_TEXT_H

#include <cstdint>
#include <string>

#include <r2/r2_packet.h>

namespace renderer::seam {

std::string packet_section_key_text(const R2SectionKey& key);
std::string packet_dimension_hash_text(std::uint64_t dimension_hash);

}  // namespace renderer::seam

#endif  // NATIVE_RENDERER_SEAM_PACKET_TEXT_H
