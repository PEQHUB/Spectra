#ifndef NATIVE_RENDERER_SEAM_PACKET_BYTES_H
#define NATIVE_RENDERER_SEAM_PACKET_BYTES_H

#include <cstdint>
#include <cstring>

namespace renderer::seam {

template <typename T>
T packet_copy_from(const std::uint8_t* source) {
    T value{};
    std::memcpy(&value, source, sizeof(T));
    return value;
}

}  // namespace renderer::seam

#endif  // NATIVE_RENDERER_SEAM_PACKET_BYTES_H
