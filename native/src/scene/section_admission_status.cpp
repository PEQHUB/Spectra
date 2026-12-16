#include "section_admission_status.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace renderer::scene {

void update_world_rt_payload_world_bounds(
    SectionAdmissionStatus& status,
    const WorldRtSectionPayload& geometry) {
    status.compiled_geometry_world_space = false;
    bool initialized = false;
    float min_x = 0.0f;
    float min_y = 0.0f;
    float min_z = 0.0f;
    float max_x = 0.0f;
    float max_y = 0.0f;
    float max_z = 0.0f;
    for (size_t i = 0; i + 2 < geometry.vertices.size(); i += 3) {
        const float x = geometry.vertices[i];
        const float y = geometry.vertices[i + 1];
        const float z = geometry.vertices[i + 2];
        // std::isfinite, inline: an exponent of all ones is an infinity or NaN.
        constexpr std::uint32_t kExponent = 0x7F800000u;
        if ((std::bit_cast<std::uint32_t>(x) & kExponent) == kExponent
            || (std::bit_cast<std::uint32_t>(y) & kExponent) == kExponent
            || (std::bit_cast<std::uint32_t>(z) & kExponent) == kExponent) {
            continue;
        }
        if (!initialized) {
            min_x = max_x = x;
            min_y = max_y = y;
            min_z = max_z = z;
            initialized = true;
        } else {
            min_x = std::min(min_x, x);
            min_y = std::min(min_y, y);
            min_z = std::min(min_z, z);
            max_x = std::max(max_x, x);
            max_y = std::max(max_y, y);
            max_z = std::max(max_z, z);
        }
    }
    if (!initialized) {
        return;
    }
    status.compiled_geometry_world_space = true;
    status.compiled_geometry_min_x = min_x;
    status.compiled_geometry_min_y = min_y;
    status.compiled_geometry_min_z = min_z;
    status.compiled_geometry_max_x = max_x;
    status.compiled_geometry_max_y = max_y;
    status.compiled_geometry_max_z = max_z;
}

}  // namespace renderer::scene
