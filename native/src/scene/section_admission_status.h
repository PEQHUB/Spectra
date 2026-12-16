#ifndef SCENE_SECTION_ADMISSION_STATUS_H
#define SCENE_SECTION_ADMISSION_STATUS_H

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "world_rt_section_payload.h"

namespace renderer::scene {

inline constexpr int kSectionAdmissionVertexStrideBytes = 28;

// What publication reads of a meshed section (section_proxy_staging.cpp,
// section_proxy_admission.cpp): its identity, its geometry's hash, its
// triangle count and its world-space bounds.
struct SectionAdmissionStatus {
    bool available = false;
    std::string dimension;
    std::string section_key;
    std::string native_hash;
    int triangle_count = 0;
    bool compiled_geometry_world_space = false;
    float compiled_geometry_min_x = 0.0f;
    float compiled_geometry_min_y = 0.0f;
    float compiled_geometry_min_z = 0.0f;
    float compiled_geometry_max_x = 0.0f;
    float compiled_geometry_max_y = 0.0f;
    float compiled_geometry_max_z = 0.0f;
};

void update_world_rt_payload_world_bounds(
    SectionAdmissionStatus& status,
    const WorldRtSectionPayload& geometry);

}  // namespace renderer::scene

#endif  // SCENE_SECTION_ADMISSION_STATUS_H
