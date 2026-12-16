#pragma once

#include "section_admission_status.h"
#include "world_rt_section_payload.h"

namespace renderer::scene {

enum class SectionSurfaceResolution : std::uint8_t { Unresolved, Empty, Occluded, Invisible, Geometry, BakedEmpty, Omitted };

struct NativeSectionAdmission {
    bool available = false;
    SectionSurfaceResolution surface_resolution = SectionSurfaceResolution::Unresolved;
    SectionAdmissionStatus status;
    WorldRtSectionPayload geometry;
    int vertex_byte_count = 0;
    int index_byte_count = 0;
};

}  // namespace renderer::scene
