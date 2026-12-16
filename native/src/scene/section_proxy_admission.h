#ifndef NATIVE_RENDERER_SCENE_SECTION_PROXY_ADMISSION_H
#define NATIVE_RENDERER_SCENE_SECTION_PROXY_ADMISSION_H

#include <cstdint>

#include "section_admission_status.h"
#include "section_store.h"
#include "world_rt_section_payload.h"

namespace renderer::scene {

NativeSectionProxySlot make_native_section_proxy_slot(
    const SectionAdmissionStatus& status,
    WorldRtSectionPayload payload,
    std::uint64_t handle,
    std::uint64_t& generation,
    std::uint64_t& access_generation);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_PROXY_ADMISSION_H
