#include "scene.h"

namespace renderer::scene {

SceneState::SceneState(SectionGpuDestroyContext destroy_context)
    : destroy_context_(destroy_context) {}

void SceneState::destroy_section_proxy(NativeSectionProxySlot& slot) const {
    destroy_native_section_proxy_slot(destroy_context_, slot);
}

}  // namespace renderer::scene
