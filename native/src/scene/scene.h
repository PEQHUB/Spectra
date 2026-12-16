#ifndef NATIVE_RENDERER_SCENE_SCENE_H
#define NATIVE_RENDERER_SCENE_SCENE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "section_proxy_lifecycle.h"
#include "section_store.h"

namespace renderer::scene {

class SceneState {
public:
    explicit SceneState(SectionGpuDestroyContext destroy_context);

    void destroy_section_proxy(NativeSectionProxySlot& slot) const;

private:
    SectionGpuDestroyContext destroy_context_{};
};

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SCENE_H
