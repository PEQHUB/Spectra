#ifndef NATIVE_RENDERER_SCENE_WORLD_RT_SECTION_PAYLOAD_H
#define NATIVE_RENDERER_SCENE_WORLD_RT_SECTION_PAYLOAD_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "emitter_manifest.h"
#include "world_rt_material_layout.h"

namespace renderer::texture {
class TextureStore;
}

namespace renderer::scene {

struct WorldRtSectionPayload {
    bool available = false;
    std::string section_key;
    std::string payload_hash;
    std::string blas_hash;
    int quad_count = 0;
    std::vector<float> vertices;
    std::vector<float> uvs;
    std::vector<std::int32_t> materials;
    std::vector<std::uint64_t> material_ids;
    // The store the materials' texture slots (kWorldRtMaterialSpriteIndex)
    // index, and the distinct slots they use, which upload before the
    // section can be drawn.
    std::shared_ptr<texture::TextureStore> textures;
    std::vector<std::uint32_t> texture_slots;
    SectionEmitterManifest emitter_manifest;
};

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_WORLD_RT_SECTION_PAYLOAD_H
