#pragma once

#include <cstdint>
#include <vector>

namespace renderer::scene {

struct SectionEmitterQuad {
    int quad_index = -1;
    int emission_level = 0;
    int material_flags = 0;
    int sprite_index = -1;
    // The corners in world space, in the order the quad's triangles (0, 1, 2)
    // and (0, 2, 3) take them.
    float corners[4][3]{};
    float center[3]{};  // the mean of the corners
    // The unit normal of the side the quad faces.
    float normal[3]{0.0f, 1.0f, 0.0f};
    // The cosine of the half-angle of the cone about `normal` that holds both
    // triangles' normals: 1 when the quad is planar.
    float normal_cone_cos = 1.0f;
    float area = 0.0f;  // of both triangles (m^2)
    // Planar with right-angled corners, so the hit shaders can sample it over
    // its solid angle.
    bool rectangle = false;
    // 0, or the black-body group the quad gives off its light in
    // (material/black_body_emitters.h).
    std::int32_t emitter_group = 0;
};

struct SectionEmitterManifest {
    bool built = false;
    int source_quad_count = 0;
    int emitter_quad_count = 0;
    int max_emission_level = 0;
    float total_area = 0.0f;
    std::vector<SectionEmitterQuad> quads;
};

SectionEmitterManifest build_section_emitter_manifest(
    const std::vector<float>& vertices,
    const std::vector<std::int32_t>& material_records,
    int quad_count);

}  // namespace renderer::scene
