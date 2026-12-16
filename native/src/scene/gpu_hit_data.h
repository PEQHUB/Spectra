#ifndef NATIVE_RENDERER_SCENE_GPU_HIT_DATA_H
#define NATIVE_RENDERER_SCENE_GPU_HIT_DATA_H

#include <cstdint>
#include <string>
#include <vector>

#include "world_rt_material_layout.h"

namespace renderer::scene {

constexpr int k_gpu_hit_uv_floats_per_quad = kWorldRtUvFloatsPerQuad;
constexpr int k_gpu_hit_material_ints_per_quad = kWorldRtMaterialIntsPerQuad;

struct GpuMaterial {
    std::int32_t color = 0;
    std::int32_t flags = 0;
    std::int32_t light_emission = 0;
    std::int32_t layer = 0;
    std::int32_t sprite_index = -1;
    std::int32_t sprite_hash = 0;
    std::int32_t tint_color = 0xFFFFFF;
    std::int32_t alpha_cutoff = 0;
    std::int32_t source_face = 0;
    std::int32_t quad_direction = 0;
    std::int32_t tint_index = -1;
    std::int32_t fluid_kind = 0;
    std::int32_t block_light = 0;
    std::int32_t sky_light = 0;
    std::int32_t raw_brightness = 0;
    std::int32_t emitter_group = 0;
};

struct GpuQuadUv {
    float uv[k_gpu_hit_uv_floats_per_quad]{};
};

// sprite_index is the quad's texture: a slot of the row's texture store
// (sections, block entities), or an index into the row's own sprite records
// (entity and particle rows, until their pools move onto the store). The
// map indices are the frame rows' alone.
struct GpuPackedMaterial {
    std::uint32_t color = 0;
    std::int32_t sprite_index = -1;
    std::int32_t sprite_hash = 0;
    std::uint32_t tint_color = 0xFFFFFFu;
    std::int32_t light_emission = 0;
    std::int32_t fluid_kind = 0;
    std::int32_t emitter_group = 0;
    std::uint32_t flags_layer_alpha = 0;
    std::uint32_t face_direction_tint = 0;
    std::uint32_t light_levels = 0;
    std::int32_t normal_map_index = -1;
    std::int32_t specular_map_index = -1;
};

struct GpuPackedQuadUv {
    std::uint32_t uv[4]{};
};

static_assert(sizeof(GpuPackedMaterial) == 48, "packed material GPU stride changed");
static_assert(sizeof(GpuPackedQuadUv) == 16, "packed quad UV GPU stride changed");

// An entity or particle row's sprite record: its texture in the row's own
// pixel table.
struct GpuSpriteRecord {
    std::int32_t pixel_offset = 0;
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::int32_t flags = 0;
};

std::vector<GpuMaterial> gpu_materials_from_records(
    const std::vector<std::int32_t>& material_records,
    int quad_count);

std::vector<GpuMaterial> gpu_materials_from_record_range(
    const std::vector<std::int32_t>& material_records,
    int first_quad,
    int quad_count);

std::vector<GpuQuadUv> gpu_uvs_from_records(
    const std::vector<float>& quad_uvs,
    int quad_count);

std::vector<GpuQuadUv> gpu_uvs_from_record_range(
    const std::vector<float>& quad_uvs,
    int first_quad,
    int quad_count);

GpuPackedMaterial pack_gpu_material(const GpuMaterial& material);

GpuPackedQuadUv pack_gpu_quad_uv(const GpuQuadUv& uv);

std::vector<GpuPackedMaterial> pack_gpu_materials(
    const std::vector<GpuMaterial>& materials);

std::vector<GpuPackedMaterial> pack_gpu_material_range(
    const std::vector<GpuMaterial>& materials,
    int first_material,
    int material_count);

std::vector<GpuPackedQuadUv> pack_gpu_quad_uvs(
    const std::vector<GpuQuadUv>& uvs);

std::vector<GpuPackedQuadUv> pack_gpu_quad_uv_range(
    const std::vector<GpuQuadUv>& uvs,
    int first_uv,
    int uv_count);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_GPU_HIT_DATA_H
