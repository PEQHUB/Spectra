#include "gpu_hit_data.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace renderer::scene {
namespace {

std::uint32_t pack_unorm_2x16(float x, float y) {
    return world_rt_unorm16(x) | (world_rt_unorm16(y) << 16u);
}

template <typename T>
void validate_record_range(
    const std::vector<T>& records,
    int first_record,
    int record_count,
    int record_stride,
    const char* label) {
    if (record_count <= 0) {
        return;
    }
    if (first_record < 0 || record_stride <= 0) {
        throw std::out_of_range(label);
    }
    const std::size_t first = static_cast<std::size_t>(first_record);
    const std::size_t count = static_cast<std::size_t>(record_count);
    const std::size_t available =
        records.size() / static_cast<std::size_t>(record_stride);
    if (first > available || available - first < count) {
        throw std::out_of_range(label);
    }
}

template <typename T>
void validate_scalar_range(
    const std::vector<T>& records,
    int first_record,
    int record_count,
    const char* label) {
    if (record_count <= 0) {
        return;
    }
    if (first_record < 0) {
        throw std::out_of_range(label);
    }
    const std::size_t first = static_cast<std::size_t>(first_record);
    const std::size_t count = static_cast<std::size_t>(record_count);
    if (first > records.size() || records.size() - first < count) {
        throw std::out_of_range(label);
    }
}

}  // namespace

GpuPackedMaterial pack_gpu_material(const GpuMaterial& material) {
    const std::uint32_t flags =
        static_cast<std::uint32_t>(material.flags) & 0xFFFFu;
    const std::uint32_t layer =
        static_cast<std::uint32_t>(material.layer) & 0xFFu;
    const std::uint32_t alpha =
        static_cast<std::uint32_t>(material.alpha_cutoff) & 0xFFu;
    const std::uint32_t source_face =
        static_cast<std::uint32_t>(material.source_face) & 0xFFu;
    const std::uint32_t quad_direction =
        static_cast<std::uint32_t>(material.quad_direction) & 0xFFu;
    const std::uint32_t tint_index =
        static_cast<std::uint32_t>(static_cast<std::uint16_t>(material.tint_index));
    const std::uint32_t block_light =
        static_cast<std::uint32_t>(material.block_light) & 0xFFu;
    const std::uint32_t sky_light =
        static_cast<std::uint32_t>(material.sky_light) & 0xFFu;
    const std::uint32_t raw_brightness =
        static_cast<std::uint32_t>(material.raw_brightness) & 0xFFFFu;
    return GpuPackedMaterial{
        static_cast<std::uint32_t>(material.color),
        material.sprite_index,
        material.sprite_hash,
        static_cast<std::uint32_t>(material.tint_color),
        material.light_emission,
        material.fluid_kind,
        material.emitter_group,
        flags | (layer << 16u) | (alpha << 24u),
        source_face | (quad_direction << 8u) | (tint_index << 16u),
        block_light | (sky_light << 8u) | (raw_brightness << 16u),
        -1,
        -1};
}

GpuPackedQuadUv pack_gpu_quad_uv(const GpuQuadUv& uv) {
    GpuPackedQuadUv packed{};
    for (int corner = 0; corner < 4; ++corner) {
        const int base = corner * 2;
        packed.uv[corner] = pack_unorm_2x16(uv.uv[base], uv.uv[base + 1]);
    }
    return packed;
}

std::vector<GpuPackedMaterial> pack_gpu_materials(
    const std::vector<GpuMaterial>& materials) {
    return pack_gpu_material_range(
        materials,
        0,
        static_cast<int>(materials.size()));
}

std::vector<GpuPackedMaterial> pack_gpu_material_range(
    const std::vector<GpuMaterial>& materials,
    int first_material,
    int material_count) {
    validate_scalar_range(
        materials,
        first_material,
        material_count,
        "GPU material pack range exceeds source materials");
    std::vector<GpuPackedMaterial> packed;
    const int safe_count = std::max(0, material_count);
    packed.reserve(static_cast<std::size_t>(safe_count));
    for (int q = 0; q < safe_count; ++q) {
        packed.push_back(
            pack_gpu_material(
                materials[
                    static_cast<std::size_t>(first_material + q)]));
    }
    return packed;
}

std::vector<GpuPackedQuadUv> pack_gpu_quad_uvs(
    const std::vector<GpuQuadUv>& uvs) {
    return pack_gpu_quad_uv_range(
        uvs,
        0,
        static_cast<int>(uvs.size()));
}

std::vector<GpuPackedQuadUv> pack_gpu_quad_uv_range(
    const std::vector<GpuQuadUv>& uvs,
    int first_uv,
    int uv_count) {
    validate_scalar_range(
        uvs,
        first_uv,
        uv_count,
        "GPU UV pack range exceeds source UVs");
    std::vector<GpuPackedQuadUv> packed;
    const int safe_count = std::max(0, uv_count);
    packed.reserve(static_cast<std::size_t>(safe_count));
    for (int q = 0; q < safe_count; ++q) {
        packed.push_back(
            pack_gpu_quad_uv(
                uvs[static_cast<std::size_t>(first_uv + q)]));
    }
    return packed;
}

std::vector<GpuMaterial> gpu_materials_from_records(
    const std::vector<std::int32_t>& material_records,
    int quad_count) {
    return gpu_materials_from_record_range(material_records, 0, quad_count);
}

std::vector<GpuMaterial> gpu_materials_from_record_range(
    const std::vector<std::int32_t>& material_records,
    int first_quad,
    int quad_count) {
    validate_record_range(
        material_records,
        first_quad,
        quad_count,
        k_gpu_hit_material_ints_per_quad,
        "GPU material record range exceeds source records");
    std::vector<GpuMaterial> gpu_materials(static_cast<std::size_t>(quad_count));
    for (int q = 0; q < quad_count; ++q) {
        const std::int32_t* material =
            material_records.data()
            + static_cast<std::size_t>(first_quad + q) * k_gpu_hit_material_ints_per_quad;
        gpu_materials[static_cast<std::size_t>(q)] = GpuMaterial{
            material[kWorldRtMaterialColor],
            material[kWorldRtMaterialFlags],
            material[kWorldRtMaterialLightEmission],
            material[kWorldRtMaterialLayer],
            material[kWorldRtMaterialSpriteIndex],
            material[kWorldRtMaterialSpriteHash],
            material[kWorldRtMaterialTintColor],
            material[kWorldRtMaterialAlphaCutoff],
            material[kWorldRtMaterialSourceFace],
            material[kWorldRtMaterialQuadDirection],
            material[kWorldRtMaterialTintIndex],
            material[kWorldRtMaterialFluidKind],
            material[kWorldRtMaterialBlockLight],
            material[kWorldRtMaterialSkyLight],
            material[kWorldRtMaterialRawBrightness],
            material[kWorldRtMaterialEmitterGroup]};
    }
    return gpu_materials;
}

std::vector<GpuQuadUv> gpu_uvs_from_records(
    const std::vector<float>& quad_uvs,
    int quad_count) {
    return gpu_uvs_from_record_range(quad_uvs, 0, quad_count);
}

std::vector<GpuQuadUv> gpu_uvs_from_record_range(
    const std::vector<float>& quad_uvs,
    int first_quad,
    int quad_count) {
    validate_record_range(
        quad_uvs,
        first_quad,
        quad_count,
        k_gpu_hit_uv_floats_per_quad,
        "GPU UV record range exceeds source records");
    std::vector<GpuQuadUv> gpu_uvs(static_cast<std::size_t>(quad_count));
    for (int q = 0; q < quad_count; ++q) {
        const float* uv =
            quad_uvs.data()
            + static_cast<std::size_t>(first_quad + q) * k_gpu_hit_uv_floats_per_quad;
        std::memcpy(
            gpu_uvs[static_cast<std::size_t>(q)].uv,
            uv,
            sizeof(float) * k_gpu_hit_uv_floats_per_quad);
    }
    return gpu_uvs;
}

}  // namespace renderer::scene
