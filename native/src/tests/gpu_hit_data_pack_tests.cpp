#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

#include "../scene/gpu_hit_data.h"
#include "test_support.h"

namespace {

using renderer::tests::require;
using renderer::tests::require_equal;
using renderer::tests::require_equal_u64;
using renderer::tests::require_near;

void test_gpu_hit_data_range_packers_copy_only_requested_records() {
    std::vector<std::int32_t> material_records(3 * renderer::scene::k_gpu_hit_material_ints_per_quad);
    for (int q = 0; q < 3; ++q) {
        for (int m = 0; m < renderer::scene::k_gpu_hit_material_ints_per_quad; ++m) {
            material_records[
                static_cast<std::size_t>(q) * renderer::scene::k_gpu_hit_material_ints_per_quad
                + static_cast<std::size_t>(m)] = q * 100 + m;
        }
    }
    const std::vector<renderer::scene::GpuMaterial> material_range =
        renderer::scene::gpu_materials_from_record_range(material_records, 1, 1);
    require_equal(static_cast<int>(material_range.size()), 1, "material range pack size");
    require_equal(material_range[0].color, 100, "material range first field");
    require_equal(material_range[0].emitter_group, 115, "material range last field");

    std::vector<renderer::scene::GpuMaterial> material_rows(3);
    for (int q = 0; q < 3; ++q) {
        material_rows[static_cast<std::size_t>(q)].color = 200 + q;
        material_rows[static_cast<std::size_t>(q)].emitter_group = 300 + q;
    }
    const std::vector<renderer::scene::GpuPackedMaterial> packed_material_range =
        renderer::scene::pack_gpu_material_range(material_rows, 1, 1);
    require_equal(
        static_cast<int>(packed_material_range.size()),
        1,
        "direct material pack range size");
    require_equal(
        static_cast<int>(packed_material_range[0].color),
        201,
        "direct material pack range color");
    require_equal(
        packed_material_range[0].emitter_group,
        301,
        "direct material pack range light");

    std::vector<float> uv_records(3 * renderer::scene::k_gpu_hit_uv_floats_per_quad);
    for (int q = 0; q < 3; ++q) {
        for (int u = 0; u < renderer::scene::k_gpu_hit_uv_floats_per_quad; ++u) {
            uv_records[
                static_cast<std::size_t>(q) * renderer::scene::k_gpu_hit_uv_floats_per_quad
                + static_cast<std::size_t>(u)] = static_cast<float>(q * 10 + u);
        }
    }
    const std::vector<renderer::scene::GpuQuadUv> uv_range =
        renderer::scene::gpu_uvs_from_record_range(uv_records, 2, 1);
    require_equal(static_cast<int>(uv_range.size()), 1, "uv range pack size");
    require_near(uv_range[0].uv[0], 20.0f, "uv range first field");
    require_near(uv_range[0].uv[7], 27.0f, "uv range last field");

    std::vector<renderer::scene::GpuQuadUv> uv_rows(3);
    for (int q = 0; q < 3; ++q) {
        for (int u = 0; u < renderer::scene::k_gpu_hit_uv_floats_per_quad; ++u) {
            uv_rows[static_cast<std::size_t>(q)].uv[u] =
                static_cast<float>((q * renderer::scene::k_gpu_hit_uv_floats_per_quad + u) % 2);
        }
    }
    const std::vector<renderer::scene::GpuPackedQuadUv> packed_uv_range =
        renderer::scene::pack_gpu_quad_uv_range(uv_rows, 2, 1);
    const renderer::scene::GpuPackedQuadUv expected_packed_uv =
        renderer::scene::pack_gpu_quad_uv(uv_rows[2]);
    require_equal(
        static_cast<int>(packed_uv_range.size()),
        1,
        "direct uv pack range size");
    require_equal_u64(
        packed_uv_range[0].uv[0],
        expected_packed_uv.uv[0],
        "direct uv pack range first packed corner");

    bool rejected_bad_material_pack_range = false;
    try {
        (void)renderer::scene::pack_gpu_material_range(material_rows, 2, 2);
    } catch (const std::exception&) {
        rejected_bad_material_pack_range = true;
    }
    require(
        rejected_bad_material_pack_range,
        "invalid direct material pack ranges must throw before iterator overflow");

    bool rejected_bad_uv_pack_range = false;
    try {
        (void)renderer::scene::pack_gpu_quad_uv_range(uv_rows, 3, 1);
    } catch (const std::exception&) {
        rejected_bad_uv_pack_range = true;
    }
    require(
        rejected_bad_uv_pack_range,
        "invalid direct uv pack ranges must throw before iterator overflow");
}

void test_selected_gpu_hit_data_uses_compact_lossless_fields_and_unorm_uvs() {
    renderer::scene::GpuMaterial material{};
    material.color = static_cast<std::int32_t>(0xFFAABBCCu);
    material.flags = 0x1234;
    material.light_emission = 15;
    material.layer = 7;
    material.sprite_index = 42;
    material.sprite_hash = 0x10203040;
    material.tint_color = 0x336699;
    material.alpha_cutoff = 128;
    material.source_face = 5;
    material.quad_direction = 6;
    material.tint_index = -1;
    material.fluid_kind = 0x556677;
    material.block_light = 11;
    material.sky_light = 13;
    material.raw_brightness = 0x3456;
    material.emitter_group = 0x789ABC;

    const renderer::scene::GpuPackedMaterial packed =
        renderer::scene::pack_gpu_material(material);
    require_equal_u64(sizeof(packed), 48, "selected packed material stride");
    require_equal(static_cast<int>(packed.color), material.color, "packed material color");
    require_equal(packed.sprite_index, material.sprite_index, "packed material sprite index");
    require_equal(packed.sprite_hash, material.sprite_hash, "packed material sprite hash");
    require_equal(static_cast<int>(packed.tint_color), material.tint_color, "packed material tint");
    require_equal(packed.light_emission, material.light_emission, "packed material emission");
    require_equal(packed.fluid_kind, material.fluid_kind, "packed material fluid kind");
    require_equal(packed.emitter_group, material.emitter_group, "packed material emitter group");
    require_equal_u64(
        packed.flags_layer_alpha,
        0x80071234u,
        "packed material flags layer and alpha");
    require_equal_u64(
        packed.face_direction_tint,
        0xFFFF0605u,
        "packed material face direction and signed tint");
    require_equal_u64(
        packed.light_levels,
        0x34560D0Bu,
        "packed material block sky and raw light");

    renderer::scene::GpuQuadUv uv{};
    uv.uv[0] = 0.0f;
    uv.uv[1] = 1.0f;
    uv.uv[2] = 0.5f;
    uv.uv[3] = 0.25f;
    uv.uv[4] = 1.0f;
    uv.uv[5] = 0.0f;
    uv.uv[6] = -1.0f;
    uv.uv[7] = 2.0f;
    const renderer::scene::GpuPackedQuadUv packed_uv =
        renderer::scene::pack_gpu_quad_uv(uv);
    require_equal_u64(sizeof(packed_uv), 16, "selected packed UV stride");
    require_equal_u64(packed_uv.uv[0], 0xFFFF0000u, "packed UV corner zero");
    require_equal_u64(packed_uv.uv[1], 0x40008000u, "packed UV corner one");
    require_equal_u64(packed_uv.uv[2], 0x0000FFFFu, "packed UV corner two");
    require_equal_u64(packed_uv.uv[3], 0xFFFF0000u, "packed UV clamps corner three");
}

}  // namespace

int main() {
    try {
        test_gpu_hit_data_range_packers_copy_only_requested_records();
        test_selected_gpu_hit_data_uses_compact_lossless_fields_and_unorm_uvs();
        std::cout << "gpu_hit_data_pack_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gpu_hit_data_pack_tests failed: " << error.what() << "\n";
        return 1;
    }
}
