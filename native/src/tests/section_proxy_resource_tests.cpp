#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../scene/section_proxy_resources.h"
#include "../scene/world_rt_material_layout.h"
#include "section_scene_test_support.h"
#include "texture_pack_fixture.h"

namespace {

using namespace renderer::tests;

void test_native_section_proxy_resource_payload_packs_scene_data() {
    const renderer::scene::NativeSectionProxySlot slot =
        proxy_slot("1,2,-3", "source-a", "payload-a");

    const renderer::scene::SectionProxyResourcePayload payload =
        renderer::scene::build_section_proxy_resource_payload(slot);

    require_equal(static_cast<int>(payload.triangle_vertices.size()), 18, "proxy resource triangle float count");
    require_near(payload.triangle_vertices[0], 16.0f, "proxy resource first triangle x0");
    require_near(payload.triangle_vertices[7], 33.0f, "proxy resource first triangle y2");
    require_near(payload.triangle_vertices[15], 16.0f, "proxy resource second triangle x2");
    require_equal(static_cast<int>(payload.materials.size()), 1, "proxy resource material count");
    require_equal(static_cast<int>(payload.uvs.size()), 1, "proxy resource uv count");
}

renderer::scene::SectionEmitterQuad emitter_quad(
    const int quad_index,
    const int emission_level,
    const float area) {
    renderer::scene::SectionEmitterQuad quad{};
    quad.quad_index = quad_index;
    quad.emission_level = emission_level;
    // A unit square facing +z.
    const float corners[4][3] = {
        {16.0f, 32.0f, -48.0f},
        {17.0f, 32.0f, -48.0f},
        {17.0f, 33.0f, -48.0f},
        {16.0f, 33.0f, -48.0f}};
    for (int corner = 0; corner < 4; ++corner) {
        for (int axis = 0; axis < 3; ++axis) {
            quad.corners[corner][axis] = corners[corner][axis];
        }
    }
    quad.center[0] = 16.5f;
    quad.center[1] = 32.5f;
    quad.center[2] = -48.0f;
    quad.normal[1] = 0.0f;
    quad.normal[2] = 1.0f;
    quad.area = area;
    quad.rectangle = true;
    return quad;
}

void test_native_section_proxy_resource_payload_carries_usable_emitters_for_its_row() {
    renderer::scene::NativeSectionProxySlot slot =
        proxy_slot("1,2,-3", "source-a", "payload-a");
    slot.emitter_manifest.built = true;
    slot.emitter_manifest.source_quad_count = slot.quad_count;
    slot.emitter_manifest.quads = {
        emitter_quad(0, 12, 1.0f),
        emitter_quad(0, 15, 0.0f),
        emitter_quad(slot.quad_count, 15, 1.0f)};

    const renderer::scene::SectionHitBlob blob =
        renderer::scene::build_section_proxy_resource_payload(slot).hit_blob;
    require_equal(blob.layout.emitter_count, 1, "only the usable emitter travels with the section");
    renderer::scene::GpuSectionEmitter emitter{};
    std::memcpy(&emitter, blob.bytes.data() + blob.layout.emitters_offset, sizeof(emitter));
    require(emitter.merge[0] == 0 && blob.layout.merged_light_count == 0 && emitter.merge[3] == 12,
        "an emitter names its level, and no merged lights where no faces merge");
    // 133,334 x 5/21 cd/m^2 at level 15, by the square of the level: 20317.56
    // cd/m^2 for white. Without a texture it shows Minecraft's missing
    // texture, half sRGB (248, 0, 248), decoded per IEC 61966-2-1.
    const float magenta = 0.5f * std::pow((248.0f / 255.0f + 0.055f) / 1.055f, 2.4f);
    const float luminance = (0.2126f + 0.0722f) * magenta;
    require(
        std::abs(emitter.normal_power[3] / (20317.562f * luminance) - 1.0f) < 1.0e-5f,
        "an emitter's intensity is its area times its luminance");
    require(emitter.material[1] == 0x00FF00FF, "an emitter without its texture gives off the missing texture's light");
    // Corners half a metre off its centre on each axis, the farthest
    // sqrt(1/2) m away; picked by its intensity.
    require(
        emitter.corners[0][0] == -0.5f && emitter.corners[0][1] == -0.5f
            && emitter.corners[0][2] == 0.0f && emitter.corners[2][0] == 0.5f
            && emitter.corners[2][1] == 0.5f && emitter.corners[3][0] == -0.5f
            && emitter.corners[3][1] == 0.5f && emitter.corners[3][2] == 0.0f,
        "an emitter carries its corners about its centre");
    require(
        std::abs(emitter.corners[0][3] - 0.70710678f) < 1.0e-6f && emitter.corners[1][3] == 1.0f
            && emitter.corners[3][3] == 1.0f && emitter.corners[2][3] == emitter.normal_power[3],
        "an emitter carries its bounding radius, whether it is a rectangle, its normal cone and its pick weight");

    const std::uint64_t blob_address = 0x10000;
    const renderer::scene::GpuSectionHitEntry row =
        renderer::scene::section_hit_entry(blob_address, blob.layout);
    require(
        row.emitter_count == 1
            && row.materials + row.emitters_offset == blob_address + blob.layout.emitters_offset,
        "a section's row locates its emitters");

    // On a cut-out texture (cutoff 128), a white texel of alpha 128 shows at
    // full strength and one of alpha 0 is cut out: the quad gives off half of
    // white, in linear terms.
    const TexturePackFixture pack;
    pack.texture("minecraft:block/half_white", 2, 1, {0x80FFFFFFu, 0x00FFFFFFu});
    pack.texture("minecraft:block/dark", 2, 1, {0xFF060606u, 0xFF060606u});
    slot.textures = pack.store();
    const std::uint32_t half_white =
        slot.textures->acquire(renderer::asset::intern_texture("minecraft:block/half_white"));
    const std::uint32_t dark =
        slot.textures->acquire(renderer::asset::intern_texture("minecraft:block/dark"));
    slot.materials[renderer::scene::kWorldRtMaterialAlphaCutoff] = 128;
    renderer::scene::SectionEmitterQuad textured = emitter_quad(0, 12, 1.0f);
    textured.sprite_index = static_cast<int>(half_white);
    slot.emitter_manifest.quads = {textured};
    const renderer::scene::SectionHitBlob textured_blob =
        renderer::scene::build_section_proxy_resource_payload(slot).hit_blob;
    std::memcpy(
        &emitter,
        textured_blob.bytes.data() + textured_blob.layout.emitters_offset,
        sizeof(emitter));
    // White light at half a white quad's intensity.
    require(
        emitter.material[1] == 0xFFFFFF
            && std::abs(emitter.normal_power[3] / 10158.781f - 1.0f) < 1.0e-6f,
        "an emitter gives off the mean of what its texels show");
    // Opaque sRGB (6, 6, 6) is linear 6 / 255 / 12.92 (IEC 61966-2-1), which
    // 8 linear bits would round to nothing.
    textured.sprite_index = static_cast<int>(dark);
    slot.emitter_manifest.quads = {textured};
    const renderer::scene::SectionHitBlob dark_blob =
        renderer::scene::build_section_proxy_resource_payload(slot).hit_blob;
    std::memcpy(
        &emitter,
        dark_blob.bytes.data() + dark_blob.layout.emitters_offset,
        sizeof(emitter));
    require(
        std::abs(emitter.normal_power[3] / (20317.562f * 6.0f / 255.0f / 12.92f) - 1.0f) < 1.0e-5f,
        "a dark emitter keeps its light");

    // A 1x1 emission map over a 2x1 albedo whose left texel is clear: a
    // quad that shows only the left half shows nothing and lights nothing;
    // one that shows the right half glows white over all of itself.
    pack.texture("minecraft:block/half_clear", 2, 1, {0x00FFFFFFu, 0xFFFFFFFFu});
    pack.texture("minecraft:block/half_clear_s", 1, 1, {0xFE000000u});
    renderer::scene::SectionEmitterQuad masked = emitter_quad(0, 12, 1.0f);
    masked.material_flags = renderer::scene::kWorldRtFlagEmissionMasked;
    masked.sprite_index = static_cast<int>(
        slot.textures->acquire(renderer::asset::intern_texture("minecraft:block/half_clear")));
    slot.emitter_manifest.quads = {masked};
    slot.uvs = {0.0f, 0.0f, 0.5f, 0.0f, 0.5f, 1.0f, 0.0f, 1.0f};
    require_equal(
        renderer::scene::build_section_proxy_resource_payload(slot).hit_blob.layout.emitter_count,
        0,
        "a quad that shows only clear texels gives no light");
    slot.uvs = {0.5f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.5f, 1.0f};
    const renderer::scene::SectionHitBlob shown_blob =
        renderer::scene::build_section_proxy_resource_payload(slot).hit_blob;
    require_equal(shown_blob.layout.emitter_count, 1, "a quad that shows the white texel gives one light");
    std::memcpy(&emitter, shown_blob.bytes.data() + shown_blob.layout.emitters_offset, sizeof(emitter));
    require(
        emitter.material[1] == 0xFFFFFF
            && std::abs(emitter.normal_power[3] / 20317.562f - 1.0f) < 1.0e-5f,
        "it glows white over its whole area");
    slot.uvs = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};

    // A 2x1 emission map whose left texel alone glows: the quad gives off
    // half of white over all of itself, and its cells cover the left half,
    // 1/4 of its first triangle (UVs (0, 0), (1, 0), (1, 1)) and 3/4 of its
    // second.
    pack.texture("minecraft:block/half_glow", 2, 1, {0xFFFFFFFFu, 0xFFFFFFFFu});
    pack.texture("minecraft:block/half_glow_s", 2, 1, {0xFE000000u, 0xFF000000u});
    masked.sprite_index = static_cast<int>(
        slot.textures->acquire(renderer::asset::intern_texture("minecraft:block/half_glow")));
    slot.emitter_manifest.quads = {masked};
    const renderer::scene::SectionHitBlob half_blob =
        renderer::scene::build_section_proxy_resource_payload(slot).hit_blob;
    require_equal(half_blob.layout.emitter_count, 1, "a quad that glows in half gives one light");
    std::memcpy(&emitter, half_blob.bytes.data() + half_blob.layout.emitters_offset, sizeof(emitter));
    renderer::scene::GpuEmitterCellsHeader cells{};
    std::memcpy(&cells,
        half_blob.bytes.data() + half_blob.layout.emitters_offset + static_cast<std::size_t>(emitter.merge[2]),
        sizeof(cells));
    require(
        std::abs(emitter.normal_power[3] / (20317.562f * 0.5f) - 1.0f) < 1.0e-5f
            && half_blob.layout.emitters_offset + static_cast<std::uint32_t>(emitter.merge[2])
                == half_blob.layout.emitter_cells_offset
            && std::abs(cells.covered[0] - 0.25f) < 1.0e-4f && std::abs(cells.covered[1] - 0.75f) < 1.0e-4f,
        "it gives off half of white, drawn over the half that glows");

    slot.emitter_manifest.source_quad_count = slot.quad_count + 1;
    require_equal(
        renderer::scene::build_section_proxy_resource_payload(slot).hit_blob.layout.emitter_count,
        0,
        "a manifest that does not match its section brings no emitters");
}

void test_native_section_proxy_resource_commit_sets_blas_and_hit_data() {
    renderer::scene::NativeSectionProxySlot slot =
        proxy_slot("1,2,-3", "source-a", "payload-a");
    std::uint64_t generation = 100;
    std::uint64_t access_generation = 200;

    renderer::scene::SectionProxyBuiltResources resources{};
    resources.blas.handle = fake_handle<VkAccelerationStructureKHR>(0x1001);
    resources.blas.storage_buffer = fake_handle<VkBuffer>(0x1002);
    resources.blas.storage_memory = fake_handle<renderer::device::GpuAllocation>(0x1003);
    resources.blas.storage_size = 4096;
    resources.blas.address = 0xABCDEF;
    resources.blas.vertex_buffer = fake_handle<VkBuffer>(0x1004);
    resources.blas.vertex_memory = fake_handle<renderer::device::GpuAllocation>(0x1005);
    resources.blas.vertex_size = 216;
    resources.blas.build_gpu_micros = 31;
    resources.blas.upload_gpu_micros = 17;
    resources.blas.scratch_bytes = 8192;
    resources.blas.triangle_count = 2;
    resources.hit_data.material_buffer = fake_handle<VkBuffer>(0x2001);
    resources.hit_data.material_memory = fake_handle<renderer::device::GpuAllocation>(0x2002);
    resources.hit_data.material_size = 64;
    resources.hit_data.uv_buffer = fake_handle<VkBuffer>(0x2003);
    resources.hit_data.uv_memory = fake_handle<renderer::device::GpuAllocation>(0x2004);
    resources.hit_data.uv_size = 32;
    resources.hit_data.upload_gpu_micros = 17;
    resources.hit_data.material_count = 1;
    resources.hit_data.uv_count = 1;

    renderer::scene::commit_section_proxy_resources(
        slot,
        resources,
        generation,
        access_generation);

    require(slot.blas.built, "proxy resource commit should mark blas built");
    require(slot.hit_data.built, "proxy resource commit should mark hit-data built");
    require_equal_u64(generation, 102, "proxy resource commit generation");
    require_equal_u64(access_generation, 202, "proxy resource commit access generation");
    require(slot.blas.dimension == slot.dimension, "proxy resource commit blas dimension");
    require(slot.blas.section_key == "1,2,-3", "proxy resource commit blas section key");
    require(slot.blas.payload_hash == slot.blas_hash, "proxy resource commit blas payload hash");
    require(slot.blas.handle == resources.blas.handle, "proxy resource commit blas handle");
    require(slot.blas.vertex_buffer == resources.blas.vertex_buffer, "proxy resource commit vertex buffer");
    require_equal(static_cast<int>(slot.blas.storage_size), 4096, "proxy resource commit blas storage size");
    require_equal_u64(slot.blas.build_gpu_micros, 31, "proxy resource commit blas build micros");
    require_equal_u64(slot.blas.upload_gpu_micros, 17, "proxy resource commit blas upload micros");
    require_equal(slot.blas.triangle_count, 2, "proxy resource commit triangle count");
    require(slot.hit_data.dimension == slot.dimension, "proxy resource commit hit-data dimension");
    require(slot.hit_data.section_key == "1,2,-3", "proxy resource commit hit-data section key");
    require(slot.hit_data.payload_hash == "payload-a", "proxy resource commit hit-data payload hash");
    require(slot.hit_data.material_buffer == resources.hit_data.material_buffer, "proxy resource commit material buffer");
    require_equal(static_cast<int>(slot.hit_data.material_size), 64, "proxy resource commit material size");
    require_equal(slot.hit_data.material_count, 1, "proxy resource commit material count");
    require_equal(slot.hit_data.uv_count, 1, "proxy resource commit uv count");
}

}  // namespace

int main() {
    try {
        test_native_section_proxy_resource_payload_packs_scene_data();
        test_native_section_proxy_resource_payload_carries_usable_emitters_for_its_row();
        test_native_section_proxy_resource_commit_sets_blas_and_hit_data();
    } catch (const std::exception& error) {
        std::cerr << "section_proxy_resource_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "section_proxy_resource_tests passed\n";
    return 0;
}
