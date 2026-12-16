#include "scene/baked_section_geometry.h"
#include "scene/geometry_payload_hash.h"
#include "texture_pack_fixture.h"

#include "asset/block_model.h"     // CubeFace
#include "asset/model_geometry.h"  // BakedQuad / BakedVertex

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using renderer::asset::BakedQuad;
using renderer::asset::BakedVertex;
using renderer::asset::CubeFace;
using renderer::scene::TintColorSource;
using renderer::scene::baked_section_geometry_world_rt_payload_size;
using renderer::scene::build_section_geometry_from_baked_quads;
using renderer::scene::WorldRtSectionPayload;

namespace {

int g_failures = 0;
constexpr int kWorldRtFlagLight = 32;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

// A south-facing quad (normal +z) with small known positions inside [0,16].
BakedQuad south_quad(const std::string& texture) {
    BakedQuad q;
    q.vertices[0] = BakedVertex{{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}};
    q.vertices[1] = BakedVertex{{1.0f, 0.0f, 1.0f}, {1.0f, 0.0f}};
    q.vertices[2] = BakedVertex{{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f}};
    q.vertices[3] = BakedVertex{{0.0f, 1.0f, 1.0f}, {0.0f, 1.0f}};
    q.normal = {0.0f, 0.0f, 1.0f};
    q.face = CubeFace::South;
    q.texture = renderer::asset::intern_texture(texture);
    q.tintindex = -1;
    q.cullface = CubeFace::South;
    return q;
}

BakedQuad south_quad_reversed(const std::string& texture) {
    BakedQuad q = south_quad(texture);
    std::swap(q.vertices[0], q.vertices[3]);
    std::swap(q.vertices[1], q.vertices[2]);
    return q;
}

std::string read_source_file(const std::filesystem::path& relative_path) {
    std::filesystem::path base = std::filesystem::current_path();
    for (int depth = 0; depth < 5; ++depth) {
        for (const std::filesystem::path& candidate_base : {base, base / "native"}) {
            std::ifstream file(candidate_base / relative_path, std::ios::binary);
            if (file) {
                std::ostringstream out;
                out << file.rdbuf();
                return out.str();
            }
        }
        if (!base.has_parent_path() || base.parent_path() == base) {
            break;
        }
        base = base.parent_path();
    }
    return {};
}

#include "baked_cutout_geometry_preservation_tests.inl"
#include "structured_material_geometry_tests.inl"
#include "alpha_coverage_geometry_tests.inl"

}  // namespace

int main() {
    test_actual_alpha_coverage();
    test_structured_material_geometry();
    test_authored_cutout_geometry_preservation();
    test_cutout_material_rows();
    check(
        baked_section_geometry_world_rt_payload_size() == sizeof(WorldRtSectionPayload),
        "ABI sentinel: baked geometry and caller agree on WORLD section payload size");

    // Layout + world-space translation for a section at (1,0,0) => origin x = 16.
    {
        std::vector<BakedQuad> quads = {south_quad("minecraft:block/stone")};
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads("dim:1,0,0", 1, 0, 0, quads);

        check(g.available, "single quad: available");
        check(g.quad_count == 1, "single quad: quad_count == 1");
        check(g.vertices.size() == 12, "single quad: 12 vertex floats");
        check(g.uvs.size() == 8, "single quad: 8 uv floats");
        check(g.materials.size() == 16, "single quad: 16 material ints");
        check(g.material_ids.size() == 1, "single quad: 1 material id");

        // Vertex 0 local (0,0,1) -> world (16,0,1) at section origin (16,0,0).
        check(g.vertices[0] > 15.999f && g.vertices[0] < 16.001f, "translate: v0.x == 16");
        check(g.vertices[1] > -0.001f && g.vertices[1] < 0.001f, "translate: v0.y == 0");
        check(g.vertices[2] > 0.999f && g.vertices[2] < 1.001f, "translate: v0.z == 1");
        // UVs pass through unchanged.
        check(g.uvs[0] == 0.0f && g.uvs[1] == 0.0f, "uv: v0 == (0,0)");

        // Material record fields (mirrors the old fallback path).
        check(g.materials[1] == 128, "material: texture-fallback flag set");
        check((g.materials[1] & kWorldRtFlagLight) == 0, "material: stone is not emissive");
        check(g.materials[2] == 0, "material: no emission level");
        check(g.materials[3] == 1, "material: solid layer");
        check(g.materials[4] == -1, "material: no sprite");
        check(g.materials[12] == 0 && g.materials[13] == 0, "material: no block or sky light");
        check(g.materials[14] == 0 && g.materials[15] == 0, "material: no packed lightmap");
        check(g.materials[8] == g.materials[9], "material: source_face == quad_direction");
    }

    // TEX-1: a configured pack that cannot resolve a texture yields the missing-texture
    // checkerboard, never an arbitrary per-block solid color.
    {
        const renderer::tests::TexturePackFixture pack;
        const auto store = pack.store();
        std::vector<BakedQuad> quads = {south_quad("minecraft:block/does_not_exist")};
        const WorldRtSectionPayload g = build_section_geometry_from_baked_quads(
            "dim:0,0,0", 0, 0, 0, quads, store, TintColorSource{});
        check(g.quad_count == 1, "missing texture: one quad");
        check(g.texture_slots.size() == 1, "missing texture: one texture slot");
        check(g.materials[4] >= 0, "missing texture: quad samples a texture (not untextured)");
        check((g.materials[1] & 128) == 0, "missing texture: no solid-fallback flag");
        const auto slot = static_cast<std::uint32_t>(g.materials[4]);
        check((store->facts(slot).flags & renderer::texture::kTextureFlagMissing) != 0,
              "missing texture: the store knows it is missing");
        bool has_magenta = false;
        if (const auto texels = store->texels(slot)) {
            for (std::size_t i = 0; i + 3 < texels->albedo.texels.size(); i += 4) {
                has_magenta = has_magenta
                    || (texels->albedo.texels[i] == 0xF8 && texels->albedo.texels[i + 1] == 0
                        && texels->albedo.texels[i + 2] == 0xF8);
            }
        }
        check(has_magenta, "missing texture: checkerboard contains magenta");
    }

    // Quads that name the same texture share its one slot, in a section and
    // across sections of one store, which loads it once.
    {
        const renderer::tests::TexturePackFixture pack;
        pack.texture("minecraft:block/stone", 1, 1, {0xFF336699u});
        const auto store = pack.store();
        BakedQuad shifted = south_quad("block/stone");
        for (BakedVertex& vertex : shifted.vertices) {
            vertex.position[2] += 1.0f;
        }
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads(
                "dim:0,0,0", 0, 0, 0, {south_quad("block/stone"), shifted}, store);
        const WorldRtSectionPayload other =
            build_section_geometry_from_baked_quads(
                "dim:1,0,0", 1, 0, 0, {south_quad("minecraft:block/stone")}, store);

        check(g.quad_count == 2, "shared texture: two quads survive");
        check(g.texture_slots.size() == 1, "shared texture: one slot per section");
        check(g.materials[4] == static_cast<std::int32_t>(g.texture_slots[0]) && g.materials[20] == g.materials[4],
              "shared texture: both materials name the slot");
        check(other.texture_slots == g.texture_slots, "shared texture: sections of one store share the slot");
        check(store->counters().textures == 1, "shared texture: the store loads it once");
        const auto texels = store->texels(g.texture_slots[0]);
        check(texels != nullptr && texels->albedo.texels == std::vector<std::uint8_t>{0x33, 0x66, 0x99, 0xFF},
              "shared texture: decoded texel preserved");
    }

    // Tinted model faces keep tint_index and accept an injected native tint color.
    {
        BakedQuad tinted = south_quad("minecraft:block/grass_block_top");
        tinted.tintindex = 0;
        int call_count = 0;
        int seen_tint = -1;
        int seen_x = -1;
        int seen_y = -1;
        int seen_z = -1;
        std::string seen_texture;
        const TintColorSource tint_source =
            [&](int tint_index, int block_x, int block_y, int block_z,
                renderer::asset::TextureHandle texture)
                -> std::optional<std::int32_t> {
                ++call_count;
                seen_tint = tint_index;
                seen_x = block_x;
                seen_y = block_y;
                seen_z = block_z;
                seen_texture = renderer::asset::texture_id(texture);
                return 0x336699;
            };
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads(
                "dim:1,0,2", 1, 0, 2, {tinted}, nullptr, tint_source);

        check(call_count == 1, "tint: resolver called once");
        check(seen_tint == 0, "tint: resolver sees tint index");
        check(seen_x == 16 && seen_y == 0 && seen_z == 32, "tint: resolver sees world block position");
        check(seen_texture == "minecraft:block/grass_block_top", "tint: resolver sees texture id");
        check(g.materials[6] == 0x336699, "tint: material tint color");
        check(g.materials[10] == 0, "tint: material tint index");
    }

    // Without a tint resolver, native-palette geometry must not pretend tint is solved.
    {
        BakedQuad tinted = south_quad("minecraft:block/oak_leaves");
        tinted.tintindex = 0;
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads(
                "dim:0,0,0", 0, 0, 0, {tinted}, nullptr, TintColorSource{});

        check(g.materials[6] == 0xFFFFFF, "tint unresolved: material tint stays white");
        check(g.materials[10] == 0, "tint unresolved: tint index preserved");
    }

    // Emission comes from the quad's block state, never its texture name; lightmap
    // fields stay zero.
    {
        BakedQuad lit = south_quad("minecraft:block/stone");
        lit.light_emission = 9;
        std::vector<BakedQuad> quads = {lit, south_quad("minecraft:block/lava_still")};
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads("dim:0,0,0", 0, 0, 0, quads);

        check(g.emitter_manifest.quads.size() == 1, "emitters: manifest stores the emitting quad");
        check((g.materials[1] & kWorldRtFlagLight) != 0, "emitters: state emission sets light flag");
        check(g.materials[2] == 9, "emitters: state emission level");
        check((g.materials[17] & kWorldRtFlagLight) == 0, "emitters: texture name alone emits nothing");
        check(g.materials[18] == 0, "emitters: no emission without state emission");
        for (int q = 0; q < 2; ++q) {
            const std::size_t base = static_cast<std::size_t>(q) * 16u;
            check(g.materials[base + 12u] == 0 && g.materials[base + 13u] == 0,
                  "emitters: no block or sky light");
            check(g.materials[base + 14u] == 0 && g.materials[base + 15u] == 0,
                  "emitters: no packed lightmap");
        }
    }

    // An element's own emission (an open eyeblossom's eyes) lights its quad
    // alone over a state that gives off none, and the higher of the two
    // levels where both do (a firefly bush's fireflies).
    {
        BakedQuad eyes = south_quad("minecraft:block/stone");
        eyes.element_emission = 15;
        BakedQuad fireflies = south_quad("minecraft:block/stone");
        fireflies.light_emission = 2;
        fireflies.element_emission = 15;
        std::vector<BakedQuad> quads = {eyes, south_quad("minecraft:block/dirt"), fireflies};
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads("dim:0,0,0", 0, 0, 0, quads);

        check((g.materials[1] & kWorldRtFlagLight) != 0 && g.materials[2] == 15,
              "element emission: lights its quad");
        check((g.materials[17] & kWorldRtFlagLight) == 0 && g.materials[18] == 0,
              "element emission: not the model's other quads");
        check(g.materials[34] == 15 && g.emitter_manifest.quads.size() == 2,
              "element emission: the higher level, a light of each");
    }

    // Distinct textures -> distinct material ids; same texture -> same id.
    {
        std::vector<BakedQuad> quads = {
            south_quad("minecraft:block/stone"),
            south_quad("minecraft:block/dirt"),
            south_quad("minecraft:block/stone"),
        };
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads("dim:0,0,0", 0, 0, 0, quads);
        check(g.quad_count == 3, "three quads: quad_count == 3");
        check(g.materials.size() == 48, "three quads: 48 material ints");
        check(g.material_ids[0] != g.material_ids[1], "ids: stone != dirt");
        check(g.material_ids[0] == g.material_ids[2], "ids: stone == stone");
    }

    // A section's identity includes the store its slots index: the same quads
    // drawn from another resource generation's textures are new geometry.
    {
        const std::string first = renderer::scene::geometry_hash({}, {}, {0, 1}, {}, 1, 0);
        const std::string second = renderer::scene::geometry_hash({}, {}, {0, 1}, {}, 2, 0);
        check(first != second, "payload hash: another texture store invalidates geometry");
    }

    if (g_failures == 0) {
        std::printf("native_baked_section_geometry_tests: all passed\n");
        return 0;
    }
    std::printf("native_baked_section_geometry_tests: %d failure(s)\n", g_failures);
    return 1;
}
