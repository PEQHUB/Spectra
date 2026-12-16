#ifndef NATIVE_RENDERER_SCENE_WORLD_RT_MATERIAL_LAYOUT_H
#define NATIVE_RENDERER_SCENE_WORLD_RT_MATERIAL_LAYOUT_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace renderer::scene {

constexpr int kWorldRtVertexFloatsPerQuad = 12;
constexpr int kWorldRtUvFloatsPerQuad = 8;
constexpr int kWorldRtMaterialIntsPerQuad = 16;
constexpr int kWorldRtPbrMapRecordInts = 8;

constexpr std::int32_t kWorldRtFlagTranslucent = 2;
constexpr std::int32_t kWorldRtFlagCutout = 4;
// The quad is the surface of a fluid (mesh/section_fluid_mesher.h): its
// material's fluid kind names which (kWorldRtFluidWater, kWorldRtFluidLava).
constexpr std::int32_t kWorldRtFlagFluid = 16;
constexpr std::int32_t kWorldRtFlagLight = 32;
constexpr std::int32_t kWorldRtFlagTextureFallback = 128;
constexpr std::int32_t kWorldRtFlagTextureSampled = 256;
// Set on the GPU copy alone (pack_section_hit_blob): the quad is one of its
// section's emitters, which the frame's light buffer holds while the section
// is selected (shaders/world_rt_lights.comp).
constexpr std::int32_t kWorldRtFlagSampledLight = 512;
// The quad's block state gives off light and its emission maps (GOAL.md G2)
// say which texels: only the texels its LabPBR specular map marks glow, at
// the state's level (shaders/world_rt.rchit), and only they light the scene
// (section_proxy_resources.cpp).
constexpr std::int32_t kWorldRtFlagEmissionMasked = 1024;
// The quad lies over the quad just before it in its section, an opaque one it
// covers corner for corner with the same UVs (asset::BakedQuad::layer:
// grass_block's tinted side overlay). The two are one opaque surface: rays
// meet this quad, whose texel shows where it is opaque and the one under it
// elsewhere, both displaced by the heights under it
// (shaders/rtxpt/path_tracer_surface_bridge_minecraft.hlsli).
constexpr std::int32_t kWorldRtFlagLayer = 2048;
// A thin non-block particle billboard (bubbles, underwater specks, smoke,
// splashes, snow): scatters light from both sides so upward-looking views do
// not turn backlit particles black.
constexpr std::int32_t kWorldRtFlagParticleThin = 4096;
constexpr std::int32_t kWorldRtFlagIce = 8192;
// Last two flag bits, below the layer byte in GpuPackedMaterial.
constexpr std::int32_t kWorldRtRoughnessShift = 14;

constexpr std::int32_t kWorldRtAlphaCutoff = 128;

// WorldRtMaterialRecord.fluid_kind: r2_packet.h's R2_FLUID_KIND_* values in
// its low two bits. A water quad whose surface moves at a corner sets
// kWorldRtFluidFlowing, and from bit kWorldRtFluidCornerShift up it holds a
// code of kWorldRtFluidCornerBits for each corner, in its quad's order
// (shaders/rtxpt/minecraft_scene.hlsli): on a top, the way its surface flows
// there, which every quad meeting there shares (mesh/section_fluid_mesher.cpp),
// 0 where it lies still, else kWorldRtFluidCornerMoving and its direction in
// 64 steps of the turn from east toward south. The trace carries the waves
// along it (shaders/rtxpt/minecraft_water.hlsli, WaveSlopes). On a side, how
// much of the water about the corner falls, 127 times the share, 0 beside
// still water: the trace runs the waves down falling water's sides
// (FallingWaterNormal).
constexpr std::int32_t kWorldRtFluidNone = 0;
constexpr std::int32_t kWorldRtFluidWater = 1;
constexpr std::int32_t kWorldRtFluidLava = 2;
constexpr std::int32_t kWorldRtFluidKindMask = 3;
constexpr std::int32_t kWorldRtFluidFlowing = 4;
constexpr std::int32_t kWorldRtFluidCornerShift = 3;
constexpr std::int32_t kWorldRtFluidCornerBits = 7;
constexpr std::int32_t kWorldRtFluidCornerMoving = 64;

// A top corner's code for its unit flow (x, z); 0 for none.
inline std::int32_t world_rt_water_flow_code(const float x, const float z) {
    if (x == 0.0f && z == 0.0f) {
        return 0;
    }
    const double turn = std::atan2(static_cast<double>(z), static_cast<double>(x)) / 6.283185307179586;
    return kWorldRtFluidCornerMoving | (static_cast<std::int32_t>(std::lround(turn * 64.0)) & 63);
}

// The fluid kind's bits that hold a corner's code, with kWorldRtFluidFlowing
// where the code moves.
inline std::int32_t world_rt_water_corner_code(const int corner, const std::int32_t code) {
    return code == 0 ? 0 : kWorldRtFluidFlowing | (code << (kWorldRtFluidCornerShift + kWorldRtFluidCornerBits * corner));
}

// A water top's or bottom's UVs (mesh/section_fluid_mesher.cpp): water's
// texture is never read (shaders/rtxpt/path_tracer_surface_bridge_minecraft.hlsli),
// so each corner's pair holds the slope of the surface there, dh/dx and
// dh/dz, each as the unorm16 code 32768 + 16384 times it (|slope| < 2). The
// code 32768, level water's, reads back as exactly 0
// (shaders/rtxpt/minecraft_scene.hlsli, WaterCornerSlope).
inline float world_rt_water_slope_uv(const float slope) {
    const long code = std::clamp(std::lround(slope * 16384.0f) + 32768L, 0L, 65535L);
    return static_cast<float>(code) / 65535.0f;
}

// A UV's unorm16 code, lround(clamp(value, 0, 1) * 65535), without the library
// call per coordinate: the product lies in [0, 65535], so truncation is its
// floor and the fraction left is exact (Sterbenz), and rounding up from one
// half is lround's rounding there. NaN keeps lround's answer.
inline std::uint32_t world_rt_unorm16(const float value) {
    const float scaled = std::clamp(value, 0.0f, 1.0f) * 65535.0f;
    if (!(scaled >= 0.0f)) {
        return static_cast<std::uint32_t>(std::lround(scaled));
    }
    const auto whole = static_cast<std::uint32_t>(scaled);
    return whole + (scaled - static_cast<float>(whole) >= 0.5f ? 1u : 0u);
}

constexpr std::int32_t kWorldRtLayerSolid = 1;
constexpr std::int32_t kWorldRtLayerCutout = 2;
constexpr std::int32_t kWorldRtLayerTranslucent = 3;

enum WorldRtMaterialField : int {
    kWorldRtMaterialColor = 0,
    kWorldRtMaterialFlags = 1,
    kWorldRtMaterialLightEmission = 2,
    kWorldRtMaterialLayer = 3,
    // The quad's texture: its slot in the section's texture store
    // (texture/texture_store.h).
    kWorldRtMaterialSpriteIndex = 4,
    kWorldRtMaterialSpriteHash = 5,
    kWorldRtMaterialTintColor = 6,
    kWorldRtMaterialAlphaCutoff = 7,
    kWorldRtMaterialSourceFace = 8,
    kWorldRtMaterialQuadDirection = 9,
    kWorldRtMaterialTintIndex = 10,
    kWorldRtMaterialFluidKind = 11,
    kWorldRtMaterialBlockLight = 12,
    kWorldRtMaterialSkyLight = 13,
    kWorldRtMaterialRawBrightness = 14,
    kWorldRtMaterialEmitterGroup = 15,
};

struct WorldRtMaterialRecord {
    std::int32_t color = 0;
    std::int32_t flags = 0;
    std::int32_t light_emission = 0;
    std::int32_t layer = kWorldRtLayerSolid;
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
    // The black-body group an emitting quad gives off its light in: 0 for its
    // texture's own colour (material/black_body_emitters.h).
    std::int32_t emitter_group = 0;
};

// A LabPBR map in a frame row's own pixel table (the entity and particle
// rows' texture pools, which keep their texels until they move onto the
// texture store). width/height describe one frame, source_width/height the
// whole image.
struct WorldRtPbrMapRecord {
    std::int32_t pixel_offset = 0;
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::int32_t source_width = 0;
    std::int32_t source_height = 0;
    std::int32_t frame_count = 0;
    std::int32_t flags = 0;
    std::int32_t reserved = 0;
};

// WorldRtPbrMapRecord.flags, as world_rt_material.glsl reads them: the map
// has pixels; it is RADSER2's own, whose emission marks the glowing texels of
// emitting blocks and lights nothing else.
constexpr std::int32_t kWorldRtPbrMapFlagValid = 1;
constexpr std::int32_t kWorldRtPbrMapFlagRadser2Materials = 2;

static_assert(
    sizeof(WorldRtPbrMapRecord)
        == static_cast<std::size_t>(kWorldRtPbrMapRecordInts) * sizeof(std::int32_t),
    "WORLD RT PBR map record GPU stride changed");

inline void append_world_rt_material_record(
    const WorldRtMaterialRecord& record,
    std::vector<std::int32_t>& materials) {
    const std::size_t required =
        materials.size() + static_cast<std::size_t>(kWorldRtMaterialIntsPerQuad);
    if (materials.capacity() < required) {
        const std::size_t doubled = materials.capacity() == 0u
            ? required
            : materials.capacity() * 2u;
        materials.reserve(std::max(required, doubled));
    }
    const std::array<std::int32_t, kWorldRtMaterialIntsPerQuad> values{
        record.color,
        record.flags,
        record.light_emission,
        record.layer,
        record.sprite_index,
        record.sprite_hash,
        record.tint_color & 0xFFFFFF,
        record.alpha_cutoff,
        record.source_face,
        record.quad_direction,
        record.tint_index,
        record.fluid_kind,
        record.block_light,
        record.sky_light,
        record.raw_brightness,
        record.emitter_group};
    materials.insert(materials.end(), values.begin(), values.end());
}

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_WORLD_RT_MATERIAL_LAYOUT_H
