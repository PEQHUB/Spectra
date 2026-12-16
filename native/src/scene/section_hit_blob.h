#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gpu_hit_data.h"
#include "light_tree.h"

namespace renderer::scene {

// The luminance of a white texel of a block that emits light at a level
// (cd/m^2). At level 15 it is 5/21 of the luminous solar constant's lux,
// 133,334 lx above the atmosphere (Darula, Kittler and Gueymard 2005, as
// frame/world_rt_sky.cpp has it): 31,746 cd/m^2. That ratio is Caustica's
// balance of block light against its sun of 128 klx, also a value above the
// atmosphere. A white texel at level 14, a torch's level, then shines at
// 2.77e4 cd/m^2, nearly three times a candle flame's luminance (about
// 1e4 cd/m^2, National Physical Laboratory, "Typical luminances"). The
// luminance goes with the square of the level, so a source's reach under the
// inverse-square law grows with its level as Minecraft's light does.
// shaders/world_rt_material.glsl (kFullLevelLuminance, emitterLuminance)
// holds the same.
inline float emitter_luminance(const int level) {
    constexpr float kFullLevelLuminance = 133334.0f * 5.0f / 21.0f;
    const float relative = static_cast<float>(level) / 15.0f;
    return kFullLevelLuminance * relative * relative;
}

// One light of a section, an emitter quad, uploaded with its hit records;
// next-event estimation draws it through the section's light tree
// (shaders/world_rt_emitters.glsl). A quad whose block glows only where its
// emission maps mark (kWorldRtFlagEmissionMasked) gives off the mean over
// all of it, and its cells (GpuEmitterCell) say where it glows.
struct GpuSectionEmitter {
    // centre (the mean of the corners) in world space, area (m^2)
    float center_area[4]{};
    // unit normal of the side the quad faces; area x emitter_luminance (the
    // luminous intensity along it of a white quad, cd) times its texels' mean
    // luminance: the quad's luminous intensity
    float normal_power[4]{};
    // corners 0 to 3 less the centre; w: the farthest corner's distance from
    // the centre (m), 1 when the quad is a rectangle else 0, the intensity
    // (cd), by which the hit shaders pick it, and the cosine of the
    // half-angle of the cone about the normal that holds its triangles'
    // normals (1 when it is planar)
    float corners[4][4]{};
    // x: bytes from the row's first emitter to its merged lights
    // (scene/emitter_merge.h), 0 when it has none; y: the index among them
    // of the light that holds this one; z: a masked quad's, bytes from the
    // first light of the array that holds this one to its cells, which
    // pack_section_hit_blob sets from their place among the section's; w:
    // the emission level.
    std::int32_t merge[4]{};
    // flags; the light's colour: the mean over the quad of its texels, linear
    // 0xRRGGBB with its largest channel 255, and above bit 24 the quad's
    // black-body group (material/black_body_emitters.h), whose colour the
    // shaders give it instead while the group glows as one; texture slot;
    // quad index
    std::int32_t material[4]{};
};

static_assert(sizeof(GpuSectionEmitter) == 128, "section emitter GPU stride changed");

// Where a masked emitter glows (scene/emitter_cells.h): for each of its
// triangles, corners 0, 1, 2 and 0, 2, 3 as its BLAS holds them, the parts
// its glowing texels cover, which next-event estimation draws by their area.
// A block is this header, the first triangle's cells, then the second's.
struct GpuEmitterCellsHeader {
    // Each triangle's cells, and the part of its area they cover.
    std::uint32_t count[2]{};
    float covered[2]{};
};

// A cell: a triangle within its emitter's, its corners as barycentrics
// (b1, b2) of that triangle's second and third corners, as the hit shaders
// interpolate UVs (HitUv), each a unorm16 pair with b1 low; the area of the
// triangle's cells up to this one's end over all of theirs; and what it
// gives off, as a GpuSectionEmitter does: its colour (material[1]) and its
// luminance (normal_power[3] / center_area[3], cd/m^2).
struct GpuEmitterCell {
    std::uint32_t corners[3]{};
    float cumulative = 0.0f;
    std::int32_t colour = 0;
    float luminance = 0.0f;
};

static_assert(sizeof(GpuEmitterCellsHeader) == 16, "emitter cells header GPU stride changed");
static_assert(sizeof(GpuEmitterCell) == 24, "emitter cell GPU stride changed");

// Per-quad hit records for one section, uploaded once with its BLAS. The
// blob is appended after the BLAS positions in the same vertex buffer, so it
// shares that buffer's staging upload, residency budget and frame-retire
// lifetime. Offsets are bytes from the blob start; every region is 16-byte
// aligned for GLSL buffer references. Textures live in the texture store the
// row names, not here.
struct SectionHitBlobLayout {
    std::uint32_t materials_offset = 0;       // GpuPackedMaterial[quad_count]
    std::uint32_t uvs_offset = 0;             // GpuPackedQuadUv[quad_count]
    std::uint32_t emitters_offset = 0;        // GpuSectionEmitter[emitter_count]
                                              // then GpuLightTreeNode[light_node_count]
    std::int32_t quad_count = 0;
    std::int32_t emitter_count = 0;
    // The section's light tree (light_tree.h), its leaves indexing the
    // emitters, and the bounds its root holds: none without emitters.
    std::int32_t light_node_count = 0;
    LightTreeBounds light_root{};
    // The emitters merged (scene/emitter_merge.h), after the light tree's
    // nodes: none when no two faces merge.
    std::uint32_t merged_lights_offset = 0;
    std::int32_t merged_light_count = 0;
    // The masked emitters' cells (GpuEmitterCellsHeader), after the merged
    // lights: none without masked emitters.
    std::uint32_t emitter_cells_offset = 0;
    std::uint32_t size = 0;
    // From the BLAS positions the blob follows to the blob's start.
    std::uint32_t positions_offset = 0;
    // The texture store the materials' slots index: the device addresses of
    // its records and tick tables (texture/texture_store.h); 0 for none.
    std::uint64_t texture_records = 0;
    std::uint64_t texture_animations = 0;
};

struct SectionHitBlob {
    SectionHitBlobLayout layout{};
    std::vector<std::byte> bytes;
};

// One section-table row, read by the hit shaders at gl_InstanceCustomIndexEXT.
// std430 layout; mirrors SectionHitEntry in native/shaders/world_rt_section_table.glsl.
// Addresses are absolute device addresses of each blob region.
struct GpuSectionHitEntry {
    std::uint64_t materials = 0;
    std::uint64_t uvs = 0;
    // A frame row's own texture pool (entities, particles): its sprite
    // records and texels, and LabPBR map records and texels. Zero in rows
    // whose textures are in a texture store, but where the relief surface has
    // carved the section's blocks (rtxpt/relief_surface.h): there
    // sprite_records is the device address of its shells
    // (shaders/rtxpt/minecraft_relief_surface.h: RELIEF_SHELL_BYTES each,
    // then their boxes) and sprite_record_count their number; and where it
    // dropped the section's plants onto the carving under them, sprite_pixels
    // is the address of the positions its BLAS's first geometry was built
    // from (three float3 a triangle), else 0.
    std::uint64_t sprite_records = 0;
    std::uint64_t sprite_pixels = 0;
    std::uint64_t pbr_records = 0;
    std::uint64_t pbr_pixels = 0;
    // The texture store the row's texture slots index: its records
    // (texture/texture_store.h GpuTextureRecord) and tick tables. Zero in a
    // frame row with a pool of its own.
    std::uint64_t texture_records = 0;
    std::uint64_t texture_animations = 0;
    std::int32_t quad_count = 0;
    std::int32_t sprite_record_count = 0;
    std::int32_t sprite_pixel_count = 0;
    std::int32_t pbr_record_count = 0;
    std::int32_t pbr_pixel_count = 0;
    // The section's emitters, in bytes from materials (one blob holds both),
    // and right after them its light tree's nodes.
    std::uint32_t emitters_offset = 0;
    std::int32_t emitter_count = 0;
    // The BLAS positions (three float3 per triangle, no index buffer), in
    // bytes before materials (one vertex buffer holds both); 0 for none.
    std::uint32_t positions_offset = 0;
};

static_assert(sizeof(GpuSpriteRecord) == 16, "sprite record GPU stride changed");
static_assert(sizeof(WorldRtPbrMapRecord) == 32, "PBR map record GPU stride changed");
static_assert(sizeof(GpuSectionHitEntry) == 96, "section table GPU stride changed");

namespace section_hit_blob_detail {

constexpr std::size_t kRegionAlignment = 16;

inline std::size_t aligned(const std::size_t value) {
    return (value + kRegionAlignment - 1) / kRegionAlignment * kRegionAlignment;
}

inline std::uint32_t checked_u32(const std::size_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("section-hit-blob-too-large");
    }
    return static_cast<std::uint32_t>(value);
}

inline std::int32_t checked_count(const std::size_t value) {
    if (value > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("section-hit-blob-count-too-large");
    }
    return static_cast<std::int32_t>(value);
}

template <typename T>
std::uint32_t append_region(std::vector<std::byte>& bytes, const T* data, const std::size_t count) {
    const std::size_t offset = aligned(bytes.size());
    bytes.resize(offset + count * sizeof(T));
    if (count > 0) {
        std::memcpy(bytes.data() + offset, data, count * sizeof(T));
    }
    return checked_u32(offset);
}

}  // namespace section_hit_blob_detail

// Byte offset of the hit blob inside a vertex buffer that starts with
// vertex_bytes of BLAS positions.
inline std::uint64_t section_hit_blob_offset(const std::uint64_t vertex_bytes) {
    return section_hit_blob_detail::aligned(static_cast<std::size_t>(vertex_bytes));
}

// Materials name their textures by slots of the section's texture store. The
// blob follows position_bytes of BLAS positions in their vertex buffer. A
// masked emitter's merge[2] gives its cells' place in emitter_cells, which
// the blob's emitters and merged lights then give from their own arrays.
inline SectionHitBlob pack_section_hit_blob(
    const std::size_t position_bytes,
    const std::vector<GpuMaterial>& materials,
    const std::vector<GpuQuadUv>& uvs,
    const std::vector<GpuSectionEmitter>& emitters = {},
    const LightTree& light_tree = {},
    const std::vector<GpuSectionEmitter>& merged_lights = {},
    const std::vector<std::byte>& emitter_cells = {}) {
    const std::vector<GpuLightTreeNode>& light_nodes = light_tree.nodes;
    using namespace section_hit_blob_detail;
    // A quad without both a material and UVs is a miss in the shader.
    const std::size_t quad_count = std::min(materials.size(), uvs.size());
    std::vector<GpuPackedMaterial> packed_materials = pack_gpu_materials(materials);
    std::vector<GpuPackedQuadUv> packed_uvs = pack_gpu_quad_uvs(uvs);
    packed_materials.resize(quad_count);
    packed_uvs.resize(quad_count);
    // The hit shader tells next-event estimation's lights by this flag
    // (shaders/world_rt.rchit), so a bounce that finds one leaves its light
    // to the estimator.
    for (const GpuSectionEmitter& emitter : emitters) {
        const std::int32_t quad = emitter.material[3];
        if (quad >= 0 && static_cast<std::size_t>(quad) < quad_count) {
            packed_materials[static_cast<std::size_t>(quad)].flags_layer_alpha |=
                static_cast<std::uint32_t>(kWorldRtFlagSampledLight);
        }
    }

    SectionHitBlob blob{};
    SectionHitBlobLayout& layout = blob.layout;
    layout.quad_count = checked_count(quad_count);
    layout.emitter_count = checked_count(emitters.size());
    layout.positions_offset = checked_u32(
        static_cast<std::size_t>(section_hit_blob_offset(position_bytes)));
    blob.bytes.reserve(
        aligned(quad_count * sizeof(GpuPackedMaterial))
        + aligned(quad_count * sizeof(GpuPackedQuadUv))
        + aligned(emitters.size() * sizeof(GpuSectionEmitter))
        + aligned(light_nodes.size() * sizeof(GpuLightTreeNode))
        + aligned(merged_lights.size() * sizeof(GpuSectionEmitter))
        + aligned(emitter_cells.size()));
    layout.materials_offset = append_region(blob.bytes, packed_materials.data(), quad_count);
    layout.uvs_offset = append_region(blob.bytes, packed_uvs.data(), quad_count);
    layout.emitters_offset = append_region(blob.bytes, emitters.data(), emitters.size());
    // Where the shaders look for them: right after the emitters.
    (void)append_region(blob.bytes, light_nodes.data(), light_nodes.size());
    layout.light_node_count = checked_count(light_nodes.size());
    layout.light_root = light_tree.root;
    if (!merged_lights.empty()) {
        layout.merged_lights_offset = append_region(blob.bytes, merged_lights.data(), merged_lights.size());
        layout.merged_light_count = checked_count(merged_lights.size());
        // Every emitter says where its row's merged lights start.
        const std::int32_t from_emitters = static_cast<std::int32_t>(layout.merged_lights_offset - layout.emitters_offset);
        for (std::size_t index = 0; index < emitters.size(); ++index) {
            std::memcpy(blob.bytes.data() + layout.emitters_offset + index * sizeof(GpuSectionEmitter)
                    + offsetof(GpuSectionEmitter, merge),
                &from_emitters, sizeof(from_emitters));
        }
    }
    if (!emitter_cells.empty()) {
        layout.emitter_cells_offset = append_region(blob.bytes, emitter_cells.data(), emitter_cells.size());
        const auto point_at_cells = [&](const std::uint32_t array_offset, const std::size_t count) {
            for (std::size_t index = 0; index < count; ++index) {
                std::byte* const light = blob.bytes.data() + array_offset + index * sizeof(GpuSectionEmitter);
                std::int32_t material_flags = 0;
                std::int32_t cells = 0;
                std::memcpy(&material_flags, light + offsetof(GpuSectionEmitter, material), sizeof(material_flags));
                if ((material_flags & kWorldRtFlagEmissionMasked) == 0) {
                    continue;
                }
                std::memcpy(&cells, light + offsetof(GpuSectionEmitter, merge) + 2 * sizeof(std::int32_t), sizeof(cells));
                cells = static_cast<std::int32_t>(layout.emitter_cells_offset + static_cast<std::uint32_t>(cells)
                    - array_offset);
                std::memcpy(light + offsetof(GpuSectionEmitter, merge) + 2 * sizeof(std::int32_t), &cells, sizeof(cells));
            }
        };
        point_at_cells(layout.emitters_offset, emitters.size());
        point_at_cells(layout.merged_lights_offset, merged_lights.size());
    }
    blob.bytes.resize(aligned(blob.bytes.size()));
    layout.size = checked_u32(blob.bytes.size());
    return blob;
}

// A zero address (no blob) yields an all-zero row, which every shader access
// treats as an empty section.
inline GpuSectionHitEntry section_hit_entry(
    const std::uint64_t blob_address,
    const SectionHitBlobLayout& layout) {
    GpuSectionHitEntry entry{};
    if (blob_address == 0 || layout.size == 0) {
        return entry;
    }
    entry.materials = blob_address + layout.materials_offset;
    entry.uvs = blob_address + layout.uvs_offset;
    entry.texture_records = layout.texture_records;
    entry.texture_animations = layout.texture_animations;
    entry.quad_count = layout.quad_count;
    entry.emitters_offset = layout.emitters_offset - layout.materials_offset;
    entry.emitter_count = layout.emitter_count;
    entry.positions_offset = layout.positions_offset == 0
        ? 0u
        : layout.positions_offset + layout.materials_offset;
    return entry;
}

}  // namespace renderer::scene
