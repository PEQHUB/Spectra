// Minecraft's scene as RTXPT's bridge reads it (GOAL.md, "Order" step 3):
// the records the renderer uploads with each section's BLAS, reached through
// the section table row of a TLAS instance's custom index. The HLSL twin of
// world_rt_section_table.glsl, world_rt_hit_data.glsl and
// world_rt_textures.glsl; the layouts are std430 and match
// native/src/scene/section_hit_blob.h byte for byte.

#ifndef MINECRAFT_SCENE_HLSLI
#define MINECRAFT_SCENE_HLSLI

// One row per TLAS instance custom index (GpuSectionHitEntry, 96 bytes).
struct SectionHitEntry
{
    uint2 materials;
    uint2 uvs;
    // A frame row's own texture pool (entities, particles); zero in rows
    // whose textures are in the texture store.
    uint2 spriteRecords;
    uint2 spritePixels;
    uint2 pbrRecords;
    uint2 pbrPixels;
    // The texture store the row's texture slots index: its records and tick
    // tables; zero in a frame row with a pool of its own.
    uint2 textureRecords;
    uint2 textureAnimations;
    int quadCount;
    int spriteRecordCount;
    int spritePixelCount;
    int pbrRecordCount;
    int pbrPixelCount;
    // The section's lights, in bytes from materials.
    uint emittersOffset;
    int emitterCount;
    // The BLAS positions (three float3 per triangle), in bytes before
    // materials; 0 for none.
    uint positionsOffset;
};

// The frame's own rows (native/src/scene/terrain_section_limits.h).
static const int kEntityFrameCustomIndex = 131072;
static const int kParticleFrameCustomIndex = 131073;
static const int kParticleSheetCustomIndex = 131074;
static const int kViewModelCustomIndex = 131075;
// The water's surface about the camera (rtxpt/water_surface.h).
static const int kWaterSurfaceCustomIndex = 131076;

// The TLAS's instance masks (native/src/frame/world_rt_particles.h): the
// scene's every instance but the particle sheets and the camera's hands; the
// camera's first-person hands, which only the camera's own rays meet; and
// every instance any other ray meets, which leaves the hands out: at a tenth
// of their size by the eye they would cast a hand's shadow from the camera's
// own lights over half the view, and show in mirrors where the eye is.
static const uint kInstanceMaskScene = 0x01u;
static const uint kInstanceMaskViewModel = 0x04u;
static const uint kInstanceMaskAll = 0xFFu & ~kInstanceMaskViewModel;

// An entity's row or the camera's hands', which are entities' quads.
bool EntityRow(int customIndex)
{
    return customIndex == kEntityFrameCustomIndex || customIndex == kViewModelCustomIndex;
}

bool ParticleRow(int customIndex)
{
    return customIndex == kParticleFrameCustomIndex || customIndex == kParticleSheetCustomIndex;
}

// A quad's material (GpuPackedMaterial, 48 bytes).
struct PackedMaterial
{
    uint color;
    int spriteIndex;
    int spriteHash;
    uint tintColor;
    int lightEmission;
    // kMaterialFluidWater, kMaterialFluidLava or 0 in the low two bits; a
    // water quad's corners' codes above them (FluidCornerCode).
    int fluidKind;
    // 0, or the black-body group the quad gives off its light in.
    int emitterGroup;
    uint flagsLayerAlpha;
    uint faceDirectionTint;
    uint lightLevels;
    int normalMapIndex;
    int specularMapIndex;
};

static const uint kMaterialFlagTranslucent = 2u;
static const uint kMaterialFlagCutout = 4u;
static const uint kMaterialFlagSampledLight = 512u;
static const uint kMaterialFlagEmissionMasked = 1024u;
// The quad lies over the quad before it, the two one opaque surface
// (scene/world_rt_material_layout.h, kWorldRtFlagLayer; LayeredQuads).
static const uint kMaterialFlagLayer = 2048u;
// A thin non-block particle billboard (scene/world_rt_material_layout.h,
// kWorldRtFlagParticleThin): two-sided diffuse scattering.
static const uint kMaterialFlagParticleThin = 4096u;
static const uint kMaterialFlagIce = 8192u;
static const uint kMaterialRoughnessShift = 14u;
static const int kMaterialFluidWater = 1;
static const int kMaterialFluidLava = 2;
static const int kMaterialFluidKindMask = 3;
static const int kMaterialFluidFlowing = 4;
static const uint kMaterialFluidCornerShift = 3u;
static const uint kMaterialFluidCornerBits = 7u;
static const uint kMaterialFluidCornerMoving = 64u;

struct GpuSpriteRecord
{
    int pixelOffset;
    int width;
    int height;
    int flags;
};

static const int kSpriteFlagAlphaCutout = 2;
static const int kTerrainAlphaCutoff = 128;

// The texture store (native/src/texture/texture_store.h): an image names a
// page of the bindless set and a first layer, and an animated one a tick
// table.
struct TextureImage
{
    // Page slot in bits 0-11 and first layer in bits 12-23, or kNoPageLayer.
    uint pageLayer;
    // Word offset of the image's tick table, or kNoAnimation.
    uint animation;
};

struct TextureRecord
{
    TextureImage albedo;
    TextureImage normal;
    TextureImage specular;
    TextureImage emissive;
    uint flags;
    // The normal map's deepest relief, 0-255 of LabPBR's full depth.
    uint reliefDepth;
    // Its relief bounds' page and layer (texture/texture_mips.h,
    // build_relief_bounds), or kNoPageLayer.
    uint reliefBounds;
};

static const uint kNoPageLayer = 0xFFFFFFFFu;
static const uint kNoAnimation = 0xFFFFFFFFu;
static const int kMaxStoreTextures = 65536;
static const uint kTextureFlagMissing = 1u;
static const uint kTextureFlagCutout = 2u;
static const uint kTextureFlagTranslucent = 4u;
static const uint kTextureFlagRadser2Specular = 8u;
static const uint kTextureFlagDerivedRelief = 16u;
static const uint kTextureFlagNonTiling = 32u;
static const uint kTextureFlagWrapSheet = 64u;

uint64_t DeviceAddress(uint2 address)
{
    return (uint64_t(address.y) << 32) | uint64_t(address.x);
}

bool AddressPresent(uint2 address)
{
    return (address.x | address.y) != 0u;
}

// The row of a TLAS instance's custom index; false outside the table or for
// an empty row.
bool LoadSectionRow(StructuredBuffer<SectionHitEntry> table, int customIndex, out SectionHitEntry row)
{
    row = (SectionHitEntry)0;
    uint rows;
    uint stride;
    table.GetDimensions(rows, stride);
    if (customIndex < 0 || uint(customIndex) >= rows)
        return false;
    row = table[customIndex];
    return row.quadCount > 0;
}

PackedMaterial LoadMaterial(SectionHitEntry row, int quad)
{
    const uint64_t base = DeviceAddress(row.materials) + uint64_t(quad) * 48u;
    const uint4 a = vk::RawBufferLoad<uint4>(base, 16);
    const uint4 b = vk::RawBufferLoad<uint4>(base + 16u, 16);
    const uint4 c = vk::RawBufferLoad<uint4>(base + 32u, 16);
    PackedMaterial m;
    m.color = a.x;
    m.spriteIndex = int(a.y);
    m.spriteHash = int(a.z);
    m.tintColor = a.w;
    m.lightEmission = int(b.x);
    m.fluidKind = int(b.y);
    m.emitterGroup = int(b.z);
    m.flagsLayerAlpha = b.w;
    m.faceDirectionTint = c.x;
    m.lightLevels = c.y;
    m.normalMapIndex = int(c.z);
    m.specularMapIndex = int(c.w);
    return m;
}

float2 UnpackUnorm2x16(uint packed)
{
    return float2(packed & 0xFFFFu, packed >> 16) / 65535.0;
}

// The UV of a quad's corner (GpuPackedQuadUv: four unorm16 pairs).
float2 QuadCornerUv(SectionHitEntry row, int quad, int corner)
{
    const uint packed = vk::RawBufferLoad<uint>(DeviceAddress(row.uvs) + uint64_t(quad) * 16u + uint64_t(corner) * 4u, 4);
    return UnpackUnorm2x16(packed);
}

// The BLAS's triangles of a quad are its corners 0, 1, 2 and 0, 2, 3.
void TriangleCornerUvs(SectionHitEntry row, int quad, int triangleInQuad, out float2 t0, out float2 t1, out float2 t2)
{
    t0 = QuadCornerUv(row, quad, 0);
    t1 = QuadCornerUv(row, quad, triangleInQuad == 0 ? 1 : 2);
    t2 = QuadCornerUv(row, quad, triangleInQuad == 0 ? 2 : 3);
}

float2 HitUv(SectionHitEntry row, int quad, int triangleInQuad, float2 barycentrics)
{
    float2 t0, t1, t2;
    TriangleCornerUvs(row, quad, triangleInQuad, t0, t1, t2);
    return t0 * (1.0 - barycentrics.x - barycentrics.y) + t1 * barycentrics.x + t2 * barycentrics.y;
}

// The slope (dh/dx, dh/dz) of a water top's or bottom's surface at a corner of
// its quad, which its UVs hold in place of a texture's
// (native/src/scene/world_rt_material_layout.h, world_rt_water_slope_uv):
// exactly 0 at level water's code, 32768.
float2 WaterCornerSlope(SectionHitEntry row, int quad, int corner)
{
    const uint packed = vk::RawBufferLoad<uint>(DeviceAddress(row.uvs) + uint64_t(quad) * 16u + uint64_t(corner) * 4u, 4);
    return float2(float(int(packed & 0xFFFFu) - 32768), float(int(packed >> 16) - 32768)) / 16384.0;
}

// The same at a hit at barycentrics b of the quad's triangle, between its
// corners: every quad that meets at a corner holds the same slope there, so
// the slope runs on across their edges and the triangles' shared diagonal.
float2 WaterSurfaceSlope(SectionHitEntry row, int quad, int triangleInQuad, float2 b)
{
    return WaterCornerSlope(row, quad, 0) * (1.0 - b.x - b.y)
        + WaterCornerSlope(row, quad, triangleInQuad == 0 ? 1 : 2) * b.x
        + WaterCornerSlope(row, quad, triangleInQuad == 0 ? 2 : 3) * b.y;
}

// A water quad's code for a corner of it, of kMaterialFluidCornerBits from
// kMaterialFluidCornerShift up in its fluid kind
// (native/src/scene/world_rt_material_layout.h).
uint FluidCornerCode(PackedMaterial material, int corner)
{
    return (uint(material.fluidKind) >> (kMaterialFluidCornerShift + kMaterialFluidCornerBits * uint(corner)))
        & ((1u << kMaterialFluidCornerBits) - 1u);
}

// The way a water top flows at a corner (unit, east and south; 0 where it
// lies still): its code's direction in 64 steps of the turn.
float2 WaterCornerFlow(PackedMaterial material, int corner)
{
    const uint code = FluidCornerCode(material, corner);
    if ((code & kMaterialFluidCornerMoving) == 0u)
        return 0.0;
    const float turn = float(code & (kMaterialFluidCornerMoving - 1u)) * (6.28318530718 / 64.0);
    return float2(cos(turn), sin(turn));
}

// The same at a hit at barycentrics b of the quad's triangle, between its
// corners, which every quad meeting there shares: 0 on still water, and
// running on across the edges where water flows.
float2 WaterSurfaceFlow(PackedMaterial material, int triangleInQuad, float2 b)
{
    return WaterCornerFlow(material, 0) * (1.0 - b.x - b.y)
        + WaterCornerFlow(material, triangleInQuad == 0 ? 1 : 2) * b.x
        + WaterCornerFlow(material, triangleInQuad == 0 ? 2 : 3) * b.y;
}

// How much of the water about a hit at barycentrics b of a water side's
// triangle falls (0 to 1), between its corners' codes, 127 times it, which
// every side meeting there in its plane shares: 0 beside still water.
float WaterSurfaceFall(PackedMaterial material, int triangleInQuad, float2 b)
{
    return (float(FluidCornerCode(material, 0)) * (1.0 - b.x - b.y)
        + float(FluidCornerCode(material, triangleInQuad == 0 ? 1 : 2)) * b.x
        + float(FluidCornerCode(material, triangleInQuad == 0 ? 2 : 3)) * b.y) / 127.0;
}

// The corners of a triangle of the row's BLAS in object space, in their
// winding order; false when the row has no positions.
bool TrianglePositions(SectionHitEntry row, int primitive, out float3 p0, out float3 p1, out float3 p2)
{
    p0 = 0.0;
    p1 = 0.0;
    p2 = 0.0;
    if (row.positionsOffset == 0u || primitive < 0)
        return false;
    const uint64_t base = DeviceAddress(row.materials) - uint64_t(row.positionsOffset) + uint64_t(primitive) * 36u;
    p0 = vk::RawBufferLoad<float3>(base, 4);
    p1 = vk::RawBufferLoad<float3>(base + 12u, 4);
    p2 = vk::RawBufferLoad<float3>(base + 24u, 4);
    return true;
}

// The corners of a triangle of the row's section as rays meet it: where
// the relief surface dropped the plants on a carved top onto its carving
// (native/src/rtxpt/relief_surface.h), the positions its BLAS was built from,
// which a store row keeps in spritePixels; else the row's own.
bool HitTrianglePositions(SectionHitEntry row, int primitive, out float3 p0, out float3 p1, out float3 p2)
{
    if (!AddressPresent(row.textureRecords) || !AddressPresent(row.spritePixels) || primitive < 0)
        return TrianglePositions(row, primitive, p0, p1, p2);
    const uint64_t base = DeviceAddress(row.spritePixels) + uint64_t(primitive) * 36u;
    p0 = vk::RawBufferLoad<float3>(base, 4);
    p1 = vk::RawBufferLoad<float3>(base + 12u, 4);
    p2 = vk::RawBufferLoad<float3>(base + 24u, 4);
    return true;
}

// A point of a quad's texture carried to the texture of the layer over it
// (kMaterialFlagLayer), with its footprint's axes du and dv: the two quads'
// corners lie one over the other, so the point's place in the under quad's
// corners' parallelogram is its place in the layer's.
float2 LayerUv(SectionHitEntry row, int underQuad, int layerQuad, float2 uv, inout float2 du, inout float2 dv)
{
    const float2 b0 = QuadCornerUv(row, underQuad, 0);
    const float2 bu = QuadCornerUv(row, underQuad, 1) - b0;
    const float2 bv = QuadCornerUv(row, underQuad, 3) - b0;
    const float2 l0 = QuadCornerUv(row, layerQuad, 0);
    const float2 lu = QuadCornerUv(row, layerQuad, 1) - l0;
    const float2 lv = QuadCornerUv(row, layerQuad, 3) - l0;
    const float determinant = bu.x * bv.y - bu.y * bv.x;
    if (abs(determinant) < 1.0e-12)
        return l0;
    const float2 d = uv - b0;
    const float s = (d.x * bv.y - d.y * bv.x) / determinant;
    const float t = (bu.x * d.y - bu.y * d.x) / determinant;
    const float2 ds = float2(du.x * bv.y - du.y * bv.x, dv.x * bv.y - dv.y * bv.x) / determinant;
    const float2 dt = float2(bu.x * du.y - bu.y * du.x, bu.x * dv.y - bu.y * dv.x) / determinant;
    du = lu * ds.x + lv * dt.x;
    dv = lu * ds.y + lv * dt.y;
    return l0 + lu * s + lv * t;
}

// One of a section's lights (GpuSectionEmitter, 128 bytes): an emitter quad
// in world space.
struct SectionEmitter
{
    // xyz the mean of the corners; w the area (m^2).
    float4 centerArea;
    // xyz the unit normal of the side it faces; w its luminous intensity
    // (cd), its area times its texels' mean luminance.
    float4 normalPower;
    // The corners less the centre, in the order the quad's triangles (0, 1,
    // 2) and (0, 2, 3) take them.
    float4 corners[4];
    // x bytes from the row's first emitter to its merged lights, y the index
    // among them of the one holding this emitter (scene/emitter_merge.h); z
    // a masked emitter's, bytes from the first light of its array to its
    // cells (EmitterCells); w the emission level.
    int4 merge;
    // x the quad's flags; y its colour (RgbFromPacked) with its black-body
    // group above bit 24; z its texture slot; w its quad's index in the row.
    int4 material;
};

static const uint kSectionEmitterBytes = 128u;
static const uint kSectionEmitterQuadOffset = 124u;

// The device address of the row's emitters, which follow its materials in
// their blob, in the order of their quads.
uint64_t SectionEmittersAddress(SectionHitEntry row)
{
    return DeviceAddress(row.materials) + uint64_t(row.emittersOffset);
}

// Where an entity quad's point was the frame before, less where it is now
// (native/src/frame/world_rt_entities.h, WorldRtEntityQuadGpuData, which an
// entity row keeps in place of emitters; shaders/world_rt_integrator.glsl,
// entityMotion): a model part moves rigidly, so its motion is affine over
// its quad, axis k dot(motion_k.xyz, point - corner) + motion_k.w.
float3 EntityQuadMotion(SectionHitEntry row, int quad, float3 posW)
{
    const uint64_t base = SectionEmittersAddress(row) + uint64_t(quad) * 64u;
    const float3 offset = posW - vk::RawBufferLoad<float4>(base, 16).xyz;
    const float4 motionX = vk::RawBufferLoad<float4>(base + 16u, 16);
    const float4 motionY = vk::RawBufferLoad<float4>(base + 32u, 16);
    const float4 motionZ = vk::RawBufferLoad<float4>(base + 48u, 16);
    return float3(dot(motionX.xyz, offset), dot(motionY.xyz, offset), dot(motionZ.xyz, offset))
        + float3(motionX.w, motionY.w, motionZ.w);
}

// Where a particle quad was the frame before, less where it is now
// (native/src/frame/world_rt_particles.h, WorldRtParticleQuadGpuData, which
// a particle row keeps in place of emitters; shaders/world_rt_particles.glsl):
// its centre's, which the whole quad moves by.
float3 ParticleQuadMotion(SectionHitEntry row, int quad)
{
    return vk::RawBufferLoad<float4>(SectionEmittersAddress(row) + uint64_t(quad) * 48u + 16u, 16).xyz;
}

SectionEmitter LoadSectionEmitter(uint64_t emitters, uint index)
{
    const uint64_t base = emitters + uint64_t(index) * kSectionEmitterBytes;
    SectionEmitter emitter;
    emitter.centerArea = vk::RawBufferLoad<float4>(base, 16);
    emitter.normalPower = vk::RawBufferLoad<float4>(base + 16u, 16);
    [unroll]
    for (uint corner = 0; corner < 4; ++corner)
        emitter.corners[corner] = vk::RawBufferLoad<float4>(base + 32u + corner * 16u, 16);
    emitter.merge = vk::RawBufferLoad<int4>(base + 96u, 16);
    emitter.material = vk::RawBufferLoad<int4>(base + 112u, 16);
    return emitter;
}

int SectionEmitterQuad(uint64_t emitters, uint index)
{
    return vk::RawBufferLoad<int>(emitters + uint64_t(index) * kSectionEmitterBytes + kSectionEmitterQuadOffset, 4);
}

// A masked emitter's cells on one of its triangles (GpuEmitterCellsHeader,
// GpuEmitterCell): how many, the part of the triangle they cover, and where
// the first is. A cell holds its corners as barycentrics of the triangle
// (unorm16 pairs), the triangle's area up to its end, its colour and its
// luminance.
struct EmitterCells
{
    uint count;
    float covered;
    uint64_t first;
};

static const uint kEmitterCellBytes = 24u;

EmitterCells LoadEmitterCells(uint64_t block, uint second)
{
    const uint4 header = vk::RawBufferLoad<uint4>(block, 16);
    EmitterCells cells;
    cells.count = second != 0u ? header.y : header.x;
    cells.covered = asfloat(second != 0u ? header.w : header.z);
    cells.first = block + 16u + uint64_t(second != 0u ? header.x : 0u) * kEmitterCellBytes;
    return cells;
}

void EmitterCellCorners(uint64_t cell, out float2 c0, out float2 c1, out float2 c2)
{
    const uint3 corners = vk::RawBufferLoad<uint3>(cell, 4);
    c0 = UnpackUnorm2x16(corners.x);
    c1 = UnpackUnorm2x16(corners.y);
    c2 = UnpackUnorm2x16(corners.z);
}

float EmitterCellCumulative(EmitterCells cells, uint index)
{
    return vk::RawBufferLoad<float>(cells.first + uint64_t(index) * kEmitterCellBytes + 12u, 4);
}

// Whether the point of the triangle at barycentrics b lies in one of its
// cells, within their corners' rounding.
bool InEmitterCells(EmitterCells cells, float2 b)
{
    const float slack = 2.0e-3;
    for (uint index = 0; index < cells.count; ++index)
    {
        float2 c0, c1, c2;
        EmitterCellCorners(cells.first + uint64_t(index) * kEmitterCellBytes, c0, c1, c2);
        const float2 d = c1 - c0;
        const float2 e = c2 - c0;
        const float2 q = b - c0;
        const float determinant = d.x * e.y - d.y * e.x;
        if (determinant == 0.0)
            continue;
        const float l1 = (q.x * e.y - q.y * e.x) / determinant;
        const float l2 = (d.x * q.y - d.y * q.x) / determinant;
        if (l1 >= -slack && l2 >= -slack && l1 + l2 <= 1.0 + slack)
            return true;
    }
    return false;
}

bool TexturesInStore(SectionHitEntry row)
{
    return AddressPresent(row.textureRecords);
}

// A section's carved faces (native/src/rtxpt/relief_surface.h) are a BLAS
// of their own, under an instance of its own with the section's custom
// index: a box each, a shell, whose procedural primitive the relief
// surface's intersection finds (minecraft_relief_trace.hlsli) and reports
// with kReliefHitKind, where the quads the section's triangles have made
// inactive stood, so that the triangles' primitive indices are still its
// quads'. A row that has them keeps, in the fields a store row leaves empty,
// the address of the shells (sprite_records, minecraft_relief_surface.h)
// and their number (sprite_record_count).
static const uint kReliefHitKind = 1u;

bool DisplacedRow(SectionHitEntry row)
{
    return TexturesInStore(row) && AddressPresent(row.spriteRecords) && row.spriteRecordCount > 0;
}

// What a hit on a carved face stands for: the flat quad whose texture it
// shows, the flat triangle of it and the barycentrics there, the hit and the
// direction its surface faces with that direction's normal, in object space,
// the direction the flat face faces, a texel of its carving (m), how it is
// carved (RELIEF_MODE_*) and how far below the face its own carving reaches
// (m).
struct DisplacedHit
{
    int quad;
    int flatTriangle;
    float2 barycentrics;
    float3 position;
    float3 normal;
    uint direction;
    uint faceDirection;
    float texel;
    uint mode;
    float deepest;
};

TextureImage UnpackTextureImage(uint2 words)
{
    TextureImage image;
    image.pageLayer = words.x;
    image.animation = words.y;
    return image;
}

// The store's record of the texture in `slot`; false outside the store.
bool LoadTextureRecord(SectionHitEntry row, int slot, out TextureRecord record)
{
    record = (TextureRecord)0;
    if (slot < 0 || slot >= kMaxStoreTextures || !TexturesInStore(row))
        return false;
    const uint64_t base = DeviceAddress(row.textureRecords) + uint64_t(slot) * 48u;
    const uint4 a = vk::RawBufferLoad<uint4>(base, 16);
    const uint4 b = vk::RawBufferLoad<uint4>(base + 16u, 16);
    const uint4 c = vk::RawBufferLoad<uint4>(base + 32u, 16);
    record.albedo = UnpackTextureImage(a.xy);
    record.normal = UnpackTextureImage(a.zw);
    record.specular = UnpackTextureImage(b.xy);
    record.emissive = UnpackTextureImage(b.zw);
    record.flags = c.x;
    record.reliefDepth = c.y;
    record.reliefBounds = c.z;
    return true;
}

bool TextureImagePresent(TextureImage image)
{
    return image.pageLayer != kNoPageLayer;
}

// An image as it shows at a tick: its page, the layer of the frame shown and
// of the next one, and how far an interpolated animation has blended towards
// it (SpriteContents.AnimationState: subFrame / time).
struct TextureFrame
{
    uint page;
    float layer;
    float nextLayer;
    float blend;
};

TextureFrame MakeTextureFrame(TextureImage image, uint2 animations, uint ticks)
{
    TextureFrame frame;
    frame.page = image.pageLayer & 0xFFFu;
    const uint first = (image.pageLayer >> 12u) & 0xFFFu;
    frame.layer = float(first);
    frame.nextLayer = frame.layer;
    frame.blend = 0.0;
    if (image.animation != kNoAnimation && AddressPresent(animations))
    {
        const uint64_t table = DeviceAddress(animations);
        const uint period = max(vk::RawBufferLoad<uint>(table + uint64_t(image.animation) * 4u, 4), 1u);
        const uint entry = vk::RawBufferLoad<uint>(table + uint64_t(image.animation + 1u + ticks % period) * 4u, 4);
        frame.layer = float(first + (entry & 0x7FFu));
        frame.nextLayer = float(first + ((entry >> 11u) & 0x7FFu));
        frame.blend = float(entry >> 22u) / 1000.0;
    }
    return frame;
}

// A frame row's pool: sprite texels packed ARGB.
bool LoadSpriteRecord(SectionHitEntry row, int index, out GpuSpriteRecord record)
{
    record = (GpuSpriteRecord)0;
    if (index < 0 || index >= row.spriteRecordCount)
        return false;
    const int4 words = vk::RawBufferLoad<int4>(DeviceAddress(row.spriteRecords) + uint64_t(index) * 16u, 16);
    record.pixelOffset = words.x;
    record.width = words.y;
    record.height = words.z;
    record.flags = words.w;
    return record.width > 0 && record.height > 0;
}

// Packed ARGB texel; 0 (transparent black) outside the row's pixels.
uint LoadSpritePixel(SectionHitEntry row, int index)
{
    if (index < 0 || index >= row.spritePixelCount)
        return 0u;
    return vk::RawBufferLoad<uint>(DeviceAddress(row.spritePixels) + uint64_t(index) * 4u, 4);
}

float4 ArgbFromPacked(uint packed)
{
    return float4(float((packed >> 16) & 255u), float((packed >> 8) & 255u), float(packed & 255u), float(packed >> 24)) / 255.0;
}

float4 SampleSpriteNearest(SectionHitEntry row, GpuSpriteRecord sprite, float2 uv)
{
    const float2 wrapped = clamp(uv, 0.0, 0.999999);
    const int x = clamp(int(floor(wrapped.x * float(sprite.width))), 0, sprite.width - 1);
    const int y = clamp(int(floor(wrapped.y * float(sprite.height))), 0, sprite.height - 1);
    return ArgbFromPacked(LoadSpritePixel(row, sprite.pixelOffset + y * sprite.width + x));
}

// A frame row's pool: a texture's LabPBR maps (WorldRtPbrMapRecord, 32 bytes,
// native/src/scene/world_rt_material_layout.h), packed ARGB in the sprites'
// pixels, as world_rt_particles.glsl reads them.
struct GpuPbrMapRecord
{
    int pixelOffset;
    int width;
    int height;
    int sourceWidth;
    int flags;
};

// WorldRtPbrMapRecord.flags: the map has pixels; it is RADSER2's own.
static const int kPbrMapFlagValid = 1;
static const int kPbrMapFlagRadser2Materials = 2;

bool LoadPbrMapRecord(SectionHitEntry row, int index, out GpuPbrMapRecord record)
{
    record = (GpuPbrMapRecord)0;
    if (index < 0 || index >= row.pbrRecordCount)
        return false;
    const uint64_t base = DeviceAddress(row.pbrRecords) + uint64_t(index) * 32u;
    const int4 a = vk::RawBufferLoad<int4>(base, 16);
    const int4 b = vk::RawBufferLoad<int4>(base + 16u, 16);
    record.pixelOffset = a.x;
    record.width = a.y;
    record.height = a.z;
    record.sourceWidth = a.w;
    record.flags = b.z;
    return (record.flags & kPbrMapFlagValid) != 0 && record.width > 0 && record.height > 0;
}

// The map's nearest texel, its codes as stored; 0 outside the row's pixels.
float4 SamplePbrMapNearest(SectionHitEntry row, GpuPbrMapRecord map, float2 uv)
{
    const float2 wrapped = clamp(uv, 0.0, 0.999999);
    const int x = clamp(int(floor(wrapped.x * float(map.width))), 0, map.width - 1);
    const int y = clamp(int(floor(wrapped.y * float(map.height))), 0, map.height - 1);
    const int index = map.pixelOffset + y * map.sourceWidth + x;
    if (index < 0 || index >= row.pbrPixelCount)
        return 0.0;
    return ArgbFromPacked(vk::RawBufferLoad<uint>(DeviceAddress(row.pbrPixels) + uint64_t(index) * 4u, 4));
}

#endif // MINECRAFT_SCENE_HLSLI
