// The relief of a section's block faces as rays meet it: its full blocks'
// faces carved into true geometry (rtxpt/relief_surface.h), each a shell, a
// box of the section's BLAS whose solid the rays find from the face's
// texture (minecraft_relief_trace.hlsli), made before the TLAS over push
// constants, the texture store's set and device addresses
// (ReliefSurfacePush, minecraft_relief_surface.h).
//
// Its passes, in two frames (the host reads back between them):
// - ReliefPopulateHalo: each quad of the section and of its 26 neighbours
//   names its block and face in the halo, the section's 16^3 blocks and their
//   shell: the face's sprite, flags, row, how its texture lies on it as its
//   shell takes it, and the count of quads on it; a block with any quad that
//   is no whole face is marked partial; each quad marks where it meets its
//   block's faces' planes, and the cells it spans (MarkContacts);
// - ReliefClassifyBlocks: each face of a block of the section's own that is
//   a full opaque cube, with the pack's heights laid on it as a square of
//   whole texels and nothing standing on it, gets a shell, and so does every
//   other face such a block shows, flat, which its carving cuts; its block's
//   shells a run; the blocks resting on a carved top, as plants do, are
//   counted;
// - ReliefEmitShells: the shells and their boxes, with the walls their
//   carving opens onto and as deep as the steps down to them from the faces
//   of their direction carved beside them;
// - ReliefFlatCopy: the section's own positions, a shell's quads NaN, so
//   that the triangles they stood for are inactive (Vulkan, "Acceleration
//   Structure Build") and the primitive index of every other quad stays its
//   flat quad's, and its opacity the section's own BLAS's; a block resting
//   on a carved top dropped onto its carving (RestingDrop).
//
// Whether a face is carved, and how, is read from the blocks around it alone,
// so that every section that sees a block decides alike: the block's own and
// its neighbours' rows, and the faces' textures.

#include "minecraft_scene.hlsli"
#include "minecraft_relief_surface.h"

[[vk::push_constant]] ReliefSurfacePush g_Push;

// The texture store's set (texture/texture_heap.h): its immutable samplers,
// then its pages, by page slot; the bridge declares them at set 1.
[[vk::binding(0, 0)]] SamplerState s_TextureSamplers[3];
[[vk::binding(1, 0)]] Texture2DArray<float4> t_TexturePages[];

#include "minecraft_relief_trace.hlsli"

#define RELIEF_GROUP_SIZE 64

static const int kCells = int(RELIEF_CELLS);
static const float kCellsF = float(RELIEF_CELLS);
static const int kShell = int(RELIEF_HALO_SHELL);

// A halo block's word: its flags, and the faces of its that have shells.
static const uint kBlockQuads = 1u;
static const uint kBlockPartial = 2u;
// Its quads, cut out or translucent, meet its bottom's plane: it rests on the
// block under it as a plant does (MarkContacts).
static const uint kBlockRooted = 16u;
static const uint kBlockShellsShift = 8u;
// A halo entry's flags: a face rays may meet as carved geometry, one whose
// texture has the pack's heights, and one whose texture lies on it as a
// square of whole texels, a power of two of them a side (FaceMapping).
static const uint kFaceEligible = 1u;
static const uint kFaceHeights = 2u;
static const uint kFaceMapped = 4u;
// Its carving is too shallow to show from where the camera is (FaceShows):
// it has heights, lies as its shell would take them, and stays flat.
static const uint kFaceFar = 8u;

// ---------------------------------------------------------------------------
// Addresses

SectionHitEntry PushRow()
{
    SectionHitEntry row = (SectionHitEntry)0;
    row.materials = g_Push.records.xy;
    row.uvs = g_Push.records.zw;
    row.textureRecords = g_Push.store.xy;
    row.quadCount = int(g_Push.shape.x);
    return row;
}

float DepthUnit()
{
    return asfloat(g_Push.params.x);
}

uint64_t ControlAddress(uint word)
{
    return DeviceAddress(g_Push.control.xy) + uint64_t(word) * 4u;
}

uint LoadControl(uint word)
{
    return vk::RawBufferLoad<uint>(ControlAddress(word), 4);
}

void StoreControl(uint word, uint value)
{
    vk::RawBufferStore<uint>(ControlAddress(word), value, 4);
}

uint AtomicAdd(uint64_t address, uint value)
{
    vk::BufferPointer<uint, 4> pointer = vk::BufferPointer<uint, 4>(address);
    uint previous;
    InterlockedAdd(pointer.Get(), value, previous);
    return previous;
}

void AtomicOr(uint64_t address, uint value)
{
    vk::BufferPointer<uint, 4> pointer = vk::BufferPointer<uint, 4>(address);
    InterlockedOr(pointer.Get(), value);
}

void AtomicMax(uint64_t address, uint value)
{
    vk::BufferPointer<uint, 4> pointer = vk::BufferPointer<uint, 4>(address);
    InterlockedMax(pointer.Get(), value);
}

// A quad's six positions in the flat BLAS: its triangles' (0, 1, 2) and
// (0, 2, 3), 72 bytes.
uint64_t FlatQuadAddress(uint quad)
{
    return DeviceAddress(g_Push.store.zw) + uint64_t(quad) * 72u;
}

bool InHalo(int3 local)
{
    return all(local >= 0) && all(local < int(RELIEF_HALO_SIDE));
}

bool Interior(int3 local)
{
    return all(local >= kShell) && all(local < kShell + 16);
}

uint HaloBlock(int3 local)
{
    return (uint(local.y) * RELIEF_HALO_SIDE + uint(local.z)) * RELIEF_HALO_SIDE + uint(local.x);
}

int3 HaloLocal(uint block)
{
    return int3(int(block % RELIEF_HALO_SIDE), int(block / (RELIEF_HALO_SIDE * RELIEF_HALO_SIDE)),
        int((block / RELIEF_HALO_SIDE) % RELIEF_HALO_SIDE));
}

// Whether the section a halo block lies in populated the halo (shape.w, a
// bit for each of the 27 sections about the section's own).
bool SectionPresent(int3 local)
{
    const int3 side = int3(local >= kShell + 16) - int3(local < kShell);
    const uint bit = uint((side.y + 1) * 9 + (side.z + 1) * 3 + (side.x + 1));
    return ((g_Push.shape.w >> bit) & 1u) != 0u;
}

uint64_t EntryAddress(uint block, uint dir)
{
    return DeviceAddress(g_Push.control.zw) + uint64_t(block * 6u + dir) * uint64_t(RELIEF_HALO_ENTRY_BYTES);
}

uint64_t BlockWordAddress(uint block)
{
    return DeviceAddress(g_Push.control.zw) + uint64_t(RELIEF_HALO_ENTRIES) * uint64_t(RELIEF_HALO_ENTRY_BYTES)
        + uint64_t(block) * 4u;
}

uint LoadBlockWord(int3 local)
{
    return InHalo(local) ? vk::RawBufferLoad<uint>(BlockWordAddress(HaloBlock(local)), 4) : 0u;
}

uint EntryCount(uint block, uint dir)
{
    return vk::RawBufferLoad<uint>(EntryAddress(block, dir) + 28u, 4);
}

uint EntryFlags(uint block, uint dir)
{
    return vk::RawBufferLoad<uint>(EntryAddress(block, dir) + 4u, 4);
}

// A carved face as its halo entry holds it (minecraft_relief_surface.h): its
// shell's a.w fields of the face alone, its b.x and b.y.
uint3 EntryShellWords(uint block, uint dir)
{
    return vk::RawBufferLoad<uint3>(EntryAddress(block, dir) + 8u, 4);
}

ReliefFace EntryFace(uint block, uint dir)
{
    const uint3 words = EntryShellWords(block, dir);
    return UnpackReliefFace(words.x, words.y, words.z, DepthUnit());
}

// ---------------------------------------------------------------------------
// Faces

// A full block face: corner 0, the edges to corners 1 and 3 (unit lengths along
// two axes) and the outward normal, which the corners wind counter-clockwise
// around (native/src/mesh).
struct Face
{
    float3 corner0;
    float3 edgeU;
    float3 edgeV;
    float3 normal;
};

bool UnitAxis(float3 edge)
{
    const float3 magnitude = abs(edge);
    return magnitude.x + magnitude.y + magnitude.z == 1.0 && max(magnitude.x, max(magnitude.y, magnitude.z)) == 1.0;
}

// False unless the quad is a whole face of a block of the lattice: a unit
// square, its corners at whole metres, its two triangles the face's. A half
// block's, a stair's, a carpet's or a model's inset face is none; all of that
// is exact in fp32 for any world position the mesher's own corners are.
bool LoadFace(uint quad, out Face face)
{
    face = (Face)0;
    const uint64_t base = FlatQuadAddress(quad);
    const float3 p0 = vk::RawBufferLoad<float3>(base, 4);
    const float3 p1 = vk::RawBufferLoad<float3>(base + 12u, 4);
    const float3 p2 = vk::RawBufferLoad<float3>(base + 24u, 4);
    const float3 p3 = vk::RawBufferLoad<float3>(base + 36u, 4);
    const float3 p4 = vk::RawBufferLoad<float3>(base + 48u, 4);
    const float3 p5 = vk::RawBufferLoad<float3>(base + 60u, 4);
    const float3 edgeU = p1 - p0;
    const float3 edgeV = p5 - p0;
    if (!all(p3 == p0) || !all(p4 == p2) || !all(p0 == round(p0)) || !UnitAxis(edgeU) || !UnitAxis(edgeV)
        || dot(edgeU, edgeV) != 0.0 || !all(p2 == p0 + edgeU + edgeV))
        return false;
    face.corner0 = p0;
    face.edgeU = edgeU;
    face.edgeV = edgeV;
    face.normal = cross(edgeU, edgeV);
    return true;
}

int3 BlockOfFace(Face face)
{
    return int3(floor(face.corner0 + 0.5 * face.edgeU + 0.5 * face.edgeV - 0.5 * face.normal));
}

// The block a quad that is no whole face belongs to: the one just behind its
// middle.
int3 BlockOfQuad(uint quad)
{
    const uint64_t base = FlatQuadAddress(quad);
    const float3 p0 = vk::RawBufferLoad<float3>(base, 4);
    const float3 p1 = vk::RawBufferLoad<float3>(base + 12u, 4);
    const float3 p2 = vk::RawBufferLoad<float3>(base + 24u, 4);
    const float3 p5 = vk::RawBufferLoad<float3>(base + 60u, 4);
    const float3 normal = cross(p1 - p0, p5 - p0);
    const float length2 = dot(normal, normal);
    const float3 middle = 0.5 * (p0 + p2);
    return int3(floor(middle - (length2 > 0.0 ? normal * rsqrt(length2) : 0.0) * 1.0e-3));
}

// The six directions: 0 +x, 1 -x, 2 +y, 3 -y, 4 +z, 5 -z.
uint FaceDirection(float3 normal)
{
    if (normal.x > 0.5) return 0u;
    if (normal.x < -0.5) return 1u;
    if (normal.y > 0.5) return 2u;
    if (normal.y < -0.5) return 3u;
    if (normal.z > 0.5) return 4u;
    return 5u;
}

// The world axes a face's square spans, its canonical (u, v): z, y across an
// x face; x, z across a y face; x, y across a z face.
uint2 CanonicalAxes(uint dir)
{
    return dir <= 1u ? uint2(2u, 1u) : (dir <= 3u ? uint2(0u, 2u) : uint2(0u, 1u));
}

// The (u, v) of a point of the block on a face of direction dir.
float2 CanonicalOf(uint dir, float3 p)
{
    const uint2 axes = CanonicalAxes(dir);
    return float2(p[axes.x], p[axes.y]);
}

// ---------------------------------------------------------------------------
// Contacts: what a block's quads meet of its faces' planes

// The cells along a side of a square of a face's plane, and how far (cells) a
// corner may lie off a plane and still be on it: a layer's lift is less.
static const int kContactCells = kCells / int(RELIEF_CONTACT_SIDE);
static const float kContactSlack = 1.0 / 16.0;

uint64_t ContactAddress(uint block, uint word)
{
    return DeviceAddress(g_Push.control.zw) + uint64_t(RELIEF_HALO_ENTRIES) * uint64_t(RELIEF_HALO_ENTRY_BYTES)
        + uint64_t(RELIEF_HALO_BLOCKS) * 4u + (uint64_t(block) * RELIEF_HALO_CONTACT_WORDS + uint64_t(word)) * 4u;
}

// The squares of a block's face plane of direction dir its quads meet.
uint2 LoadContact(uint block, uint dir)
{
    return vk::RawBufferLoad<uint2>(ContactAddress(block, dir * 2u), 4);
}

// The columns of cells along x (x) and along z (y) a block's quads span.
uint2 LoadFootprint(uint block)
{
    return vk::RawBufferLoad<uint2>(ContactAddress(block, 12u), 4);
}

// The height (m) a halo block's fluid stands to, its quads' highest corner;
// 0 for a block that holds none.
float FluidTop(int3 local)
{
    return InHalo(local) ? asfloat(vk::RawBufferLoad<uint>(ContactAddress(HaloBlock(local), RELIEF_HALO_FLUID_WORD), 4))
                         : 0.0;
}

// The squares of a plane that a segment or a rectangle on it, lo to hi in
// cells, touches, its ends included.
uint2 ContactBits(float2 lo, float2 hi)
{
    const int last = int(RELIEF_CONTACT_SIDE) - 1;
    const int2 first = clamp(int2(floor((lo - 1.0e-2) / float(kContactCells))), 0, last);
    const int2 stop = clamp(int2(floor((hi + 1.0e-2) / float(kContactCells))), first, last);
    const uint row = ((1u << uint(stop.x - first.x + 1)) - 1u) << uint(first.x);
    uint2 bits = 0u;
    for (int v = first.y; v <= stop.y; ++v)
    {
        const uint shift = uint(v) * RELIEF_CONTACT_SIDE;
        if (shift < 32u)
            bits.x |= row << shift;
        else
            bits.y |= row << (shift - 32u);
    }
    return bits;
}

// The columns of a block's cells along an axis that a span lo to hi (cells)
// crosses, or the one it lies in.
uint SpanBits(float lo, float hi)
{
    const int first = clamp(int(floor(lo + 1.0e-3)), 0, kCells - 1);
    const int last = clamp(int(ceil(hi - 1.0e-3)) - 1, first, kCells - 1);
    const uint count = uint(last - first + 1);
    return (count >= 32u ? 0xFFFFFFFFu : ((1u << count) - 1u)) << uint(first);
}

// What a quad of a block tells the carving about the block's faces' planes:
// the squares of each plane where two of its corners or more lie on it, as a
// slab's side, a fence's arm, a door, a torch or a path stands against a
// face (StandsOn, WallFrom); and the columns of cells its corners span, the
// block's footprint. A fluid's quads tell the height it stands to, their
// highest corner: its surface's edge stands against a block's side, and a
// carving beside it is open above it and closed below (the bed under the
// water is carved). A quad that is cut out or translucent, a plant's, rests
// on the plane under it (kBlockRooted) and drops onto the carving there
// (ReliefFlatCopy); an opaque one, or a light's, stands on it.
void MarkContacts(uint haloBlock, int3 blockWorld, uint quad, PackedMaterial material)
{
    const uint64_t base = FlatQuadAddress(quad);
    float3 corners[4];
    corners[0] = vk::RawBufferLoad<float3>(base, 4);
    corners[1] = vk::RawBufferLoad<float3>(base + 12u, 4);
    corners[2] = vk::RawBufferLoad<float3>(base + 24u, 4);
    corners[3] = vk::RawBufferLoad<float3>(base + 60u, 4);
    [unroll]
    for (uint c = 0u; c < 4u; ++c)
        corners[c] = (corners[c] - float3(blockWorld)) * kCellsF;
    if ((material.fluidKind & kMaterialFluidKindMask) != 0)
    {
        const float top = max(max(corners[0].y, corners[1].y), max(corners[2].y, corners[3].y)) / kCellsF;
        AtomicMax(ContactAddress(haloBlock, RELIEF_HALO_FLUID_WORD), asuint(clamp(top, 1.0 / 1024.0, 1.0)));
        return;
    }
    const bool translucent = (material.flagsLayerAlpha & kMaterialFlagTranslucent) != 0u;
    const bool cutout = (material.flagsLayerAlpha & kMaterialFlagCutout) != 0u
        || ((material.flagsLayerAlpha >> 24u) & 255u) != 0u;
    const bool rooting = material.lightEmission == 0 && (translucent || cutout);
    // A cutout laid on the ground (leaf litter, petals) can reach a
    // block boundary, including when its model is slightly above the
    // floor. Only its edge touches the wall. It has no solid bearing
    // there and must not suppress the entire neighbouring face.
    const bool groundCover = rooting && cutout && !translucent
        && all(abs(float3(corners[1].y, corners[2].y, corners[3].y) - corners[0].y) <= kContactSlack);
    [unroll]
    for (uint dir = 0u; dir < 6u; ++dir)
    {
        const uint axis = dir >> 1u;
        const float plane = (dir & 1u) == 0u ? kCellsF : 0.0;
        uint on = 0u;
        float2 lo = 1.0e30;
        float2 hi = -1.0e30;
        [unroll]
        for (uint c = 0u; c < 4u; ++c)
        {
            if (abs(corners[c][axis] - plane) <= kContactSlack)
            {
                ++on;
                lo = min(lo, CanonicalOf(dir, corners[c]));
                hi = max(hi, CanonicalOf(dir, corners[c]));
            }
        }
        if (on < 2u || (groundCover && axis != 1u && on == 2u))
            continue;
        // The 8x8 occupancy mask puts a 15/16 path and a full block in
        // the same top row. Keep the actual height per side when a flat
        // opaque edge spans it. On both vertical planes canonical v is y.
        // A culled side still has the edge of its top quad.
        if (axis != 1u && !rooting && lo.x <= kContactSlack && hi.x >= kCellsF - kContactSlack
            && hi.y - lo.y <= kContactSlack && hi.y > 0.0)
        {
            const uint height = uint(round(saturate(hi.y / kCellsF) * RELIEF_WALL_UNITS));
            AtomicMax(EntryAddress(haloBlock, dir) + 20u, height);
        }
        if (dir == 3u && rooting)
        {
            AtomicOr(BlockWordAddress(haloBlock), kBlockRooted);
            continue;
        }
        const uint2 bits = ContactBits(lo, hi);
        if (bits.x != 0u)
            AtomicOr(ContactAddress(haloBlock, dir * 2u), bits.x);
        if (bits.y != 0u)
            AtomicOr(ContactAddress(haloBlock, dir * 2u + 1u), bits.y);
    }
    const float2 lo = min(min(corners[0].xz, corners[1].xz), min(corners[2].xz, corners[3].xz));
    const float2 hi = max(max(corners[0].xz, corners[1].xz), max(corners[2].xz, corners[3].xz));
    AtomicOr(ContactAddress(haloBlock, 12u), SpanBits(lo.x, hi.x));
    AtomicOr(ContactAddress(haloBlock, 13u), SpanBits(lo.y, hi.y));
}

bool TextureTiles(TextureRecord record, float2 uvLow, float2 uvHigh)
{
    return (record.flags & kTextureFlagWrapSheet) != 0u
        || ((record.flags & kTextureFlagNonTiling) == 0u && all(uvLow <= 1.0e-3) && all(uvHigh >= 1.0 - 1.0e-3));
}

// The texture's UVs at the face's canonical corners (u, v) = (0, 0), (1, 0)
// and (0, 1), whichever way the mesher wound and rotated it.
void CanonicalCornerUvs(float2 uv0, float2 uv1, float2 uv2, float2 uv3, Face face, int3 blockPos, uint dir,
    out float2 c00, out float2 c10, out float2 c01)
{
    const uint2 axes = CanonicalAxes(dir);
    float3 canonU = float3(0.0, 0.0, 0.0);
    float3 canonV = float3(0.0, 0.0, 0.0);
    canonU[axes.x] = 1.0;
    canonV[axes.y] = 1.0;
    const float3 canonBase = float3(blockPos) + max(face.normal, 0.0);
    const float3 d00 = canonBase - face.corner0;
    const float3 d10 = canonBase + canonU - face.corner0;
    const float3 d01 = canonBase + canonV - face.corner0;
    const float s00 = saturate(dot(d00, face.edgeU));
    const float t00 = saturate(dot(d00, face.edgeV));
    const float s10 = saturate(dot(d10, face.edgeU));
    const float t10 = saturate(dot(d10, face.edgeV));
    const float s01 = saturate(dot(d01, face.edgeU));
    const float t01 = saturate(dot(d01, face.edgeV));
    c00 = lerp(lerp(uv0, uv1, s00), lerp(uv3, uv2, s00), t00);
    c10 = lerp(lerp(uv0, uv1, s10), lerp(uv3, uv2, s10), t10);
    c01 = lerp(lerp(uv0, uv1, s01), lerp(uv3, uv2, s01), t01);
}

// How a face's heights lie on it, as its shell takes them (ReliefFace): its
// quad's texture laid on it as a square of whole texels, a power of two of
// them a side, its edges along the face's own, starting at a texel a whole
// number of squares from the texture's corner, as a pack's textures, its
// connected-texture tiles and its sheets lie on a block. Its shell's a.w
// fields of the face alone (x), b.x (y) and b.y (z); false for any other
// mapping, which stays flat.
static const float kTexelSlack = 0.25;

bool WholeTexels(float value)
{
    return abs(value - round(value)) <= kTexelSlack;
}

bool FaceMapping(TextureRecord record, uint dir, float2 c00, float2 c10, float2 c01, bool wraps, out uint3 words)
{
    words = uint3(0u, 0u, 0u);
    const uint page = record.reliefBounds & 0xFFFu;
    uint width;
    uint height;
    uint layers;
    uint levels;
    t_TexturePages[NonUniformResourceIndex(page)].GetDimensions(0, width, height, layers, levels);
    const float2 size = float2(width, height);
    const float2 t00 = c00 * size;
    const float2 ds = c10 * size - t00;
    const float2 dt = c01 * size - t00;
    // Which of the square's canonical axes runs along the texture's x.
    const bool straight = abs(ds.y) <= kTexelSlack && abs(dt.x) <= kTexelSlack;
    const bool turned = abs(ds.x) <= kTexelSlack && abs(dt.y) <= kTexelSlack;
    if (!straight && !turned)
        return false;
    const float2 along = straight ? float2(ds.x, dt.y) : float2(dt.x, ds.y);
    const float res = round(abs(along.x));
    if (res < 1.0 || res > 32768.0 || abs(abs(along.x) - res) > kTexelSlack || abs(abs(along.y) - res) > kTexelSlack)
        return false;
    const uint texels = uint(res);
    if ((texels & (texels - 1u)) != 0u)
        return false;
    const float2 lowest = t00 + min(ds, 0.0) + min(dt, 0.0);
    if (!WholeTexels(lowest.x) || !WholeTexels(lowest.y))
        return false;
    const int2 offset = int2(round(lowest));
    if (any(offset < 0) || any(offset + int(texels) > int2(width, height)) || any((offset & int(texels - 1u)) != 0))
        return false;
    const uint2 axes = CanonicalAxes(dir);
    const uint axisU = straight ? axes.x : axes.y;
    const uint axisV = straight ? axes.y : axes.x;
    const uint flipU = along.x < 0.0 ? 1u : 0u;
    const uint flipV = along.y < 0.0 ? 1u : 0u;
    const uint filter = g_Push.params.y;
    const uint mode = filter == RELIEF_FILTER_AUTO
        ? (texels < RELIEF_AUTO_SMOOTH_TEXELS ? RELIEF_MODE_PIXELATED : RELIEF_MODE_SMOOTH) : min(filter, RELIEF_MODE_COLUMNS);
    words.x = dir | (firstbitlow(texels) << RELIEF_SHELL_SIZE_SHIFT)
        | ((axisU | (flipU << 2u) | (axisV << 3u) | (flipV << 5u)) << RELIEF_SHELL_AXES_SHIFT)
        | (wraps ? RELIEF_SHELL_WRAPS : 0u) | (mode << RELIEF_SHELL_MODE_SHIFT);
    words.y = (record.reliefBounds & RELIEF_PAGE_LAYER_MASK) | (min(record.reliefDepth, 255u) << RELIEF_SHELL_DEEPEST_SHIFT);
    words.z = uint(offset.x) | (uint(offset.y) << 16u);
    return true;
}

// Whether the carving of a face of the block at `block` (world), `deepest`
// deep in 1/255 of the depth unit, can show in the camera's picture. A point
// h below a face a distance D off moves by at most h / D across the view
// (h sin(angle off the face's normal) / D), so a face whose deepest column is
// under g_Push.origin.w (float bits: half a pixel of the picture, rad) times
// its distance moves nothing by half a pixel, and stays the flat face it is.
// The distance is taken from the centre of the camera's cell
// (g_Push.params.w), less the farthest the camera is from it
// (RELIEF_VIEW_CELL_MARGIN past the cell's corner) and the block's corner
// from its centre, so that every section decides a face alike while the
// camera keeps its cell, and no face that could show stays flat.
static const float kViewCellSlack = (0.5 * float(RELIEF_VIEW_CELL) + RELIEF_VIEW_CELL_MARGIN + 0.5) * 1.7320508;

bool FaceShows(int3 block, uint deepest)
{
    const float limit = asfloat(uint(g_Push.origin.w));
    if (!(limit > 0.0))
        return true;
    const int3 cell = int3(int(g_Push.params.w & 255u), int((g_Push.params.w >> 8u) & 255u),
        int((g_Push.params.w >> 16u) & 255u)) - 128;
    const float3 centre = float3(g_Push.origin.xyz + cell * RELIEF_VIEW_CELL) + 0.5 * float(RELIEF_VIEW_CELL);
    const float distance = max(length(float3(block) + 0.5 - centre) - kViewCellSlack, 0.0);
    return float(deepest) * (DepthUnit() / 255.0) >= limit * distance;
}

// A face rays may meet as carved geometry: opaque, no fluid, no cut-out or
// translucent texture. A light's carving glows as its face does, and its
// emitters stay the flat quad's.
bool EligibleMaterial(PackedMaterial material)
{
    const bool translucent = (material.flagsLayerAlpha & kMaterialFlagTranslucent) != 0u;
    const bool cutout = (material.flagsLayerAlpha & kMaterialFlagCutout) != 0u || ((material.flagsLayerAlpha >> 24u) & 255u) != 0u;
    return !translucent && !cutout && (material.fluidKind & kMaterialFluidKindMask) == 0;
}

// ---------------------------------------------------------------------------
// Frame A: the halo

[numthreads(RELIEF_GROUP_SIZE, 1, 1)]
void ReliefPopulateHalo(uint3 id : SV_DispatchThreadID)
{
    const uint quad = id.x;
    if (quad >= g_Push.shape.x)
        return;
    const SectionHitEntry row = PushRow();
    const PackedMaterial material = LoadMaterial(row, int(quad));
    const bool own = (g_Push.shape.z & RELIEF_FLAG_OWN) != 0u;
    if (own)
    {
        // The flags the micromap tells a section's any-hit triangles by
        // (section_opacity_micromap.cpp): a cut-out's, and a nonzero alpha
        // cutoff; the host builds the BLAS by them.
        const bool translucent = (material.flagsLayerAlpha & kMaterialFlagTranslucent) != 0u;
        const bool cutout = (material.flagsLayerAlpha & kMaterialFlagCutout) != 0u
            || ((material.flagsLayerAlpha >> 24u) & 255u) != 0u;
        const uint flags = (translucent ? RELIEF_QUAD_TRANSLUCENT : 0u) | (translucent || cutout ? RELIEF_QUAD_ANY_HIT : 0u);
        if (flags != 0u)
            AtomicOr(ControlAddress(RELIEF_WORD_QUAD_FLAGS), flags);
    }
    // A layer is its under quad's face (kMaterialFlagLayer): that quad stands
    // for the two, and the bridge shows the layer over it.
    if ((material.flagsLayerAlpha & kMaterialFlagLayer) != 0u)
        return;
    Face face;
    const bool whole = LoadFace(quad, face);
    const int3 block = whole ? BlockOfFace(face) : BlockOfQuad(quad);
    const int3 local = block - g_Push.origin.xyz + int3(kShell, kShell, kShell);
    // The section's own blocks from its own quads; the shell's from its
    // neighbours'.
    if (!InHalo(local) || own != Interior(local))
        return;
    const uint haloBlock = HaloBlock(local);
    AtomicOr(BlockWordAddress(haloBlock), kBlockQuads | (whole ? 0u : kBlockPartial));
    MarkContacts(haloBlock, block, quad, material);
    if (!whole)
        return;
    const uint dir = FaceDirection(face.normal);
    TextureRecord record;
    const bool haveRecord = LoadTextureRecord(row, material.spriteIndex, record);
    const bool eligible = haveRecord && EligibleMaterial(material)
        && (record.flags & (kTextureFlagMissing | kTextureFlagCutout | kTextureFlagTranslucent)) == 0u;
    // Heights the loader gave bounds (texture/texture_loader.h,
    // LoadedTexture::relief_bounds): the pack's own, and those its normal
    // maps imply where the setting carves them too.
    const bool heights = eligible && record.reliefBounds != kNoPageLayer
        && ((record.flags & kTextureFlagDerivedRelief) == 0u || g_Push.params.z != 0u);
    uint3 words = uint3(0u, 0u, 0u);
    bool mapped = false;
    if (heights)
    {
        const float2 uv0 = QuadCornerUv(row, int(quad), 0);
        const float2 uv1 = QuadCornerUv(row, int(quad), 1);
        const float2 uv2 = QuadCornerUv(row, int(quad), 2);
        const float2 uv3 = QuadCornerUv(row, int(quad), 3);
        const float2 uvLow = min(min(uv0, uv1), min(uv2, uv3));
        const float2 uvHigh = max(max(uv0, uv1), max(uv2, uv3));
        float2 c00;
        float2 c10;
        float2 c01;
        CanonicalCornerUvs(uv0, uv1, uv2, uv3, face, block, dir, c00, c10, c01);
        mapped = FaceMapping(record, dir, c00, c10, c01, TextureTiles(record, uvLow, uvHigh), words);
    }
    const bool far = mapped && !FaceShows(block, words.y >> RELIEF_SHELL_DEEPEST_SHIFT);
    if (mapped)
    {
        AtomicMax(ControlAddress(RELIEF_WORD_HEIGHTS_MOST), words.y >> RELIEF_SHELL_DEEPEST_SHIFT);
        AtomicMax(ControlAddress(RELIEF_WORD_HEIGHTS_LEAST), 256u - (words.y >> RELIEF_SHELL_DEEPEST_SHIFT));
    }
    mapped = mapped && !far;
    const uint flags = (eligible ? kFaceEligible : 0u) | (heights ? kFaceHeights : 0u) | (mapped ? kFaceMapped : 0u)
        | (far ? kFaceFar : 0u) | (g_Push.shape.y << RELIEF_ENTRY_ROW_SHIFT);
    const uint64_t entry = EntryAddress(haloBlock, dir);
    // A face with more than one quad is never carved, so which of them wrote
    // the entry does not matter; the count does.
    vk::RawBufferStore<uint4>(entry, uint4(uint(material.spriteIndex), flags, words.x, words.y), 16);
    vk::RawBufferStore<uint>(entry + 16u, words.z, 4);
    vk::RawBufferStore<uint>(entry + 24u, quad, 4);
    AtomicAdd(entry + 28u, 1u);
}

// ---------------------------------------------------------------------------
// What a block is, read from the halo

bool HasQuads(int3 local)
{
    return (LoadBlockWord(local) & kBlockQuads) != 0u;
}

// Whether a face of a halo block is hidden: the block across it covers it,
// so the mesher made no quad of it. Unknown outside the halo, and for a
// block of a section that did not populate it.
bool Hidden(int3 local, uint dir)
{
    return InHalo(local) && SectionPresent(local) && EntryCount(HaloBlock(local), dir) == 0u;
}

// Whether a halo block's quads make it a full opaque cube: none of them
// partial, each face it shows one whole opaque quad. A block without quads
// passes; that it is solid, and no air, its neighbours prove.
bool Cube(int3 local)
{
    if (!InHalo(local) || !SectionPresent(local))
        return false;
    const uint block = HaloBlock(local);
    if ((LoadBlockWord(local) & kBlockPartial) != 0u)
        return false;
    [unroll]
    for (uint dir = 0u; dir < 6u; ++dir)
    {
        const uint count = EntryCount(block, dir);
        if (count > 1u || (count == 1u && (EntryFlags(block, dir) & kFaceEligible) == 0u))
            return false;
    }
    return true;
}

// Whether something stands on face dir of a halo block: the block across it
// has geometry on the face's plane (a slab's or a stair's side, a fence's
// arm, a door, a path, a torch or a carpet on a top), or a fluid's surface
// whose edge lies against a side, where the face's own was hidden by it and
// a carving would open under it. A plant meets no side's plane, and drops
// onto a top's carving (ReliefFlatCopy).
bool StandsOn(int3 local, uint dir)
{
    const int3 across = local + ReliefDirectionStep(dir);
    if (!InHalo(across) || (LoadBlockWord(across) & kBlockPartial) == 0u)
        return false;
    return any(LoadContact(HaloBlock(across), dir ^ 1u) != 0u) || ((dir >> 1u) != 1u && FluidTop(across) > 0.0);
}

// Whether face dir of a halo block is carved: the block a full opaque cube
// with quads, the face one whole quad with the pack's heights laid on it as a
// square of whole texels, and nothing standing on it.
bool Carved(int3 local, uint dir)
{
    if (!InHalo(local) || !HasQuads(local))
        return false;
    const uint block = HaloBlock(local);
    return EntryCount(block, dir) == 1u && (EntryFlags(block, dir) & kFaceMapped) != 0u && Cube(local)
        && !StandsOn(local, dir);
}

// At a re-entrant corner the two visible faces border the same open
// cell. The diagonal cube hides both contacts. Require both contacts so
// a pair of blocks touching only along an edge never acquires a bridge.
bool InsideCorner(int3 diagonal, uint u, uint v)
{
    const int3 a = diagonal + ReliefDirectionStep(u);
    const int3 b = diagonal + ReliefDirectionStep(v);
    return Hidden(diagonal, u) && Hidden(diagonal, v)
        && Hidden(a, u ^ 1u) && Hidden(b, v ^ 1u)
        && Carved(a, v) && Carved(b, u);
}

uint2 CornerDirections(uint dir, uint corner)
{
    return CanonicalAxes(dir) * 2u + uint2(corner & 1u, corner >> 1u);
}

// Whether a block rests on the top of the block under it as a plant does: its
// quads, cut out or translucent, meet its bottom's plane, and no opaque one
// stands on it.
bool Rests(uint block, uint word)
{
    return (word & (kBlockPartial | kBlockRooted)) == (kBlockPartial | kBlockRooted)
        && all(LoadContact(block, 3u) == 0u);
}

[numthreads(RELIEF_GROUP_SIZE, 1, 1)]
void ReliefClassifyBlocks(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= RELIEF_OWN_BLOCKS)
        return;
    const int3 local = int3(int(id.x & 15u), int(id.x >> 8u), int((id.x >> 4u) & 15u)) + int3(kShell, kShell, kShell);
    const uint block = HaloBlock(local);
    const uint word = LoadBlockWord(local);
    // A block of the section's own resting on a carved top: it drops onto
    // that top's carving.
    if (Rests(block, word) && Carved(local - int3(0, 1, 0), 2u))
        AtomicAdd(ControlAddress(RELIEF_WORD_DEPENDENTS), 1u);
    if ((word & kBlockQuads) == 0u || !Cube(local))
        return;
    uint carved = 0u;
    uint shown = 0u;
    uint omitted = 0u;
    uint deepest = 0u;
    [unroll]
    for (uint dir = 0u; dir < 6u; ++dir)
    {
        if (EntryCount(block, dir) != 1u)
            continue;
        shown |= 1u << dir;
        const uint flags = EntryFlags(block, dir);
        if ((flags & kFaceHeights) == 0u)
            continue;
        if ((flags & kFaceMapped) == 0u)
        {
            omitted += (flags & kFaceFar) == 0u ? 1u : 0u;
            continue;
        }
        if (StandsOn(local, dir))
            continue;
        carved |= 1u << dir;
        deepest = max(deepest, EntryShellWords(block, dir).y >> RELIEF_SHELL_DEEPEST_SHIFT);
    }
    if (omitted != 0u)
        AtomicAdd(ControlAddress(RELIEF_WORD_OMITTED), omitted);
    // An exposed end of the diagonal cube can cover the opening, even
    // when that end has no height map. Keep its two incident profiles.
    uint corners = 0u;
    [loop]
    for (uint faces = shown; faces != 0u; faces &= faces - 1u)
    {
        const uint dir = firstbitlow(faces);
        [loop]
        for (uint corner = 0u; corner < 4u; ++corner)
        {
            const uint2 uv = CornerDirections(dir, corner);
            if (InsideCorner(local, uv.x, uv.y))
                corners |= 1u << (dir * 4u + corner);
        }
    }
    if (carved == 0u && corners == 0u)
        return;
    if (corners != 0u)
        AtomicAdd(ControlAddress(RELIEF_WORD_CORNERS), countbits(corners));
    // Its shells, a run by direction (ReliefKeptByOthers finds the others
    // from any one): its carved faces, and the faces it shows that stay flat,
    // whose quads would stand over the carving where it cuts their edges.
    const uint first = AtomicAdd(ControlAddress(RELIEF_WORD_SHELLS), countbits(shown));
    AtomicOr(BlockWordAddress(block), shown << kBlockShellsShift);
    AtomicMax(ControlAddress(RELIEF_WORD_DEEPEST), deepest);
    uint rank = 0u;
    [unroll]
    for (uint dir = 0u; dir < 6u; ++dir)
    {
        if (((shown >> dir) & 1u) == 0u)
            continue;
        const uint trim = (corners >> (dir * 4u)) & 15u;
        StoreControl(RELIEF_CONTROL_SHELLS + first + rank, block | (dir << 16u)
            | (((carved >> dir) & 1u) != 0u ? 0u : RELIEF_NAMED_FLAT) | (trim << RELIEF_NAMED_CORNERS_SHIFT));
        ++rank;
    }
}

// ---------------------------------------------------------------------------
// Frame B: what rays meet

// The drop from the block's top to the rim of the solid neighbour
// across edgeDir (1/256 m), independent of which face exposes its side:
// RELIEF_SHELL_NO_WALL where onto nothing solid, or onto a carving of the
// face's direction, which the carving meets at a common level
// (ReliefEmitShells). A block without quads is solid where it hides the
// block's side toward it (else it is air); a full block is; a partial one is
// where its quads meet its side toward the block along the face's edge, as a
// slab's or a stair's side does, and a plant is not. A fluid stands only
// as high as its surface along a horizontal contact.
uint WallFrom(int3 local, uint dir, uint edgeDir)
{
    const int3 next = local + ReliefDirectionStep(edgeDir);
    if (!InHalo(next) || !SectionPresent(next))
        return RELIEF_SHELL_NO_WALL;
    const uint word = LoadBlockWord(next);
    if ((word & kBlockQuads) == 0u)
        return Hidden(local, edgeDir) ? 0u : RELIEF_SHELL_NO_WALL;
    if ((word & kBlockPartial) == 0u)
        return 0u;
    if ((word & kBlockRooted) == 0u)
    {
        // The neighbour's side toward the block, its squares by its plane's
        // canonical axes: those along the face's edge.
        const uint side = edgeDir ^ 1u;
        if ((side >> 1u) != 1u)
        {
            // The top and the front of a carved cube can both expose
            // this contact. Both must stop at the same rim, even if the
            // mesher culled the side of the neighbouring path or slab.
            const uint height = vk::RawBufferLoad<uint>(EntryAddress(HaloBlock(next), side) + 20u, 4);
            if (height != 0u)
                return uint(RELIEF_WALL_UNITS) - height;
        }
        const uint2 contact = LoadContact(HaloBlock(next), side);
        const uint across = (CanonicalAxes(side).x == (dir >> 1u)) ? 0u : 1u;
        const uint index = (dir & 1u) == 0u ? RELIEF_CONTACT_SIDE - 1u : 0u;
        const uint rowBits = index < 4u ? contact.x >> (index * 8u) : contact.y >> ((index - 4u) * 8u);
        if (across == 0u ? ((contact.x | contact.y) & (0x01010101u << index)) != 0u : (rowBits & 0xFFu) != 0u)
            return 0u;
    }
    const float fluid = FluidTop(next);
    if (fluid > 0.0)
        return (edgeDir >> 1u) != 1u ? uint(floor(saturate(1.0 - fluid) * RELIEF_WALL_UNITS)) : 0u;
    return RELIEF_SHELL_NO_WALL;
}

[numthreads(RELIEF_GROUP_SIZE, 1, 1)]
void ReliefEmitShells(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g_Push.mesh.z)
        return;
    const uint64_t box = DeviceAddress(g_Push.mesh.xy) + uint64_t(g_Push.mesh.z) * uint64_t(RELIEF_SHELL_BYTES)
        + uint64_t(id.x) * uint64_t(RELIEF_BOX_BYTES);
    // A changed section can classify and build in one submission. In that
    // case mesh.z is the capacity, not the count. Vulkan Ray Tracing,
    // Inactive Primitives: a NaN minX makes an AABB inactive. Never read a
    // shell index beyond the run the classifier actually produced.
    if (id.x >= LoadControl(RELIEF_WORD_SHELLS))
    {
        vk::RawBufferStore<uint3>(box, uint3(0x7fc00000u, 0u, 0u), 4);
        vk::RawBufferStore<uint3>(box + 12u, uint3(0u, 0u, 0u), 4);
        return;
    }
    const uint named = LoadControl(RELIEF_CONTROL_SHELLS + id.x);
    const uint block = named & 0xFFFFu;
    const uint dir = (named >> 16u) & 7u;
    const int3 local = HaloLocal(block);
    const int3 world = g_Push.origin.xyz + local - int3(kShell, kShell, kShell);
    const uint run = (LoadBlockWord(local) >> kBlockShellsShift) & 63u;
    // A flat face is its plane alone: no texture's heights, no walls.
    uint3 words = uint3(dir | RELIEF_SHELL_FLAT, 0u, 0u);
    uint walls = 0xFFFFFFFFu;
    uint levels = 0u;
    uint extend = 0u;
    float3 low = float3(world);
    float3 high = float3(world + int3(1, 1, 1));
    uint floorDepth = 0u;
    if ((named & RELIEF_NAMED_FLAT) == 0u)
    {
        words = EntryShellWords(block, dir);
        const ReliefFace face = UnpackReliefFace(words.x, words.y, words.z, DepthUnit());
        const float mean = ReliefBounds(face, int2(0, 0), int(face.size)).b;
        // Its edges -u, +u, -v, +v, the world direction each lies toward:
        // the wall each opens onto, or the face of its direction carved
        // beside it, met at the shallower of their mean depths (above both
        // deepest columns) unless it lays the same texture the same way,
        // whose heights go on across the edge as they tile; and how deep
        // that face goes, whose step down to this one its box closes.
        walls = 0u;
        floorDepth = words.y >> RELIEF_SHELL_DEEPEST_SHIFT;
        [unroll]
        for (uint edge = 0u; edge < 4u; ++edge)
        {
            const uint k = edge >> 1u;
            const bool rising = (edge & 1u) != 0u;
            const uint axis = k == 0u ? face.axisU : face.axisV;
            const bool flip = k == 0u ? face.flipU : face.flipV;
            const uint edgeDir = axis * 2u + (rising != flip ? 0u : 1u);
            const int3 next = local + ReliefDirectionStep(edgeDir);
            uint meets = RELIEF_SHELL_NO_WALL;
            if (Carved(next, dir))
            {
                const uint3 theirs = EntryShellWords(HaloBlock(next), dir);
                const uint theirDeepest = theirs.y >> RELIEF_SHELL_DEEPEST_SHIFT;
                floorDepth = max(floorDepth, theirDeepest);
                if (any(theirs != words))
                {
                    const ReliefFace other = UnpackReliefFace(theirs.x, theirs.y, theirs.z, DepthUnit());
                    const float common = min(mean, ReliefBounds(other, int2(0, 0), int(other.size)).b);
                    meets = min(uint(floor(saturate(common) * 255.0)),
                        min(words.y >> RELIEF_SHELL_DEEPEST_SHIFT, theirDeepest));
                    levels |= 1u << edge;
                }
            }
            else if (Hidden(local, edgeDir) && Cube(next) && InsideCorner(next, edgeDir ^ 1u, dir))
            {
                // Continue this edge until the perpendicular surface can
                // take over. The nearest of the two real profiles wins.
                const int3 other = next + ReliefDirectionStep(dir);
                meets = EntryShellWords(HaloBlock(other), edgeDir ^ 1u).y >> RELIEF_SHELL_DEEPEST_SHIFT;
                extend |= 1u << edge;
                const float extra = float(meets) * (DepthUnit() / 255.0);
                if ((edgeDir & 1u) == 0u)
                    high[axis] += extra;
                else
                    low[axis] -= extra;
            }
            else
                meets = WallFrom(local, dir, edgeDir);
            walls |= meets << (edge * 8u);
        }
    }
    const uint64_t address = DeviceAddress(g_Push.mesh.xy) + uint64_t(id.x) * uint64_t(RELIEF_SHELL_BYTES);
    uint quad = vk::RawBufferLoad<uint>(EntryAddress(block, dir) + 24u, 4);
    uint fields = words.x | (run << RELIEF_SHELL_RUN_SHIFT) | (levels << RELIEF_SHELL_LEVELS_SHIFT)
        | (extend << RELIEF_SHELL_EXTEND_SHIFT);
    uint trim = named >> RELIEF_NAMED_CORNERS_SHIFT;
    if (trim != 0u)
    {
        const uint count = countbits(trim);
        const uint start = AtomicAdd(ControlAddress(RELIEF_WORD_EMITTED_CORNERS), count);
        const uint tail = (g_Push.mesh.z * (RELIEF_SHELL_BYTES + RELIEF_BOX_BYTES) + 15u) & ~15u;
        uint64_t pair = DeviceAddress(g_Push.mesh.xy) + uint64_t(tail + start * RELIEF_CORNER_BYTES);
        const uint info = (quad & RELIEF_SHELL_QUAD_MASK) | (count << 24u);
        fields |= RELIEF_SHELL_TRIM;
        quad = uint((pair - address) >> 4u);
        [loop]
        while (trim != 0u)
        {
            const uint2 uv = CornerDirections(dir, firstbitlow(trim));
            const uint3 a = EntryShellWords(HaloBlock(local + ReliefDirectionStep(uv.x)), uv.y);
            const uint3 b = EntryShellWords(HaloBlock(local + ReliefDirectionStep(uv.y)), uv.x);
            vk::RawBufferStore<uint4>(pair, uint4(a, info), 16);
            vk::RawBufferStore<uint4>(pair + 16u, uint4(b, info), 16);
            pair += RELIEF_CORNER_BYTES;
            trim &= trim - 1u;
        }
    }
    vk::RawBufferStore<uint4>(address, uint4(asuint(world.x), asuint(world.y), asuint(world.z), fields), 16);
    vk::RawBufferStore<uint4>(address + 16u,
        uint4(words.y, words.z, (quad & RELIEF_SHELL_QUAD_MASK) | (floorDepth << RELIEF_SHELL_FLOOR_SHIFT), walls), 16);
    // Its box: the face's square by its floor into the block, as
    // ReliefShellMarch bounds it.
    const uint a = dir >> 1u;
    const float reach = float(floorDepth) * (DepthUnit() / 255.0) + RELIEF_SHELL_SKIN;
    if ((dir & 1u) == 0u)
        low[a] = high[a] - reach;
    else
        high[a] = low[a] + reach;
    vk::RawBufferStore<float3>(box, low, 4);
    vk::RawBufferStore<float3>(box + 12u, high, 4);
}

// ---------------------------------------------------------------------------
// The flat copy

// How far (m) a block of the section's own drops onto the carved top under
// it, if it rests there (Rests): to the deepest point of the carving under its
// footprint, so that what grows on the top grows from within it wherever it
// is cut and stands on air nowhere. A block whose plant goes on above it (its
// quads meet its top's plane, and the block above has quads not whole) keeps
// its top where it is and stretches down instead, so that the two still meet.
// 0 for any other block.
float RestingDrop(int3 local, out bool stretch)
{
    stretch = false;
    if (!Interior(local))
        return 0.0;
    const uint block = HaloBlock(local);
    if (!Rests(block, LoadBlockWord(local)))
        return 0.0;
    const int3 underLocal = local - int3(0, 1, 0);
    if (!Carved(underLocal, 2u))
        return 0.0;
    const uint2 footprint = LoadFootprint(block);
    if (footprint.x == 0u || footprint.y == 0u)
        return 0.0;
    const ReliefFace top = EntryFace(HaloBlock(underLocal), 2u);
    stretch = (LoadBlockWord(local + int3(0, 1, 0)) & kBlockPartial) != 0u && any(LoadContact(block, 2u) != 0u);
    // The texels under the footprint, and on the smooth surface the
    // neighbours its blend reaches.
    const float3 low = float3(float(firstbitlow(footprint.x)), kCellsF, float(firstbitlow(footprint.y))) / kCellsF;
    const float3 high = float3(float(firstbithigh(footprint.x) + 1u), kCellsF, float(firstbithigh(footprint.y) + 1u)) / kCellsF;
    const float2 a = ReliefFaceTexels(top, low);
    const float2 b = ReliefFaceTexels(top, high);
    const int res = int(1u << top.size);
    const int reach = top.mode == RELIEF_MODE_SMOOTH ? 1 : 0;
    int2 first = int2(floor(min(a, b))) - reach;
    int2 last = int2(ceil(max(a, b))) - 1 + reach;
    if (top.wraps && (any(first < 0) || any(last >= res)))
        return top.deepest;
    first = clamp(first, int2(0, 0), int2(res - 1, res - 1));
    last = clamp(last, first, int2(res - 1, res - 1));
    // Their deepest, from a level at which they are a few texels a side.
    int level = 0;
    [loop]
    while (level < int(top.size) && any((last >> level) - (first >> level) > 3))
        ++level;
    float deepest = 0.0;
    [loop]
    for (int y = first.y >> level; y <= (last.y >> level); ++y)
    {
        [loop]
        for (int x = first.x >> level; x <= (last.x >> level); ++x)
            deepest = max(deepest, ReliefBounds(top, int2(x, y), level).a);
    }
    return deepest * DepthUnit();
}

[numthreads(RELIEF_GROUP_SIZE, 1, 1)]
void ReliefFlatCopy(uint3 id : SV_DispatchThreadID)
{
    const uint quad = id.x;
    if (quad >= g_Push.shape.x)
        return;
    const SectionHitEntry row = PushRow();
    const PackedMaterial material = LoadMaterial(row, int(quad));
    // A layer goes with the quad under it.
    const uint faceQuad = (material.flagsLayerAlpha & kMaterialFlagLayer) != 0u && quad > 0u ? quad - 1u : quad;
    Face face;
    const bool whole = LoadFace(faceQuad, face);
    const int3 block = whole ? BlockOfFace(face) : BlockOfQuad(faceQuad);
    const int3 local = block - g_Push.origin.xyz + int3(kShell, kShell, kShell);
    const bool shelled = whole && Interior(local)
        && ((LoadBlockWord(local) >> (kBlockShellsShift + FaceDirection(face.normal))) & 1u) != 0u;
    // A plant's quads drop onto the carving under them; its water's stay.
    bool stretch = false;
    const float drop = shelled || (material.fluidKind & kMaterialFluidKindMask) != 0 ? 0.0 : RestingDrop(local, stretch);
    const uint64_t source = FlatQuadAddress(quad);
    const uint64_t target = DeviceAddress(g_Push.flat.xy) + uint64_t(quad) * 72u;
    // NaN: its triangles are inactive, the face's shell takes their place.
    const float nothing = asfloat(0x7fc00000u);
    [unroll]
    for (uint corner = 0u; corner < 6u; ++corner)
    {
        float3 position = shelled ? nothing.xxx : vk::RawBufferLoad<float3>(source + corner * 12u, 4);
        if (drop > 0.0)
            position.y -= drop * (stretch ? 1.0 - saturate(position.y - float(block.y)) : 1.0);
        vk::RawBufferStore<float3>(target + corner * 12u, position, 4);
    }
}
