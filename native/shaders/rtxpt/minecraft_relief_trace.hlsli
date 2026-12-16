// The relief surface's carved faces as rays meet them (rtxpt/relief_surface.h,
// minecraft_relief_surface.hlsl): each a shell, a box of its section's BLAS,
// a procedural primitive whose intersection this finds.
//
// A face's texture is laid on it as its quad lays it, a square of whole texels
// (its shell's axes, size and the texel the square starts at), so a pack's
// connected-texture tiles and sheets join up across blocks as they are drawn.
//
// A shell is its face's square by its texture's deepest column into the
// block, in which a ray finds the face's texel columns through a pyramid of
// their depths (texture/texture_mips.h, build_relief_bounds): a level coarser
// than the ray's LOD skips what the ray passes over (by the least depth under
// it), and at the LOD a column stands at its texels' mean depth (at level 0,
// the texel's own). The LOD is the coarsest level whose texels are no wider
// than the camera's pixel where the ray meets the shell
// (MinecraftConstants::reliefSurface): what no pixel resolves is not marched.
// A block's solid is what all its carved faces keep, so a ray's way into one
// face's column counts only where the block's other carved faces have not cut
// it away; a face the block shows that stays flat is a shell of its plane
// alone, which those cut too. At an edge where a face meets the carving of
// the face of its direction beside it, both rise or sink to a common level
// (the shallower of their mean depths) over RELIEF_EDGE_BAND in from it, so
// that they join without a step. At a perpendicular wall each surface
// retains its own relief. At an inside corner each last column continues
// into the diagonal until it meets the perpendicular carving. The shell
// exit test closes remaining solid sides.
//
// How a face is carved (RELIEF_MODE_*): pixelated and columns, a column a
// texel; smooth, the depths blended between the texels' centres, where the
// surface over a quarter of a texel is the bilinear patch of four centres'
// depths, met exactly (a quadratic in t), and the pyramid's least depths
// bound a texel's eight neighbours too, as the blend over a texel reaches
// theirs.
//
// The includer declares the texture store's pages, t_TexturePages.

#ifndef MINECRAFT_RELIEF_TRACE_HLSLI
#define MINECRAFT_RELIEF_TRACE_HLSLI

#include "minecraft_scene.hlsli"
#include "minecraft_relief_surface.h"

#ifndef RELIEF_ALLOW_SMOOTH
#define RELIEF_ALLOW_SMOOTH 1
#endif

static const uint kReliefShellSteps = 1024u;
// How far behind the box's side a hit where a ray comes in through it is
// reported (m): a block's own flat side face, where it shows, lies on that
// side and is met first.
static const float kReliefEntryBias = 1.0e-4;

// Exact 2^(-shift) in IEEE 754 for shift in [0, 15].
float ReliefInvPow2(uint shift)
{
    return asfloat((127u - shift) << 23u);
}

// Branchless component select (avoids stack spills and short-circuit branches).
float ReliefAxis(float3 v, uint axis)
{
    return select(axis == 0u, v.x, select(axis == 1u, v.y, v.z));
}

int ReliefAxisI(int3 v, uint axis)
{
    return select(axis == 0u, v.x, select(axis == 1u, v.y, v.z));
}

// Directions: 0 +x, 1 -x, 2 +y, 3 -y, 4 +z, 5 -z.
float3 ReliefDirectionNormal(uint direction)
{
    const float s = (direction & 1u) == 0u ? 1.0 : -1.0;
    return direction < 2u ? float3(s, 0.0, 0.0) : (direction < 4u ? float3(0.0, s, 0.0) : float3(0.0, 0.0, s));
}

int3 ReliefDirectionStep(uint direction)
{
    const int s = (direction & 1u) == 0u ? 1 : -1;
    return direction < 2u ? int3(s, 0, 0) : (direction < 4u ? int3(0, s, 0) : int3(0, 0, s));
}

// ---------------------------------------------------------------------------
// Faces

// A carved face as the march reads it: from its shell, or from its halo
// entry's same fields (minecraft_relief_surface.h).
struct ReliefFace
{
    uint direction;
    // The world axis its texture's u runs along, and whether u falls as the
    // axis rises; v's.
    uint axisU;
    bool flipU;
    uint axisV;
    bool flipV;
    // log2 of the texels across its square.
    uint size;
    bool wraps;
    uint mode;
    // Its bounds' page and layer.
    uint page;
    int layer;
    // Its deepest column (m).
    float deepest;
    // The texel its square starts at.
    int2 offset;
    // What its carving meets at its edges -u, +u, -v, +v: a byte each, and
    // a bit each where a carving beside it (its shell's b.w and levels,
    // minecraft_relief_surface.h).
    uint edges;
    uint levels;
    // The depth unit (m).
    float unit;
};

ReliefFace UnpackReliefFace(uint fields, uint bounds, uint offset, float depthUnit)
{
    ReliefFace face;
    face.direction = fields & RELIEF_SHELL_DIRECTION;
    const uint axes = (fields >> RELIEF_SHELL_AXES_SHIFT) & 63u;
    face.axisU = axes & 3u;
    face.flipU = ((axes >> 2u) & 1u) != 0u;
    face.axisV = (axes >> 3u) & 3u;
    face.flipV = ((axes >> 5u) & 1u) != 0u;
    face.size = (fields >> RELIEF_SHELL_SIZE_SHIFT) & 15u;
    face.wraps = (fields & RELIEF_SHELL_WRAPS) != 0u;
    face.mode = (fields >> RELIEF_SHELL_MODE_SHIFT) & 3u;
    face.page = bounds & 0xFFFu;
    face.layer = int((bounds >> 12u) & 0xFFFu);
    face.deepest = float(bounds >> RELIEF_SHELL_DEEPEST_SHIFT) * (depthUnit / 255.0);
    face.offset = int2(int(offset & 0xFFFFu), int(offset >> 16u));
    face.edges = 0xFFFFFFFFu;
    face.levels = 0u;
    face.unit = depthUnit;
    return face;
}

// Where block-local point p lies across a face's square, in its texels.
float2 ReliefFaceTexels(ReliefFace face, float3 p)
{
    const float u = ReliefAxis(p, face.axisU);
    const float v = ReliefAxis(p, face.axisV);
    return float2(face.flipU ? 1.0 - u : u, face.flipV ? 1.0 - v : v) * float(1u << face.size);
}

// The world direction a column's (or a box's) side faces where a ray
// stepping `stride` along face axis k (0 u, 1 v) runs into it: against the
// step.
uint ReliefSideDirection(ReliefFace face, uint k, int stride)
{
    const uint axis = k == 0u ? face.axisU : face.axisV;
    const bool flip = k == 0u ? face.flipU : face.flipV;
    return axis * 2u + (((stride > 0) != flip) ? 1u : 0u);
}

// The block-local coordinate of a bound of the face's square along axis k,
// `bound` texels from its start.
float ReliefFaceBound(ReliefFace face, uint k, float bound)
{
    const float along = bound * ReliefInvPow2(face.size);
    return (k == 0u ? face.flipU : face.flipV) ? 1.0 - along : along;
}

// A texel of the face's bounds at `level` (texture/texture_mips.h): r the
// least depth under it, g that of it and its eight neighbours, b its mean, a
// its deepest, in the depth unit; `cell` within the face's square.
float4 ReliefBounds(ReliefFace face, int2 cell, int level)
{
    return t_TexturePages[NonUniformResourceIndex(face.page)].Load(int4(cell + (face.offset >> level), face.layer, level));
}

// How many texels the face's cell `cell` at `level` lies in from its edge e
// (-u, +u, -v, +v), to the cell's side toward the edge.
float ReliefEdgeNear(ReliefFace face, uint e, int2 cell, int level)
{
    const float size = float(1u << uint(level));
    const float at = float((e & 2u) == 0u ? cell.x : cell.y) * size;
    return (e & 1u) == 0u ? at : float(1u << face.size) - at - size;
}

// Only coplanar neighbours share a height. A wall byte tells the exit
// tests where the solid side begins. It must not also pull the last
// texels of the floor or wall up to the block plane.
bool ReliefSharpCorners()
{
#if defined(MINECRAFT_BINDINGS_HLSLI)
    return g_Minecraft.reliefSurface.z > 0.0;
#else
    return true;
#endif
}

// A contact's height is in block-local Y. Face-space depth measures
// distance into the face and only coincides with the drop from the rim
// on a top. A side using its own depth here makes a one-sided sheet.
bool ReliefWallAt(ReliefFace face, uint fields, uint side, float localY)
{
    const uint drop = (face.edges >> (side * 8u)) & 255u;
    if (((face.levels >> side) & 1u) != 0u || drop == RELIEF_SHELL_NO_WALL)
        return false;
    if (ReliefSharpCorners() && ((fields >> (RELIEF_SHELL_EXTEND_SHIFT + side)) & 1u) != 0u)
        return false;
    return drop == 0u || localY <= 1.0 - float(drop) / RELIEF_WALL_UNITS;
}

// Column depths and conservative bounds use the same edge constraint.
// Only a top can use the rim's vertical drop as a ramp depth.
float4 ReliefEdgeDepths(ReliefFace face, bool4 isLevel)
{
    const uint4 bytes = (face.edges.xxxx >> uint4(0u, 8u, 16u, 24u)) & 255u;
    const float4 heights = float4(bytes) * (face.unit / 255.0);
    if (ReliefSharpCorners())
        return select(isLevel, heights, 1.0e9.xxxx);
    const float4 wall = select(bytes == RELIEF_SHELL_NO_WALL, 1.0e9.xxxx,
        face.direction == 2u ? float4(bytes) * (1.0 / RELIEF_WALL_UNITS) : 0.0.xxxx);
    return select(isLevel, heights, wall);
}

float ReliefEdged(ReliefFace face, int2 cell, int level, float depth)
{
    if (face.levels == 0u && (ReliefSharpCorners() || face.edges == 0xFFFFFFFFu))
        return depth;
    const float size = float(1u << uint(level));
    const float resF = float(1u << face.size);
    const float2 at = float2(cell) * size;
    const float4 near = float4(at.x, resF - at.x - size, at.y, resF - at.y - size);
    const float4 blend = saturate(near * asfloat((130u - face.size) << 23u));
    if (all(blend >= 1.0))
        return depth;
    const bool4 isLevel = ((face.levels.xxxx >> uint4(0u, 1u, 2u, 3u)) & 1u) != 0u;
    const float4 meet = ReliefEdgeDepths(face, isLevel);
    depth = select(isLevel.x || depth > meet.x, meet.x + (depth - meet.x) * blend.x, depth);
    depth = select(isLevel.y || depth > meet.y, meet.y + (depth - meet.y) * blend.y, depth);
    depth = select(isLevel.z || depth > meet.z, meet.z + (depth - meet.z) * blend.z, depth);
    depth = select(isLevel.w || depth > meet.w, meet.w + (depth - meet.w) * blend.w, depth);
    return depth;
}

// A depth (m) no column, nor smooth surface, over the face's node `cell` at
// `level` lies above as its edges have it (ReliefEdged), from `least`, the
// least under it as carved: smooth, the blend reaches a cell further toward
// each edge.
float ReliefEdgedLeast(ReliefFace face, int2 cell, int level, bool smooth, float least)
{
    if (face.levels == 0u && (ReliefSharpCorners() || face.edges == 0xFFFFFFFFu))
        return least;
    const float size = float(1u << uint(level));
    const float resF = float(1u << face.size);
    const float2 at = float2(cell) * size;
#if RELIEF_ALLOW_SMOOTH
    const float reach = smooth ? size : 0.0;
#else
    const float reach = 0.0;
#endif
    const float4 near = float4(at.x, resF - at.x - size, at.y, resF - at.y - size) - reach;
    const float4 blend = saturate(near * asfloat((130u - face.size) << 23u));
    if (all(blend >= 1.0))
        return least;
    const bool4 isLevel = ((face.levels.xxxx >> uint4(0u, 1u, 2u, 3u)) & 1u) != 0u;
    const float4 meet = ReliefEdgeDepths(face, isLevel);
    least = select(least > meet.x, meet.x + (least - meet.x) * blend.x, least);
    least = select(least > meet.y, meet.y + (least - meet.y) * blend.y, least);
    least = select(least > meet.z, meet.z + (least - meet.z) * blend.z, least);
    least = select(least > meet.w, meet.w + (least - meet.w) * blend.w, least);
    return least;
}

#if RELIEF_ALLOW_SMOOTH
// The mean depth (m) of the face's texel `cell` at `level`, as its edges
// have it: past the square's edge its texture's own where it tiles (around
// the sheet it is a tile of), else the edge's.
float ReliefMeanAt(ReliefFace face, int2 cell, int level, float depthUnit)
{
    const int last = (int(1u << face.size) >> level) - 1;
    int2 at = clamp(cell, int2(0, 0), int2(last, last));
    if (face.wraps && any(at != cell))
    {
        // A smooth patch may reach one texel past the square. Clamp
        // that axis at a wall instead of wrapping to the opposite side.
        if (ReliefSharpCorners())
        {
            const uint u = cell.x < 0 ? 0u : 1u;
            const uint v = cell.y < 0 ? 2u : 3u;
            if (((face.edges >> (u * 8u)) & 255u) != RELIEF_SHELL_NO_WALL) cell.x = at.x;
            if (((face.edges >> (v * 8u)) & 255u) != RELIEF_SHELL_NO_WALL) cell.y = at.y;
        }
        uint width;
        uint height;
        uint layers;
        uint levels;
        t_TexturePages[NonUniformResourceIndex(face.page)].GetDimensions(uint(level), width, height, layers, levels);
        const int2 image = max(int2(int(width), int(height)), int2(1, 1));
        const int2 start = face.offset >> level;
        at = ((cell + start) % image + image) % image - start;
    }
    return ReliefEdged(face, cell, level, ReliefBounds(face, at, level).b * depthUnit);
}

// The depths (m) at the centres of the face's texel `lower` at `level` and of
// its neighbours along u, v and both, the first `count` of them: the smooth
// surface's patch between them. (One read in a loop: the march is inlined at
// every ray query, and SPIR-V's ids run out past a few dozen reads a copy.)
float4 ReliefPatch(ReliefFace face, int2 lower, int level, float depthUnit, uint count)
{
    float corners[4] = { 0.0, 0.0, 0.0, 0.0 };
    [loop]
    for (uint k = 0u; k < count; ++k)
        corners[k] = ReliefMeanAt(face, lower + int2(int(k & 1u), int(k >> 1u)), level, depthUnit);
    return float4(corners[0], corners[1], corners[2], corners[3]);
}
#endif

// The depth (m) at `level` of the face's surface over `texels` across its
// square: its column's, or smooth, the blend of the four centres about it.
float ReliefSurfaceDepth(ReliefFace face, float2 texels, int level, float depthUnit)
{
    level = min(level, int(face.size));
    const int last = (int(1u << face.size) >> level) - 1;
    const float invStep = ReliefInvPow2(uint(level));
#if RELIEF_ALLOW_SMOOTH
    if (face.mode == RELIEF_MODE_SMOOTH)
    {
        const float2 c = texels * invStep - 0.5;
        const int2 lower = int2(floor(c));
        const float2 f = c - float2(lower);
        const float4 corners = ReliefPatch(face, lower, level, depthUnit, 4u);
        return lerp(lerp(corners.x, corners.y, f.x), lerp(corners.z, corners.w, f.x), f.y);
    }
#endif
    const int2 cell = clamp(int2(floor(texels * invStep)), int2(0, 0), int2(last, last));
    return ReliefEdged(face, cell, level, ReliefBounds(face, cell, level).b * depthUnit);
}

// ---------------------------------------------------------------------------
// Shells

struct ReliefShell
{
    uint4 a;
    uint4 b;
};

ReliefShell LoadReliefShell(uint64_t address)
{
    ReliefShell shell;
    shell.a = vk::RawBufferLoad<uint4>(address, 16);
    shell.b = vk::RawBufferLoad<uint4>(address + 16u, 16);
    return shell;
}

uint64_t ReliefShellAddress(SectionHitEntry row, uint index)
{
    return DeviceAddress(row.spriteRecords) + uint64_t(index) * uint64_t(RELIEF_SHELL_BYTES);
}

ReliefFace ReliefShellFace(ReliefShell shell, float depthUnit)
{
    ReliefFace face = UnpackReliefFace(shell.a.w, shell.b.x, shell.b.y, depthUnit);
    face.edges = shell.b.w;
    // These were ordinary full walls (depth zero) in the ramped mode.
    // Keep the wall marker for smooth edge clamping in either mode.
    const uint extend = (shell.a.w >> RELIEF_SHELL_EXTEND_SHIFT) & 15u;
    const uint lanes = ((extend * 0x00204081u) & 0x01010101u) * 255u;
    face.edges &= ~lanes;
    face.levels = (shell.a.w >> RELIEF_SHELL_LEVELS_SHIFT) & 15u;
    return face;
}

// Bounds in face texels. The march already clamps the first cell and
// lets the final cell run to the box exit, so no texture is stretched
// or sampled outside the tile when an edge continues past the square.
float4 ReliefSpan(ReliefShell shell, float res, float depthUnit)
{
    const uint extend = ReliefSharpCorners() ? (shell.a.w >> RELIEF_SHELL_EXTEND_SHIFT) & 15u : 0u;
    const uint4 bytes = (shell.b.wwww >> uint4(0u, 16u, 8u, 24u)) & 255u;
    const float4 extra = float4(select((extend.xxxx & uint4(1u, 4u, 2u, 8u)) != 0u, bytes, 0u.xxxx));
    return float4(0.0, 0.0, res, res) + extra * float4(-1.0, -1.0, 1.0, 1.0) * (depthUnit / 255.0 * res);
}

uint64_t ReliefCornerAddress(uint64_t address, ReliefShell shell)
{
    return address + uint64_t(shell.b.z & RELIEF_SHELL_QUAD_MASK) * 16u;
}

// The level of a face's bounds the march reads where the camera's pixel is
// `width` (m) wide: the coarsest whose texels are no wider.
int ReliefLod(ReliefFace face, float width)
{
    return min(int(floor(log2(max(width * float(1u << face.size), 1.0)))), int(face.size));
}

// Whether block-local point p (m) is solid for each of the block's shells
// `run` but `own`, the run from `first` (one a face, by direction), where the
// camera's pixel is `width` (m) wide. A flat face cuts nothing.
bool ReliefKeptByOthers(uint64_t first, uint run, uint64_t trim, uint own, float3 p, float width, float depthUnit)
{
    // An exposed end of the diagonal is open only where BOTH incident
    // walls were carved away. Read the two edge columns at this height
    // from the original tiles, including their rotation and reflection.
    if (trim != 0u)
    {
        uint count = 1u;
        [loop]
        for (uint i = 0u; i < count; ++i)
        {
            const uint64_t pair = trim + uint64_t(i * RELIEF_CORNER_BYTES);
            const uint4 a = vk::RawBufferLoad<uint4>(pair, 16);
            const uint4 b = vk::RawBufferLoad<uint4>(pair + 16u, 16);
            count = a.w >> 24u;
            bool open = true;
            [loop]
            for (uint k = 0u; k < 2u; ++k)
            {
                const uint4 words = k == 0u ? a : b;
                ReliefFace face = UnpackReliefFace(words.x, words.y, words.z, depthUnit);
                const float at = ReliefAxis(p, face.direction >> 1u);
                const float below = (face.direction & 1u) == 0u ? 1.0 - at : at;
                face.wraps = false;
                const float3 q = saturate(p - ReliefDirectionNormal((k == 0u ? b.x : a.x) & RELIEF_SHELL_DIRECTION));
                if (below >= face.deepest ||
                    below >= ReliefSurfaceDepth(face, ReliefFaceTexels(face, q), ReliefLod(face, width), depthUnit))
                {
                    open = false;
                    break;
                }
            }
            if (open)
                return false;
        }
    }
    uint others = run & ~(1u << own);
    if (others == 0u)
        return true;
    const float maxDeepest = 255.0 * (depthUnit / 255.0);
    [loop]
    while (others != 0u)
    {
        const uint g = firstbitlow(others);
        others &= others - 1u;
        const uint axis = g >> 1u;
        const float pa = ReliefAxis(p, axis);
        const float below = (g & 1u) == 0u ? 1.0 - pa : pa;
        if (below >= maxDeepest)
            continue;
        const ReliefShell shell = LoadReliefShell(
            first + uint64_t(countbits(run & ((1u << g) - 1u))) * uint64_t(RELIEF_SHELL_BYTES));
        if ((shell.a.w & RELIEF_SHELL_FLAT) != 0u)
            continue;
        const float deepest = float(shell.b.x >> RELIEF_SHELL_DEEPEST_SHIFT) * (depthUnit / 255.0);
        if (below >= deepest)
            continue;
        const ReliefFace face = ReliefShellFace(shell, depthUnit);
        if (below < ReliefSurfaceDepth(face, ReliefFaceTexels(face, saturate(p)), ReliefLod(face, width), depthUnit))
            return false;
    }
    return true;
}

// Where a ray meets a carved face, and how.
struct ReliefHit
{
    float t;
    // The direction the surface it meets faces.
    uint direction;
    // On a smooth surface: no plane of its own.
    bool curved;
    // Else the world coordinate of its plane along the direction's axis.
    float plane;
};

// The word a hit's attributes carry (RELIEF_HIT_*): a normal number as a
// float.
uint ReliefHitWord(ReliefHit hit)
{
    return RELIEF_HIT_WORD | hit.direction | (hit.curved ? RELIEF_HIT_CURVED : 0u);
}

// What the LOD reads a ray by (MinecraftConstants::reliefSurface): the depth
// (m) a height map's whole range carves, and the width (m) of the finest
// texel the carving shows where the ray meets it. A camera's ray shows what
// its pixel resolves: the camera's place (world) and that width a metre off.
// A ray past the camera's carries its path's cone (RTXPT's RayCone, which
// picks its textures' levels too; Akenine-Moller et al., "Improved Shader and
// Texture Level of Detail Using Ray Cones", JCGT 10(1), 2021): its width (m)
// at the ray's origin and the angle (rad) it spreads by, so the width t
// along it is coneWidth + coneSpread * t, times the setting's detail; a
// coneWidth below 0 is the camera's ray.
struct ReliefView
{
    float3 camera;
    float footprint;
    float depthUnit;
    float coneWidth;
    float coneSpread;
    float detail;
};

// The width (m) the LOD is picked by where the ray is t along it.
float ReliefWidth(ReliefView view, float3 origin, float3 dir, float t)
{
    return view.coneWidth >= 0.0
        ? (view.coneWidth + view.coneSpread * t) * view.detail
        : length(origin + dir * t - view.camera) * view.footprint;
}

// A path's cone as the tMin of a ray that would start at 0: an intersection
// shader reads of its ray only the ray itself, and a ray's tMin reaches it
// unchanged. The cone's width and spread are each a byte, eighths of a power
// of two rounded down (a narrower cone, a finer level), in a whole number of
// 2^-40 m: under 2^-24 m (6e-8 m), far below a float's step at any place a
// ray starts, so no hit moves. The width is from 2^-16 m, the spread from
// 2^-25 rad; the code is never 0, which is a ray without a cone.
static const float kReliefConeUnit = 9.094947017729282e-13;  // 2^-40
float ReliefConeTMin(float width, float spread)
{
    const float w = clamp(floor(8.0 * log2(max(width, 1.0e-9))) + 128.0, 1.0, 255.0);
    const float s = clamp(floor(8.0 * log2(max(spread, 1.0e-9))) + 200.0, 0.0, 255.0);
    return (w * 256.0 + s) * kReliefConeUnit;
}

// The cone a ray's tMin carries (ReliefConeTMin) into `view`, and the tMin
// the ray was given, 0; a ray with any other tMin keeps both.
void ReliefConeFromTMin(inout ReliefView view, inout float tMin)
{
    const float code = tMin * (1.0 / kReliefConeUnit);
    if (!(code >= 256.0 && code < 65536.0))
        return;
    const uint bits = uint(code);
    view.coneWidth = exp2((float(bits >> 8u) - 128.0) * 0.125);
    view.coneSpread = exp2((float(bits & 255u) - 200.0) * 0.125);
    tMin = 0.0;
}

// Where a ray (origin and direction in world space, the instance's being the
// identity) first meets the block of the shell at `address` within [tMin,
// tMax], the direction the surface it meets faces (the face's own on a
// column's top and on the smooth surface) and the plane it lies on.
bool ReliefShellMarch(uint64_t address, float3 origin, float3 dir, float tMin, float tMax, ReliefView view,
    out ReliefHit hit)
{
    hit = (ReliefHit)0;
    const ReliefShell shell = LoadReliefShell(address);
    const float depthUnit = view.depthUnit;
    const uint direction = shell.a.w & RELIEF_SHELL_DIRECTION;
    const uint run = (shell.a.w >> RELIEF_SHELL_RUN_SHIFT) & 63u;
    const uint rank = countbits(run & ((1u << direction) - 1u));
    const uint64_t first = address - uint64_t(rank) * uint64_t(RELIEF_SHELL_BYTES);
    const uint64_t trim = ReliefSharpCorners() && (shell.a.w & RELIEF_SHELL_TRIM) != 0u
        ? ReliefCornerAddress(address, shell) : 0u;
    const bool hasOthers = (run & ~(1u << direction)) != 0u || trim != 0u;
    const uint a = direction >> 1u;
    const bool positive = (direction & 1u) == 0u;
    const int3 block = asint(shell.a.xyz);
    const float3 local = origin - float3(block);
    const float dirA = ReliefAxis(dir, a);
    const float localA = ReliefAxis(local, a);

    if ((shell.a.w & RELIEF_SHELL_FLAT) != 0u)
    {
        // A face the block shows flat: its plane, met on the way into the
        // block where the block's carved faces keep it.
        if (!(positive ? dirA < 0.0 : dirA > 0.0))
            return false;
        const float face01 = positive ? 1.0 : 0.0;
        const float tPlane = (face01 - localA) / dirA;
        if (!(tPlane >= tMin && tPlane <= tMax))
            return false;
        float3 p = local + dir * tPlane;
        p = a == 0u ? float3(face01, p.y, p.z) : (a == 1u ? float3(p.x, face01, p.z) : float3(p.x, p.y, face01));
        const uint b = a == 0u ? 1u : (a == 1u ? 2u : 0u);
        const uint c = a == 0u ? 2u : (a == 1u ? 0u : 1u);
        const float pb = ReliefAxis(p, b);
        const float pc = ReliefAxis(p, c);
        if (!(pb >= 0.0 && pb <= 1.0 && pc >= 0.0 && pc <= 1.0))
            return false;
        if (hasOthers)
        {
            const float width = ReliefWidth(view, origin, dir, tPlane);
            if (!ReliefKeptByOthers(first, run, trim, direction, p, width, depthUnit))
                return false;
        }
        hit.t = tPlane;
        hit.direction = direction;
        hit.plane = float(ReliefAxisI(block, a)) + face01;
        return true;
    }

    const ReliefFace face = ReliefShellFace(shell, depthUnit);
#if RELIEF_ALLOW_SMOOTH
    const bool smooth = face.mode == RELIEF_MODE_SMOOTH;
#else
    const bool smooth = false;
#endif
    const int res = int(1u << face.size);
    const float resF = float(res);
    const int top = int(face.size);
    const float floorDepth = float(shell.b.z >> RELIEF_SHELL_FLOOR_SHIFT) * (depthUnit / 255.0) + RELIEF_SHELL_SKIN;

    // Face space: u, v in texels across the face, w in metres into the block.
    const float dirU = ReliefAxis(dir, face.axisU);
    const float dirV = ReliefAxis(dir, face.axisV);
    float3 o = float3(ReliefFaceTexels(face, local), positive ? 1.0 - localA : localA);
    float3 d = float3((face.flipU ? -dirU : dirU) * resF,
        (face.flipV ? -dirV : dirV) * resF, positive ? -dirA : dirA);
    d.x = abs(d.x) < 1.0e-9 ? 1.0e-9 : d.x;
    d.y = abs(d.y) < 1.0e-9 ? 1.0e-9 : d.y;
    d.z = abs(d.z) < 1.0e-9 ? 1.0e-9 : d.z;
    const float3 inv = 1.0 / d;
    const float4 extent = ReliefSpan(shell, resF, depthUnit);
    const float3 t0 = (float3(extent.xy, 0.0) - o) * inv;
    const float3 t1 = (float3(extent.zw, floorDepth) - o) * inv;
    const float3 tn = min(t0, t1);
    const float3 tf = max(t0, t1);
    const float tBox = max(max(tn.x, tn.y), tn.z);
    const float tEnter = max(tBox, tMin);
    const float tSlab = min(min(tf.x, tf.y), tf.z);
    const float tExit = min(tSlab, tMax);
    if (!(tEnter < tExit))
        return false;
    // Which bound the ray leaves the box by (0 a u edge, 1 a v edge, 2 the
    // face or the floor), unless tMax ends it first.
    const uint leaves = tSlab > tMax ? 3u : (tf.x <= tf.y && tf.x <= tf.z ? 0u : (tf.y <= tf.z ? 1u : 2u));

    // From here t counts from the entry point, where the numbers are small.
    o += d * tEnter;
    const float3 entry = local + dir * tEnter;
    const float span = tExit - tEnter;
    const int2 stride = int2(d.x > 0.0 ? 1 : -1, d.y > 0.0 ? 1 : -1);
    // The bound the ray last crossed: 0 a u bound, 1 a v bound, 2 the face;
    // and where it lies across the square (texels) on a u or v bound.
    uint crossed = tn.x >= tn.y && tn.x >= tn.z ? 0u : (tn.y >= tn.z ? 1u : 2u);
    float crossedBound = crossed == 0u ? (stride.x > 0 ? extent.x : extent.z)
        : (stride.y > 0 ? extent.y : extent.w);
    // Whether the ray is in the face's columns (which the block's other faces
    // may have cut away); a ray that starts in the box learns it at its first
    // column.
    bool inside = false;
    bool known = tBox >= tMin;
    // Entering through a side of the shell deeper than every column of this
    // face (with no other carved faces on the block to cut it away) hits that
    // side immediately without fetching any bounds texels.
    if (!hasOthers && known && crossed != 2u && o.z >= face.deepest + 1.0e-5)
    {
        hit.t = tEnter + kReliefEntryBias;
        hit.direction = ReliefSideDirection(face, crossed, crossed == 0u ? stride.x : stride.y);
        hit.plane = float(ReliefAxisI(block, hit.direction >> 1u)) + ReliefFaceBound(face, crossed, crossedBound);
        return true;
    }
    // The camera's pixel where it meets the box, or starts in it, and the
    // LOD there.
    const float width = ReliefWidth(view, origin, dir, tEnter);
    const int lod = ReliefLod(face, width);
    float t = 0.0;
    const bool2 posStride = stride > 0;
    const float2 boundOff = float2(posStride);
    // The node: its level and cell there. Cells step by whole indices, so a
    // march always moves on. It starts where a cell is about as wide as the
    // ray's way across the box (a steep ray needs no coarser node).
    const float travel = max(abs(d.x), abs(d.y)) * span;
    int level = clamp(int(ceil(log2(max(travel, 1.0)))), lod, top);
    int2 cell = clamp(int2(floor(o.xy * ReliefInvPow2(uint(level)) + float2(stride) * 1.0e-3)), int2(0, 0),
        int2((res >> level) - 1, (res >> level) - 1));
    bool reachedExit = false;
    [loop]
    for (uint steps = 0u; steps < kReliefShellSteps; ++steps)
    {
        const float size = float(1u << uint(level));
        const int last = (res >> level) - 1;
        const float2 bound = (float2(cell) + boundOff) * size;
        float2 tb = (bound - o.xy) * inv.xy;
        // A cell at the box's edge ends where the box does.
        const int2 edgeCell = select(posStride, int2(last, last), int2(0, 0));
        tb = select(cell == edgeCell, max(tb, span.xx), tb);
        const uint exitAxis = tb.x < tb.y ? 0u : 1u;
        const float tNode = clamp(min(tb.x, tb.y), t, span);
        const float wA = o.z + d.z * t;
        const float wB = o.z + d.z * tNode;
        const float4 bounds = ReliefBounds(face, cell, level);
        if (level > lod)
        {
            const float least = ReliefEdgedLeast(face, cell, level, smooth, (smooth ? bounds.g : bounds.r) * depthUnit);
            // Unless the ray passes over every column of the node, look closer.
            if (!(known && !inside && max(wA, wB) < least))
            {
                // Down to the child (or the LOD's cell) the ray is in.
                const int down = known && !inside ? 1 : level - lod;
                level -= down;
                const float2 p = (o.xy + d.xy * t) * ReliefInvPow2(uint(level)) + float2(stride) * 1.0e-3;
                const int2 firstCell = cell << down;
                const int lastChild = int(1u << uint(down)) - 1;
                cell = clamp(int2(floor(p)), firstCell, firstCell + int2(lastChild, lastChild));
                continue;
            }
        }
#if RELIEF_ALLOW_SMOOTH
        else if (smooth)
        {
            const float least = ReliefEdgedLeast(face, cell, level, true, bounds.g * depthUnit);
            if (!(known && !inside && max(wA, wB) < least))
            {
                // The blended surface along the ray's way through the cell, a
                // piece per quarter of the cell it crosses (each a patch of
                // four centres' depths): f(t), the surface's depth less the
                // ray's, is quadratic along a piece, and the solid is f <= 0.
                const float2 middle = (float2(cell) + 0.5) * size;
                const float2 tMiddle = (middle - o.xy) * inv.xy;
                const float invSize = ReliefInvPow2(uint(level));
                float pa = t;
                [loop]
                for (uint piece = 0u; piece < 3u && pa < tNode; ++piece)
                {
                    float pb = tNode;
                    if (tMiddle.x > pa && tMiddle.x < pb)
                        pb = tMiddle.x;
                    if (tMiddle.y > pa && tMiddle.y < pb)
                        pb = tMiddle.y;
                    const float2 q = o.xy + d.xy * (0.5 * (pa + pb));
                    const int2 side = int2(q.x >= middle.x ? 1 : -1, q.y >= middle.y ? 1 : -1);
                    // The patch from the centre below the piece on each axis:
                    // its corners, and its own coordinates, s from that
                    // centre (0) to the next along u (1), r along v.
                    const int2 lower = cell + min(side, int2(0, 0));
                    const float4 corners = ReliefPatch(face, lower, level, depthUnit, 4u);
                    const float2 origin2 = (float2(lower) + 0.5) * size;
                    const float s0 = (o.x - origin2.x) * invSize;
                    const float s1 = d.x * invSize;
                    const float r0 = (o.y - origin2.y) * invSize;
                    const float r1 = d.y * invSize;
                    const float h00 = corners.x;
                    const float hs = corners.y - corners.x;
                    const float hr = corners.z - corners.x;
                    const float hsr = corners.x - corners.y - corners.z + corners.w;
                    const float A = hsr * s1 * r1;
                    const float B = hs * s1 + hr * r1 + hsr * (s0 * r1 + s1 * r0) - d.z;
                    const float C = h00 + hs * s0 + hr * r0 + hsr * s0 * r0 - o.z;
                    float roots[2] = { -1.0, -1.0 };
                    if (abs(A) < 1.0e-12)
                    {
                        if (B != 0.0)
                            roots[0] = -C / B;
                    }
                    else
                    {
                        const float disc = B * B - 4.0 * A * C;
                        if (disc >= 0.0)
                        {
                            const float k = -0.5 * (B + (B >= 0.0 ? 1.0 : -1.0) * sqrt(disc));
                            const float x1 = k / A;
                            const float x2 = k != 0.0 ? C / k : x1;
                            roots[0] = min(x1, x2);
                            roots[1] = max(x1, x2);
                        }
                    }
                    // The piece's start, then its roots in order: where the
                    // ray goes into the solid, and out.
                    [loop]
                    for (uint e = 0u; e < 3u; ++e)
                    {
                        float te = pa;
                        if (e == 0u)
                        {
                            const bool below = (A * pa + B) * pa + C <= 0.0;
                            if (!known)
                            {
                                inside = below;
                                known = true;
                                continue;
                            }
                            if (inside || !below)
                            {
                                inside = inside && below;
                                continue;
                            }
                        }
                        else
                        {
                            te = roots[e - 1u];
                            if (!(te > pa && te <= pb))
                                continue;
                            const float df = 2.0 * A * te + B;
                            if (inside)
                            {
                                inside = !(df > 0.0);
                                continue;
                            }
                            if (!(df < 0.0))
                                continue;
                        }
                        if (!hasOthers || ReliefKeptByOthers(first, run, trim, face.direction, entry + dir * te, width, depthUnit))
                        {
                            hit.t = tEnter + te;
                            // In through the box's side: the step down to the
                            // neighbour's surface; else the surface itself.
                            if (te <= 0.0 && crossed != 2u)
                            {
                                hit.t += kReliefEntryBias;
                                hit.direction = ReliefSideDirection(face, crossed, crossed == 0u ? stride.x : stride.y);
                                hit.plane = float(ReliefAxisI(block, hit.direction >> 1u))
                                    + ReliefFaceBound(face, crossed, crossedBound);
                            }
                            else
                            {
                                hit.direction = face.direction;
                                hit.curved = true;
                            }
                            return true;
                        }
                        inside = true;
                    }
                    pa = pb;
                }
            }
        }
#endif
        else
        {
            const float column = ReliefEdged(face, cell, level, bounds.b * depthUnit);
            if (!(known && !inside && max(wA, wB) < column))
            {
                // Where the ray goes into the column in the cell: through its
                // side where it comes in (onto the face, in through it), or
                // down onto its top.
                float into = -1.0;
                bool onTop = false;
                if (!known)
                {
                    inside = wA >= column;
                    known = true;
                }
                else if (inside && wA < column)
                    inside = false;  // out of the last column's side, over this one
                else if (!inside && wA >= column)
                    into = t;
                if (into < 0.0 && !inside && d.z > 0.0)
                {
                    const float tz = max((column - o.z) * inv.z, t);
                    if (tz <= tNode)
                    {
                        into = tz;
                        onTop = true;
                    }
                }
                if (into >= 0.0)
                {
                    if (!hasOthers || ReliefKeptByOthers(first, run, trim, face.direction, entry + dir * into, width, depthUnit))
                    {
                        hit.t = tEnter + into;
                        if (onTop || crossed == 2u)
                        {
                            hit.direction = face.direction;
                            hit.plane = float(ReliefAxisI(block, a)) + (positive ? 1.0 - column : column);
                        }
                        else
                        {
                            hit.t += into <= 0.0 ? kReliefEntryBias : 0.0;
                            hit.direction = ReliefSideDirection(face, crossed, crossed == 0u ? stride.x : stride.y);
                            hit.plane = float(ReliefAxisI(block, hit.direction >> 1u)) + ReliefFaceBound(face, crossed, crossedBound);
                        }
                        return true;
                    }
                    inside = true;
                }
                if (inside && d.z < 0.0 && (column - o.z) * inv.z < tNode)
                    inside = false;  // up out of the column's top
            }
        }
        if (tNode >= span)
        {
            reachedExit = true;
            break;
        }
        t = tNode;
        crossed = exitAxis;
        int stepped;
        int stepDir;
        if (exitAxis == 0u)
        {
            cell.x += stride.x;
            stepped = cell.x;
            stepDir = stride.x;
        }
        else
        {
            cell.y += stride.y;
            stepped = cell.y;
            stepDir = stride.y;
        }
        crossedBound = float(stepDir > 0 ? stepped : stepped + 1) * size;
        if (known && !inside)
        {
            // Up a level when the ray leaves the parent node too: past an even
            // cell going up the axis, an odd one going down it. (Climbing as
            // far as the crossing allows wastes the climbs back down on a
            // pack's rough heights: 15-30% slower.)
            if (level < top && ((stepped & 1) == 0) == (stepDir > 0))
            {
                cell >>= 1;
                ++level;
            }
        }
    }
    if (reachedExit && leaves < 2u)
    {
        // Out of the box through an edge: onto a neighbour's side, as far
        // below the face as the neighbour is solid there?
        const int leaveStride = leaves == 0u ? stride.x : stride.y;
        const uint side = leaves * 2u + (leaveStride > 0 ? 1u : 0u);
        if (ReliefWallAt(face, shell.a.w, side, entry.y + dir.y * span)
            && (!inside || (hasOthers && !ReliefKeptByOthers(first, run, trim, face.direction, entry + dir * span, width, depthUnit))))
        {
            hit.t = tEnter + span;
            hit.direction = ReliefSideDirection(face, leaves, leaveStride);
            hit.plane = float(ReliefAxisI(block, hit.direction >> 1u))
                + ReliefFaceBound(face, leaves, leaveStride > 0 ? resF : 0.0);
            return true;
        }
    }
    return false;
}

bool ReliefIntersect(SectionHitEntry row, uint index, float3 origin, float3 direction, float tMin, float tMax,
    ReliefView view, out ReliefHit hit)
{
    hit = (ReliefHit)0;
    if (index >= uint(row.spriteRecordCount) || !(view.depthUnit > 0.0))
        return false;
    return ReliefShellMarch(ReliefShellAddress(row, index), origin, direction, tMin, tMax, view, hit);
}

// Whether a visibility ray (ACCEPT_FIRST_HIT_AND_END_SEARCH) meets the solid
// of the shell's block anywhere within [tMin, tMax]: returns any hit distance
// t in [tMin, tMax] without resolving the nearest hit, normal or plane.
bool ReliefShellVisibility(uint64_t address, float3 origin, float3 dir, float tMin, float tMax, ReliefView view,
    out float hitT)
{
    hitT = 0.0;
    const ReliefShell shell = LoadReliefShell(address);
    const float depthUnit = view.depthUnit;
    const uint direction = shell.a.w & RELIEF_SHELL_DIRECTION;
    const uint run = (shell.a.w >> RELIEF_SHELL_RUN_SHIFT) & 63u;
    const uint rank = countbits(run & ((1u << direction) - 1u));
    const uint64_t first = address - uint64_t(rank) * uint64_t(RELIEF_SHELL_BYTES);
    const uint64_t trim = ReliefSharpCorners() && (shell.a.w & RELIEF_SHELL_TRIM) != 0u
        ? ReliefCornerAddress(address, shell) : 0u;
    const bool hasOthers = (run & ~(1u << direction)) != 0u || trim != 0u;
    const uint a = direction >> 1u;
    const bool positive = (direction & 1u) == 0u;
    const int3 block = asint(shell.a.xyz);
    const float3 local = origin - float3(block);
    const float dirA = ReliefAxis(dir, a);
    const float localA = ReliefAxis(local, a);

    if ((shell.a.w & RELIEF_SHELL_FLAT) != 0u)
    {
        if (!(positive ? dirA < 0.0 : dirA > 0.0))
            return false;
        const float face01 = positive ? 1.0 : 0.0;
        const float tPlane = (face01 - localA) / dirA;
        if (!(tPlane >= tMin && tPlane <= tMax))
            return false;
        float3 p = local + dir * tPlane;
        p = a == 0u ? float3(face01, p.y, p.z) : (a == 1u ? float3(p.x, face01, p.z) : float3(p.x, p.y, face01));
        const uint b = a == 0u ? 1u : (a == 1u ? 2u : 0u);
        const uint c = a == 0u ? 2u : (a == 1u ? 0u : 1u);
        const float pb = ReliefAxis(p, b);
        const float pc = ReliefAxis(p, c);
        if (!(pb >= 0.0 && pb <= 1.0 && pc >= 0.0 && pc <= 1.0))
            return false;
        if (hasOthers)
        {
            const float width = ReliefWidth(view, origin, dir, tPlane);
            if (!ReliefKeptByOthers(first, run, trim, direction, p, width, depthUnit))
                return false;
        }
        hitT = tPlane;
        return true;
    }

    const ReliefFace face = ReliefShellFace(shell, depthUnit);
#if RELIEF_ALLOW_SMOOTH
    const bool smooth = face.mode == RELIEF_MODE_SMOOTH;
#else
    const bool smooth = false;
#endif
    const int res = int(1u << face.size);
    const float resF = float(res);
    const int top = int(face.size);
    const float floorDepth = float(shell.b.z >> RELIEF_SHELL_FLOOR_SHIFT) * (depthUnit / 255.0) + RELIEF_SHELL_SKIN;

    const float dirU = ReliefAxis(dir, face.axisU);
    const float dirV = ReliefAxis(dir, face.axisV);
    float3 o = float3(ReliefFaceTexels(face, local), positive ? 1.0 - localA : localA);
    float3 d = float3((face.flipU ? -dirU : dirU) * resF,
        (face.flipV ? -dirV : dirV) * resF, positive ? -dirA : dirA);
    d.x = abs(d.x) < 1.0e-9 ? 1.0e-9 : d.x;
    d.y = abs(d.y) < 1.0e-9 ? 1.0e-9 : d.y;
    d.z = abs(d.z) < 1.0e-9 ? 1.0e-9 : d.z;
    const float3 inv = 1.0 / d;
    const float4 extent = ReliefSpan(shell, resF, depthUnit);
    const float3 t0 = (float3(extent.xy, 0.0) - o) * inv;
    const float3 t1 = (float3(extent.zw, floorDepth) - o) * inv;
    const float3 tn = min(t0, t1);
    const float3 tf = max(t0, t1);
    const float tBox = max(max(tn.x, tn.y), tn.z);
    const float tEnter = max(tBox, tMin);
    const float tSlab = min(min(tf.x, tf.y), tf.z);
    const float tExit = min(tSlab, tMax);
    if (!(tEnter < tExit))
        return false;
    const uint leaves = tSlab > tMax ? 3u : (tf.x <= tf.y && tf.x <= tf.z ? 0u : (tf.y <= tf.z ? 1u : 2u));

    o += d * tEnter;
    const float3 entry = local + dir * tEnter;
    const float span = tExit - tEnter;
    bool inside = false;
    bool known = tBox >= tMin;

    // A ray entering the shell from outside that reaches deeper than every
    // column (and smooth surface) of this face, at a point kept by the
    // block's other faces, must enter the block's solid within [tEnter, tExit].
    const float wStart = o.z;
    const float wEnd = o.z + d.z * span;
    if (known && max(wStart, wEnd) >= face.deepest + 1.0e-5)
    {
        const float tTest = wStart >= wEnd ? 0.0 : span;
        if (!hasOthers)
        {
            hitT = min(tEnter + tTest, tExit);
            return true;
        }
        const float earlyWidth = ReliefWidth(view, origin, dir, tEnter);
        if (ReliefKeptByOthers(first, run, trim, face.direction, entry + dir * tTest, earlyWidth, depthUnit))
        {
            hitT = min(tEnter + tTest, tExit);
            return true;
        }
    }

    const float width = ReliefWidth(view, origin, dir, tEnter);

    // Upper bound on any edge level that could sink a column below bounds.a.
    float maxLevelMeet = 0.0;
    if (face.levels != 0u)
    {
        [unroll]
        for (uint e = 0u; e < 4u; ++e)
        {
            if (((face.levels >> e) & 1u) != 0u)
                maxLevelMeet = max(maxLevelMeet, float((face.edges >> (e * 8u)) & 255u) * (depthUnit / 255.0));
        }
    }

    const int2 stride = int2(d.x > 0.0 ? 1 : -1, d.y > 0.0 ? 1 : -1);
    const bool2 posStride = stride > 0;
    const float2 boundOff = float2(posStride);
    const int lod = ReliefLod(face, width);
    float t = 0.0;
    const float travel = max(abs(d.x), abs(d.y)) * span;
    int level = clamp(int(ceil(log2(max(travel, 1.0)))), lod, top);
    int2 cell = clamp(int2(floor(o.xy * ReliefInvPow2(uint(level)) + float2(stride) * 1.0e-3)), int2(0, 0),
        int2((res >> level) - 1, (res >> level) - 1));
    bool reachedExit = false;
    [loop]
    for (uint steps = 0u; steps < kReliefShellSteps; ++steps)
    {
        const float size = float(1u << uint(level));
        const int last = (res >> level) - 1;
        const float2 bound = (float2(cell) + boundOff) * size;
        float2 tb = (bound - o.xy) * inv.xy;
        const int2 edgeCell = select(posStride, int2(last, last), int2(0, 0));
        tb = select(cell == edgeCell, max(tb, span.xx), tb);
        const uint exitAxis = tb.x < tb.y ? 0u : 1u;
        const float tNode = clamp(min(tb.x, tb.y), t, span);
        const float wA = o.z + d.z * t;
        const float wB = o.z + d.z * tNode;
        const float4 bounds = ReliefBounds(face, cell, level);
        float testT = -1.0;
        bool descend = false;
        float leafColumn = 0.0;
        if (level > lod)
        {
            const float least = ReliefEdgedLeast(face, cell, level, smooth, (smooth ? bounds.g : bounds.r) * depthUnit);
            if (!(known && !inside && max(wA, wB) < least))
            {
                descend = true;
                // Coarse early-accept: for columns/pixelated, every column in
                // this node lies at or above max(bounds.a * depthUnit, maxLevelMeet).
                if (!smooth && known && !inside)
                {
                    const float nodeDeepest = max(bounds.a * depthUnit, maxLevelMeet);
                    if (max(wA, wB) >= nodeDeepest + 1.0e-5)
                        testT = wA >= wB ? t : tNode;
                }
            }
        }
#if RELIEF_ALLOW_SMOOTH
        else if (smooth)
        {
            const float least = ReliefEdgedLeast(face, cell, level, true, bounds.g * depthUnit);
            if (!(known && !inside && max(wA, wB) < least))
            {
                const float2 middle = (float2(cell) + 0.5) * size;
                const float2 tMiddle = (middle - o.xy) * inv.xy;
                const float invSize = ReliefInvPow2(uint(level));
                float pa = t;
                [loop]
                for (uint piece = 0u; piece < 3u && pa < tNode; ++piece)
                {
                    float pb = tNode;
                    if (tMiddle.x > pa && tMiddle.x < pb)
                        pb = tMiddle.x;
                    if (tMiddle.y > pa && tMiddle.y < pb)
                        pb = tMiddle.y;
                    const float2 q = o.xy + d.xy * (0.5 * (pa + pb));
                    const int2 side = int2(q.x >= middle.x ? 1 : -1, q.y >= middle.y ? 1 : -1);
                    const int2 lower = cell + min(side, int2(0, 0));
                    const float4 corners = ReliefPatch(face, lower, level, depthUnit, 4u);
                    const float2 origin2 = (float2(lower) + 0.5) * size;
                    const float s0 = (o.x - origin2.x) * invSize;
                    const float s1 = d.x * invSize;
                    const float r0 = (o.y - origin2.y) * invSize;
                    const float r1 = d.y * invSize;
                    const float h00 = corners.x;
                    const float hs = corners.y - corners.x;
                    const float hr = corners.z - corners.x;
                    const float hsr = corners.x - corners.y - corners.z + corners.w;
                    const float A = hsr * s1 * r1;
                    const float B = hs * s1 + hr * r1 + hsr * (s0 * r1 + s1 * r0) - d.z;
                    const float C = h00 + hs * s0 + hr * r0 + hsr * s0 * r0 - o.z;
                    float roots[2] = { -1.0, -1.0 };
                    if (abs(A) < 1.0e-12)
                    {
                        if (B != 0.0)
                            roots[0] = -C / B;
                    }
                    else
                    {
                        const float disc = B * B - 4.0 * A * C;
                        if (disc >= 0.0)
                        {
                            const float k = -0.5 * (B + (B >= 0.0 ? 1.0 : -1.0) * sqrt(disc));
                            const float x1 = k / A;
                            const float x2 = k != 0.0 ? C / k : x1;
                            roots[0] = min(x1, x2);
                            roots[1] = max(x1, x2);
                        }
                    }
                    [loop]
                    for (uint e = 0u; e < 3u; ++e)
                    {
                        float te = pa;
                        if (e == 0u)
                        {
                            const bool below = (A * pa + B) * pa + C <= 0.0;
                            if (!known)
                            {
                                inside = below;
                                known = true;
                                continue;
                            }
                            if (inside || !below)
                            {
                                inside = inside && below;
                                continue;
                            }
                        }
                        else
                        {
                            te = roots[e - 1u];
                            if (!(te > pa && te <= pb))
                                continue;
                            const float df = 2.0 * A * te + B;
                            if (inside)
                            {
                                inside = !(df > 0.0);
                                continue;
                            }
                            if (!(df < 0.0))
                                continue;
                        }
                        if (!hasOthers || ReliefKeptByOthers(first, run, trim, face.direction, entry + dir * te, width, depthUnit))
                        {
                            hitT = min(tEnter + te, tExit);
                            return true;
                        }
                        inside = true;
                    }
                    pa = pb;
                }
            }
        }
#endif
        else
        {
            leafColumn = ReliefEdged(face, cell, level, bounds.b * depthUnit);
            if (!(known && !inside && max(wA, wB) < leafColumn))
            {
                if (!known)
                {
                    inside = wA >= leafColumn;
                    known = true;
                }
                else if (inside && wA < leafColumn)
                    inside = false;
                else if (!inside && wA >= leafColumn)
                    testT = t;
                if (testT < 0.0 && !inside && d.z > 0.0)
                {
                    const float tz = max((leafColumn - o.z) * inv.z, t);
                    if (tz <= tNode)
                        testT = tz;
                }
            }
        }
        if (testT >= 0.0)
        {
            if (!hasOthers || ReliefKeptByOthers(first, run, trim, face.direction, entry + dir * testT, width, depthUnit))
            {
                hitT = min(tEnter + testT, tExit);
                return true;
            }
            if (!descend)
                inside = true;
        }
        if (descend)
        {
            const int down = known && !inside ? 1 : level - lod;
            level -= down;
            const float2 p = (o.xy + d.xy * t) * ReliefInvPow2(uint(level)) + float2(stride) * 1.0e-3;
            const int2 firstCell = cell << down;
            const int lastChild = int(1u << uint(down)) - 1;
            cell = clamp(int2(floor(p)), firstCell, firstCell + int2(lastChild, lastChild));
            continue;
        }
        if (!smooth && level == lod && inside && d.z < 0.0 && (leafColumn - o.z) * inv.z < tNode)
            inside = false;
        if (tNode >= span)
        {
            reachedExit = true;
            break;
        }
        t = tNode;
        int stepped;
        int stepDir;
        if (exitAxis == 0u)
        {
            cell.x += stride.x;
            stepped = cell.x;
            stepDir = stride.x;
        }
        else
        {
            cell.y += stride.y;
            stepped = cell.y;
            stepDir = stride.y;
        }
        if (known && !inside)
        {
            if (level < top && ((stepped & 1) == 0) == (stepDir > 0))
            {
                cell >>= 1;
                ++level;
            }
        }
    }
    if (reachedExit && leaves < 2u)
    {
        const int leaveStride = leaves == 0u ? stride.x : stride.y;
        const uint side = leaves * 2u + (leaveStride > 0 ? 1u : 0u);
        if (ReliefWallAt(face, shell.a.w, side, entry.y + dir.y * span)
            && (!inside || (hasOthers && !ReliefKeptByOthers(first, run, trim, face.direction, entry + dir * span, width, depthUnit))))
        {
            hitT = tExit;
            return true;
        }
    }
    return false;
}

bool ReliefVisibilityIntersect(SectionHitEntry row, uint index, float3 origin, float3 direction, float tMin, float tMax,
    ReliefView view, out float hitT)
{
    hitT = 0.0;
    if (index >= uint(row.spriteRecordCount) || !(view.depthUnit > 0.0))
        return false;
    return ReliefShellVisibility(ReliefShellAddress(row, index), origin, direction, tMin, tMax, view, hitT);
}

// ---------------------------------------------------------------------------
// The flat face a hit shows

// A hit on a shell (its attributes' word and plane, at objectHit) as the flat
// face whose texture it shows: the shell's quad, the direction the face and
// the surface face, and the hit, on its plane where it has one, with its
// normal; depthUnit as the march's (ReliefView). The texel is chosen by
// ReliefFlatPoint.
bool LoadReliefHit(SectionHitEntry row, uint index, uint word, float plane, float3 objectHit, float depthUnit,
    out DisplacedHit hit)
{
    hit = (DisplacedHit)0;
    const uint direction = word & RELIEF_HIT_DIRECTION;
    if (index >= uint(row.spriteRecordCount) || direction > 5u)
        return false;
    const uint64_t address = ReliefShellAddress(row, index);
    const ReliefShell shell = LoadReliefShell(address);
    uint quad = shell.b.z;
    if ((shell.a.w & RELIEF_SHELL_TRIM) != 0u)
        quad = vk::RawBufferLoad<uint>(ReliefCornerAddress(address, shell) + 12u, 4);
    hit.quad = int(quad & RELIEF_SHELL_QUAD_MASK);
    hit.faceDirection = shell.a.w & RELIEF_SHELL_DIRECTION;
    hit.direction = direction;
    hit.normal = ReliefDirectionNormal(direction);
    hit.texel = 1.0 / float(1u << ((shell.a.w >> RELIEF_SHELL_SIZE_SHIFT) & 15u));
    hit.mode = (shell.a.w >> RELIEF_SHELL_MODE_SHIFT) & 3u;
    hit.deepest = float(shell.b.x >> RELIEF_SHELL_DEEPEST_SHIFT) * (depthUnit / 255.0);
    hit.position = objectHit;
    if ((word & RELIEF_HIT_CURVED) == 0u)
    {
        const uint axis = direction >> 1u;
        hit.position = axis == 0u ? float3(plane, objectHit.y, objectHit.z)
            : (axis == 1u ? float3(objectHit.x, plane, objectHit.z) : float3(objectHit.x, objectHit.y, plane));
    }
    return hit.faceDirection <= 5u;
}

// The flat face's triangle and barycentrics a hit on its carving shows, from
// the face's own row. A surface facing as the face does (a column's top, the
// smooth surface) shows the face's texel under it; any other is a wall. A
// column's side shows the texel of the column: the one over the point a
// quarter of a texel behind it. Below the face's own carving, where a deeper
// neighbour has bared the block's side, the side shows the face's texture as
// it would lie folded down over the edge from that depth on: the texel as
// far in from the edge as the point is below the carving's depth. A
// neighbour's side, past the square's edge, shows it folded down from the
// face: the texel as far in from the edge as the point is below the face.
bool ReliefFlatPoint(SectionHitEntry row, inout DisplacedHit hit)
{
    float3 p0;
    float3 p1;
    float3 p2;
    if (hit.quad < 0 || hit.quad >= row.quadCount || !TrianglePositions(row, hit.quad * 2, p0, p1, p2))
        return false;
    const bool onFace = hit.faceDirection == hit.direction;
    const float below = max(dot(p0 - hit.position, ReliefDirectionNormal(hit.faceDirection)), 0.0);
    float3 solid = onFace
        ? hit.position
        : hit.position - hit.normal * (max(below - hit.deepest, 0.0) + 0.25 * hit.texel);
    // The flat quad's corners 0, 1, 2 (and 3 = 0 + 2 - 1): its triangles are
    // (0, 1, 2) where t <= s and (0, 2, 3) where t >= s.
    const float3 edgeU = p1 - p0;
    const float3 edgeV = p2 - p1;
    const float uu = max(dot(edgeU, edgeU), 1.0e-12);
    const float vv = max(dot(edgeV, edgeV), 1.0e-12);
    float s = dot(solid - p0, edgeU) / uu;
    float t = dot(solid - p0, edgeV) / vv;
    if (!onFace && (s < 0.0 || s > 1.0 || t < 0.0 || t > 1.0))
    {
        solid = hit.position + hit.normal * (below + 0.25 * hit.texel);
        s = dot(solid - p0, edgeU) / uu;
        t = dot(solid - p0, edgeV) / vv;
    }
    s = saturate(s);
    t = saturate(t);
    hit.flatTriangle = t <= s ? 0 : 1;
    hit.barycentrics = t <= s ? float2(s - t, t) : float2(s, t - s);
    return true;
}

#if defined(MINECRAFT_BINDINGS_HLSLI)
// The LOD's view of the frame (MinecraftConstants::reliefSurface): the
// camera's pixel a metre off, at the detail the setting asks.
ReliefView MinecraftReliefView()
{
    ReliefView view;
    view.camera = g_Const.ptConsts.camera.PosW;
    view.footprint = g_Const.ptConsts.camera.PixelConeSpreadAngle * g_Minecraft.reliefSurface.y;
    view.depthUnit = g_Minecraft.reliefSurface.x;
    view.coneWidth = -1.0;
    view.coneSpread = 0.0;
    view.detail = g_Minecraft.reliefSurface.y;
    return view;
}

// A ray query's procedural candidate, which only a shell is: where the ray
// meets the carving within [tMin, tMax].
bool ReliefCandidateHit(uint customIndex, uint primitive, float3 objectOrigin, float3 objectDirection, float tMin,
    float tMax, out float t)
{
    t = 0.0;
    SectionHitEntry row;
    ReliefHit hit;
    if (int(customIndex) >= kEntityFrameCustomIndex || !LoadSectionRow(t_SectionTable, int(customIndex), row)
        || !DisplacedRow(row)
        || !ReliefIntersect(row, primitive, objectOrigin, objectDirection, tMin, tMax, MinecraftReliefView(), hit))
        return false;
    t = hit.t;
    return true;
}

bool ReliefVisibilityCandidateHit(uint customIndex, uint primitive, float3 objectOrigin, float3 objectDirection,
    float tMin, float tMax, out float t)
{
    t = 0.0;
    SectionHitEntry row;
    if (int(customIndex) >= kEntityFrameCustomIndex || !LoadSectionRow(t_SectionTable, int(customIndex), row)
        || !DisplacedRow(row)
        || !ReliefVisibilityIntersect(row, primitive, objectOrigin, objectDirection, tMin, tMax, MinecraftReliefView(), t))
        return false;
    return true;
}
#endif

#endif // MINECRAFT_RELIEF_TRACE_HLSLI
