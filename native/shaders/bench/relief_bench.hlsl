// relief_bench (src/bench/relief_bench.cpp): what carving block faces by
// their packs' height maps costs a frame, and how it looks, against the same
// terrain flat (lit by the packs' normal maps alone).
//
// A face's texture is laid on as Minecraft lays a full block's (s, t below:
// its u and v), so a pack's connected-texture tiles join up across blocks.
//
// A carved face is a box, the face square by its texture's deepest carving,
// in which a ray finds the face's texel columns through a pyramid of their
// depths: a level coarser than the face's LOD skips what the ray passes over
// (by the least depth under it), and at the LOD a column stands at its
// texels' mean depth (at level 0, the texel's own). A block's solid is what
// all its carved faces keep, so a ray's way into one face's column counts
// only where the block's other carved faces have not cut it away. Where a
// face's carving opens onto a solid neighbour with no carved face of the same
// direction, that neighbour's side is a wall.
//
// Three ways to carve, as shader packs offer them for a pack's heights:
// - Smooth (kFlagSmooth), SEUS PTGI HRR 2.1's default (SMOOTH_PARALLAX):
//   the depths blend between the texels' centres. The surface over a quarter
//   of a cell is the bilinear patch of four centres' depths, met exactly (a
//   quadratic in t); its pyramid's least depths bound a cell's eight
//   neighbours too, as the blend over a cell reaches theirs.
// - Pixelated (BSL, Complementary, Bliss, Photon, Solas): a column a texel.
// - Columns (kFlagSideNormals): a column a texel, its sides lit as the side
//   walls they are (Complementary's and Shrimple's "Sharp").
// Every surface is lit by the normal map of the texel it shows (but for the
// columns' sides with kFlagSideNormals), as every shader pack lights its
// parallax: the height map moves and hides the texels, the normal map lights
// them. g_Push.depthUnit is the depth a height map's full range carves:
// LabPBR's 25% of a block by default.
//
// A bounce sees the carving about where it leaves at its face's LOD (a
// groove's walls still shade and light it), and what it meets further on at
// the LOD of its cone: a diffuse bounce spreads kBounceSpread radians, so a
// face 1 m off needs no column finer than half a metre. Its shadow ray sees
// everything at the LOD its bounce met (sunlight's rays do not spread: the
// footprint stays the bounce's).
//
// Built three times: with RELIEF_BENCH_INTERSECTION the intersection shader
// alone (its RayTCurrent() is volatile, which a module's other shaders'
// cannot share), and with RELIEF_BENCH_SECONDARY too, the bounces' (their
// hit groups follow the primary rays' in the table).

struct BenchConstants
{
    float4 camPos;      // xyz
    float4 camRight;    // xyz: the right edge of the view at unit distance
    float4 camUp;       // xyz: the top edge of the view at unit distance
    float4 camForward;  // xyz
    float4 sunDir;      // xyz toward the sun, w: its radiance onto a facing white surface
    float4 sky;         // rgb: the sky's radiance
};

struct BenchPush
{
    uint frame;
    uint flags;  // kFlag*
    uint res;    // the pack's texels a side
    uint top;    // log2(res): the pyramid's level of one cell a face
    float depthUnit;  // the depth (m) a height map's full range carves
};

static const uint kFlagAccumulate = 1u;
static const uint kFlagCost = 2u;
static const uint kFlagSteps = 4u;
static const uint kFlagNoShadows = 8u;
static const uint kFlagNoBounce = 16u;
static const uint kFlagCalls = 32u;
static const uint kFlagSmooth = 64u;
// Bounces see every face at its own LOD, as primary rays do.
static const uint kFlagFineBounce = 128u;
// The columns' sides are lit by their own direction, not the normal map.
static const uint kFlagSideNormals = 256u;
// A hit's kind: a carved face's surface, its direction in the attributes' x.
static const uint kShellHitKind = 1u;
// A hit's kind holds the LOD it was met at above its two low bits.
static const uint kHitKindLodShift = 2u;
// A diffuse bounce's cone (radians): its width at a distance sets the LOD.
static const float kBounceSpread = 0.5;
// The secondary rays' hit groups: after the primary rays' two.
static const uint kSecondaryHitGroups = 2u;
static const uint kMaxSteps = 1024u;
// How far a carved face's box reaches below its deepest column (m).
static const float kShellSkin = 1.0e-3;

[[vk::binding(0, 0)]] ConstantBuffer<BenchConstants> g_Const;
[[vk::binding(1, 0)]] RaytracingAccelerationStructure g_Scene;
// A carved face. a: its block (x, y, z; the high 16 bits of x its texture
// layer, of y its deepest column in 1/255 of the depth unit), and in w its
// direction (bits 0-2), block type (3-10), LOD level (11-14), its block's
// other carved faces (15-20, a bit per direction), and which of its edges
// (-u, +u, -v, +v: bits 21-24) open onto a solid block with no carved face
// of the same direction. b: the texture layers of its block's six faces, by
// direction, 16 bits each.
struct Shell
{
    uint4 a;
    uint4 b;
};
[[vk::binding(2, 0)]] StructuredBuffer<Shell> g_Shells;
// A flat face: its direction (bits 0-2), texture layer (6-31).
[[vk::binding(3, 0)]] StructuredBuffer<uint> g_Faces;
// Per layer and level: x the least depth of the texels a cell covers (with
// kFlagSmooth, of its eight neighbours' too), y their mean (in the depth
// unit). A texture, not a buffer: its tiled 2D layout keeps a march's cells
// in fewer cache lines (a buffer's rows: 7-20% slower).
[[vk::binding(4, 0)]] Texture2DArray<float2> g_Heights;
// Per layer. rgb: the colour's tint, w: its deepest column (in the depth unit).
[[vk::binding(5, 0)]] StructuredBuffer<float4> g_Materials;
[[vk::binding(6, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> g_Accum;
[[vk::binding(7, 0)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> g_Cost;
[[vk::binding(8, 0)]] Texture2DArray<float4> g_Colours;
// Per layer: LabPBR's normal map (rg: x along u, y along v, as DirectX's).
[[vk::binding(9, 0)]] Texture2DArray<float4> g_Normals;
// Per layer and level: the depths (in the depth unit) at the centres of a cell
// and of its neighbours along u, along v and along both, wrapping around the
// face: the smooth surface's patch from the cell's centre on.
[[vk::binding(10, 0)]] Texture2DArray<float4> g_Patches;
[[vk::push_constant]] BenchPush g_Push;

struct Payload
{
    float t;       // < 0: missed
    uint surface;  // the surface's direction (bits 0-2), its face's (3-5), the face's texture layer (6-31)
    int lod;       // the LOD a carved face was met at; -1 elsewhere
};

float3 DirectionNormal(uint direction)
{
    float3 n = float3(0.0, 0.0, 0.0);
    n[direction >> 1u] = (direction & 1u) == 0u ? 1.0 : -1.0;
    return n;
}

// A face's texture axes, as Minecraft lays a full block's: u runs along
// world axis AxisU (falling when FlipU), v along AxisV. By direction:
// +X: 1-z, 1-y; -X: z, 1-y; +Y: x, z; -Y: x, 1-z; +Z: x, 1-y; -Z: 1-x, 1-y.
uint AxisU(uint face)
{
    return (0xAu >> (face * 2u)) & 3u;
}

uint AxisV(uint face)
{
    return (0x5A5u >> (face * 2u)) & 3u;
}

bool FlipU(uint face)
{
    return ((0x21u >> face) & 1u) != 0u;
}

bool FlipV(uint face)
{
    return ((0x3Bu >> face) & 1u) != 0u;
}

// Face `face`'s texture coordinates (0-1 across it) of block-local `p`.
float2 FaceUv(uint face, float3 p)
{
    const float u = p[AxisU(face)];
    const float v = p[AxisV(face)];
    return float2(FlipU(face) ? 1.0 - u : u, FlipV(face) ? 1.0 - v : v);
}

// The direction a column's (or box's) side faces where a ray stepping
// `stride` along face `face`'s axis `k` (0 u, 1 v) runs into it: against
// the step, in the world.
uint SideDirection(uint face, uint k, int stride)
{
    const uint axis = k == 0u ? AxisU(face) : AxisV(face);
    const bool flip = k == 0u ? FlipU(face) : FlipV(face);
    return axis * 2u + (((stride > 0) != flip) ? 1u : 0u);
}

// The texture layer of direction `g`'s face in a shell's `layers` (its b).
uint ShellLayer(uint3 layers, uint g)
{
    return (layers[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
}

// The depths (m) at the centres of `layer`'s cell `lower` at `level` and of
// its neighbours along u, v and both: the smooth surface's patch between
// them. Cells wrap around the face (a block's texture tiles).
float4 Patch(uint layer, int2 lower, int level)
{
    // A power of two cells a side: a mask wraps negative cells too.
    const int mask = (int(g_Push.res) >> level) - 1;
    return g_Patches.Load(int4(lower & mask, int(layer), level)) * g_Push.depthUnit;
}

// The depth (m) at `level` of `layer`'s surface over face texel position
// `uv`: its column's, or with kFlagSmooth the blend of the four centres
// about it.
float SurfaceDepth(uint layer, float2 uv, int level)
{
    const float size = float(1u << uint(level));
    if ((g_Push.flags & kFlagSmooth) != 0u)
    {
        const float2 c = uv / size - 0.5;
        const int2 i = int2(floor(c));
        const float2 f = c - float2(i);
        const float4 corners = Patch(layer, i, level);
        return lerp(lerp(corners.x, corners.y, f.x), lerp(corners.z, corners.w, f.x), f.y);
    }
    const int last = (int(g_Push.res) >> level) - 1;
    const int2 cell = clamp(int2(floor(uv / size)), int2(0, 0), int2(last, last));
    const float2 depths = g_Heights.Load(int4(cell, int(layer), level));
    return (level == 0 ? depths.x : depths.y) * g_Push.depthUnit;
}

// Whether block-local point `p` (m) is solid for each of the block's carved
// faces (`carved`, by direction; their layers in `layers`) off axis
// `skipAxis`.
bool KeptByOthers(float3 p, uint carved, uint3 layers, uint skipAxis, int lod)
{
    carved &= ~(3u << (skipAxis * 2u));
    if (carved == 0u)
        return true;
    [loop]
    for (uint g = 0u; g < 6u; ++g)
    {
        const uint b = g >> 1u;
        if (((carved >> g) & 1u) == 0u || b == skipAxis)
            continue;
        const float w = (g & 1u) == 0u ? 1.0 - p[b] : p[b];
        const uint layer = ShellLayer(layers, g);
        if (w >= g_Materials[layer].w * g_Push.depthUnit)
            continue;
        if (w < SurfaceDepth(layer, FaceUv(g, p) * float(g_Push.res), lod))
            return false;
    }
    return true;
}

// `n` onto the pixel's count when `flag` is set: kFlagSteps counts a march's
// steps (1 << 20 for one that runs out of them), kFlagCalls the marches.
void Count(uint flag, uint n)
{
    if ((g_Push.flags & flag) != 0u)
        InterlockedAdd(g_Cost[DispatchRaysIndex().xy], n);
}

// Where a ray first meets carved face `shell`'s block in [tMin, tMax], the
// outward direction of the surface it meets there (the face's own on a
// column's top and on the smooth surface), and the LOD it was met at. A box the ray starts in is seen at `baseLod` (-1:
// the face's own); one it enters no finer than its face's LOD, `baseLod`,
// and (with `spread` > 0) what the ray's cone of that spread (radians) is
// wide where it enters.
bool ShellMarch(Shell shell, float3 origin, float3 dir, float tMin, float tMax, int baseLod, float spread,
    out float tHit, out uint direction, out int lodUsed)
{
    tHit = 0.0;
    direction = 0u;
    lodUsed = 0;
    Count(kFlagCalls, 1u);
    const bool smooth = (g_Push.flags & kFlagSmooth) != 0u;
    const uint face = shell.a.w & 7u;
    const int faceLod = int((shell.a.w >> 11u) & 0xFu);
    const uint carved = (shell.a.w >> 15u) & 0x3Fu;
    const uint walls = (shell.a.w >> 21u) & 0xFu;
    const uint layer = shell.a.x >> 16u;
    const uint3 layers = shell.b.xyz;
    const uint a = face >> 1u;
    const bool positive = (face & 1u) == 0u;
    const uint ua = AxisU(face);
    const uint va = AxisV(face);
    const float res = float(g_Push.res);
    const int top = int(g_Push.top);
    const float floorDepth = float(shell.a.y >> 16u) * (g_Push.depthUnit / 255.0) + kShellSkin;

    // Face space: u, v in texels across the face, w in metres into the block.
    const float3 local = origin - float3(shell.a.xyz & 0xFFFFu);
    float3 o = float3(FaceUv(face, local) * res, positive ? 1.0 - local[a] : local[a]);
    float3 d = float3((FlipU(face) ? -dir[ua] : dir[ua]) * res, (FlipV(face) ? -dir[va] : dir[va]) * res,
        positive ? -dir[a] : dir[a]);
    d.x = abs(d.x) < 1.0e-9 ? 1.0e-9 : d.x;
    d.y = abs(d.y) < 1.0e-9 ? 1.0e-9 : d.y;
    d.z = abs(d.z) < 1.0e-9 ? 1.0e-9 : d.z;
    const float3 inv = 1.0 / d;
    const float3 t0 = -o * inv;
    const float3 t1 = (float3(res, res, floorDepth) - o) * inv;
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
    const float3 entry = local + dir * tEnter;  // block-local
    const float span = tExit - tEnter;
    const int2 stride = int2(d.x > 0.0 ? 1 : -1, d.y > 0.0 ? 1 : -1);
    // The bound the ray last crossed: 0 a u bound, 1 a v bound, 2 the face.
    uint crossed = tn.x >= tn.y && tn.x >= tn.z ? 0u : (tn.y >= tn.z ? 1u : 2u);
    // Whether the ray is in the face's columns (which the block's other faces
    // may have cut away); a ray that starts in the box learns it at its first
    // column.
    bool inside = false;
    bool known = tBox >= tMin;
    float t = 0.0;
    int lod = faceLod;
    if (!known && baseLod >= 0)
        lod = baseLod;
    else if (known)
    {
        lod = max(lod, baseLod);
        if (spread > 0.0)
            lod = max(lod, int(floor(log2(max(tEnter * spread * res, 1.0)))));
    }
    lod = min(lod, top);
    lodUsed = lod;
    // The node: its level and cell there. Cells step by whole indices, so a
    // march always moves on. It starts where a cell is about as wide as the
    // ray's way across the box (a steep ray needs no coarser node).
    const float travel = max(abs(d.x), abs(d.y)) * span;
    int level = clamp(int(ceil(log2(max(travel, 1.0)))), lod, top);
    int2 cell = clamp(int2(floor(o.xy / float(1u << uint(level)) + float2(stride) * 1.0e-3)), int2(0, 0),
        int2((int(g_Push.res) >> level) - 1, (int(g_Push.res) >> level) - 1));
    [loop]
    for (uint step = 0u; step < kMaxSteps; ++step)
    {
        const float size = float(1u << uint(level));
        const int last = (int(g_Push.res) >> level) - 1;
        const float2 bound = (float2(cell) + float2(stride > 0)) * size;
        float2 tb = (bound - o.xy) * inv.xy;
        // A cell at the box's edge ends where the box does.
        tb.x = (stride.x > 0 ? cell.x == last : cell.x == 0) ? max(tb.x, span) : tb.x;
        tb.y = (stride.y > 0 ? cell.y == last : cell.y == 0) ? max(tb.y, span) : tb.y;
        const uint exitAxis = tb.x < tb.y ? 0u : 1u;
        const float tNode = clamp(min(tb.x, tb.y), t, span);
        const float wA = o.z + d.z * t;
        const float wB = o.z + d.z * tNode;
        const float2 depths = g_Heights.Load(int4(cell, int(layer), level)) * g_Push.depthUnit;
        // Unless the ray passes over every column of the node, look closer.
        if (!(known && !inside && max(wA, wB) < depths.x))
        {
            if (level > lod)
            {
                // Down to the child (or the LOD's cell) the ray is in.
                const int down = known && !inside ? 1 : level - lod;
                level -= down;
                const float2 p = (o.xy + d.xy * t) / float(1u << uint(level)) + float2(stride) * 1.0e-3;
                const int2 first = cell << down;
                cell = clamp(int2(floor(p)), first, first + int2((1u << uint(down)) - 1u, (1u << uint(down)) - 1u));
                continue;
            }
            if (smooth)
            {
                // The blended surface along the ray's way through the cell, a
                // piece per quarter of the cell it crosses (each a patch of
                // four centres' depths): f(t), the surface's depth less the
                // ray's, is quadratic along a piece, and the solid is f <= 0.
                const float2 middle = (float2(cell) + 0.5) * size;
                const float2 tMiddle = (middle - o.xy) * inv.xy;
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
                    // its corners in one load, and its own coordinates, s
                    // from that centre (0) to the next along u (1), r along v.
                    const int2 lower = cell + min(side, int2(0, 0));
                    const float4 corners = Patch(layer, lower, level);
                    const float2 origin2 = (float2(lower) + 0.5) * size;
                    const float s0 = (o.x - origin2.x) / size, s1 = d.x / size;
                    const float r0 = (o.y - origin2.y) / size, r1 = d.y / size;
                    const float h00 = corners.x;
                    const float hs = corners.y - corners.x, hr = corners.z - corners.x;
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
                    [unroll]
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
                        if (KeptByOthers(entry + dir * te, carved, layers, a, lod))
                        {
                            tHit = tEnter + te;
                            // In through the box's side: the step down to the
                            // neighbour's surface; else the surface itself.
                            direction = te <= 0.0 && crossed != 2u ? SideDirection(face, crossed, stride[crossed]) : face;
                            Count(kFlagSteps, step + 1u);
                            return true;
                        }
                        inside = true;
                    }
                    pa = pb;
                }
            }
            else
            {
                const float column = level == 0 ? depths.x : depths.y;
                if (!known)
                {
                    inside = wA >= column;
                    known = true;
                }
                else if (inside && wA < column)
                    inside = false;  // out of the last column's side, over this one
                else if (!inside && wA >= column)
                {
                    // Into this column's side, or onto the face.
                    if (KeptByOthers(entry + dir * t, carved, layers, a, lod))
                    {
                        tHit = tEnter + t;
                        direction = crossed == 2u ? face : SideDirection(face, crossed, stride[crossed]);
                        Count(kFlagSteps, step + 1u);
                        return true;
                    }
                    inside = true;
                }
                if (!inside && d.z > 0.0)
                {
                    // Down onto the column's top.
                    const float tz = max((column - o.z) * inv.z, t);
                    if (tz <= tNode)
                    {
                        if (KeptByOthers(entry + dir * tz, carved, layers, a, lod))
                        {
                            tHit = tEnter + tz;
                            direction = face;
                            Count(kFlagSteps, step + 1u);
                            return true;
                        }
                        inside = true;
                    }
                }
                else if (inside && d.z < 0.0 && (column - o.z) * inv.z < tNode)
                    inside = false;  // up out of the column's top
            }
        }
        if (tNode >= span)
        {
            // Out of the box; through an edge onto a solid neighbour's side?
            if (leaves < 2u)
            {
                const uint side = leaves * 2u + (stride[leaves] > 0 ? 1u : 0u);
                if (((walls >> side) & 1u) != 0u && (!inside || !KeptByOthers(entry + dir * span, carved, layers, a, lod)))
                {
                    tHit = tEnter + span;
                    direction = SideDirection(face, leaves, stride[leaves]);
                    Count(kFlagSteps, step + 1u);
                    return true;
                }
            }
            Count(kFlagSteps, step + 1u);
            return false;
        }
        t = tNode;
        crossed = exitAxis;
        cell[exitAxis] += stride[exitAxis];
        if (known && !inside)
        {
            // Up a level when the ray leaves the parent node too: past an even
            // cell going up the axis, an odd one going down it. (Climbing as
            // far as the crossing allows wastes the climbs back down on a
            // pack's rough heights: 15-30% slower.)
            if (level < top && ((cell[exitAxis] & 1) == 0) == (stride[exitAxis] > 0))
            {
                cell >>= 1;
                ++level;
            }
        }
    }
    Count(kFlagSteps, 1u << 20);
    return false;
}

#if defined(RELIEF_BENCH_INTERSECTION)
[shader("intersection")]
void ShellIntersection()
{
    const Shell shell = g_Shells[InstanceID() + PrimitiveIndex()];
    float tHit;
    uint direction;
    int lodUsed;
#if defined(RELIEF_BENCH_SECONDARY)
    const float spread = kBounceSpread;
#else
    const float spread = 0.0;
#endif
    if (ShellMarch(shell, WorldRayOrigin(), WorldRayDirection(), RayTMin(), RayTCurrent(), -1, spread, tHit, direction,
        lodUsed))
    {
        BuiltInTriangleIntersectionAttributes attributes;
        attributes.barycentrics = float2(float(direction), 0.0);
        ReportHit(tHit, kShellHitKind | (uint(lodUsed) << kHitKindLodShift), attributes);
    }
}

#else
[shader("closesthit")]
void ClosestHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    payload.t = RayTCurrent();
    payload.lod = -1;
    if (HitKind() < 128u && (HitKind() & ((1u << kHitKindLodShift) - 1u)) == kShellHitKind)
    {
        const Shell shell = g_Shells[InstanceID() + PrimitiveIndex()];
        payload.lod = int(HitKind() >> kHitKindLodShift);
        payload.surface = uint(attributes.barycentrics.x + 0.5) | ((shell.a.w & 7u) << 3u) | ((shell.a.x >> 16u) << 6u);
    }
    else
    {
        const uint flat = g_Faces[InstanceID() + PrimitiveIndex() / 2u];
        payload.surface = flat | ((flat & 7u) << 3u);
    }
}

[shader("miss")]
void Miss(inout Payload payload)
{
    payload.t = -1.0;
    payload.surface = 0u;
    payload.lod = -1;
}

// As RTXPT's visibility rays: inline, the first hit ends them. Carved faces
// as ShellMarch sees them with `baseLod` and `spread`.
bool Visible(float3 origin, float3 dir, int baseLod, float spread)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = 1.0e5;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(g_Scene, RAY_FLAG_NONE, 0xFFu, ray);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            const Shell shell = g_Shells[query.CandidateInstanceID() + query.CandidatePrimitiveIndex()];
            float tHit;
            uint direction;
            int lodUsed;
            if (ShellMarch(shell, origin, dir, ray.TMin, ray.TMax, baseLod, spread, tHit, direction, lodUsed))
                query.CommitProceduralPrimitiveHit(tHit);
        }
    }
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

// `hitGroups`: 0 for the primary rays' hit groups, kSecondaryHitGroups for
// the bounces'.
Payload Trace(float3 origin, float3 dir, uint hitGroups)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = 1.0e5;
    Payload payload;
    payload.t = -1.0;
    payload.surface = 0u;
    payload.lod = -1;
    TraceRay(g_Scene, RAY_FLAG_NONE, 0xFFu, hitGroups, 0u, 0u, ray, payload);
    return payload;
}

// The texel of its face's texture that `surface` shows at `position`: the
// one whose column it bounds.
int2 Texel(uint surface, float3 position)
{
    const float3 p = frac(position - DirectionNormal(surface & 7u) * 1.0e-4);
    const int res = int(g_Push.res);
    return clamp(int2(FaceUv((surface >> 3u) & 7u, p) * float(res)), int2(0, 0), int2(res - 1, res - 1));
}

float3 Albedo(uint surface, int2 texel)
{
    const uint layer = surface >> 6u;
    return g_Colours.Load(int4(texel, int(layer), 0)).rgb * g_Materials[layer].rgb;
}

// The normal `surface` is lit by: its texel's normal map about its face's
// (LabPBR's, x along u and y along v; z = sqrt(1 - x^2 - y^2)), or with
// kFlagSideNormals a column's side's own.
float3 ShadingNormal(uint surface, int2 texel)
{
    const uint direction = surface & 7u;
    const uint face = (surface >> 3u) & 7u;
    if (direction != face && (g_Push.flags & kFlagSideNormals) != 0u)
        return DirectionNormal(direction);
    float2 xy = g_Normals.Load(int4(texel, int(surface >> 6u), 0)).xy * 2.0 - 1.0;
    if (dot(xy, xy) > 1.0)
        xy = normalize(xy);
    float3 u = float3(0.0, 0.0, 0.0);
    float3 v = float3(0.0, 0.0, 0.0);
    u[AxisU(face)] = FlipU(face) ? -1.0 : 1.0;
    v[AxisV(face)] = FlipV(face) ? -1.0 : 1.0;
    return normalize(u * xy.x + v * xy.y + DirectionNormal(face) * sqrt(max(1.0 - dot(xy, xy), 0.0)));
}

uint Hash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

float Random(inout uint state)
{
    state = Hash(state);
    return float(state >> 8u) * (1.0 / 16777216.0);
}

float3 CosineDirection(float3 n, inout uint state)
{
    const float r1 = Random(state);
    const float r2 = Random(state);
    const float phi = 6.28318530718 * r1;
    const float s = sqrt(r2);
    const float3 helper = abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 tx = normalize(cross(helper, n));
    const float3 ty = cross(n, tx);
    return normalize(tx * (cos(phi) * s) + ty * (sin(phi) * s) + n * sqrt(max(1.0 - r2, 0.0)));
}

// A path of one bounce, as a path tracer's first: the hit lit by the sun
// (a shadow ray), and one cosine bounce lit by the sun (a shadow ray) or sky.
[shader("raygeneration")]
void RayGen()
{
    const uint2 pixel = DispatchRaysIndex().xy;
    const uint2 size = DispatchRaysDimensions().xy;
    const bool cost = (g_Push.flags & kFlagCost) != 0u;
    const uint64_t started = cost ? vk::ReadClock(vk::SubgroupScope) : 0u;
    uint state = Hash(pixel.x + pixel.y * 65536u + g_Push.frame * 0x9E3779B9u);
    const bool accumulate = (g_Push.flags & kFlagAccumulate) != 0u;
    const float2 jitter = accumulate ? float2(Random(state), Random(state)) : float2(0.5, 0.5);
    float2 ndc = (float2(pixel) + jitter) / float2(size) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    const float3 dir = normalize(g_Const.camForward.xyz + ndc.x * g_Const.camRight.xyz + ndc.y * g_Const.camUp.xyz);
    const float3 sun = g_Const.sunDir.xyz;
    const float sunRadiance = g_Const.sunDir.w;

    float3 colour = g_Const.sky.rgb;
    const Payload hit = Trace(g_Const.camPos.xyz, dir, 0u);
    if (hit.t >= 0.0)
    {
        const float3 position = g_Const.camPos.xyz + dir * hit.t;
        const int2 texel = Texel(hit.surface, position);
        const float3 n = ShadingNormal(hit.surface, texel);
        const float3 albedo = Albedo(hit.surface, texel);
        // Rays leave off the surface itself (its normal map may lean over it).
        const float3 surfaceNormal = DirectionNormal(hit.surface & 7u);
        const float3 p = position + surfaceNormal * 1.0e-3;
        const float lit = dot(n, sun);
        const bool shadows = (g_Push.flags & kFlagNoShadows) == 0u;
        colour = lit > 0.0 && (!shadows || Visible(p, sun, -1, 0.0)) ? albedo * (lit * sunRadiance) : float3(0.0, 0.0, 0.0);
        if ((g_Push.flags & kFlagNoBounce) == 0u)
        {
            const bool fine = (g_Push.flags & kFlagFineBounce) != 0u;
            float3 bounceDir = CosineDirection(n, state);
            if (dot(bounceDir, surfaceNormal) < 0.0)
                bounceDir -= 2.0 * dot(bounceDir, surfaceNormal) * surfaceNormal;
            const Payload bounce = Trace(p, bounceDir, fine ? 0u : kSecondaryHitGroups);
            if (bounce.t < 0.0)
                colour += albedo * g_Const.sky.rgb;
            else
            {
                const float3 position2 = p + bounceDir * bounce.t;
                const int2 texel2 = Texel(bounce.surface, position2);
                const float3 n2 = ShadingNormal(bounce.surface, texel2);
                const float lit2 = dot(n2, sun);
                const float3 p2 = position2 + DirectionNormal(bounce.surface & 7u) * 1.0e-3;
                if (lit2 > 0.0 && (!shadows || Visible(p2, sun, fine ? -1 : bounce.lod, 0.0)))
                    colour += albedo * Albedo(bounce.surface, texel2) * (lit2 * sunRadiance);
            }
        }
    }

    if (accumulate)
        g_Accum[pixel] = g_Push.frame == 0u ? float4(colour, 1.0) : g_Accum[pixel] + float4(colour, 1.0);
    else
        g_Accum[pixel] = float4(colour, 1.0);
    if (cost)
        g_Cost[pixel] = uint(vk::ReadClock(vk::SubgroupScope) - started);
}
#endif
