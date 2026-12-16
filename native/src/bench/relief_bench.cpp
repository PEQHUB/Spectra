// relief_bench: what carving block faces by their packs' height maps costs a
// frame, and how it looks (shaders/bench/relief_bench.hlsl), against the same
// terrain flat.
//
// Nothing of the game runs: raw Vulkan on the first NVIDIA GPU, a generated
// world of render distance 32 (1024 x 1024 blocks, 192 high, with caves) in
// 16^3 sections of a BLAS each, and real packs' textures, normal maps and
// heights, with their connected-texture tiles (repeat and random, picked as
// Continuity picks them; ctm.txt in a pack's folder). Per camera pose it
// writes each variant's trace time over alternating rounds, its picture (64
// frames accumulated), its per-pixel cost (shader clock) and march steps
// under --out, all of it in summary.json, and viewer.html.
//
// The trace is a path tracer's first bounce at 1920 x 1080: a primary ray, a
// sun shadow ray, a cosine bounce and the bounce's sun shadow ray, the shadow
// rays inline. Per pack (Patrix 32x, whose heights are in a few blocks'
// tiles; coffeePBR 128x, with heights everywhere; and a 512x pack made from
// coffeePBR's at the full depth) the variants are flat, lit by the normal
// maps alone, and carved the shader's three ways (Smooth, Pixelated,
// Columns) at High: a column about half a rendered pixel wide. A face is
// carved (a box of procedural geometry in place of its two triangles) while
// its deepest column is deeper than its pixel footprint, so a texture
// without heights never is.
//
//   relief_bench [--out DIR] [--packs DIR] [--rounds N] [--frames N]
//                [--poses a,b] [--validate]

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "asset/png_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kWidth = 1920;
constexpr uint32_t kHeight = 1080;
constexpr float kFovYDegrees = 70.0f;
// The angle a rendered pixel spans at the centre of the view.
const float kPixelAngle = 2.0f * std::tan(kFovYDegrees * 0.5f * 3.14159265f / 180.0f) / float(kHeight);

constexpr int kWorld = 1024;
constexpr int kWorldHeight = 192;
constexpr int kSection = 16;
constexpr int kSectionsXZ = kWorld / kSection;
constexpr int kSectionsY = kWorldHeight / kSection;
constexpr int kSectionCount = kSectionsXZ * kSectionsY * kSectionsXZ;

// The depth (m) a height map's full range carves by default: LabPBR's 25%
// of a block.
constexpr float kDepthUnit = 0.25f;
constexpr float kShellSkin = 1.0e-3f;  // as the shader's
constexpr uint32_t kMaterialCount = 11;
constexpr uint32_t kMostCustomIndex = (1u << 24) - 1;

const std::array<const char*, kMaterialCount> kMaterialNames = {
    "grass_block_top", "grass_block_side", "dirt", "stone", "deepslate", "andesite",
    "gravel", "sand", "coarse_dirt", "cobblestone", "stone_bricks"};

// Block types; each but grass is its own material.
enum Block : uint8_t {
    kAir, kGrass, kDirt, kStone, kDeepslate, kAndesite, kGravel, kSand, kCoarseDirt, kCobblestone, kStoneBricks
};

// Directions: +X, -X, +Y, -Y, +Z, -Z (axis = d >> 1, positive when even), as the shader's.
constexpr int kStep[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

uint32_t FaceMaterial(uint8_t type, int direction) {
    if (type == kGrass) return direction == 2 ? 0u : (direction == 3 ? 2u : 1u);
    return type;
}

// A face's texture axes, as Minecraft lays a full block's (and the shader):
// u runs along world axis kAxisU (falling when kFlipU), v along kAxisV.
constexpr int kAxisU[6] = {2, 2, 0, 0, 0, 0};
constexpr bool kFlipU[6] = {true, false, false, false, false, true};
constexpr int kAxisV[6] = {1, 1, 2, 2, 1, 1};
constexpr bool kFlipV[6] = {true, true, false, true, true, true};
// Minecraft's Direction (down, up, north, south, west, east) of a direction.
constexpr int kMinecraftFace[6] = {5, 4, 1, 0, 3, 2};

// The seed Continuity's random rules pick a tile by (MathUtil.mix over
// Mth.getSeed, with Java's wrapping arithmetic), as the game's
// ctm_random_seed (asset/ctm_rules.cpp).
uint64_t SplitMix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

int32_t CtmRandomSeed(int32_t x, int32_t y, int32_t z, int face) {
    constexpr uint64_t kGoldenGamma = 0x9E3779B97F4A7C15ull;
    const int32_t xm = int32_t(uint32_t(x) * 3129871u);
    const uint64_t zm = uint64_t(int64_t(z)) * 116129781ull;
    const uint64_t l = uint64_t(int64_t(xm)) ^ zm ^ uint64_t(int64_t(y));
    const int64_t blockSeed = int64_t(l * l * 42317861ull + l * 11ull) >> 16;
    uint64_t seed = (uint64_t(blockSeed) ^ SplitMix64(kGoldenGamma * uint64_t(1 + face))) + kGoldenGamma;
    seed = (seed ^ (seed >> 33)) * 0x62A9D9ED799705F5ull;
    return int32_t(uint32_t(((seed ^ (seed >> 28)) * 0xCB24D0A5C88C35B3ull) >> 32));
}

int64_t FloorMod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r < 0 ? r + b : r;
}

[[noreturn]] void Fail(const std::string& what) {
    std::fprintf(stderr, "relief_bench: %s\n", what.c_str());
    std::fflush(stderr);
    std::exit(1);
}

void Check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) Fail(std::string(what) + " failed (" + std::to_string(int(result)) + ")");
}

constexpr VkDeviceSize Align(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

double Seconds(Clock::time_point since) {
    return std::chrono::duration<double>(Clock::now() - since).count();
}

template <class F>
void ParallelFor(size_t count, F&& body) {
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < count;) body(i);
        });
    }
    for (std::thread& thread : pool) thread.join();
}

// ------------------------------------------------------------------ noise

uint32_t Mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

float Lattice(int x, int y, int z, uint32_t seed) {
    const uint32_t h = Mix(uint32_t(x) * 0x9E3779B1u ^ Mix(uint32_t(y) * 0x85EBCA77u ^ Mix(uint32_t(z) * 0xC2B2AE3Du + seed)));
    return float(h) * (2.0f / 4294967295.0f) - 1.0f;
}

float Smooth(float t) { return t * t * (3.0f - 2.0f * t); }
float Lerp(float a, float b, float t) { return a + (b - a) * t; }

float Noise3(float x, float y, float z, uint32_t seed) {
    const float fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
    const int ix = int(fx), iy = int(fy), iz = int(fz);
    const float tx = Smooth(x - fx), ty = Smooth(y - fy), tz = Smooth(z - fz);
    float c[2][2];
    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < 2; ++k) {
            c[j][k] = Lerp(Lattice(ix, iy + j, iz + k, seed), Lattice(ix + 1, iy + j, iz + k, seed), tx);
        }
    }
    return Lerp(Lerp(c[0][0], c[1][0], ty), Lerp(c[0][1], c[1][1], ty), tz);
}

float Noise2(float x, float z, uint32_t seed) { return Noise3(x, 0.5f, z, seed); }

float Fbm2(float x, float z, int octaves, uint32_t seed) {
    float sum = 0.0f, amplitude = 0.5f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amplitude * Noise2(x, z, seed + uint32_t(i) * 101u);
        norm += amplitude;
        x *= 2.03f;
        z *= 2.03f;
        amplitude *= 0.5f;
    }
    return sum / norm;
}

float SmoothStep(float edge0, float edge1, float x) {
    return Smooth(std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f));
}

// ------------------------------------------------------------------ world

struct World {
    std::vector<uint8_t> blocks;  // (x * kWorld + z) * kWorldHeight + y
    std::vector<int> heights;     // per column: the first air above the ground

    static size_t Index(int x, int y, int z) { return (size_t(x) * kWorld + size_t(z)) * kWorldHeight + size_t(y); }
    static bool In(int x, int y, int z) {
        return x >= 0 && z >= 0 && y >= 0 && x < kWorld && z < kWorld && y < kWorldHeight;
    }
    uint8_t Type(int x, int y, int z) const { return In(x, y, z) ? blocks[Index(x, y, z)] : uint8_t(kAir); }
    // Past the world's sides and below it: solid (no faces there); above it: air.
    bool Solid(int x, int y, int z) const {
        if (y >= kWorldHeight) return false;
        if (!In(x, y, z)) return true;
        return blocks[Index(x, y, z)] != kAir;
    }
    int Height(int x, int z) const { return heights[size_t(x) * kWorld + size_t(z)]; }
};

float RawHeight(float x, float z) {
    float h = 70.0f + Fbm2(x / 230.0f, z / 230.0f, 5, 1) * 46.0f;
    // Terraces where a broad field says so: steps of 7 blocks with steep risers.
    const float terrace = std::clamp(Noise2(x / 170.0f, z / 170.0f, 7) * 2.2f + 0.3f, 0.0f, 1.0f);
    const float step = std::floor(h / 7.0f) * 7.0f + 7.0f * SmoothStep(0.78f, 1.0f, h / 7.0f - std::floor(h / 7.0f));
    return Lerp(h, step, terrace);
}

int SurfaceHeight(int x, int z) {
    const float fx = float(x) + 0.5f, fz = float(z) + 0.5f;
    float h = RawHeight(fx, fz);
    // Level ground around the spawn, for the poses.
    const float spawn = std::hypot(fx - 512.0f, fz - 512.0f);
    h = Lerp(h, RawHeight(512.0f, 512.0f), SmoothStep(30.0f, 14.0f, spawn));
    h += Fbm2(fx / 23.0f, fz / 23.0f, 3, 3) * 3.0f;
    // A plateau east of the spawn: an 11-block cliff 18 blocks away.
    if (std::hypot(fx - 566.0f, fz - 512.0f) < 36.0f) h += 11.0f;
    return std::clamp(int(h), 8, kWorldHeight - 24);
}

World Generate() {
    World world;
    world.blocks.assign(size_t(kWorld) * kWorld * kWorldHeight, kAir);
    world.heights.assign(size_t(kWorld) * kWorld, 0);
    ParallelFor(kWorld, [&](size_t x) {
        for (int z = 0; z < kWorld; ++z) world.heights[x * kWorld + size_t(z)] = SurfaceHeight(int(x), z);
    });

    // Caves from noise on a grid of 4 blocks, as Minecraft's: tunnels where
    // two fields are both near zero, chambers where a third is high.
    constexpr int kCell = 4;
    constexpr int cx = kWorld / kCell + 1, cy = kWorldHeight / kCell + 1;
    std::vector<std::array<float, 3>> caves(size_t(cx) * cy * cx);
    ParallelFor(cx, [&](size_t i) {
        for (int j = 0; j < cy; ++j) {
            for (int k = 0; k < cx; ++k) {
                const float x = float(int(i) * kCell), y = float(j * kCell), z = float(k * kCell);
                caves[(i * cy + size_t(j)) * cx + size_t(k)] = {
                    Noise3(x / 52.0f, y / 30.0f, z / 52.0f, 21), Noise3(x / 52.0f, y / 30.0f, z / 52.0f, 22),
                    Noise3(x / 70.0f, y / 34.0f, z / 70.0f, 23)};
            }
        }
    });
    auto cave = [&](int x, int y, int z) {
        const int i = x / kCell, j = y / kCell, k = z / kCell;
        const float tx = float(x % kCell) / kCell, ty = float(y % kCell) / kCell, tz = float(z % kCell) / kCell;
        std::array<float, 3> v{};
        for (int c = 0; c < 3; ++c) {
            auto at = [&](int a, int b, int d) { return caves[(size_t(i + a) * cy + size_t(j + b)) * cx + size_t(k + d)][c]; };
            v[c] = Lerp(Lerp(Lerp(at(0, 0, 0), at(1, 0, 0), tx), Lerp(at(0, 1, 0), at(1, 1, 0), tx), ty),
                        Lerp(Lerp(at(0, 0, 1), at(1, 0, 1), tx), Lerp(at(0, 1, 1), at(1, 1, 1), tx), ty), tz);
        }
        return (std::abs(v[0]) < 0.075f && std::abs(v[1]) < 0.075f) || v[2] > 0.58f;
    };

    ParallelFor(kWorld, [&](size_t xs) {
        const int x = int(xs);
        for (int z = 0; z < kWorld; ++z) {
            const int h = world.Height(x, z);
            int steepest = 0;
            for (int d = 0; d < 6; d += (d == 1 ? 3 : 1)) {
                const int nx = std::clamp(x + kStep[d][0], 0, kWorld - 1), nz = std::clamp(z + kStep[d][2], 0, kWorld - 1);
                steepest = std::max(steepest, std::abs(world.Height(nx, nz) - h));
            }
            const bool cliff = steepest >= 4;
            const float fx = float(x), fz = float(z);
            uint8_t top = kGrass;
            if (Noise2(fx / 18.0f, fz / 18.0f, 41) > 0.5f) top = kGravel;
            else if (Noise2(fx / 22.0f, fz / 22.0f, 42) > 0.5f) top = kCoarseDirt;
            for (int y = 0; y < h; ++y) {
                const int depth = h - 1 - y;
                uint8_t type = y < 20 ? kDeepslate : kStone;
                if (type == kStone && Noise3(fx / 20.0f, float(y) / 14.0f, fz / 20.0f, 31) > 0.45f) type = kAndesite;
                if (!cliff) {
                    if (h <= 52 && depth <= 3) type = kSand;
                    else if (depth == 0) type = top;
                    else if (depth <= 3) type = kDirt;
                }
                if (y >= 4 && y < h - 6 && cave(x, y, z)) type = kAir;
                world.blocks[World::Index(x, y, z)] = type;
            }
        }
    });

    // A ruin south of the spawn: a stone-brick wall on a course of
    // cobblestone, and a shorter wall at right angles.
    auto wall = [&](int x, int z, int height) {
        const int ground = world.Height(x, z);
        for (int y = ground; y < ground + height && y < kWorldHeight; ++y) {
            world.blocks[World::Index(x, y, z)] = y == ground ? kCobblestone : kStoneBricks;
        }
    };
    for (int x = 505; x < 514; ++x) wall(x, 518, (x * 7) % 3 == 0 ? 3 : 4);
    for (int z = 519; z < 523; ++z) wall(504, z, 3);
    return world;
}

// ------------------------------------------------------------------ faces

struct Face {
    uint16_t x, y, z;
    uint8_t direction, type;
};

struct Section {
    int sx, sy, sz;
    std::vector<Face> faces;
};

std::vector<Section> ExtractFaces(const World& world) {
    std::vector<std::vector<Face>> per(kSectionCount);
    ParallelFor(kSectionCount, [&](size_t s) {
        const int sx = int(s) / (kSectionsY * kSectionsXZ), sy = (int(s) / kSectionsXZ) % kSectionsY, sz = int(s) % kSectionsXZ;
        std::vector<Face>& faces = per[s];
        for (int x = sx * kSection; x < (sx + 1) * kSection; ++x) {
            for (int z = sz * kSection; z < (sz + 1) * kSection; ++z) {
                for (int y = sy * kSection; y < (sy + 1) * kSection; ++y) {
                    const uint8_t type = world.blocks[World::Index(x, y, z)];
                    if (type == kAir) continue;
                    for (int d = 0; d < 6; ++d) {
                        if (!world.Solid(x + kStep[d][0], y + kStep[d][1], z + kStep[d][2])) {
                            faces.push_back({uint16_t(x), uint16_t(y), uint16_t(z), uint8_t(d), type});
                        }
                    }
                }
            }
        }
    });
    std::vector<Section> sections;
    for (int s = 0; s < kSectionCount; ++s) {
        if (per[size_t(s)].empty()) continue;
        sections.push_back({s / (kSectionsY * kSectionsXZ), (s / kSectionsXZ) % kSectionsY, s % kSectionsXZ, std::move(per[size_t(s)])});
    }
    return sections;
}

// The face's two triangles, section-local.
void WriteQuad(const Face& f, const Section& s, float* out) {
    const int a = f.direction >> 1, ua = (a + 1) % 3, va = (a + 2) % 3;
    const float block[3] = {float(f.x - s.sx * kSection), float(f.y - s.sy * kSection), float(f.z - s.sz * kSection)};
    const float plane = block[a] + ((f.direction & 1) == 0 ? 1.0f : 0.0f);
    const float corners[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    const int order[6] = {0, 1, 2, 0, 2, 3};
    for (int i = 0; i < 6; ++i) {
        float* p = out + i * 3;
        p[a] = plane;
        p[ua] = block[ua] + corners[order[i]][0];
        p[va] = block[va] + corners[order[i]][1];
    }
}

// ------------------------------------------------------------------ packs

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
    std::byte* mapped = nullptr;
};

// A material's connected-texture rule (ctm.txt): the faces it tiles (a bit
// per direction), how (repeat: a width x height sheet across blocks; random:
// a tile by the block's seed), and its tiles' layers.
struct CtmRule {
    uint32_t faces = 0;
    bool random = false;
    uint32_t width = 1, height = 1, first = 0, count = 0;
};

struct Pack {
    std::string name;
    uint32_t res = 0, top = 0;
    // Per texture layer (each material's own first, layer m, then its CTM
    // tiles): res^2 RGBA8 sRGB colours, its RGBA8 normal map, the depths (in
    // the depth unit below the face), its deepest column (of the depths the
    // pyramid holds, in the depth unit) and its material.
    std::vector<std::vector<uint8_t>> colours, normals;
    std::vector<std::vector<float>> depths;
    std::vector<float> deepest;
    std::vector<uint32_t> materialOf;
    std::array<std::vector<CtmRule>, kMaterialCount> rules;
    std::vector<uint8_t> pyramid;               // RG8 per level (16-byte aligned), all layers per level
    // As pyramid, R the least of a cell's and its eight neighbours' (wrapping
    // around the face): what bounds the smooth surface over the cell.
    std::vector<uint8_t> smoothPyramid;
    std::vector<VkDeviceSize> levelOffsets;
    // Per level, all layers: RGBA8 the depths at the centres of a cell and
    // of its neighbours along u, along v and along both (wrapping): the
    // smooth surface's patch from that centre on.
    std::vector<uint8_t> patchPyramid;
    std::vector<VkDeviceSize> patchOffsets;
    Image heights, smoothHeights, patches, colourImage, normalImage;
    Buffer materials;

    uint32_t Layers() const { return uint32_t(colours.size()); }

    // The layer face `direction` of a `material` block at (x, y, z) shows:
    // the tile its material's first rule for that face picks, as Continuity's
    // repeat and random sprite providers do, else the material's own.
    uint32_t Layer(uint32_t material, int direction, int x, int y, int z) const {
        const int face = kMinecraftFace[direction];
        for (const CtmRule& rule : rules[material]) {
            if (((rule.faces >> direction) & 1u) == 0) continue;
            if (rule.random) return rule.first + (uint32_t(CtmRandomSeed(x, y, z, face)) & 0x7FFFFFFFu) % rule.count;
            int64_t sx = 0, sy = 0;
            switch (face) {
                case 0: sx = x; sy = -int64_t(z) - 1; break;
                case 1: sx = x; sy = z; break;
                case 2: sx = -int64_t(x) - 1; sy = -int64_t(y); break;
                case 3: sx = x; sy = -int64_t(y); break;
                case 4: sx = z; sy = -int64_t(y); break;
                default: sx = -int64_t(z) - 1; sy = -int64_t(y); break;
            }
            return rule.first + uint32_t(FloorMod(sy, rule.height) * rule.width + FloorMod(sx, rule.width));
        }
        return material;
    }
};

uint32_t Log2(uint32_t v) {
    uint32_t l = 0;
    while ((1u << l) < v) ++l;
    return l;
}

// A texture layer: the colour at `colourPath` and the normal map beside it
// (`_n`; none: flat and without heights), whose alpha is LabPBR's height.
void AddLayer(Pack& pack, const fs::path& colourPath, uint32_t material) {
    renderer::asset::PngImage colour = renderer::asset::load_png_rgba(colourPath.string());
    if (!colour.valid() || colour.width != colour.height) Fail("cannot read a square texture at " + colourPath.string());
    const uint32_t res = uint32_t(colour.width);
    if (pack.res == 0) pack.res = res;
    if (res != pack.res || (res & (res - 1)) != 0) Fail(colourPath.string() + ": every texture of a pack must be one power-of-two size");
    fs::path normalPath = colourPath;
    normalPath.replace_filename(colourPath.stem().string() + "_n.png");
    renderer::asset::PngImage normal = renderer::asset::load_png_rgba(normalPath.string());
    std::vector<uint8_t> normals;
    if (normal.valid()) {
        if (normal.width != colour.width || normal.height != colour.height) Fail(normalPath.string() + ": not its colour's size");
        normals = std::move(normal.rgba);
    } else {
        for (size_t i = 0; i < size_t(res) * res; ++i) normals.insert(normals.end(), {128, 128, 255, 255});
    }
    std::vector<float> depth(size_t(res) * res);
    for (size_t i = 0; i < depth.size(); ++i) depth[i] = float(255 - normals[i * 4 + 3]) / 255.0f;
    pack.colours.push_back(std::move(colour.rgba));
    pack.normals.push_back(std::move(normals));
    pack.depths.push_back(std::move(depth));
    pack.materialOf.push_back(material);
}

Pack LoadPack(const fs::path& dir, const std::string& name) {
    Pack pack;
    pack.name = name;
    for (uint32_t m = 0; m < kMaterialCount; ++m) AddLayer(pack, dir / (std::string(kMaterialNames[m]) + ".png"), m);
    // ctm.txt, a rule a line: its material, faces (a bit per direction),
    // repeat or random, width, height, tile count and the folder of its
    // tiles (0.png, 0_n.png, 1.png ...).
    std::ifstream ctm(dir / "ctm.txt");
    std::string material, method, folder;
    uint32_t faces = 0, width = 0, height = 0, count = 0;
    while (ctm >> material >> faces >> method >> width >> height >> count >> folder) {
        const auto found = std::find(kMaterialNames.begin(), kMaterialNames.end(), material);
        if (found == kMaterialNames.end()) Fail("ctm.txt: no material " + material);
        if (count == 0 || (method != "random" && method != "repeat") || (method == "repeat" && width * height != count)) {
            Fail("ctm.txt: a bad rule for " + material);
        }
        const uint32_t m = uint32_t(found - kMaterialNames.begin());
        pack.rules[m].push_back({faces, method == "random", width, height, pack.Layers(), count});
        for (uint32_t i = 0; i < count; ++i) AddLayer(pack, dir / folder / (std::to_string(i) + ".png"), m);
    }
    pack.top = Log2(pack.res);
    return pack;
}

// `from` made `factor` times finer: colours by nearest texel, depths bilinear
// (wrapping) with a fine grain added, then stretched to the full range (the
// deepest texel at kDepthUnit): a pack at its worst.
Pack StressPack(const Pack& from, uint32_t factor, const std::string& name) {
    Pack pack;
    pack.name = name;
    pack.res = from.res * factor;
    pack.top = Log2(pack.res);
    pack.rules = from.rules;
    pack.materialOf = from.materialOf;
    const uint32_t r = from.res, R = pack.res;
    for (uint32_t l = 0; l < from.Layers(); ++l) {
        std::vector<uint8_t> colour(size_t(R) * R * 4), normal(size_t(R) * R * 4);
        std::vector<float> depth(size_t(R) * R);
        for (uint32_t y = 0; y < R; ++y) {
            for (uint32_t x = 0; x < R; ++x) {
                const size_t source = (size_t(y / factor) * r + x / factor) * 4;
                std::memcpy(&colour[(size_t(y) * R + x) * 4], &from.colours[l][source], 4);
                std::memcpy(&normal[(size_t(y) * R + x) * 4], &from.normals[l][source], 4);
                const float sx = (float(x) + 0.5f) / float(factor) - 0.5f, sy = (float(y) + 0.5f) / float(factor) - 0.5f;
                const int x0 = int(std::floor(sx)), y0 = int(std::floor(sy));
                const float tx = sx - float(x0), ty = sy - float(y0);
                auto at = [&](int xi, int yi) {
                    return from.depths[l][size_t((yi + int(r)) % int(r)) * r + size_t((xi + int(r)) % int(r))];
                };
                const float d = Lerp(Lerp(at(x0, y0), at(x0 + 1, y0), tx), Lerp(at(x0, y0 + 1), at(x0 + 1, y0 + 1), tx), ty);
                depth[size_t(y) * R + x] = d + 0.04f * Noise2(float(x) / 2.5f, float(y) / 2.5f, 900 + l);
            }
        }
        const auto [lo, hi] = std::minmax_element(depth.begin(), depth.end());
        const float low = *lo, range = std::max(*hi - *lo, 1.0e-6f);
        for (float& d : depth) d = (d - low) / range;
        pack.colours.push_back(std::move(colour));
        pack.normals.push_back(std::move(normal));
        pack.depths.push_back(std::move(depth));
    }
    return pack;
}

// Per level: R the least depth of the texels a cell covers (rounded up the
// face, so that a ray over it is over them), G their mean; and each layer's
// deepest column.
void BuildPyramid(Pack& pack) {
    const uint32_t res = pack.res, layers = pack.Layers();
    std::vector<std::vector<uint8_t>> least(layers);
    std::vector<std::vector<float>> mean(layers);
    pack.deepest.assign(layers, 0.0f);
    for (uint32_t m = 0; m < layers; ++m) {
        least[m].resize(size_t(res) * res);
        mean[m].resize(size_t(res) * res);
        uint8_t deepest = 0;
        for (size_t i = 0; i < least[m].size(); ++i) {
            const uint8_t q = uint8_t(std::clamp(std::floor(pack.depths[m][i] * 255.0f + 1.0e-3f), 0.0f, 255.0f));
            least[m][i] = q;
            mean[m][i] = float(q);
            deepest = std::max(deepest, q);
        }
        pack.deepest[m] = float(deepest) / 255.0f;
    }
    pack.pyramid.clear();
    pack.smoothPyramid.clear();
    pack.levelOffsets.clear();
    pack.patchPyramid.clear();
    pack.patchOffsets.clear();
    for (uint32_t level = 0; level <= pack.top; ++level) {
        const uint32_t size = res >> level;
        pack.levelOffsets.push_back(pack.pyramid.size());
        pack.patchOffsets.push_back(pack.patchPyramid.size());
        for (uint32_t m = 0; m < layers; ++m) {
            if (level > 0) {
                std::vector<uint8_t> l(size_t(size) * size);
                std::vector<float> e(size_t(size) * size);
                const uint32_t below = size * 2;
                for (uint32_t y = 0; y < size; ++y) {
                    for (uint32_t x = 0; x < size; ++x) {
                        const size_t c[4] = {size_t(y * 2) * below + x * 2, size_t(y * 2) * below + x * 2 + 1,
                                             size_t(y * 2 + 1) * below + x * 2, size_t(y * 2 + 1) * below + x * 2 + 1};
                        l[size_t(y) * size + x] = std::min({least[m][c[0]], least[m][c[1]], least[m][c[2]], least[m][c[3]]});
                        e[size_t(y) * size + x] = (mean[m][c[0]] + mean[m][c[1]] + mean[m][c[2]] + mean[m][c[3]]) * 0.25f;
                    }
                }
                least[m] = std::move(l);
                mean[m] = std::move(e);
            }
            for (uint32_t y = 0; y < size; ++y) {
                for (uint32_t x = 0; x < size; ++x) {
                    const size_t i = size_t(y) * size + x;
                    const uint8_t centre = uint8_t(std::clamp(std::lround(mean[m][i]), 0L, 255L));
                    pack.pyramid.push_back(least[m][i]);
                    pack.pyramid.push_back(centre);
                    uint8_t around = least[m][i];
                    for (uint32_t dy = size - 1; dy <= size + 1; ++dy) {
                        for (uint32_t dx = size - 1; dx <= size + 1; ++dx) {
                            around = std::min(around, least[m][size_t((y + dy) % size) * size + (x + dx) % size]);
                        }
                    }
                    pack.smoothPyramid.push_back(around);
                    pack.smoothPyramid.push_back(centre);
                }
            }
            auto centreAt = [&](uint32_t x, uint32_t y) {
                return uint8_t(std::clamp(std::lround(mean[m][size_t(y % size) * size + x % size]), 0L, 255L));
            };
            for (uint32_t y = 0; y < size; ++y) {
                for (uint32_t x = 0; x < size; ++x) {
                    for (const uint8_t corner : {centreAt(x, y), centreAt(x + 1, y), centreAt(x, y + 1), centreAt(x + 1, y + 1)}) {
                        pack.patchPyramid.push_back(corner);
                    }
                }
            }
        }
        pack.pyramid.resize(Align(pack.pyramid.size(), 16));
        pack.smoothPyramid.resize(pack.pyramid.size());
        pack.patchPyramid.resize(Align(pack.patchPyramid.size(), 16));
    }
}

// ------------------------------------------------------------------ the GPU

enum class Memory { Device, Upload, Readback };

struct Gpu {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    double nsPerTick = 1.0;
    std::string name, driver;

    PFN_vkCreateAccelerationStructureKHR createAs = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroyAs = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR buildSizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAs = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR asAddress = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmdWriteAsProperties = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR createRtPipelines = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR groupHandles = nullptr;
    PFN_vkCmdTraceRaysKHR cmdTraceRays = nullptr;

    // A command buffer whose work follows everything before it.
    void Begin() {
        Check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        Check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);
    }

    void Submit() {
        Check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        Check(vkResetFences(device, 1, &fence), "vkResetFences");
        Check(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");
        Check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    }
};

void Barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags srcAccess, VkPipelineStageFlags dst, VkAccessFlags dstAccess) {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void ImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags src,
                  VkAccessFlags srcAccess, VkPipelineStageFlags dst, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

template <class T>
void Load(VkDevice device, T& fn, const char* name) {
    fn = reinterpret_cast<T>(vkGetDeviceProcAddr(device, name));
    if (fn == nullptr) Fail(std::string("missing ") + name);
}

Gpu MakeGpu(bool validate) {
    Gpu gpu;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "relief_bench";
    app.apiVersion = VK_API_VERSION_1_3;
    std::vector<const char*> layers;
    if (validate) {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> available(count);
        vkEnumerateInstanceLayerProperties(&count, available.data());
        for (const VkLayerProperties& layer : available) {
            if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0) layers.push_back("VK_LAYER_KHRONOS_validation");
        }
        if (layers.empty()) Fail("--validate: VK_LAYER_KHRONOS_validation is not installed");
    }
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &app;
    instanceInfo.enabledLayerCount = uint32_t(layers.size());
    instanceInfo.ppEnabledLayerNames = layers.data();
    Check(vkCreateInstance(&instanceInfo, nullptr, &gpu.instance), "vkCreateInstance");

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(gpu.instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(gpu.instance, &count, devices.data());
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(device, &properties);
        if (properties.vendorID == 0x10DE && properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            gpu.physical = device;
            break;
        }
    }
    if (gpu.physical == VK_NULL_HANDLE) Fail("no NVIDIA GPU");

    VkPhysicalDeviceVulkan12Properties v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    gpu.as.pNext = &v12;
    gpu.rt.pNext = &gpu.as;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &gpu.rt;
    vkGetPhysicalDeviceProperties2(gpu.physical, &properties);
    gpu.as.pNext = nullptr;
    gpu.rt.pNext = nullptr;
    gpu.name = properties.properties.deviceName;
    gpu.driver = v12.driverInfo;
    gpu.nsPerTick = properties.properties.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(gpu.physical, &gpu.memory);

    vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &count, families.data());
    gpu.family = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) {
        if ((families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            gpu.family = i;
            break;
        }
    }
    if (gpu.family == UINT32_MAX) Fail("no graphics queue");

    VkPhysicalDeviceShaderClockFeaturesKHR clock{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    clock.shaderSubgroupClock = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    rayQuery.rayQuery = VK_TRUE;
    rayQuery.pNext = &clock;
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR pipelineFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    pipelineFeatures.rayTracingPipeline = VK_TRUE;
    pipelineFeatures.pNext = &rayQuery;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    asFeatures.accelerationStructure = VK_TRUE;
    asFeatures.pNext = &pipelineFeatures;
    VkPhysicalDeviceVulkan12Features v12Features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12Features.bufferDeviceAddress = VK_TRUE;
    v12Features.pNext = &asFeatures;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.features.shaderInt64 = VK_TRUE;
    features.pNext = &v12Features;
    const char* extensions[] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
                                VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                                VK_KHR_SHADER_CLOCK_EXTENSION_NAME};
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = gpu.family;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &features;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = uint32_t(std::size(extensions));
    deviceInfo.ppEnabledExtensionNames = extensions;
    Check(vkCreateDevice(gpu.physical, &deviceInfo, nullptr, &gpu.device), "vkCreateDevice");
    vkGetDeviceQueue(gpu.device, gpu.family, 0, &gpu.queue);

    Load(gpu.device, gpu.createAs, "vkCreateAccelerationStructureKHR");
    Load(gpu.device, gpu.destroyAs, "vkDestroyAccelerationStructureKHR");
    Load(gpu.device, gpu.buildSizes, "vkGetAccelerationStructureBuildSizesKHR");
    Load(gpu.device, gpu.cmdBuildAs, "vkCmdBuildAccelerationStructuresKHR");
    Load(gpu.device, gpu.asAddress, "vkGetAccelerationStructureDeviceAddressKHR");
    Load(gpu.device, gpu.cmdWriteAsProperties, "vkCmdWriteAccelerationStructuresPropertiesKHR");
    Load(gpu.device, gpu.createRtPipelines, "vkCreateRayTracingPipelinesKHR");
    Load(gpu.device, gpu.groupHandles, "vkGetRayTracingShaderGroupHandlesKHR");
    Load(gpu.device, gpu.cmdTraceRays, "vkCmdTraceRaysKHR");

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = gpu.family;
    Check(vkCreateCommandPool(gpu.device, &poolInfo, nullptr, &gpu.pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmdInfo.commandPool = gpu.pool;
    cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdInfo.commandBufferCount = 1;
    Check(vkAllocateCommandBuffers(gpu.device, &cmdInfo, &gpu.cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    Check(vkCreateFence(gpu.device, &fenceInfo, nullptr, &gpu.fence), "vkCreateFence");
    return gpu;
}

uint32_t FindMemory(const Gpu& gpu, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < gpu.memory.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 && (gpu.memory.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

uint32_t MemoryFor(const Gpu& gpu, uint32_t bits, Memory kind) {
    uint32_t type = UINT32_MAX;
    switch (kind) {
    case Memory::Device:
        type = FindMemory(gpu, bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        break;
    case Memory::Upload:
        type = FindMemory(gpu, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        break;
    case Memory::Readback:
        type = FindMemory(gpu, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (type == UINT32_MAX) type = FindMemory(gpu, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        break;
    }
    if (type == UINT32_MAX) Fail("no memory type");
    return type;
}

Buffer MakeBuffer(const Gpu& gpu, VkDeviceSize size, VkBufferUsageFlags usage, Memory kind) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    Check(vkCreateBuffer(gpu.device, &info, nullptr, &b.buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(gpu.device, b.buffer, &requirements);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.pNext = &flags;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = MemoryFor(gpu, requirements.memoryTypeBits, kind);
    Check(vkAllocateMemory(gpu.device, &allocate, nullptr, &b.memory), "vkAllocateMemory");
    Check(vkBindBufferMemory(gpu.device, b.buffer, b.memory, 0), "vkBindBufferMemory");
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address.buffer = b.buffer;
    b.address = vkGetBufferDeviceAddress(gpu.device, &address);
    if (kind != Memory::Device) {
        void* mapped = nullptr;
        Check(vkMapMemory(gpu.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
        b.mapped = static_cast<std::byte*>(mapped);
    }
    return b;
}

void Destroy(const Gpu& gpu, Buffer& b) {
    if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(gpu.device, b.buffer, nullptr);
    if (b.memory != VK_NULL_HANDLE) vkFreeMemory(gpu.device, b.memory, nullptr);
    b = {};
}

Image MakeImage(const Gpu& gpu, VkFormat format, uint32_t width, uint32_t height, uint32_t layers, uint32_t levels,
                VkImageUsageFlags usage, VkImageViewType viewType) {
    Image image;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = levels;
    info.arrayLayers = layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    Check(vkCreateImage(gpu.device, &info, nullptr, &image.image), "vkCreateImage");
    VkMemoryRequirements requirements;
    vkGetImageMemoryRequirements(gpu.device, image.image, &requirements);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = MemoryFor(gpu, requirements.memoryTypeBits, Memory::Device);
    Check(vkAllocateMemory(gpu.device, &allocate, nullptr, &image.memory), "vkAllocateMemory");
    Check(vkBindImageMemory(gpu.device, image.image, image.memory, 0), "vkBindImageMemory");
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image.image;
    view.viewType = viewType;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
    Check(vkCreateImageView(gpu.device, &view, nullptr, &image.view), "vkCreateImageView");
    return image;
}

// Device memory handed out in pieces from buffers of 1 GiB.
struct Arena {
    const Gpu* gpu = nullptr;
    VkBufferUsageFlags usage = 0;
    std::vector<Buffer> buffers;
    VkDeviceSize used = 0;
    VkDeviceSize taken = 0;

    struct Slice {
        VkBuffer buffer;
        VkDeviceSize offset;
    };

    Slice Take(VkDeviceSize size, VkDeviceSize alignment) {
        VkDeviceSize offset = Align(used, alignment);
        if (buffers.empty() || offset + size > buffers.back().size) {
            buffers.push_back(MakeBuffer(*gpu, std::max<VkDeviceSize>(VkDeviceSize(1) << 30, size), usage, Memory::Device));
            offset = 0;
        }
        used = offset + size;
        taken += size;
        return {buffers.back().buffer, offset};
    }

    void Free() {
        for (Buffer& b : buffers) Destroy(*gpu, b);
        buffers.clear();
        used = 0;
        taken = 0;
    }
};

// Staging and scratch for builds and uploads.
struct Builder {
    Gpu* gpu = nullptr;
    Buffer staging;  // host: build inputs, uploads
    Buffer scratch;
    VkQueryPool sizes = VK_NULL_HANDLE;
    VkQueryPool times = VK_NULL_HANDLE;
    static constexpr uint32_t kBatch = 4096;
};

Builder MakeBuilder(Gpu& gpu) {
    Builder b;
    b.gpu = &gpu;
    b.staging = MakeBuffer(gpu, VkDeviceSize(256) << 20,
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                           Memory::Upload);
    b.scratch = MakeBuffer(gpu, VkDeviceSize(1) << 30, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::Device);
    VkQueryPoolCreateInfo sizes{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    sizes.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    sizes.queryCount = Builder::kBatch;
    Check(vkCreateQueryPool(gpu.device, &sizes, nullptr, &b.sizes), "vkCreateQueryPool");
    VkQueryPoolCreateInfo times{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    times.queryType = VK_QUERY_TYPE_TIMESTAMP;
    times.queryCount = 2;
    Check(vkCreateQueryPool(gpu.device, &times, nullptr, &b.times), "vkCreateQueryPool");
    return b;
}

void CopyToBuffer(Builder& b, const Buffer& dst, VkDeviceSize at, const void* data, VkDeviceSize size) {
    for (VkDeviceSize done = 0; done < size;) {
        const VkDeviceSize chunk = std::min(size - done, b.staging.size);
        std::memcpy(b.staging.mapped, static_cast<const std::byte*>(data) + done, size_t(chunk));
        b.gpu->Begin();
        const VkBufferCopy region{0, at + done, chunk};
        vkCmdCopyBuffer(b.gpu->cmd, b.staging.buffer, dst.buffer, 1, &region);
        b.gpu->Submit();
        done += chunk;
    }
}

Buffer UploadBuffer(Builder& b, const void* data, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer out = MakeBuffer(*b.gpu, std::max<VkDeviceSize>(size, 16), usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Device);
    if (size > 0) CopyToBuffer(b, out, 0, data, size);
    return out;
}

void UploadImage(Builder& b, const Image& image, const uint8_t* bytes, size_t size, const std::vector<VkDeviceSize>& levelOffsets,
                 uint32_t res, uint32_t layers) {
    if (size > b.staging.size) Fail("an image larger than the staging buffer");
    std::memcpy(b.staging.mapped, bytes, size);
    Gpu& gpu = *b.gpu;
    gpu.Begin();
    ImageBarrier(gpu.cmd, image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    std::vector<VkBufferImageCopy> regions;
    for (uint32_t level = 0; level < levelOffsets.size(); ++level) {
        VkBufferImageCopy region{};
        region.bufferOffset = levelOffsets[level];
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, layers};
        region.imageExtent = {res >> level, res >> level, 1};
        regions.push_back(region);
    }
    vkCmdCopyBufferToImage(gpu.cmd, b.staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()),
                           regions.data());
    ImageBarrier(gpu.cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                 VK_ACCESS_SHADER_READ_BIT);
    gpu.Submit();
}

void UploadPack(Builder& b, Pack& pack) {
    BuildPyramid(pack);
    const uint32_t layers = pack.Layers();
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    pack.heights = MakeImage(*b.gpu, VK_FORMAT_R8G8_UNORM, pack.res, pack.res, layers, pack.top + 1, usage, VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    UploadImage(b, pack.heights, pack.pyramid.data(), pack.pyramid.size(), pack.levelOffsets, pack.res, layers);
    pack.smoothHeights = MakeImage(*b.gpu, VK_FORMAT_R8G8_UNORM, pack.res, pack.res, layers, pack.top + 1, usage, VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    UploadImage(b, pack.smoothHeights, pack.smoothPyramid.data(), pack.smoothPyramid.size(), pack.levelOffsets, pack.res, layers);
    pack.patches = MakeImage(*b.gpu, VK_FORMAT_R8G8B8A8_UNORM, pack.res, pack.res, layers, pack.top + 1, usage, VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    UploadImage(b, pack.patches, pack.patchPyramid.data(), pack.patchPyramid.size(), pack.patchOffsets, pack.res, layers);
    std::vector<uint8_t> colours, normals;
    for (const std::vector<uint8_t>& c : pack.colours) colours.insert(colours.end(), c.begin(), c.end());
    for (const std::vector<uint8_t>& n : pack.normals) normals.insert(normals.end(), n.begin(), n.end());
    pack.colourImage = MakeImage(*b.gpu, VK_FORMAT_R8G8B8A8_SRGB, pack.res, pack.res, layers, 1, usage, VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    UploadImage(b, pack.colourImage, colours.data(), colours.size(), {0}, pack.res, layers);
    pack.normalImage = MakeImage(*b.gpu, VK_FORMAT_R8G8B8A8_UNORM, pack.res, pack.res, layers, 1, usage, VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    UploadImage(b, pack.normalImage, normals.data(), normals.size(), {0}, pack.res, layers);
    std::vector<float> materials(size_t(layers) * 4);
    for (uint32_t l = 0; l < layers; ++l) {
        // Grass is grey in a pack; the game tints it by biome (plains here).
        const bool grass = pack.materialOf[l] == 0;
        materials[l * 4 + 0] = grass ? 0.569f : 1.0f;
        materials[l * 4 + 1] = grass ? 0.741f : 1.0f;
        materials[l * 4 + 2] = grass ? 0.373f : 1.0f;
        materials[l * 4 + 3] = pack.deepest[l];
    }
    pack.materials = UploadBuffer(b, materials.data(), materials.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
}

// ------------------------------------------------------------------ acceleration structures

struct Blas {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    VkDeviceSize size = 0, compacted = 0;
};

struct BlasJob {
    bool boxes = false;
    uint32_t primitives = 0;
    std::function<void(float*)> write;  // 9 floats a triangle, 6 a box
};

struct BuildStats {
    double gpuMs = 0.0;
    uint64_t bytes = 0, compactedBytes = 0, primitives = 0;
};

VkAccelerationStructureGeometryKHR Describe(const BlasJob& job, VkDeviceAddress data) {
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    if (job.boxes) {
        geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
        VkAccelerationStructureGeometryAabbsDataKHR boxes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR};
        boxes.data.deviceAddress = data;
        boxes.stride = sizeof(VkAabbPositionsKHR);
        geometry.geometry.aabbs = boxes;
    } else {
        geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        VkAccelerationStructureGeometryTrianglesDataKHR triangles{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triangles.vertexData.deviceAddress = data;
        triangles.vertexStride = 12;
        triangles.maxVertex = job.primitives * 3 - 1;
        triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
        geometry.geometry.triangles = triangles;
    }
    return geometry;
}

std::vector<Blas> BuildBlases(Builder& b, Arena& storage, std::vector<BlasJob>& jobs, BuildStats& stats) {
    Gpu& gpu = *b.gpu;
    const VkDeviceSize scratchAlignment = gpu.as.minAccelerationStructureScratchOffsetAlignment;
    std::vector<Blas> out(jobs.size());
    std::vector<VkAccelerationStructureGeometryKHR> geometries(Builder::kBatch);
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos(Builder::kBatch);
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(Builder::kBatch);
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePointers(Builder::kBatch);
    std::vector<VkAccelerationStructureKHR> handles(Builder::kBatch);
    size_t next = 0;
    while (next < jobs.size()) {
        const size_t first = next;
        VkDeviceSize inputUsed = 0, scratchUsed = 0;
        uint32_t count = 0;
        while (next < jobs.size() && count < Builder::kBatch) {
            BlasJob& job = jobs[next];
            const VkAccelerationStructureGeometryKHR sizing = Describe(job, 0);
            VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
            info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            info.geometryCount = 1;
            info.pGeometries = &sizing;
            VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            gpu.buildSizes(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &job.primitives, &sizes);
            const VkDeviceSize bytes = VkDeviceSize(job.primitives) * (job.boxes ? 24 : 36);
            const VkDeviceSize inputAt = Align(inputUsed, 256);
            const VkDeviceSize scratchAt = Align(scratchUsed, scratchAlignment);
            if (inputAt + bytes > b.staging.size || scratchAt + sizes.buildScratchSize > b.scratch.size) {
                if (count == 0) Fail("a BLAS larger than a batch");
                break;
            }
            job.write(reinterpret_cast<float*>(b.staging.mapped + inputAt));
            const Arena::Slice slice = storage.Take(sizes.accelerationStructureSize, 256);
            VkAccelerationStructureCreateInfoKHR create{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            create.buffer = slice.buffer;
            create.offset = slice.offset;
            create.size = sizes.accelerationStructureSize;
            create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            Blas& blas = out[next];
            Check(gpu.createAs(gpu.device, &create, nullptr, &blas.handle), "vkCreateAccelerationStructureKHR");
            VkAccelerationStructureDeviceAddressInfoKHR addressInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            addressInfo.accelerationStructure = blas.handle;
            blas.address = gpu.asAddress(gpu.device, &addressInfo);
            blas.size = sizes.accelerationStructureSize;
            geometries[count] = Describe(job, b.staging.address + inputAt);
            infos[count] = info;
            infos[count].pGeometries = &geometries[count];
            infos[count].dstAccelerationStructure = blas.handle;
            infos[count].scratchData.deviceAddress = b.scratch.address + scratchAt;
            ranges[count] = {job.primitives, 0, 0, 0};
            rangePointers[count] = &ranges[count];
            handles[count] = blas.handle;
            inputUsed = inputAt + bytes;
            scratchUsed = scratchAt + sizes.buildScratchSize;
            stats.primitives += job.primitives;
            ++count;
            ++next;
        }
        gpu.Begin();
        vkCmdResetQueryPool(gpu.cmd, b.sizes, 0, count);
        vkCmdResetQueryPool(gpu.cmd, b.times, 0, 2);
        vkCmdWriteTimestamp(gpu.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, b.times, 0);
        gpu.cmdBuildAs(gpu.cmd, count, infos.data(), rangePointers.data());
        Barrier(gpu.cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        vkCmdWriteTimestamp(gpu.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, b.times, 1);
        gpu.cmdWriteAsProperties(gpu.cmd, count, handles.data(), VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, b.sizes, 0);
        gpu.Submit();
        std::vector<uint64_t> compacted(count);
        Check(vkGetQueryPoolResults(gpu.device, b.sizes, 0, count, count * sizeof(uint64_t), compacted.data(), sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults");
        uint64_t stamps[2] = {};
        Check(vkGetQueryPoolResults(gpu.device, b.times, 0, 2, sizeof(stamps), stamps, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults");
        stats.gpuMs += double(stamps[1] - stamps[0]) * gpu.nsPerTick * 1.0e-6;
        for (uint32_t i = 0; i < count; ++i) {
            out[first + i].compacted = compacted[i];
            stats.bytes += out[first + i].size;
            stats.compactedBytes += compacted[i];
        }
    }
    return out;
}

struct Tlas {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    double gpuMs = 0.0;
};

Tlas BuildTlas(Builder& b, Arena& storage, const std::vector<VkAccelerationStructureInstanceKHR>& instances) {
    Gpu& gpu = *b.gpu;
    const VkDeviceSize bytes = instances.size() * sizeof(VkAccelerationStructureInstanceKHR);
    if (bytes > b.staging.size) Fail("too many instances");
    std::memcpy(b.staging.mapped, instances.data(), size_t(bytes));
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    VkAccelerationStructureGeometryInstancesDataKHR data{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    data.data.deviceAddress = b.staging.address;
    geometry.geometry.instances = data;
    VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geometry;
    const uint32_t count = uint32_t(instances.size());
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    gpu.buildSizes(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sizes);
    if (sizes.buildScratchSize > b.scratch.size) Fail("TLAS scratch");
    Tlas tlas;
    const Arena::Slice slice = storage.Take(sizes.accelerationStructureSize, 256);
    VkAccelerationStructureCreateInfoKHR create{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    create.buffer = slice.buffer;
    create.offset = slice.offset;
    create.size = sizes.accelerationStructureSize;
    create.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    Check(gpu.createAs(gpu.device, &create, nullptr, &tlas.handle), "vkCreateAccelerationStructureKHR");
    tlas.size = sizes.accelerationStructureSize;
    info.dstAccelerationStructure = tlas.handle;
    info.scratchData.deviceAddress = b.scratch.address;
    const VkAccelerationStructureBuildRangeInfoKHR range{count, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* rangePointer = &range;
    gpu.Begin();
    vkCmdResetQueryPool(gpu.cmd, b.times, 0, 2);
    vkCmdWriteTimestamp(gpu.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, b.times, 0);
    gpu.cmdBuildAs(gpu.cmd, 1, &info, &rangePointer);
    vkCmdWriteTimestamp(gpu.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, b.times, 1);
    gpu.Submit();
    uint64_t stamps[2] = {};
    Check(vkGetQueryPoolResults(gpu.device, b.times, 0, 2, sizeof(stamps), stamps, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
          "vkGetQueryPoolResults");
    tlas.gpuMs = double(stamps[1] - stamps[0]) * gpu.nsPerTick * 1.0e-6;
    return tlas;
}

VkAccelerationStructureInstanceKHR Instance(const Section& s, const Blas& blas, uint32_t customIndex, uint32_t hitGroup) {
    if (customIndex > kMostCustomIndex) Fail("more records than an instance's custom index reaches");
    VkAccelerationStructureInstanceKHR instance{};
    instance.transform = {{{1, 0, 0, float(s.sx * kSection)}, {0, 1, 0, float(s.sy * kSection)}, {0, 0, 1, float(s.sz * kSection)}}};
    instance.instanceCustomIndex = customIndex;
    instance.mask = 0xFF;
    instance.instanceShaderBindingTableRecordOffset = hitGroup;
    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    instance.accelerationStructureReference = blas.address;
    return instance;
}

// ------------------------------------------------------------------ carving

struct Camera {
    float pos[3];
    float yaw, pitch;  // degrees; yaw 0 looks +Z, 90 +X
};

struct Carving {
    const World* world;
    const Pack* pack;
    float cam[3];
    float footprintPerMetre;  // the pixel footprint a metre away (m)
    float depthUnit;          // the depth (m) a height map's full range carves

    uint32_t Layer(int x, int y, int z, int direction) const {
        return pack->Layer(FaceMaterial(world->Type(x, y, z), direction), direction, x, y, z);
    }

    float Footprint(int x, int y, int z, int direction) const {
        const int a = direction >> 1;
        float lo[3] = {float(x), float(y), float(z)}, hi[3] = {float(x + 1), float(y + 1), float(z + 1)};
        if ((direction & 1) == 0) lo[a] = hi[a];
        else hi[a] = lo[a];
        float d2 = 0.0f;
        for (int i = 0; i < 3; ++i) {
            const float c = std::clamp(cam[i], lo[i], hi[i]) - cam[i];
            d2 += c * c;
        }
        return std::sqrt(d2) * footprintPerMetre;
    }

    // Whether the face is carved: shown, with columns deeper than its footprint.
    bool Carved(int x, int y, int z, int direction, uint32_t* lod = nullptr) const {
        const uint8_t type = world->Type(x, y, z);
        if (type == kAir || world->Solid(x + kStep[direction][0], y + kStep[direction][1], z + kStep[direction][2])) return false;
        const float deepest = pack->deepest[Layer(x, y, z, direction)] * depthUnit;
        const float footprint = Footprint(x, y, z, direction);
        if (!(deepest > footprint)) return false;
        if (lod != nullptr) {
            // The coarsest level whose cells are no wider than the footprint.
            const float cells = footprint * float(pack->res);
            *lod = cells < 2.0f ? 0u : std::min(pack->top, uint32_t(std::floor(std::log2(cells))));
        }
        return true;
    }

    std::array<uint32_t, 8> Record(const Face& f, uint32_t lod) const {
        const int d = f.direction, a = d >> 1;
        uint32_t carved = 0;
        for (int g = 0; g < 6; ++g) {
            if ((g >> 1) != a && Carved(f.x, f.y, f.z, g)) carved |= 1u << g;
        }
        // The face's edges -u, +u, -v, +v: across each, a neighbour.
        uint32_t walls = 0;
        const int axis[4] = {kAxisU[d], kAxisU[d], kAxisV[d], kAxisV[d]};
        const bool flip[4] = {kFlipU[d], kFlipU[d], kFlipV[d], kFlipV[d]};
        for (int side = 0; side < 4; ++side) {
            int n[3] = {f.x, f.y, f.z};
            n[axis[side]] += ((side & 1) != 0) != flip[side] ? 1 : -1;
            if (world->Solid(n[0], n[1], n[2]) && !Carved(n[0], n[1], n[2], d)) walls |= 1u << side;
        }
        uint32_t layers[6];
        for (int g = 0; g < 6; ++g) layers[g] = pack->Layer(FaceMaterial(f.type, g), g, f.x, f.y, f.z);
        const uint32_t deepest = uint32_t(std::lround(pack->deepest[layers[d]] * 255.0f));
        return {f.x | layers[d] << 16, f.y | deepest << 16, f.z,
                uint32_t(d) | uint32_t(f.type) << 3 | lod << 11 | carved << 15 | walls << 21,
                layers[0] | layers[1] << 16, layers[2] | layers[3] << 16, layers[4] | layers[5] << 16, 0};
    }

    VkAabbPositionsKHR Box(const Face& f, const Section& s) const {
        const int a = f.direction >> 1;
        const float block[3] = {float(f.x - s.sx * kSection), float(f.y - s.sy * kSection), float(f.z - s.sz * kSection)};
        float lo[3] = {block[0], block[1], block[2]}, hi[3] = {block[0] + 1, block[1] + 1, block[2] + 1};
        const float depth = pack->deepest[Layer(f.x, f.y, f.z, f.direction)] * depthUnit + kShellSkin;
        if ((f.direction & 1) == 0) lo[a] = hi[a] - depth;
        else hi[a] = lo[a] + depth;
        return {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
    }
};

// A variant's scene for one pose: its TLAS and the records its instances index.
struct Scene {
    Tlas tlas;
    std::vector<Blas> blases;  // the variant's own (the flat ones are shared)
    Buffer faces, shells;
    uint64_t shellCount = 0, carvedSections = 0, sectionsDropped = 0;
    double buildMs = 0.0, cpuMs = 0.0;
    int64_t extraBytes = 0, extraCompactedBytes = 0;
};

struct FlatWorld {
    std::vector<Blas> blases;      // per section
    std::vector<std::vector<uint32_t>> records; // per pack, per face: direction | texture layer << 6
    std::vector<uint32_t> base;    // per section: its first record
    BuildStats stats;
};

Scene BuildScene(Builder& b, Arena& storage, const std::vector<Section>& sections, const FlatWorld& flat, uint32_t pack,
                 const Carving* carving) {
    const auto started = Clock::now();
    Scene scene;
    struct Carve {
        std::vector<uint32_t> kept;  // faces left flat
        std::vector<std::array<uint32_t, 8>> records;
        std::vector<VkAabbPositionsKHR> boxes;
    };
    std::vector<Carve> carves(sections.size());
    if (carving != nullptr) {
        ParallelFor(sections.size(), [&](size_t i) {
            const Section& s = sections[i];
            Carve& c = carves[i];
            for (uint32_t k = 0; k < s.faces.size(); ++k) {
                const Face& f = s.faces[k];
                uint32_t lod = 0;
                if (carving->Carved(f.x, f.y, f.z, f.direction, &lod)) {
                    c.records.push_back(carving->Record(f, lod));
                    c.boxes.push_back(carving->Box(f, s));
                } else {
                    c.kept.push_back(k);
                }
            }
            if (c.records.empty()) c.kept.clear();
        });
    }

    std::vector<uint32_t> faces = flat.records[pack];
    std::vector<std::array<uint32_t, 8>> shells;
    std::vector<BlasJob> jobs;
    struct Slot {
        int triangles = -1, boxes = -1;
        uint32_t triangleBase = 0, boxBase = 0;
    };
    std::vector<Slot> slots(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        Carve& c = carves[i];
        if (c.records.empty()) continue;
        const Section& s = sections[i];
        scene.carvedSections += 1;
        scene.extraBytes -= int64_t(flat.blases[i].size);
        scene.extraCompactedBytes -= int64_t(flat.blases[i].compacted);
        if (!c.kept.empty()) {
            slots[i].triangles = int(jobs.size());
            slots[i].triangleBase = uint32_t(faces.size());
            for (uint32_t k : c.kept) faces.push_back(flat.records[pack][flat.base[i] + k]);
            jobs.push_back({false, uint32_t(c.kept.size() * 2), [&s, &c](float* out) {
                                for (size_t j = 0; j < c.kept.size(); ++j) WriteQuad(s.faces[c.kept[j]], s, out + j * 18);
                            }});
        }
        slots[i].boxes = int(jobs.size());
        slots[i].boxBase = uint32_t(shells.size());
        shells.insert(shells.end(), c.records.begin(), c.records.end());
        jobs.push_back({true, uint32_t(c.boxes.size()), [&c](float* out) {
                            std::memcpy(out, c.boxes.data(), c.boxes.size() * sizeof(VkAabbPositionsKHR));
                        }});
    }
    scene.shellCount = shells.size();
    BuildStats stats;
    scene.blases = BuildBlases(b, storage, jobs, stats);
    scene.extraBytes += int64_t(stats.bytes);
    scene.extraCompactedBytes += int64_t(stats.compactedBytes);

    std::vector<VkAccelerationStructureInstanceKHR> instances;
    for (size_t i = 0; i < sections.size(); ++i) {
        const Slot& slot = slots[i];
        if (slot.boxes < 0) {
            instances.push_back(Instance(sections[i], flat.blases[i], flat.base[i], 0));
            continue;
        }
        if (slot.triangles >= 0) instances.push_back(Instance(sections[i], scene.blases[size_t(slot.triangles)], slot.triangleBase, 0));
        instances.push_back(Instance(sections[i], scene.blases[size_t(slot.boxes)], slot.boxBase, 1));
    }
    scene.tlas = BuildTlas(b, storage, instances);
    scene.buildMs = stats.gpuMs + scene.tlas.gpuMs;
    scene.faces = UploadBuffer(b, faces.data(), faces.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    scene.shells = UploadBuffer(b, shells.data(), shells.size() * sizeof(shells[0]), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    scene.cpuMs = Seconds(started) * 1000.0;
    return scene;
}

void DestroyScene(const Gpu& gpu, Scene& scene) {
    for (Blas& blas : scene.blases) gpu.destroyAs(gpu.device, blas.handle, nullptr);
    gpu.destroyAs(gpu.device, scene.tlas.handle, nullptr);
    Destroy(gpu, scene.faces);
    Destroy(gpu, scene.shells);
    scene = {};
}

// ------------------------------------------------------------------ the pipeline

struct Pipeline {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    Buffer sbt;
    VkStridedDeviceAddressRegionKHR raygen{}, miss{}, hit{}, callable{};
};

constexpr VkShaderStageFlags kRtStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
                                         VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR;

constexpr VkDescriptorType kBindings[11] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};

std::vector<uint32_t> ReadSpirv(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) Fail("cannot read " + path);
    const std::streamsize size = file.tellg();
    std::vector<uint32_t> code(size_t(size) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), size);
    return code;
}

VkShaderModule Module(const Gpu& gpu, const std::vector<uint32_t>& code) {
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = code.size() * 4;
    info.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    Check(vkCreateShaderModule(gpu.device, &info, nullptr, &module), "vkCreateShaderModule");
    return module;
}

// The hit table: the primary rays' groups (triangles, carved faces), then
// the bounces' (the same triangles, carved faces seen through their cone).
Pipeline MakePipeline(Builder& b, const std::vector<uint32_t>& mainCode, const std::vector<uint32_t>& intersectionCode,
                      const std::vector<uint32_t>& secondaryCode) {
    Gpu& gpu = *b.gpu;
    Pipeline p;
    std::array<VkDescriptorSetLayoutBinding, 11> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) bindings[i] = {i, kBindings[i], 1, kRtStages, nullptr};
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.bindingCount = uint32_t(bindings.size());
    setInfo.pBindings = bindings.data();
    Check(vkCreateDescriptorSetLayout(gpu.device, &setInfo, nullptr, &p.setLayout), "vkCreateDescriptorSetLayout");
    const VkPushConstantRange push{kRtStages, 0, 20};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &p.setLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &push;
    Check(vkCreatePipelineLayout(gpu.device, &layoutInfo, nullptr, &p.layout), "vkCreatePipelineLayout");

    const VkShaderModule main = Module(gpu, mainCode), intersection = Module(gpu, intersectionCode),
                         secondary = Module(gpu, secondaryCode);
    const VkPipelineShaderStageCreateInfo stages[5] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, main, "RayGen", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, main, "Miss", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, main, "ClosestHit", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_INTERSECTION_BIT_KHR, intersection,
         "ShellIntersection", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_INTERSECTION_BIT_KHR, secondary,
         "ShellIntersection", nullptr}};
    auto group = [](VkRayTracingShaderGroupTypeKHR type, uint32_t general, uint32_t closest, uint32_t isect) {
        VkRayTracingShaderGroupCreateInfoKHR g{VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
        g.type = type;
        g.generalShader = general;
        g.closestHitShader = closest;
        g.anyHitShader = VK_SHADER_UNUSED_KHR;
        g.intersectionShader = isect;
        return g;
    };
    const VkRayTracingShaderGroupCreateInfoKHR groups[5] = {
        group(VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR),
        group(VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR),
        group(VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2, VK_SHADER_UNUSED_KHR),
        group(VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2, 3),
        group(VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2, 4)};
    VkRayTracingPipelineCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    info.stageCount = 5;
    info.pStages = stages;
    info.groupCount = 5;
    info.pGroups = groups;
    info.maxPipelineRayRecursionDepth = 1;
    info.layout = p.layout;
    Check(gpu.createRtPipelines(gpu.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &p.pipeline), "vkCreateRayTracingPipelinesKHR");
    vkDestroyShaderModule(gpu.device, main, nullptr);
    vkDestroyShaderModule(gpu.device, intersection, nullptr);
    vkDestroyShaderModule(gpu.device, secondary, nullptr);

    const uint32_t handleSize = gpu.rt.shaderGroupHandleSize;
    const VkDeviceSize record = Align(handleSize, gpu.rt.shaderGroupHandleAlignment);
    const VkDeviceSize base = gpu.rt.shaderGroupBaseAlignment;
    std::vector<uint8_t> handles(size_t(handleSize) * 5);
    Check(gpu.groupHandles(gpu.device, p.pipeline, 0, 5, handles.size(), handles.data()), "vkGetRayTracingShaderGroupHandlesKHR");
    const VkDeviceSize raygenSize = Align(record, base), missOffset = raygenSize, missSize = Align(record, base);
    const VkDeviceSize hitOffset = missOffset + missSize, hitSize = Align(record * 4, base);
    p.sbt = MakeBuffer(gpu, hitOffset + hitSize + base,
                       VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Device);
    const VkDeviceSize start = Align(p.sbt.address, base) - p.sbt.address;
    std::vector<uint8_t> table(size_t(hitOffset + hitSize), 0);
    std::memcpy(&table[0], &handles[0], handleSize);
    std::memcpy(&table[size_t(missOffset)], &handles[handleSize], handleSize);
    std::memcpy(&table[size_t(hitOffset)], &handles[size_t(handleSize) * 2], handleSize);
    std::memcpy(&table[size_t(hitOffset + record)], &handles[size_t(handleSize) * 3], handleSize);
    std::memcpy(&table[size_t(hitOffset + record * 2)], &handles[size_t(handleSize) * 2], handleSize);
    std::memcpy(&table[size_t(hitOffset + record * 3)], &handles[size_t(handleSize) * 4], handleSize);
    CopyToBuffer(b, p.sbt, start, table.data(), table.size());
    const VkDeviceAddress at = p.sbt.address + start;
    p.raygen = {at, raygenSize, raygenSize};
    p.miss = {at + missOffset, record, missSize};
    p.hit = {at + hitOffset, record, hitSize};
    return p;
}

struct Push {
    uint32_t frame, flags, res, top;
    float depthUnit;
};

constexpr uint32_t kFlagAccumulate = 1, kFlagCost = 2, kFlagSteps = 4, kFlagNoShadows = 8, kFlagNoBounce = 16, kFlagCalls = 32,
                   kFlagSmooth = 64, kFlagFineBounce = 128, kFlagSideNormals = 256;
constexpr uint32_t kRanOut = 1u << 20;  // as the shader's count for a march that runs out of steps

// What a timing traces: the whole path (the primary ray, its sun shadow, a
// bounce and the bounce's shadow), and less of it, to tell where time goes.
struct Mode {
    const char* name;
    uint32_t flags;
};
constexpr Mode kModes[] = {{"full", 0}, {"primary+shadow", kFlagNoBounce}, {"primary", kFlagNoBounce | kFlagNoShadows}};
constexpr size_t kModeCount = std::size(kModes);

void Trace(Gpu& gpu, const Pipeline& p, VkDescriptorSet set, const Push& push) {
    vkCmdBindPipeline(gpu.cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, p.pipeline);
    vkCmdBindDescriptorSets(gpu.cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, p.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(gpu.cmd, p.layout, kRtStages, 0, sizeof(push), &push);
    gpu.cmdTraceRays(gpu.cmd, &p.raygen, &p.miss, &p.hit, &p.callable, kWidth, kHeight, 1);
    Barrier(gpu.cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
}

// ------------------------------------------------------------------ output

float Aces(float x) {
    return std::clamp(x * (2.51f * x + 0.03f) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}

uint8_t Srgb(float linear) {
    const float c = linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::clamp(c * 255.0f + 0.5f, 0.0f, 255.0f));
}

void WritePicture(const fs::path& path, const float* accum) {
    std::vector<uint8_t> rgb(size_t(kWidth) * kHeight * 3);
    for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
        const float n = std::max(accum[i * 4 + 3], 1.0f);
        for (int c = 0; c < 3; ++c) rgb[i * 3 + size_t(c)] = Srgb(Aces(accum[i * 4 + size_t(c)] / n));
    }
    if (stbi_write_jpg(path.string().c_str(), int(kWidth), int(kHeight), 3, rgb.data(), 94) == 0) Fail("cannot write " + path.string());
}

// Google's Turbo, by its polynomial fit.
std::array<uint8_t, 3> Turbo(float x) {
    x = std::clamp(x, 0.0f, 1.0f);
    const float r = 0.13572138f + x * (4.61539260f + x * (-42.66032258f + x * (132.13108234f + x * (-152.94239396f + x * 59.28637943f))));
    const float g = 0.09140261f + x * (2.19418839f + x * (4.84296658f + x * (-14.18503333f + x * (4.27729857f + x * 2.82956604f))));
    const float b = 0.10667330f + x * (12.64194608f + x * (-60.58204836f + x * (110.36276771f + x * (-89.90310912f + x * 27.34824973f))));
    auto u = [](float v) { return uint8_t(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f)); };
    return {u(r), u(g), u(b)};
}

void WriteCost(const fs::path& path, const std::vector<uint32_t>& cycles, float lo, float hi) {
    std::vector<uint8_t> rgb(size_t(kWidth) * kHeight * 3);
    for (size_t i = 0; i < cycles.size(); ++i) {
        const float v = (std::log2(float(std::max(cycles[i], 1u))) - lo) / (hi - lo);
        const std::array<uint8_t, 3> c = Turbo(v);
        std::memcpy(&rgb[i * 3], c.data(), 3);
    }
    if (stbi_write_jpg(path.string().c_str(), int(kWidth), int(kHeight), 3, rgb.data(), 92) == 0) Fail("cannot write " + path.string());
}

double Quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    if (v.empty()) return 0.0;
    const double at = q * double(v.size() - 1);
    const size_t i = size_t(at);
    const double t = at - double(i);
    return i + 1 < v.size() ? v[i] * (1.0 - t) + v[i + 1] * t : v[i];
}

// How a variant carves: not at all, or one of the shader's three ways.
enum class Relief { Flat, Smooth, Pixelated, Columns };

struct Variant {
    const char* name;
    uint32_t pack;
    Relief relief;
    float depth = kDepthUnit;     // the depth slider: what a height map's full range carves (m)
    float footprintScale = 0.5f;  // 1: Low (a column a pixel wide), 0.5: High (half one)
    bool cone = true;             // bounces see faces they meet no finer than their cone (else at the faces' own LOD)
};

// The flags a variant adds to every trace.
uint32_t Flags(const Variant& v) {
    return (v.relief == Relief::Smooth ? kFlagSmooth : 0u) | (v.relief == Relief::Columns ? kFlagSideNormals : 0u) |
           (v.cone ? 0u : kFlagFineBounce);
}

struct Pose {
    const char* name;
    float x, z, yaw, pitch;
};

struct Options {
    fs::path out;
    fs::path packs;
    uint32_t rounds = 10;
    uint32_t frames = 12;
    uint32_t accumulate = 64;
    std::vector<std::string> poses;
    bool validate = false;
};

Options Parse(int argc, char** argv) {
    Options o;
    const fs::path root = RELIEF_BENCH_ROOT;
    o.packs = root / ".tmp" / "relief-bench" / "packs";
    char stamp[32];
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_s(&local, &now);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
    o.out = root / "results" / "relief-bench" / stamp;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) Fail(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--out") o.out = value();
        else if (arg == "--packs") o.packs = value();
        else if (arg == "--rounds") o.rounds = uint32_t(std::stoul(value()));
        else if (arg == "--frames") o.frames = uint32_t(std::stoul(value()));
        else if (arg == "--accumulate") o.accumulate = uint32_t(std::stoul(value()));
        else if (arg == "--poses") {
            const std::string list = value();
            for (size_t start = 0; start <= list.size();) {
                const size_t end = std::min(list.find(',', start), list.size());
                o.poses.push_back(list.substr(start, end - start));
                start = end + 1;
            }
        } else if (arg == "--validate") o.validate = true;
        else Fail("unknown option " + arg);
    }
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = Parse(argc, argv);
    const auto started = Clock::now();
    Gpu gpu = MakeGpu(options.validate);
    std::printf("%s, driver %s\n", gpu.name.c_str(), gpu.driver.c_str());

    auto phase = Clock::now();
    const World world = Generate();
    const std::vector<Section> sections = ExtractFaces(world);
    uint64_t faceCount = 0;
    for (const Section& s : sections) faceCount += s.faces.size();
    std::printf("world: %zu sections with faces, %llu faces (%.1f s)\n", sections.size(), (unsigned long long)faceCount, Seconds(phase));
    if (faceCount > kMostCustomIndex / 2) Fail("too many faces for one record buffer");

    phase = Clock::now();
    std::vector<Pack> packs;
    packs.push_back(LoadPack(options.packs / "patrix32", "patrix32"));
    packs.push_back(LoadPack(options.packs / "coffee128", "coffee128"));
    packs.push_back(StressPack(packs[1], 4, "stress512"));
    Builder builder = MakeBuilder(gpu);
    // Per pack and material: its layers' deepest column (cm, at the default depth).
    std::vector<std::array<float, kMaterialCount>> deepestCm(packs.size());
    for (size_t i = 0; i < packs.size(); ++i) {
        Pack& pack = packs[i];
        UploadPack(builder, pack);
        size_t rules = 0;
        for (const std::vector<CtmRule>& r : pack.rules) rules += r.size();
        for (uint32_t l = 0; l < pack.Layers(); ++l) {
            float& cm = deepestCm[i][pack.materialOf[l]];
            cm = std::max(cm, pack.deepest[l] * kDepthUnit * 100.0f);
        }
        std::printf("pack %s: %ux, %u layers (%zu CTM rules); deepest column at %.0f cm a height map (cm):", pack.name.c_str(), pack.res,
                    pack.Layers(), rules, kDepthUnit * 100.0f);
        for (uint32_t m = 0; m < kMaterialCount; ++m) std::printf(" %s %.1f", kMaterialNames[m], deepestCm[i][m]);
        std::printf("\n");
    }
    std::printf("packs uploaded (%.1f s)\n", Seconds(phase));

    const Pipeline pipeline = MakePipeline(builder, ReadSpirv(RELIEF_BENCH_SPV), ReadSpirv(RELIEF_BENCH_INTERSECTION_SPV),
                                           ReadSpirv(RELIEF_BENCH_SECONDARY_SPV));

    // The flat world: every face two triangles, a BLAS a section.
    phase = Clock::now();
    Arena worldStorage{&gpu, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR};
    FlatWorld flat;
    {
        std::vector<BlasJob> jobs;
        flat.base.resize(sections.size());
        flat.records.resize(packs.size());
        for (size_t i = 0; i < sections.size(); ++i) {
            const Section& s = sections[i];
            flat.base[i] = uint32_t(flat.records[0].size());
            for (const Face& f : s.faces) {
                for (size_t p = 0; p < packs.size(); ++p) {
                    flat.records[p].push_back(uint32_t(f.direction) |
                                              packs[p].Layer(FaceMaterial(f.type, f.direction), f.direction, f.x, f.y, f.z) << 6);
                }
            }
            jobs.push_back({false, uint32_t(s.faces.size() * 2), [&s](float* out) {
                                for (size_t j = 0; j < s.faces.size(); ++j) WriteQuad(s.faces[j], s, out + j * 18);
                            }});
        }
        flat.blases = BuildBlases(builder, worldStorage, jobs, flat.stats);
    }
    std::printf("flat BLASes: %.0f MB (%.0f MB compacted), built in %.0f ms on the GPU (%.1f s)\n", flat.stats.bytes / 1048576.0,
                flat.stats.compactedBytes / 1048576.0, flat.stats.gpuMs, Seconds(phase));

    const Image accum = MakeImage(gpu, VK_FORMAT_R32G32B32A32_SFLOAT, kWidth, kHeight, 1, 1,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D);
    const Image cost = MakeImage(gpu, VK_FORMAT_R32_UINT, kWidth, kHeight, 1, 1,
                                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_IMAGE_VIEW_TYPE_2D);
    gpu.Begin();
    for (const Image* image : {&accum, &cost}) {
        ImageBarrier(gpu.cmd, image->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_SHADER_WRITE_BIT);
    }
    gpu.Submit();
    Buffer readback = MakeBuffer(gpu, VkDeviceSize(kWidth) * kHeight * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback);
    Buffer ubo = MakeBuffer(gpu, 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::Upload);
    const uint32_t frames = std::max(1u, options.frames);
    VkQueryPool timestamps = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo timestampInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    timestampInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    timestampInfo.queryCount = frames * 2;
    Check(vkCreateQueryPool(gpu.device, &timestampInfo, nullptr, &timestamps), "vkCreateQueryPool");

    // Per pack: flat, and carved the three ways at LabPBR's depth; Patrix
    // also as its players' settings sheet has it for Shrimple ("Smooth POM,
    // Depth: 60%").
    const std::vector<Variant> variants = {
        {"patrix32-flat", 0, Relief::Flat},          {"patrix32-smooth", 0, Relief::Smooth},
        {"patrix32-pixelated", 0, Relief::Pixelated}, {"patrix32-columns", 0, Relief::Columns},
        {"patrix32-smooth-60", 0, Relief::Smooth, 0.6f},
        {"coffee128-flat", 1, Relief::Flat},          {"coffee128-smooth", 1, Relief::Smooth},
        {"coffee128-pixelated", 1, Relief::Pixelated}, {"coffee128-columns", 1, Relief::Columns},
        {"stress512-flat", 2, Relief::Flat},          {"stress512-smooth", 2, Relief::Smooth},
        {"stress512-pixelated", 2, Relief::Pixelated}, {"stress512-columns", 2, Relief::Columns}};
    // Each variant's pack's flat one, which it is timed against.
    std::vector<size_t> flatOf(variants.size());
    for (size_t vi = 0; vi < variants.size(); ++vi) {
        for (size_t fi = 0; fi < variants.size(); ++fi) {
            if (variants[fi].pack == variants[vi].pack && variants[fi].relief == Relief::Flat) flatOf[vi] = fi;
        }
    }
    const std::vector<Pose> allPoses = {{"horizon", 512.5f, 512.5f, 270.0f, -6.0f},
                                        {"ground", 512.5f, 512.5f, 300.0f, -45.0f},
                                        {"cliff", 525.5f, 509.5f, 90.0f, 8.0f},
                                        {"wall", 509.5f, 514.5f, 0.0f, -4.0f},
                                        // Along the ruin's wall, 2 m off it: its carving at a grazing angle.
                                        {"along", 503.5f, 516.0f, 76.0f, -6.0f}};
    std::vector<Pose> poses;
    for (const Pose& pose : allPoses) {
        if (options.poses.empty() || std::find(options.poses.begin(), options.poses.end(), pose.name) != options.poses.end()) poses.push_back(pose);
    }

    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    {
        const uint32_t n = uint32_t(variants.size());
        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, n},
                                              {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, n},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n * 3},
                                              {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, n * 4},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, n * 2}};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = n;
        info.poolSizeCount = uint32_t(std::size(sizes));
        info.pPoolSizes = sizes;
        Check(vkCreateDescriptorPool(gpu.device, &info, nullptr, &descriptorPool), "vkCreateDescriptorPool");
    }
    std::vector<VkDescriptorSet> sets(variants.size());
    {
        std::vector<VkDescriptorSetLayout> layouts(variants.size(), pipeline.setLayout);
        VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        info.descriptorPool = descriptorPool;
        info.descriptorSetCount = uint32_t(layouts.size());
        info.pSetLayouts = layouts.data();
        Check(vkAllocateDescriptorSets(gpu.device, &info, sets.data()), "vkAllocateDescriptorSets");
    }

    std::error_code ignored;
    fs::create_directories(options.out, ignored);
    std::string json = "{\n  \"gpu\": \"" + gpu.name + "\",\n  \"driver\": \"" + gpu.driver + "\",\n";
    char line[1024];
    std::snprintf(line, sizeof(line),
                  "  \"resolution\": [%u, %u],\n  \"faces\": %llu,\n  \"sections\": %zu,\n  \"flatBlasMB\": %.1f,\n  \"flatBlasCompactedMB\": %.1f,\n",
                  kWidth, kHeight, (unsigned long long)faceCount, sections.size(), flat.stats.bytes / 1048576.0, flat.stats.compactedBytes / 1048576.0);
    json += line;
    json += "  \"packs\": [";
    for (size_t i = 0; i < packs.size(); ++i) {
        std::snprintf(line, sizeof(line), "%s{\"name\": \"%s\", \"res\": %u, \"layers\": %u, \"pyramidMB\": %.2f, \"deepestCm\": [",
                      i ? ", " : "", packs[i].name.c_str(), packs[i].res, packs[i].Layers(), packs[i].pyramid.size() / 1048576.0);
        json += line;
        for (uint32_t m = 0; m < kMaterialCount; ++m) {
            std::snprintf(line, sizeof(line), "%s%.2f", m ? ", " : "", deepestCm[i][m]);
            json += line;
        }
        json += "]}";
    }
    json += "],\n  \"poses\": [\n";

    const float tanHalf = std::tan(kFovYDegrees * 0.5f * 3.14159265f / 180.0f);
    const float sun[3] = {-0.55f, 0.5f, -0.67f};
    const float sunNorm = std::sqrt(sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]);
    uint32_t frameCounter = 0;
    for (size_t pi = 0; pi < poses.size(); ++pi) {
        const Pose& pose = poses[pi];
        const int bx = int(std::floor(pose.x)), bz = int(std::floor(pose.z));
        Camera camera{{pose.x, float(world.Height(bx, bz)) + 1.62f, pose.z}, pose.yaw, pose.pitch};
        const float yaw = camera.yaw * 3.14159265f / 180.0f, pitch = camera.pitch * 3.14159265f / 180.0f;
        const float forward[3] = {std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
        float right[3] = {-forward[2], 0.0f, forward[0]};
        const float rn = std::sqrt(right[0] * right[0] + right[2] * right[2]);
        right[0] /= rn;
        right[2] /= rn;
        const float up[3] = {right[1] * forward[2] - right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2],
                             right[0] * forward[1] - right[1] * forward[0]};
        const float aspect = float(kWidth) / float(kHeight);
        const float constants[24] = {camera.pos[0], camera.pos[1], camera.pos[2], 0.0f,
                                     right[0] * tanHalf * aspect, right[1] * tanHalf * aspect, right[2] * tanHalf * aspect, 0.0f,
                                     up[0] * tanHalf, up[1] * tanHalf, up[2] * tanHalf, 0.0f,
                                     forward[0], forward[1], forward[2], 0.0f,
                                     sun[0] / sunNorm, sun[1] / sunNorm, sun[2] / sunNorm, 2.6f,
                                     0.22f, 0.32f, 0.50f, 0.0f};
        std::memcpy(ubo.mapped, constants, sizeof(constants));
        std::printf("\npose %s: camera (%.1f, %.1f, %.1f), yaw %.0f, pitch %.0f\n", pose.name, camera.pos[0], camera.pos[1], camera.pos[2],
                    camera.yaw, camera.pitch);

        Arena poseStorage{&gpu, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR};
        std::vector<Scene> scenes;
        for (const Variant& v : variants) {
            Carving carving{&world, &packs[v.pack], {camera.pos[0], camera.pos[1], camera.pos[2]}, kPixelAngle * v.footprintScale,
                            v.depth};
            scenes.push_back(BuildScene(builder, poseStorage, sections, flat, v.pack, v.relief != Relief::Flat ? &carving : nullptr));
            const Scene& s = scenes.back();
            std::printf("  %-20s %9llu carved faces in %5llu sections, +%7.1f MB BLAS (%+7.1f MB compacted), rebuilt in %6.2f ms GPU (%5.0f ms CPU)\n",
                        v.name, (unsigned long long)s.shellCount, (unsigned long long)s.carvedSections, s.extraBytes / 1048576.0,
                        s.extraCompactedBytes / 1048576.0, s.buildMs, s.cpuMs);
        }
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            const Pack& pack = packs[variants[vi].pack];
            const Scene& scene = scenes[vi];
            VkWriteDescriptorSetAccelerationStructureKHR asWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            asWrite.accelerationStructureCount = 1;
            asWrite.pAccelerationStructures = &scene.tlas.handle;
            const VkDescriptorBufferInfo uboInfo{ubo.buffer, 0, 96};
            const VkDescriptorBufferInfo shellsInfo{scene.shells.buffer, 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo facesInfo{scene.faces.buffer, 0, VK_WHOLE_SIZE};
            const VkDescriptorImageInfo heightsInfo{VK_NULL_HANDLE,
                                                    (variants[vi].relief == Relief::Smooth ? pack.smoothHeights : pack.heights).view,
                                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            const VkDescriptorBufferInfo materialsInfo{pack.materials.buffer, 0, VK_WHOLE_SIZE};
            const VkDescriptorImageInfo accumInfo{VK_NULL_HANDLE, accum.view, VK_IMAGE_LAYOUT_GENERAL};
            const VkDescriptorImageInfo costInfo{VK_NULL_HANDLE, cost.view, VK_IMAGE_LAYOUT_GENERAL};
            const VkDescriptorImageInfo coloursInfo{VK_NULL_HANDLE, pack.colourImage.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            const VkDescriptorImageInfo normalsInfo{VK_NULL_HANDLE, pack.normalImage.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            const VkDescriptorImageInfo patchesInfo{VK_NULL_HANDLE, pack.patches.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            std::array<VkWriteDescriptorSet, 11> writes{};
            for (uint32_t i = 0; i < writes.size(); ++i) {
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                writes[i].dstSet = sets[vi];
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = kBindings[i];
            }
            writes[0].pBufferInfo = &uboInfo;
            writes[1].pNext = &asWrite;
            writes[2].pBufferInfo = &shellsInfo;
            writes[3].pBufferInfo = &facesInfo;
            writes[4].pImageInfo = &heightsInfo;
            writes[5].pBufferInfo = &materialsInfo;
            writes[6].pImageInfo = &accumInfo;
            writes[7].pImageInfo = &costInfo;
            writes[8].pImageInfo = &coloursInfo;
            writes[9].pImageInfo = &normalsInfo;
            writes[10].pImageInfo = &patchesInfo;
            vkUpdateDescriptorSets(gpu.device, uint32_t(writes.size()), writes.data(), 0, nullptr);
        }

        // Timing: rounds of `frames` traces per variant and mode, the order
        // turning each round; the first round warms up and is dropped.
        std::vector<std::array<std::vector<double>, kModeCount>> samples(variants.size());
        const size_t runs = variants.size() * kModeCount;
        for (uint32_t round = 0; round <= options.rounds; ++round) {
            for (size_t k = 0; k < runs; ++k) {
                const size_t run = (k + round) % runs;
                const size_t vi = run % variants.size(), mi = run / variants.size();
                const Pack& pack = packs[variants[vi].pack];
                gpu.Begin();
                vkCmdResetQueryPool(gpu.cmd, timestamps, 0, frames * 2);
                for (uint32_t f = 0; f < frames; ++f) {
                    vkCmdWriteTimestamp(gpu.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps, f * 2);
                    Trace(gpu, pipeline, sets[vi], {frameCounter++, kModes[mi].flags | Flags(variants[vi]), pack.res, pack.top, variants[vi].depth});
                    vkCmdWriteTimestamp(gpu.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps, f * 2 + 1);
                }
                gpu.Submit();
                std::vector<uint64_t> stamps(size_t(frames) * 2);
                Check(vkGetQueryPoolResults(gpu.device, timestamps, 0, frames * 2, stamps.size() * sizeof(uint64_t), stamps.data(),
                                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                      "vkGetQueryPoolResults");
                if (round == 0) continue;
                for (uint32_t f = 0; f < frames; ++f) {
                    samples[vi][mi].push_back(double(stamps[f * 2 + 1] - stamps[f * 2]) * gpu.nsPerTick * 1.0e-6);
                }
            }
        }

        // Pictures and per-pixel cost.
        std::vector<std::vector<uint32_t>> cycles(variants.size());
        std::vector<double> meanCycles(variants.size()), meanSteps(variants.size()), meanCalls(variants.size());
        std::vector<std::array<double, kModeCount>> modeSteps(variants.size()), modeCalls(variants.size());
        std::vector<uint64_t> ranOut(variants.size());
        std::vector<std::vector<uint32_t>> steps(variants.size());
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            const Pack& pack = packs[variants[vi].pack];
            gpu.Begin();
            for (uint32_t f = 0; f < options.accumulate; ++f) Trace(gpu, pipeline, sets[vi], {f, kFlagAccumulate | Flags(variants[vi]), pack.res, pack.top, variants[vi].depth});
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {kWidth, kHeight, 1};
            vkCmdCopyImageToBuffer(gpu.cmd, accum.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);
            Barrier(gpu.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            gpu.Submit();
            WritePicture(options.out / (std::string(pose.name) + "-" + variants[vi].name + ".jpg"), reinterpret_cast<const float*>(readback.mapped));

            gpu.Begin();
            Trace(gpu, pipeline, sets[vi], {frameCounter++, kFlagCost | Flags(variants[vi]), pack.res, pack.top, variants[vi].depth});
            vkCmdCopyImageToBuffer(gpu.cmd, cost.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);
            Barrier(gpu.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            gpu.Submit();
            cycles[vi].resize(size_t(kWidth) * kHeight);
            std::memcpy(cycles[vi].data(), readback.mapped, cycles[vi].size() * sizeof(uint32_t));
            double sum = 0.0;
            for (uint32_t c : cycles[vi]) sum += c;
            meanCycles[vi] = sum / double(cycles[vi].size());

            // Per pixel, over all its marches: what `flag` counts.
            auto count = [&](uint32_t flag, std::vector<uint32_t>& out) {
                gpu.Begin();
                const VkClearColorValue zero{};
                const VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(gpu.cmd, cost.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &whole);
                Barrier(gpu.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                Trace(gpu, pipeline, sets[vi], {frameCounter++, flag | Flags(variants[vi]), pack.res, pack.top, variants[vi].depth});
                vkCmdCopyImageToBuffer(gpu.cmd, cost.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);
                Barrier(gpu.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
                gpu.Submit();
                out.resize(size_t(kWidth) * kHeight);
                std::memcpy(out.data(), readback.mapped, out.size() * sizeof(uint32_t));
            };
            count(kFlagSteps, steps[vi]);
            double stepSum = 0.0;
            for (uint32_t& n : steps[vi]) {
                // A march that ran out took 1024 steps.
                ranOut[vi] += n >= kRanOut ? 1 : 0;
                n = n / kRanOut * 1024 + n % kRanOut;
                stepSum += n;
            }
            meanSteps[vi] = stepSum / double(steps[vi].size());
            std::vector<uint32_t> calls;
            count(kFlagCalls, calls);
            double callSum = 0.0;
            for (uint32_t n : calls) callSum += n;
            meanCalls[vi] = callSum / double(calls.size());
            // The same per mode, to split them by ray (a march that ran out
            // counts its 1024 steps).
            for (size_t mi = 0; mi < kModeCount; ++mi) {
                for (int what = 0; what < 2; ++what) {
                    count((what == 0 ? kFlagSteps : kFlagCalls) | kModes[mi].flags, calls);
                    double total = 0.0;
                    for (uint32_t n : calls) total += what == 0 ? double(n / kRanOut * 1024 + n % kRanOut) : double(n);
                    (what == 0 ? modeSteps : modeCalls)[vi][mi] = total / double(calls.size());
                }
            }
        }
        // One scale for the pose: from the flat picture's 1st percentile to
        // the costliest picture's 99.9th, in log2 cycles.
        std::vector<uint32_t> sorted = cycles[0];
        std::sort(sorted.begin(), sorted.end());
        float lo = std::log2(float(std::max(sorted[sorted.size() / 100], 1u)));
        float hi = lo + 1.0f;
        for (const std::vector<uint32_t>& c : cycles) {
            std::vector<uint32_t> s = c;
            std::nth_element(s.begin(), s.begin() + ptrdiff_t(s.size() * 999 / 1000), s.end());
            hi = std::max(hi, std::log2(float(std::max(s[s.size() * 999 / 1000], 1u))));
        }
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            WriteCost(options.out / (std::string(pose.name) + "-" + variants[vi].name + "-cost.jpg"), cycles[vi], lo, hi);
            if (variants[vi].relief != Relief::Flat) WriteCost(options.out / (std::string(pose.name) + "-" + variants[vi].name + "-steps.jpg"), steps[vi], 0.0f, 10.0f);
        }

        // Over its pack's flat variant, per mode: what the carving adds to the
        // whole path, to its primary rays and their shadows, and to its
        // primary rays.
        std::printf("  %-20s %8s %8s %8s %9s | %9s %9s %9s | %8s %9s %9s %8s\n", "variant", "median", "p10", "p90", "vs flat", "primary",
                    "shadow", "bounce", "kcyc/px", "steps/px", "calls/px", "ran out");
        std::snprintf(line, sizeof(line), "    {\"name\": \"%s\", \"camera\": [%.2f, %.2f, %.2f], \"yaw\": %.1f, \"pitch\": %.1f, \"costScaleLog2\": [%.2f, %.2f], \"variants\": [\n",
                      pose.name, camera.pos[0], camera.pos[1], camera.pos[2], camera.yaw, camera.pitch, lo, hi);
        json += line;
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            const std::vector<double>& full = samples[vi][0];
            const double median = Quantile(full, 0.5), p10 = Quantile(full, 0.1), p90 = Quantile(full, 0.9);
            std::array<double, kModeCount> over{};
            for (size_t mi = 0; mi < kModeCount; ++mi) over[mi] = Quantile(samples[vi][mi], 0.5) - Quantile(samples[flatOf[vi]][mi], 0.5);
            // The parts: primary rays; their shadows; the bounce and its shadow.
            const double primary = over[2], shadow = over[1] - over[2], bounce = over[0] - over[1];
            std::printf("  %-20s %8.3f %8.3f %8.3f %+9.3f | %+9.3f %+9.3f %+9.3f | %8.1f %9.1f %9.2f %8llu\n", variants[vi].name, median, p10,
                        p90, over[0], primary, shadow, bounce, meanCycles[vi] / 1000.0, meanSteps[vi], meanCalls[vi],
                        (unsigned long long)ranOut[vi]);
            const Scene& s = scenes[vi];
            std::snprintf(line, sizeof(line),
                          "      {\"name\": \"%s\", \"medianMs\": %.4f, \"p10Ms\": %.4f, \"p90Ms\": %.4f, \"overFlatMs\": %.4f, "
                          "\"overFlatPrimaryMs\": %.4f, \"overFlatShadowMs\": %.4f, \"overFlatBounceMs\": %.4f, "
                          "\"meanKcyclesPerPixel\": %.2f, \"meanStepsPerPixel\": %.2f, \"meanCallsPerPixel\": %.3f, \"pixelsRanOut\": %llu, "
                          "\"carvedFaces\": %llu, \"carvedSections\": %llu, \"extraBlasMB\": %.2f, \"extraBlasCompactedMB\": %.2f, "
                          "\"shellRecordsMB\": %.2f, \"rebuildGpuMs\": %.3f, \"samples\": %zu}%s\n",
                          variants[vi].name, median, p10, p90, over[0], primary, shadow, bounce, meanCycles[vi] / 1000.0, meanSteps[vi],
                          meanCalls[vi], (unsigned long long)ranOut[vi], (unsigned long long)s.shellCount,
                          (unsigned long long)s.carvedSections, s.extraBytes / 1048576.0, s.extraCompactedBytes / 1048576.0,
                          s.shellCount * 32 / 1048576.0, s.buildMs, full.size(), vi + 1 < variants.size() ? "," : "");
            json += line;
        }
        json += std::string("    ]}") + (pi + 1 < poses.size() ? "," : "") + "\n";

        for (Scene& s : scenes) DestroyScene(gpu, s);
        poseStorage.Free();
    }
    json += "  ]\n}\n";
    {
        std::ofstream file(options.out / "summary.json", std::ios::binary);
        file << json;
    }
    {
        // The viewer, this run's summary in place of its marker.
        std::ifstream in(RELIEF_BENCH_VIEWER, std::ios::binary);
        std::string page((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string marker = "/*SUMMARY*/null";
        const size_t at = page.find(marker);
        if (at == std::string::npos) {
            std::printf("no viewer.html: %s has no %s\n", RELIEF_BENCH_VIEWER, marker.c_str());
        } else {
            page.replace(at, marker.size(), json);
            std::ofstream(options.out / "viewer.html", std::ios::binary) << page;
        }
    }
    vkDeviceWaitIdle(gpu.device);
    std::printf("\nwrote %s (%.0f s)\n", options.out.string().c_str(), Seconds(started));
    return 0;
}
