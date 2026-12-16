#include "section_opacity_micromap.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>

#include "texture/texture_store.h"
#include "world_rt_material_layout.h"

namespace renderer::scene {
namespace {

// Micro-triangle states (VkOpacityMicromapStateEXT's values).
constexpr std::uint8_t kTransparent = 0;
constexpr std::uint8_t kOpaque = 1;
constexpr std::uint8_t kUnknownOpaque = 3;

// Texels a micro-triangle touches are found with it grown by this much:
// more than the sampler's sub-texel precision and the barycentrics'
// rounding, so a hit the hardware places in it reads one of them.
constexpr float kTexelMargin = 1.0f / 64.0f;

// The micro-triangle's area in texels a micromap triangle's level aims at.
constexpr double kMicroTexelArea = 1.0 / 8.0;

using Point = std::array<float, 2>;

// The bird curve's micro-triangle order (OptiX optix_micromap_impl.h,
// index2dbary and micro2bary; the Vulkan specification lays opacity
// micromaps out the same way).
std::uint32_t extract_even_bits(std::uint32_t x) {
    x &= 0x55555555u;
    x = (x | (x >> 1u)) & 0x33333333u;
    x = (x | (x >> 2u)) & 0x0f0f0f0fu;
    x = (x | (x >> 4u)) & 0x00ff00ffu;
    x = (x | (x >> 8u)) & 0x0000ffffu;
    return x;
}

std::uint32_t prefix_eor(std::uint32_t x) {
    x ^= x >> 1u;
    x ^= x >> 2u;
    x ^= x >> 4u;
    x ^= x >> 8u;
    return x;
}

// Micro-triangle `index` of `level` in the base triangle's barycentrics
// (u weighs its vertex 1, v its vertex 2, as a hit's do).
std::array<Point, 3> micro_triangle(const std::uint32_t index, const std::uint32_t level) {
    if (level == 0) {
        return {Point{0.0f, 0.0f}, Point{1.0f, 0.0f}, Point{0.0f, 1.0f}};
    }
    const std::uint32_t b0 = extract_even_bits(index);
    const std::uint32_t b1 = extract_even_bits(index >> 1u);
    const std::uint32_t fx = prefix_eor(b0);
    const std::uint32_t fy = prefix_eor(b0 & ~b1);
    const std::uint32_t t = fy ^ b1;
    const std::uint32_t mask = (1u << level) - 1u;
    const std::uint32_t iu = ((fx & ~t) | (b0 & ~t) | (~b0 & ~fx & t)) & mask;
    const std::uint32_t iv = (fy ^ b0) & mask;
    const std::uint32_t iw = ((~fx & ~t) | (b0 & ~t) | (~b0 & fx & t)) & mask;
    const float step = 1.0f / static_cast<float>(1u << level);
    const float u = static_cast<float>(iu) * step;
    const float v = static_cast<float>(iv) * step;
    if (((iu ^ iv ^ iw) & 1u) != 0) {
        return {Point{u, v}, Point{u + step, v}, Point{u, v + step}};
    }
    return {Point{u + step, v + step}, Point{u, v + step}, Point{u + step, v}};
}

// A triangle's three edge normals and its extent along each: the part of
// the separating-axis test (the box's two axes, which the texel range
// holds, and these three) that every box shares.
struct TriangleAxes {
    std::array<float, 3> nx{};
    std::array<float, 3> ny{};
    std::array<float, 3> low{};
    std::array<float, 3> high{};
};

TriangleAxes triangle_axes(const std::array<Point, 3>& tri) {
    TriangleAxes axes;
    for (int edge = 0; edge < 3; ++edge) {
        const Point& a = tri[edge];
        const Point& b = tri[(edge + 1) % 3];
        const float nx = a[1] - b[1];
        const float ny = b[0] - a[0];
        float low = nx * tri[0][0] + ny * tri[0][1];
        float high = low;
        for (int i = 1; i < 3; ++i) {
            const float d = nx * tri[i][0] + ny * tri[i][1];
            low = std::min(low, d);
            high = std::max(high, d);
        }
        axes.nx[edge] = nx;
        axes.ny[edge] = ny;
        axes.low[edge] = low;
        axes.high[edge] = high;
    }
    return axes;
}

// Whether the triangle meets the box [x0, x1] x [y0, y1]. Along an axis the
// box reaches least and furthest at the corners its signs pick: rounding
// keeps the order of products and sums, so those corners' values are the
// least and greatest of all four as computed.
bool triangle_meets_box(const TriangleAxes& axes, const float x0, const float y0, const float x1, const float y1) {
    for (int edge = 0; edge < 3; ++edge) {
        const float nx = axes.nx[edge];
        const float ny = axes.ny[edge];
        const float box_min = nx * (nx >= 0.0f ? x0 : x1) + ny * (ny >= 0.0f ? y0 : y1);
        const float box_max = nx * (nx >= 0.0f ? x1 : x0) + ny * (ny >= 0.0f ? y1 : y0);
        if (axes.high[edge] < box_min || axes.low[edge] > box_max) {
            return false;
        }
    }
    return true;
}

// The texels within `margin` of the triangle's bounds, clamped to the
// texture as the nearest sampler clamps to the edge.
struct TexelRange {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;
};

TexelRange texel_range(const std::array<Point, 3>& tri, const renderer::texture::TextureAlphaRange& alpha,
    const float margin) {
    float min_x = tri[0][0];
    float max_x = min_x;
    float min_y = tri[0][1];
    float max_y = min_y;
    for (int i = 1; i < 3; ++i) {
        min_x = std::min(min_x, tri[i][0]);
        max_x = std::max(max_x, tri[i][0]);
        min_y = std::min(min_y, tri[i][1]);
        max_y = std::max(max_y, tri[i][1]);
    }
    const int last_x = static_cast<int>(alpha.width) - 1;
    const int last_y = static_cast<int>(alpha.height) - 1;
    return TexelRange{
        std::clamp(static_cast<int>(std::floor(min_x - margin)), 0, last_x),
        std::clamp(static_cast<int>(std::floor(min_y - margin)), 0, last_y),
        std::clamp(static_cast<int>(std::floor(max_x + margin)), 0, last_x),
        std::clamp(static_cast<int>(std::floor(max_y + margin)), 0, last_y)};
}

// kOpaque or kTransparent when every texel of the range (never empty) is
// that; otherwise kUnknownOpaque.
std::uint8_t uniform_state(const renderer::texture::TextureAlphaRange& alpha, const std::uint32_t cutoff,
    const TexelRange& range) {
    bool opaque = false;
    bool transparent = false;
    for (int y = range.y0; y <= range.y1; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * alpha.width;
        for (int x = range.x0; x <= range.x1; ++x) {
            const std::size_t texel = row + static_cast<std::size_t>(x);
            if (alpha.least[texel] >= cutoff) {
                opaque = true;
            } else if (alpha.most[texel] < cutoff) {
                transparent = true;
            } else {
                return kUnknownOpaque;
            }
            if (opaque && transparent) {
                return kUnknownOpaque;
            }
        }
    }
    return opaque ? kOpaque : kTransparent;
}

// The state of the region `tri` covers, in texels: opaque where every texel
// it touches always passes the cutoff, transparent where every one never
// does.
std::uint8_t classify(const std::array<Point, 3>& tri, const renderer::texture::TextureAlphaRange& alpha,
    const std::uint32_t cutoff) {
    const TexelRange range = texel_range(tri, alpha, kTexelMargin);
    // Every texel within reach alike: the ones the triangle touches are that
    // too, and it touches one, the texel holding its first corner (inside it
    // by the margin, or past the clamped edge), so the box tests below could
    // only find what the texels already say.
    if (const std::uint8_t uniform = uniform_state(alpha, cutoff, range); uniform != kUnknownOpaque) {
        return uniform;
    }
    const TriangleAxes axes = triangle_axes(tri);
    const int last_x = static_cast<int>(alpha.width) - 1;
    const int last_y = static_cast<int>(alpha.height) - 1;
    bool opaque = false;
    bool transparent = false;
    for (int y = range.y0; y <= range.y1; ++y) {
        for (int x = range.x0; x <= range.x1; ++x) {
            // An edge texel holds every point clamped onto it.
            const float bx0 = x == 0 ? -1.0e30f : static_cast<float>(x) - kTexelMargin;
            const float bx1 = x == last_x ? 1.0e30f : static_cast<float>(x + 1) + kTexelMargin;
            const float by0 = y == 0 ? -1.0e30f : static_cast<float>(y) - kTexelMargin;
            const float by1 = y == last_y ? 1.0e30f : static_cast<float>(y + 1) + kTexelMargin;
            if (!triangle_meets_box(axes, bx0, by0, bx1, by1)) {
                continue;
            }
            const std::size_t texel = static_cast<std::size_t>(y) * alpha.width + static_cast<std::size_t>(x);
            if (alpha.least[texel] >= cutoff) {
                opaque = true;
            } else if (alpha.most[texel] < cutoff) {
                transparent = true;
            } else {
                return kUnknownOpaque;
            }
            if (opaque && transparent) {
                return kUnknownOpaque;
            }
        }
    }
    return opaque ? kOpaque : (transparent ? kTransparent : kUnknownOpaque);
}

// Micro-triangle `index` of `node_level` in texels: the corners of `texel`
// weighed by its barycentrics.
std::array<Point, 3> micro_triangle_texels(const std::array<Point, 3>& texel, const std::uint32_t index,
    const std::uint32_t node_level) {
    const std::array<Point, 3> bary = micro_triangle(index, node_level);
    std::array<Point, 3> covered{};
    for (int corner = 0; corner < 3; ++corner) {
        const float u = bary[corner][0];
        const float v = bary[corner][1];
        const float w = 1.0f - u - v;
        covered[corner] = Point{
            texel[0][0] * w + texel[1][0] * u + texel[2][0] * v,
            texel[0][1] * w + texel[1][1] * u + texel[2][1] * v};
    }
    return covered;
}

// The states of micro-triangle `index` of `node_level`'s descendants of
// `level`: the bird curve numbers a micro-triangle's four children 4 index to
// 4 index + 3, and each lies inside it. Where every texel within `reach` of
// the node is alike, so is every texel within the margin of each descendant,
// whose corners, rounded, lie well within reach - kTexelMargin of the node.
void classify_subtree(const std::array<Point, 3>& texel, const renderer::texture::TextureAlphaRange& alpha,
    const std::uint32_t cutoff, const std::uint32_t level, const std::uint32_t node_level, const std::uint32_t index,
    const float reach, std::uint8_t* const states) {
    const std::array<Point, 3> covered = micro_triangle_texels(texel, index, node_level);
    if (node_level == level) {
        states[index] = classify(covered, alpha, cutoff);
        return;
    }
    if (const std::uint8_t uniform = uniform_state(alpha, cutoff, texel_range(covered, alpha, reach));
        uniform != kUnknownOpaque) {
        const std::uint32_t shift = 2u * (level - node_level);
        std::fill_n(states + (static_cast<std::size_t>(index) << shift), std::size_t{1} << shift, uniform);
        return;
    }
    for (std::uint32_t child = 0; child < 4u; ++child) {
        classify_subtree(texel, alpha, cutoff, level, node_level + 1u, index * 4u + child, reach, states);
    }
}

// Refines a base-level kUnknownOpaque node down to `level`, promoting strictly
// opaque sub-triangles to kOpaque while keeping every non-opaque leaf as
// kUnknownOpaque so kTransparent stays bit-for-bit identical to the base level.
// Sets `promoted` when any leaf becomes kOpaque.
void classify_opaque_subtree(const std::array<Point, 3>& texel, const renderer::texture::TextureAlphaRange& alpha,
    const std::uint32_t cutoff, const std::uint32_t level, const std::uint32_t node_level, const std::uint32_t index,
    const float reach, std::uint8_t* const states, bool& promoted) {
    const std::array<Point, 3> covered = micro_triangle_texels(texel, index, node_level);
    if (node_level == level) {
        const std::uint8_t state = classify(covered, alpha, cutoff);
        if (state == kOpaque) {
            states[index] = kOpaque;
            promoted = true;
        } else {
            states[index] = kUnknownOpaque;
        }
        return;
    }
    const std::uint8_t uniform = uniform_state(alpha, cutoff, texel_range(covered, alpha, reach));
    if (uniform != kUnknownOpaque) {
        const std::uint32_t shift = 2u * (level - node_level);
        const std::uint8_t fill = uniform == kOpaque ? kOpaque : kUnknownOpaque;
        if (fill == kOpaque) {
            promoted = true;
        }
        std::fill_n(states + (static_cast<std::size_t>(index) << shift), std::size_t{1} << shift, fill);
        return;
    }
    for (std::uint32_t child = 0; child < 4u; ++child) {
        classify_opaque_subtree(texel, alpha, cutoff, level, node_level + 1u, index * 4u + child, reach, states,
            promoted);
    }
}

// The quantized UV the GPU reads (gpu_hit_data.cpp, pack_unorm_2x16).
std::uint32_t quantized_uv(const float value) {
    return world_rt_unorm16(value);
}

struct Key {
    std::uint32_t slot = 0;
    std::uint32_t cutoff = 0;
    std::array<std::uint32_t, 6> uv{};
    auto operator<=>(const Key&) const = default;
};

// A triangle's opacity: a special index, or a micromap triangle's level and
// data.
struct Classified {
    std::int32_t special = 0;
    std::uint32_t level = 0;
    std::vector<std::uint8_t> data;
};

// Every section with a texture names the same few triangles of it (a leaf's
// faces, a plant's crossed quads), so each is classified once per texture
// store and level: sections built in parallel share what any of them
// found. A new store (a resource reload) clears it, as does growth past
// kCacheBytes.
constexpr std::size_t kCacheBytes = 64u << 20;

struct Cache {
    std::shared_mutex mutex;
    std::uint64_t store = 0;
    std::uint32_t max_level = 0;
    std::size_t bytes = 0;
    std::map<Key, std::shared_ptr<const Classified>> entries;
};

Cache& cache() {
    static Cache instance;
    return instance;
}

std::atomic<std::uint64_t> g_fallbacks{0};

std::shared_ptr<const Classified> cached(const std::uint64_t store, const std::uint32_t max_level, const Key& key) {
    Cache& shared = cache();
    std::shared_lock lock(shared.mutex);
    if (shared.store != store || shared.max_level != max_level) {
        return {};
    }
    const auto found = shared.entries.find(key);
    return found != shared.entries.end() ? found->second : nullptr;
}

void remember(const std::uint64_t store, const std::uint32_t max_level, const Key& key,
    std::shared_ptr<const Classified> classified) {
    Cache& shared = cache();
    std::unique_lock lock(shared.mutex);
    if (shared.store != store || shared.max_level != max_level || shared.bytes > kCacheBytes) {
        shared.entries.clear();
        shared.bytes = 0;
        shared.store = store;
        shared.max_level = max_level;
    }
    const std::size_t bytes = classified->data.size() + sizeof(Classified) + sizeof(Key);
    if (shared.entries.emplace(key, std::move(classified)).second) {
        shared.bytes += bytes;
    }
}

// The opacity of the triangle whose corners lie at `texel` in the texture.
std::shared_ptr<const Classified> classify_triangle(const std::array<Point, 3>& texel,
    const renderer::texture::TextureAlphaRange& alpha, const std::uint32_t cutoff, const std::uint32_t max_level) {
    auto result = std::make_shared<Classified>();
    // The level whose micro-triangles cover kMicroTexelArea texels.
    const double area = 0.5 * std::abs(
        static_cast<double>(texel[1][0] - texel[0][0]) * (texel[2][1] - texel[0][1])
        - static_cast<double>(texel[2][0] - texel[0][0]) * (texel[1][1] - texel[0][1]));
    std::uint32_t level = 0;
    while (level < max_level && area / static_cast<double>(1ull << (2u * level)) > kMicroTexelArea) {
        ++level;
    }
    std::uint32_t count = 1u << (2u * level);
    std::vector<std::uint8_t> states(count);
    // The rounding of a corner's texel position, at most a few units in the
    // last place of the texture's size, far inside this.
    const float reach = kTexelMargin
        + static_cast<float>(std::max(alpha.width, alpha.height)) * (1.0f / 262144.0f);
    classify_subtree(texel, alpha, cutoff, level, 0u, 0u, reach, states.data());
    bool opaque = false;
    bool transparent = false;
    bool unknown = false;
    for (const std::uint8_t state : states) {
        opaque |= state == kOpaque;
        transparent |= state == kTransparent;
        unknown |= state == kUnknownOpaque;
    }
    // Refine base-level unknown micro-triangles up to two levels deeper for
    // strictly opaque sub-triangles only, keeping kTransparent unchanged so
    // opaque-forced rays (haze sun visibility) and FORCE_NON_OPAQUE rays
    // (water survey) stay bit-for-bit identical while skipping cutout any-hits.
    if (unknown && level < max_level) {
        const std::uint32_t opaque_level = std::min(level + 2u, max_level);
        const std::uint32_t shift = 2u * (opaque_level - level);
        const std::uint32_t refined_count = 1u << (2u * opaque_level);
        std::vector<std::uint8_t> refined(refined_count);
        bool promoted = false;
        for (std::uint32_t i = 0; i < count; ++i) {
            if (states[i] != kUnknownOpaque) {
                std::fill_n(refined.data() + (static_cast<std::size_t>(i) << shift), std::size_t{1} << shift, states[i]);
            } else {
                classify_opaque_subtree(texel, alpha, cutoff, opaque_level, level, i, reach, refined.data(), promoted);
            }
        }
        if (promoted) {
            states = std::move(refined);
            level = opaque_level;
            count = refined_count;
            opaque = false;
            transparent = false;
            unknown = false;
            for (const std::uint8_t state : states) {
                opaque |= state == kOpaque;
                transparent |= state == kTransparent;
                unknown |= state == kUnknownOpaque;
            }
        }
    }
    if (!transparent && !unknown) {
        result->special = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT;
    } else if (!opaque && !unknown) {
        result->special = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_TRANSPARENT_EXT;
    } else if (level == 0 || (!opaque && !transparent)) {
        // Every micro-triangle left to the shader: a map would say no more.
        result->special = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT;
    } else {
        // Two bits each, the first micro-triangle's lowest.
        result->level = level;
        result->data.assign(std::max<std::size_t>(1u, count / 4u), 0u);
        for (std::uint32_t micro = 0; micro < count; ++micro) {
            result->data[micro / 4u] |= static_cast<std::uint8_t>(states[micro] << ((micro % 4u) * 2u));
        }
    }
    return result;
}

void add_usage(std::vector<VkMicromapUsageEXT>& usage, const std::uint32_t level) {
    for (VkMicromapUsageEXT& entry : usage) {
        if (entry.subdivisionLevel == level) {
            ++entry.count;
            return;
        }
    }
    usage.push_back(VkMicromapUsageEXT{1u, level, VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT});
}

}  // namespace

SectionOpacityMicromap build_section_opacity_micromap(
    const std::vector<std::int32_t>& materials,
    const std::vector<float>& uvs,
    const int quad_count,
    const renderer::texture::TextureStore* textures,
    const std::uint32_t max_level) {
    SectionOpacityMicromap result;
    if (quad_count <= 0
        || materials.size() < static_cast<std::size_t>(quad_count) * kWorldRtMaterialIntsPerQuad
        || uvs.size() < static_cast<std::size_t>(quad_count) * kWorldRtUvFloatsPerQuad) {
        return result;
    }
    result.triangle_index.assign(
        static_cast<std::size_t>(quad_count) * 2u, VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT);
    // Each distinct triangle's index (or special index), by what decides it.
    std::map<Key, std::int32_t> known;
    bool any_hit = false;
    for (int q = 0; q < quad_count; ++q) {
        const std::size_t base = static_cast<std::size_t>(q) * kWorldRtMaterialIntsPerQuad;
        const std::int32_t flags = materials[base + kWorldRtMaterialFlags];
        // The low byte, as the GPU's material holds it (pack_gpu_material).
        const std::uint32_t packed_cutoff =
            static_cast<std::uint32_t>(materials[base + kWorldRtMaterialAlphaCutoff]) & 0xFFu;
        if ((flags & (kWorldRtFlagCutout | kWorldRtFlagTranslucent)) == 0
            && materials[base + kWorldRtMaterialAlphaCutoff] == 0) {
            continue;
        }
        any_hit = true;
        const std::size_t first = static_cast<std::size_t>(q) * 2u;
        const std::int32_t slot = materials[base + kWorldRtMaterialSpriteIndex];
        // An emitter's card is no surface from behind in RTXPT's any-hit
        // (shaders/rtxpt/path_tracer_bridge_minecraft.hlsli,
        // MinecraftAlphaTest), which its texels' opacity alone cannot say.
        const bool card = materials[base + kWorldRtMaterialLightEmission] > 0 && (flags & kWorldRtFlagFluid) == 0;
        if ((flags & kWorldRtFlagTranslucent) != 0 || card || textures == nullptr || slot < 0) {
            result.triangle_index[first] = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT;
            result.triangle_index[first + 1u] = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT;
            continue;
        }
        const std::uint32_t texture = static_cast<std::uint32_t>(slot);
        const renderer::texture::TextureFacts& facts = textures->facts(texture);
        // world_rt.rahit's cutoff: the material's, else the texture's own.
        const std::uint32_t cutoff = packed_cutoff > 0
            ? packed_cutoff
            : ((facts.flags & renderer::texture::kTextureFlagCutout) != 0u ? kWorldRtAlphaCutoff : 0u);
        const bool partly_clear =
            (facts.flags & (renderer::texture::kTextureFlagCutout | renderer::texture::kTextureFlagTranslucent)) != 0u;
        // No cutoff, or no texel below 255: every hit is accepted.
        if (cutoff == 0 || !partly_clear) {
            continue;
        }
        const renderer::texture::TextureAlphaRange* alpha = textures->alpha_range(texture);
        const float* corners = uvs.data() + static_cast<std::size_t>(q) * kWorldRtUvFloatsPerQuad;
        static constexpr int kTriangleCorners[2][3] = {{0, 1, 2}, {0, 2, 3}};
        for (int half = 0; half < 2; ++half) {
            std::int32_t& index = result.triangle_index[first + static_cast<std::size_t>(half)];
            if (alpha == nullptr || alpha->width == 0 || alpha->height == 0) {
                index = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT;
                continue;
            }
            Key key{texture, cutoff, {}};
            std::array<Point, 3> texel{};
            for (int corner = 0; corner < 3; ++corner) {
                const int c = kTriangleCorners[half][corner];
                key.uv[corner * 2] = quantized_uv(corners[c * 2]);
                key.uv[corner * 2 + 1] = quantized_uv(corners[c * 2 + 1]);
                texel[corner] = Point{
                    static_cast<float>(key.uv[corner * 2]) / 65535.0f * static_cast<float>(alpha->width),
                    static_cast<float>(key.uv[corner * 2 + 1]) / 65535.0f * static_cast<float>(alpha->height)};
            }
            const auto found = known.find(key);
            if (found != known.end()) {
                index = found->second;
                if (index >= 0) {
                    add_usage(result.reference_usage, result.triangles[static_cast<std::size_t>(index)].subdivisionLevel);
                }
                continue;
            }
            std::shared_ptr<const Classified> classified = cached(textures->id(), max_level, key);
            if (!classified) {
                classified = classify_triangle(texel, *alpha, cutoff, max_level);
                remember(textures->id(), max_level, key, classified);
            }
            if (classified->data.empty()) {
                index = classified->special;
            } else {
                const std::size_t offset = result.data.size();
                result.data.insert(result.data.end(), classified->data.begin(), classified->data.end());
                index = static_cast<std::int32_t>(result.triangles.size());
                result.triangles.push_back(VkMicromapTriangleEXT{
                    static_cast<std::uint32_t>(offset),
                    static_cast<std::uint16_t>(classified->level),
                    static_cast<std::uint16_t>(VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT)});
                add_usage(result.triangle_usage, classified->level);
                add_usage(result.reference_usage, classified->level);
            }
            known.emplace(key, index);
        }
    }
    if (!any_hit) {
        result.triangle_index.clear();
    }
    return result;
}

void leave_section_opacity_to_shaders(SectionOpacityMicromap& opacity) noexcept {
    for (std::int32_t& index : opacity.triangle_index) {
        if (index >= 0) {
            index = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT;
        }
    }
    opacity.triangles.clear();
    opacity.data.clear();
    opacity.triangle_usage.clear();
    opacity.reference_usage.clear();
    g_fallbacks.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t section_opacity_micromap_fallbacks() noexcept {
    return g_fallbacks.load(std::memory_order_relaxed);
}

}  // namespace renderer::scene
