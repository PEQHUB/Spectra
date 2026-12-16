#include "section_proxy_resources.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../material/cie_colour.h"
#include "../texture/texture_store.h"
#include "emitter_cells.h"
#include "emitter_merge.h"
#include "section_geometry.h"
#include "world_rt_material_layout.h"

namespace renderer::scene {

void release_native_section_proxy_cpu_build_payload(
    NativeSectionProxySlot& slot) noexcept {
    std::vector<float>().swap(slot.vertices);
    std::vector<float>().swap(slot.uvs);
    std::vector<std::int32_t>().swap(slot.materials);
    // The store stays: the section's rows name its records while it is
    // resident (take_native_section_proxy_frame_retire_batch).
    // The emitters travel with the hit records (section_hit_blob.h).
    slot.emitter_manifest = {};
}

namespace {

// An emitter this small or this dim lights nothing.
constexpr float kMinimumEmitterArea = 0.000001f;

// The most texels an emitter's colour is averaged over along each axis.
constexpr int kEmitterColourSamples = 32;

// The most rectangles a masked emitter quad's glowing texels become, which
// its cells are cut from (append_masked_emitter).
constexpr std::size_t kMaximumEmitterRectangles = 64;

using EmitterColourKey = std::array<int, 6>;

using LinearColour = std::array<double, 3>;

// The quads whose cells are alike: their texture slot, alpha cutoff,
// emission level and black-body group, and their corners' UVs.
using EmitterCellsKey = std::tuple<int, int, int, std::int32_t, std::array<double, 8>>;

// A masked quad's light as its first quad of a key made it: the mean of its
// glow over all of it, and its cells' place among the section's, or none.
struct MaskedEmitterGlow {
    LinearColour mean{};
    std::int32_t cells = -1;
};

// A masked quad's glow as any section's quad of its key makes it: the mean of its
// glow over all of it, and its cells' block (emitter_cell_block), empty for none.
struct SharedGlow {
    LinearColour mean{};
    std::vector<std::byte> block;
};

// What a key of emitter texels gives is the same in every section of one texture
// store, whose texels never change: sections built in parallel share what any of
// them found, as the opacity micromaps do (section_opacity_micromap.cpp). A new store
// clears it, as does growth past kSharedEmitterBytes.
constexpr std::size_t kSharedEmitterBytes = 16u << 20;

template <typename Key, typename Value>
class SharedEmitterCache {
public:
    std::shared_ptr<const Value> find(const std::uint64_t store, const Key& key) {
        const std::shared_lock lock(mutex_);
        if (store_ != store) {
            return nullptr;
        }
        const auto found = entries_.find(key);
        return found != entries_.end() ? found->second : nullptr;
    }

    void remember(const std::uint64_t store, const Key& key, std::shared_ptr<const Value> value,
        const std::size_t bytes) {
        const std::unique_lock lock(mutex_);
        if (store_ != store || bytes_ > kSharedEmitterBytes) {
            entries_.clear();
            bytes_ = 0;
            store_ = store;
        }
        if (entries_.emplace(key, std::move(value)).second) {
            bytes_ += bytes;
        }
    }

private:
    std::shared_mutex mutex_;
    std::uint64_t store_ = 0;
    std::size_t bytes_ = 0;
    std::map<Key, std::shared_ptr<const Value>> entries_;
};

SharedEmitterCache<EmitterCellsKey, SharedGlow>& shared_glows() {
    static SharedEmitterCache<EmitterCellsKey, SharedGlow> cache;
    return cache;
}

SharedEmitterCache<EmitterColourKey, LinearColour>& shared_colours() {
    static SharedEmitterCache<EmitterColourKey, LinearColour> cache;
    return cache;
}

// The least float no smaller than value: pbrt-v4's CompactLightBounds rounds
// the bounds it stores outward (floor below, ceil above), so they still hold
// what they bound.
float float_at_least(const double value) {
    const float stored = static_cast<float>(value);
    return static_cast<double>(stored) < value
        ? std::nextafter(stored, std::numeric_limits<float>::infinity())
        : stored;
}

// The luminance of a linear Rec.709 colour: the Y row of the BT.709 RGB to
// XYZ matrix (SMPTE RP 177-1993, as material/cie_colour.cpp builds it).
double luminance(const LinearColour& rgb) {
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

// What the hit shader shows of a texture without an albedo image
// (world_rt_material.glsl, missingTextureAlbedo).
const texture::Rgba8Image& missing_texture_image() {
    static const texture::Rgba8Image image = texture::missing_texture();
    return image;
}

// A linear colour as 0xRRGGBB with its largest channel at 255, as
// material/black_body_emitters.cpp packs a black body's: every channel then
// keeps 8 bits of its ratio to the largest, however dark the colour.
std::int32_t packed_at_full_strength(const LinearColour& rgb) {
    const double largest = std::max({rgb[0], rgb[1], rgb[2]});
    std::int32_t packed = 0;
    for (std::size_t channel = 0; channel < 3; ++channel) {
        packed |= static_cast<std::int32_t>(std::lround(rgb[channel] / largest * 255.0))
            << (16 - 8 * static_cast<int>(channel));
    }
    return packed;
}

// The texels of `image` the quad's corners span, picked as the hit shader
// picks them: [x0, x1) by [y0, y1).
struct TexelWindow {
    int x0 = 0;
    int x1 = 0;
    int y0 = 0;
    int y1 = 0;
};

TexelWindow texel_window(const float u0, const float u1, const float v0, const float v1, const int width, const int height) {
    TexelWindow window;
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    window.x0 = std::clamp(static_cast<int>(std::floor(u0 * w)), 0, width - 1);
    window.x1 = std::clamp(static_cast<int>(std::ceil(u1 * w)), window.x0 + 1, width);
    window.y0 = std::clamp(static_cast<int>(std::floor(v0 * h)), 0, height - 1);
    window.y1 = std::clamp(static_cast<int>(std::ceil(v1 * h)), window.y0 + 1, height);
    return window;
}

// The quad's UV corners and their bounds; false when the quad has none.
bool quad_uvs(const NativeSectionProxySlot& slot, const std::size_t quad_index, double (&uv)[4][2],
              float& u0, float& u1, float& v0, float& v1) {
    const std::size_t uv_base = quad_index * kWorldRtUvFloatsPerQuad;
    if (uv_base + kWorldRtUvFloatsPerQuad > slot.uvs.size()) {
        return false;
    }
    u0 = 1.0f;
    u1 = 0.0f;
    v0 = 1.0f;
    v1 = 0.0f;
    for (std::size_t corner = 0; corner < 4; ++corner) {
        const float u = std::clamp(slot.uvs[uv_base + corner * 2u], 0.0f, 1.0f);
        const float v = std::clamp(slot.uvs[uv_base + corner * 2u + 1u], 0.0f, 1.0f);
        uv[corner][0] = u;
        uv[corner][1] = v;
        u0 = std::min(u0, u);
        u1 = std::max(u1, u);
        v0 = std::min(v0, v);
        v1 = std::max(v1, v);
    }
    return true;
}

// What the hit shader shows of an albedo texel: its linear colour, whatever
// its alpha, or nothing (nullopt) where the material's cutoff cuts it out.
std::optional<LinearColour> shown_albedo(const std::uint8_t* rgba, const int cutoff) {
    const int alpha = rgba[3];
    if (cutoff > 0 && alpha < cutoff) {
        return std::nullopt;
    }
    LinearColour colour{};
    for (std::size_t channel = 0; channel < 3; ++channel) {
        // Texels are sRGB, decoded as the hit shader's sRGB pages do.
        colour[channel] = material::linear_from_srgb(static_cast<double>(rgba[channel]) / 255.0);
    }
    return colour;
}

// The light an emitter quad gives off as the mean, over the quad, of what the
// hit shaders show of it: a texel shows its linear colour at full strength
// unless shaders/world_rt.rahit cuts it out (alpha below the material's
// cutoff), where it shows nothing. Linear and unrounded: 8 linear bits would
// round a dark texture's light away. A quad whose texture has no albedo image
// shows Minecraft's missing texture (world_rt.rchit), and gives off its
// light.
LinearColour emitter_colour(
    const NativeSectionProxySlot& slot,
    const SectionEmitterQuad& quad,
    std::map<EmitterColourKey, LinearColour>& colours) {
    const std::size_t quad_index = static_cast<std::size_t>(quad.quad_index);
    const std::size_t material_base = quad_index * kWorldRtMaterialIntsPerQuad;
    // The whole texture where the quad has no UVs or material.
    double uv[4][2]{};
    float u0 = 0.0f;
    float u1 = 1.0f;
    float v0 = 0.0f;
    float v1 = 1.0f;
    int cutoff = 0;
    if (material_base + kWorldRtMaterialIntsPerQuad <= slot.materials.size()
        && quad_uvs(slot, quad_index, uv, u0, u1, v0, v1)) {
        cutoff = slot.materials[material_base + kWorldRtMaterialAlphaCutoff] & 255;
    }
    const std::shared_ptr<const texture::TextureTexels> texels = quad.sprite_index >= 0 && slot.textures
        ? slot.textures->texels(static_cast<std::uint32_t>(quad.sprite_index))
        : nullptr;
    const texture::Rgba8Image& albedo = texels && texels->albedo.width > 0 && texels->albedo.height > 0
        ? texels->albedo
        : missing_texture_image();
    const int width = static_cast<int>(albedo.width);
    const int height = static_cast<int>(albedo.height);
    const TexelWindow window = texel_window(u0, u1, v0, v1, width, height);
    const EmitterColourKey key{&albedo == &missing_texture_image() ? -1 : quad.sprite_index,
        window.x0, window.x1, window.y0, window.y1, cutoff};
    if (const auto found = colours.find(key); found != colours.end()) {
        return found->second;
    }
    const std::uint64_t store = slot.textures ? slot.textures->id() : 0;
    if (slot.textures) {
        if (const std::shared_ptr<const LinearColour> shared = shared_colours().find(store, key)) {
            colours.emplace(key, *shared);
            return *shared;
        }
    }
    const int step_x = std::max(1, (window.x1 - window.x0 + kEmitterColourSamples - 1) / kEmitterColourSamples);
    const int step_y = std::max(1, (window.y1 - window.y0 + kEmitterColourSamples - 1) / kEmitterColourSamples);
    double sum[3]{};
    int count = 0;
    for (int y = window.y0; y < window.y1; y += step_y) {
        for (int x = window.x0; x < window.x1; x += step_x) {
            ++count;
            const std::uint8_t* const rgba =
                albedo.texels.data() + (static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)) * 4u;
            if (const std::optional<LinearColour> shown = shown_albedo(rgba, cutoff)) {
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    sum[channel] += (*shown)[channel];
                }
            }
        }
    }
    LinearColour mean{};
    for (std::size_t channel = 0; channel < 3; ++channel) {
        mean[channel] = std::clamp(sum[channel] / static_cast<double>(count), 0.0, 1.0);
    }
    colours.emplace(key, mean);
    if (slot.textures) {
        shared_colours().remember(store, key, std::make_shared<const LinearColour>(mean),
            sizeof(LinearColour) + sizeof(EmitterColourKey));
    }
    return mean;
}

// One light: the emitter quad `quad`, or a part of it with the corners,
// area and shape given, in world space, giving off `mean`, its texels' mean
// linear colour, at the quad's emission level from the quad's front. A light
// without area or light is left out.
void append_emitter(
    std::vector<GpuSectionEmitter>& emitters,
    const SectionEmitterQuad& quad,
    const float (&corners)[4][3],
    const float area,
    const bool rectangle,
    const float normal_cone_cos,
    const LinearColour& mean) {
    const double mean_luminance = luminance(mean);
    if (!(mean_luminance > 0.0) || area <= kMinimumEmitterArea) {
        return;
    }
    // The light's colour: its texels' mean as 0xRRGGBB at full strength,
    // with the quad's black-body group (material/black_body_emitters.h)
    // above bit 24. The shaders give the light the group's colour while
    // the group glows as a black body, as the hit shader gives each of
    // its texels at the texel's own luminance, else the mean's. Either
    // way they scale the colour to unit luminance: the light gives off its
    // texels' mean luminance, which the intensity carries.
    const std::int32_t colour = packed_at_full_strength(mean) | (quad.emitter_group << 24);
    const double intensity = area * emitter_luminance(quad.emission_level) * mean_luminance;
    if (!(intensity > 0.0) || !(intensity < std::numeric_limits<float>::max())) {
        return;
    }
    double center[3]{};
    for (const auto& corner : corners) {
        for (int axis = 0; axis < 3; ++axis) {
            center[axis] += static_cast<double>(corner[axis]) * 0.25;
        }
    }
    GpuSectionEmitter emitter{};
    double radius_squared = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        emitter.center_area[axis] = static_cast<float>(center[axis]);
        emitter.normal_power[axis] = quad.normal[axis];
    }
    for (int corner = 0; corner < 4; ++corner) {
        double distance_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            const double offset = static_cast<double>(corners[corner][axis])
                - static_cast<double>(emitter.center_area[axis]);
            distance_squared += offset * offset;
            emitter.corners[corner][axis] = static_cast<float>(offset);
        }
        radius_squared = std::max(radius_squared, distance_squared);
    }
    emitter.center_area[3] = area;
    emitter.normal_power[3] = static_cast<float>(intensity);
    // About the centre as stored, rounded up, so the sphere holds every
    // corner of the light's triangles.
    emitter.corners[0][3] = float_at_least(std::sqrt(radius_squared));
    emitter.corners[1][3] = rectangle ? 1.0f : 0.0f;
    emitter.corners[2][3] = static_cast<float>(intensity);
    emitter.corners[3][3] = normal_cone_cos;
    emitter.merge[3] = quad.emission_level;
    emitter.material[0] = quad.material_flags;
    emitter.material[1] = colour;
    emitter.material[2] = quad.sprite_index;
    emitter.material[3] = quad.quad_index;
    emitters.push_back(emitter);
}

// A masked quad's glow, as append_masked_emitter takes it, from its texture's texels:
// none where they are not loaded, an empty block where nothing of it glows.
std::optional<SharedGlow> masked_glow(const NativeSectionProxySlot& slot, const SectionEmitterQuad& quad,
    const double (&uv)[4][2], const float u0, const float u1, const float v0, const float v1, const int cutoff) {
    const std::shared_ptr<const texture::TextureTexels> texels =
        slot.textures->texels(static_cast<std::uint32_t>(quad.sprite_index));
    if (!texels) {
        return std::nullopt;
    }
    if (texels->specular_frames.empty()) {
        return SharedGlow{};
    }
    // The specular map's own texels, at its own size; the albedo the hit
    // shader shows at each is read at the same UV, whatever its size.
    const texture::Rgba8Image& first_frame = texels->specular_frames.front();
    const int width = static_cast<int>(first_frame.width);
    const int height = static_cast<int>(first_frame.height);
    if (width <= 0 || height <= 0) {
        return SharedGlow{};
    }
    const TexelWindow window = texel_window(u0, u1, v0, v1, width, height);
    const int x0 = window.x0;
    const int y0 = window.y0;
    const int columns = window.x1 - window.x0;
    const int rows = window.y1 - window.y0;
    const texture::Rgba8Image& albedo = texels->albedo.width > 0 && texels->albedo.height > 0
        ? texels->albedo
        : missing_texture_image();

    // What each texel of the window gives off, zero where it does not glow,
    // and how much of it the quad shows: its part inside the quad's UVs.
    std::vector<LinearColour> glow(static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows));
    std::vector<double> coverage(glow.size(), 0.0);
    std::vector<char> glowing(glow.size(), 0);
    int glowing_texels = 0;
    for (int y = y0; y < window.y1; ++y) {
        for (int x = x0; x < window.x1; ++x) {
            const std::size_t at =
                static_cast<std::size_t>(y - y0) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(x - x0);
            // The texel's part inside the quad's UVs.
            const double tu0 = std::max(static_cast<double>(x) / width, static_cast<double>(u0));
            const double tu1 = std::min(static_cast<double>(x + 1) / width, static_cast<double>(u1));
            const double tv0 = std::max(static_cast<double>(y) / height, static_cast<double>(v0));
            const double tv1 = std::min(static_cast<double>(y + 1) / height, static_cast<double>(v1));
            if (!(tu1 > tu0 && tv1 > tv0)) {
                continue;
            }
            coverage[at] = (tu1 - tu0) * (tv1 - tv0) * width * height;
            // LabPBR: 0 to 254 emit 0% to 100%; 255 is no emission. Averaged
            // over the map's frames, as it plays.
            double emission = 0.0;
            for (const texture::Rgba8Image& frame : texels->specular_frames) {
                if (frame.width != first_frame.width || frame.height != first_frame.height) {
                    continue;
                }
                const std::uint8_t alpha =
                    frame.texels[(static_cast<std::size_t>(y) * frame.width + static_cast<std::size_t>(x)) * 4u + 3u];
                emission += alpha < 255u ? static_cast<double>(alpha) / 254.0 : 0.0;
            }
            emission /= static_cast<double>(texels->specular_frames.size());
            // The mean over the shown part of the specular texel of what the
            // hit shader shows of the albedo there, cut-out parts showing
            // nothing: the albedo texels it covers, whatever their size, each
            // by the area of it they cover.
            LinearColour colour{};
            {
                const double ax0 = tu0 * albedo.width;
                const double ax1 = tu1 * albedo.width;
                const double ay0 = tv0 * albedo.height;
                const double ay1 = tv1 * albedo.height;
                const double area = (ax1 - ax0) * (ay1 - ay0);
                const auto covered = [](const std::uint32_t i, const double lo, const double hi) {
                    return std::max(0.0, std::min(i + 1.0, hi) - std::max(static_cast<double>(i), lo));
                };
                bool shows = false;
                const std::uint32_t last_x = std::min(albedo.width, static_cast<std::uint32_t>(std::ceil(ax1)));
                const std::uint32_t last_y = std::min(albedo.height, static_cast<std::uint32_t>(std::ceil(ay1)));
                for (std::uint32_t ay = static_cast<std::uint32_t>(ay0); ay < last_y; ++ay) {
                    for (std::uint32_t ax = static_cast<std::uint32_t>(ax0); ax < last_x; ++ax) {
                        const double weight = covered(ay, ay0, ay1) * covered(ax, ax0, ax1) / area;
                        const std::optional<LinearColour> shown = shown_albedo(
                            albedo.texels.data() + (static_cast<std::size_t>(ay) * albedo.width + ax) * 4u,
                            cutoff);
                        if (weight > 0.0 && shown) {
                            shows = true;
                            for (std::size_t channel = 0; channel < 3; ++channel) {
                                colour[channel] += (*shown)[channel] * weight;
                            }
                        }
                    }
                }
                if (!shows) {
                    emission = 0.0;
                }
            }
            if (emission > 0.0) {
                glowing[at] = 1;
                ++glowing_texels;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    glow[at][channel] = colour[channel] * emission;
                }
            }
        }
    }
    if (glowing_texels == 0) {
        return SharedGlow{};
    }

    struct Rectangle {
        int x0, y0, x1, y1;  // in the window, x1 and y1 past the end
    };
    std::vector<Rectangle> rectangles;
    std::vector<char> taken(glowing.size(), 0);
    const auto free_glowing = [&](const int x, const int y) {
        const std::size_t at = static_cast<std::size_t>(y) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(x);
        return glowing[at] != 0 && taken[at] == 0;
    };
    for (int y = 0; y < rows && rectangles.size() <= kMaximumEmitterRectangles; ++y) {
        for (int x = 0; x < columns; ++x) {
            if (!free_glowing(x, y)) {
                continue;
            }
            int right = x + 1;
            while (right < columns && free_glowing(right, y)) {
                ++right;
            }
            int bottom = y + 1;
            while (bottom < rows) {
                bool row_glows = true;
                for (int column = x; column < right && row_glows; ++column) {
                    row_glows = free_glowing(column, bottom);
                }
                if (!row_glows) {
                    break;
                }
                ++bottom;
            }
            for (int row = y; row < bottom; ++row) {
                for (int column = x; column < right; ++column) {
                    taken[static_cast<std::size_t>(row) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(column)] = 1;
                }
            }
            rectangles.push_back(Rectangle{x, y, right, bottom});
        }
    }
    if (rectangles.size() > kMaximumEmitterRectangles) {
        Rectangle bounds{columns, rows, 0, 0};
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < columns; ++x) {
                if (glowing[static_cast<std::size_t>(y) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(x)] != 0) {
                    bounds = Rectangle{std::min(bounds.x0, x), std::min(bounds.y0, y),
                        std::max(bounds.x1, x + 1), std::max(bounds.y1, y + 1)};
                }
            }
        }
        rectangles.assign(1, bounds);
    }

    // Each rectangle's mean over the part of it the quad shows, and the
    // quad's over all it shows.
    std::vector<EmitterGlowRectangle> glowing_rectangles;
    LinearColour total{};
    double total_shown = 0.0;
    for (const double shown : coverage) {
        total_shown += shown;
    }
    for (const Rectangle& rectangle : rectangles) {
        LinearColour mean{};
        double shown = 0.0;
        for (int y = rectangle.y0; y < rectangle.y1; ++y) {
            for (int x = rectangle.x0; x < rectangle.x1; ++x) {
                const std::size_t at =
                    static_cast<std::size_t>(y) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(x);
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    mean[channel] += glow[at][channel] * coverage[at];
                }
                shown += coverage[at];
            }
        }
        if (!(shown > 0.0)) {
            continue;
        }
        for (std::size_t channel = 0; channel < 3; ++channel) {
            total[channel] += mean[channel];
            mean[channel] /= shown;
        }
        const double mean_luminance = luminance(mean);
        if (!(mean_luminance > 0.0)) {
            continue;
        }
        glowing_rectangles.push_back(EmitterGlowRectangle{
            static_cast<double>(x0 + rectangle.x0) / width, static_cast<double>(y0 + rectangle.y0) / height,
            static_cast<double>(x0 + rectangle.x1) / width, static_cast<double>(y0 + rectangle.y1) / height,
            packed_at_full_strength(mean) | (quad.emitter_group << 24),
            static_cast<float>(emitter_luminance(quad.emission_level) * mean_luminance)});
    }
    const std::vector<std::byte> block = emitter_cell_block(uv, glowing_rectangles);
    if (block.empty() || !(total_shown > 0.0)) {
        return SharedGlow{};
    }
    SharedGlow made;
    for (std::size_t channel = 0; channel < 3; ++channel) {
        made.mean[channel] = total[channel] / total_shown;
    }
    made.block = block;
    return made;
}

// The light of an emitter quad whose block glows only where its emission
// maps mark (kWorldRtFlagEmissionMasked): the quad, giving off the mean over
// all of it of what shaders/world_rt.rchit shows its texels give off, their
// linear colour times their LabPBR emission, the emission averaged over the
// map's animation frames; and its cells (scene/emitter_cells.h), which
// next-event estimation draws it by. They are cut from its glowing texels,
// merged into rectangles each giving off the mean over its texels: grown
// greedily, each as wide and then as tall as the glowing texels left allow,
// and past kMaximumEmitterRectangles one over the texels' bounding
// rectangle, its mean taken over all of them. The quads of a key share their
// cells. A quad without a usable specular map, or whose UVs span no area,
// gives no light here; bounces then find what it gives off
// (section_hit_blob.h).
void append_masked_emitter(
    std::vector<GpuSectionEmitter>& emitters,
    std::vector<std::byte>& cells,
    std::map<EmitterCellsKey, MaskedEmitterGlow>& glows,
    const NativeSectionProxySlot& slot,
    const SectionEmitterQuad& quad) {
    const std::size_t quad_index = static_cast<std::size_t>(quad.quad_index);
    const std::size_t material_base = quad_index * kWorldRtMaterialIntsPerQuad;
    double uv[4][2]{};
    float u0 = 0.0f;
    float u1 = 0.0f;
    float v0 = 0.0f;
    float v1 = 0.0f;
    if (quad.sprite_index < 0 || !slot.textures
        || material_base + kWorldRtMaterialIntsPerQuad > slot.materials.size()
        || !quad_uvs(slot, quad_index, uv, u0, u1, v0, v1)) {
        return;
    }
    const int cutoff = slot.materials[material_base + kWorldRtMaterialAlphaCutoff] & 255;
    const auto light = [&](const MaskedEmitterGlow& known) {
        const std::size_t before = emitters.size();
        if (known.cells >= 0) {
            append_emitter(emitters, quad, quad.corners, quad.area, quad.rectangle, quad.normal_cone_cos, known.mean);
        }
        if (emitters.size() > before) {
            emitters.back().merge[2] = known.cells;
        }
    };
    const EmitterCellsKey key{quad.sprite_index, cutoff, quad.emission_level, quad.emitter_group,
        {uv[0][0], uv[0][1], uv[1][0], uv[1][1], uv[2][0], uv[2][1], uv[3][0], uv[3][1]}};
    if (const auto found = glows.find(key); found != glows.end()) {
        light(found->second);
        return;
    }
    MaskedEmitterGlow& remembered = glows[key];
    const std::uint64_t store = slot.textures->id();
    std::shared_ptr<const SharedGlow> shared = shared_glows().find(store, key);
    if (shared == nullptr) {
        std::optional<SharedGlow> made = masked_glow(slot, quad, uv, u0, u1, v0, v1, cutoff);
        if (!made) {
            return;
        }
        const std::size_t bytes = made->block.size() + sizeof(SharedGlow) + sizeof(EmitterCellsKey);
        shared = std::make_shared<const SharedGlow>(std::move(*made));
        shared_glows().remember(store, key, shared, bytes);
    }
    if (shared->block.empty()) {
        return;
    }
    remembered.mean = shared->mean;
    remembered.cells = static_cast<std::int32_t>(cells.size());
    cells.insert(cells.end(), shared->block.begin(), shared->block.end());
    cells.resize(section_hit_blob_detail::aligned(cells.size()));
    light(remembered);
}

// pbrt-v4 DiffuseAreaLight::Bounds (src/pbrt/lights.cpp) for each light: its
// corners' bounds; its flux, pi times its intensity along its normal; its
// normals' cone; and a Lambertian emitter's spread, cos(pi/2).
std::vector<LightTreeBounds> emitter_light_bounds(const std::vector<GpuSectionEmitter>& emitters) {
    std::vector<LightTreeBounds> bounds(emitters.size());
    for (std::size_t i = 0; i < emitters.size(); ++i) {
        const GpuSectionEmitter& emitter = emitters[i];
        LightTreeBounds& light = bounds[i];
        for (int axis = 0; axis < 3; ++axis) {
            light.min[axis] = std::numeric_limits<float>::max();
            light.max[axis] = -std::numeric_limits<float>::max();
            for (int corner = 0; corner < 4; ++corner) {
                const float position = emitter.center_area[axis] + emitter.corners[corner][axis];
                light.min[axis] = std::min(light.min[axis], position);
                light.max[axis] = std::max(light.max[axis], position);
            }
            light.w[axis] = emitter.normal_power[axis];
        }
        light.phi = std::numbers::pi_v<float> * emitter.normal_power[3];
        light.cos_theta_o = emitter.corners[3][3];
        light.cos_theta_e = 0.0f;
    }
    return bounds;
}

// The section's lights as next-event estimation reads them, in manifest
// order, and the masked ones' cells. A section whose manifest does not match
// its quads has none, and a quad that cannot light is left out.
std::vector<GpuSectionEmitter> section_emitters(const NativeSectionProxySlot& slot, std::vector<std::byte>& cells) {
    std::vector<GpuSectionEmitter> emitters;
    const SectionEmitterManifest& manifest = slot.emitter_manifest;
    if (!manifest.built || manifest.source_quad_count != slot.quad_count) {
        return emitters;
    }
    emitters.reserve(manifest.quads.size());
    std::map<EmitterColourKey, LinearColour> colours;
    std::map<EmitterCellsKey, MaskedEmitterGlow> glows;
    for (const SectionEmitterQuad& quad : manifest.quads) {
        if (quad.emission_level <= 0
            || quad.area <= kMinimumEmitterArea
            || quad.quad_index < 0
            || quad.quad_index >= slot.quad_count) {
            continue;
        }
        if ((quad.material_flags & kWorldRtFlagEmissionMasked) != 0) {
            append_masked_emitter(emitters, cells, glows, slot, quad);
            continue;
        }
        append_emitter(
            emitters,
            quad,
            quad.corners,
            quad.area,
            quad.rectangle,
            quad.normal_cone_cos,
            emitter_colour(slot, quad, colours));
    }
    return emitters;
}

}  // namespace

SectionProxyResourcePayload build_section_proxy_resource_payload(
    const NativeSectionProxySlot& slot,
    const std::uint32_t micromap_max_level) {
    SectionProxyResourcePayload payload{};
    payload.triangle_vertices = triangulate_section_quad_vertices(
        slot.vertices,
        slot.quad_count,
        slot.section_x,
        slot.section_y,
        slot.section_z);
    payload.opacity = build_section_opacity_micromap(
        slot.materials, slot.uvs, slot.quad_count, slot.textures.get(), micromap_max_level);
    for (int q = 0; q < slot.quad_count && !payload.translucent; ++q) {
        const std::size_t base = static_cast<std::size_t>(q) * kWorldRtMaterialIntsPerQuad;
        payload.translucent = base + kWorldRtMaterialFlags < slot.materials.size()
            && (slot.materials[base + kWorldRtMaterialFlags] & kWorldRtFlagTranslucent) != 0;
    }
    payload.materials = gpu_materials_from_records(slot.materials, slot.quad_count);
    payload.uvs = gpu_uvs_from_records(slot.uvs, slot.quad_count);
    std::vector<std::byte> emitter_cells;
    std::vector<GpuSectionEmitter> emitters = section_emitters(slot, emitter_cells);
    const MergedEmitters merged = merge_emitters(emitters);
    for (std::size_t index = 0; index < merged.light_of.size(); ++index) {
        emitters[index].merge[1] = merged.light_of[index];
    }
    payload.hit_blob = pack_section_hit_blob(
        payload.triangle_vertices.size() * sizeof(float),
        payload.materials,
        payload.uvs,
        emitters,
        build_light_tree(emitter_light_bounds(emitters)),
        merged.lights,
        emitter_cells);
    if (slot.textures) {
        payload.hit_blob.layout.texture_records = slot.textures->records_address();
        payload.hit_blob.layout.texture_animations = slot.textures->animations_address();
    }
    return payload;
}

PreparedSectionProxyResourceCommit prepare_section_proxy_resource_commit(
    const NativeSectionProxySlot& slot,
    const SectionProxyBuiltResources& resources,
    const std::uint64_t generation,
    const std::uint64_t access_generation) {
    if (resident_section_blas_has_physical_handles(slot.blas)
        || slot.blas.built
        || slot.hit_data.built) {
        throw std::logic_error("section-proxy-resource-owner-already-populated");
    }
    if (generation > std::numeric_limits<std::uint64_t>::max() - 2u
        || access_generation > std::numeric_limits<std::uint64_t>::max() - 2u) {
        throw std::overflow_error("section-proxy-resource-generation-overflow");
    }

    const std::uint64_t blas_generation = generation + 1u;
    const std::uint64_t hit_data_generation = generation + 2u;
    const std::uint64_t blas_access_generation = access_generation + 1u;
    const std::uint64_t hit_data_access_generation = access_generation + 2u;

    ResidentSectionBlasSlot next_blas{};
    next_blas.built = true;
    next_blas.generation = blas_generation;
    next_blas.last_use_generation = blas_access_generation;
    next_blas.dimension = slot.dimension;
    next_blas.section_key = slot.section_key;
    next_blas.payload_hash = slot.blas_hash.empty() ? slot.proxy_hash : slot.blas_hash;
    next_blas.handle = resources.blas.handle;
    next_blas.storage_buffer = resources.blas.storage_buffer;
    next_blas.storage_memory = resources.blas.storage_memory;
    next_blas.storage_size = resources.blas.storage_size;
    next_blas.address = resources.blas.address;
    next_blas.vertex_buffer = resources.blas.vertex_buffer;
    next_blas.vertex_memory = resources.blas.vertex_memory;
    next_blas.vertex_size = resources.blas.vertex_size;
    next_blas.hit_blob_address = resources.blas.hit_blob_address;
    next_blas.hit_blob = resources.blas.hit_blob;
    next_blas.micromap = resources.blas.micromap;
    next_blas.micromap_buffer = resources.blas.micromap_buffer;
    next_blas.micromap_memory = resources.blas.micromap_memory;
    next_blas.micromap_size = resources.blas.micromap_size;
    next_blas.micromap_allocation_size = resources.blas.micromap_allocation_size;
    next_blas.opacity = resources.blas.opacity;
    next_blas.build_gpu_micros = resources.blas.build_gpu_micros;
    next_blas.upload_gpu_micros = resources.blas.upload_gpu_micros;
    next_blas.scratch_bytes = resources.blas.scratch_bytes;
    next_blas.triangle_count = resources.blas.triangle_count;
    next_blas.storage_allocation_size =
        resources.blas.storage_allocation_size;
    next_blas.vertex_allocation_size =
        resources.blas.vertex_allocation_size;
    publish_resident_section_blas_generation(
        next_blas,
        slot.palette_resource_generation);

    ResidentSectionHitDataSlot next_hit_data{};
    next_hit_data.built = true;
    next_hit_data.generation = hit_data_generation;
    next_hit_data.last_use_generation = hit_data_access_generation;
    next_hit_data.dimension = slot.dimension;
    next_hit_data.section_key = slot.section_key;
    next_hit_data.payload_hash = slot.proxy_hash;
    next_hit_data.material_buffer = resources.hit_data.material_buffer;
    next_hit_data.material_memory = resources.hit_data.material_memory;
    next_hit_data.material_size = resources.hit_data.material_size;
    next_hit_data.uv_buffer = resources.hit_data.uv_buffer;
    next_hit_data.uv_memory = resources.hit_data.uv_memory;
    next_hit_data.uv_size = resources.hit_data.uv_size;
    next_hit_data.upload_gpu_micros = resources.hit_data.upload_gpu_micros;
    next_hit_data.material_count = resources.hit_data.material_count;
    next_hit_data.uv_count = resources.hit_data.uv_count;

    return PreparedSectionProxyResourceCommit{
        std::move(next_blas),
        std::move(next_hit_data),
        hit_data_generation,
        hit_data_access_generation};
}

void commit_prepared_section_proxy_resources(
    NativeSectionProxySlot& slot,
    PreparedSectionProxyResourceCommit prepared,
    std::uint64_t& generation,
    std::uint64_t& access_generation) noexcept {
    static_assert(std::is_nothrow_move_assignable_v<ResidentSectionBlasSlot>);
    static_assert(std::is_nothrow_move_assignable_v<ResidentSectionHitDataSlot>);
    slot.blas = std::move(prepared.blas);
    slot.hit_data = std::move(prepared.hit_data);
    generation = prepared.next_generation;
    access_generation = prepared.next_access_generation;
}

void commit_section_proxy_resources(
    NativeSectionProxySlot& slot,
    const SectionProxyBuiltResources& resources,
    std::uint64_t& generation,
    std::uint64_t& access_generation) {
    commit_prepared_section_proxy_resources(
        slot,
        prepare_section_proxy_resource_commit(
            slot,
            resources,
            generation,
            access_generation),
        generation,
        access_generation);
}

}  // namespace renderer::scene
