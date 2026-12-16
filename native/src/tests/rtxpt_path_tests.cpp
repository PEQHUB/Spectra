// RTXPT's reference path tracer over the Minecraft bridge (GOAL.md, "Order"
// step 3), offline. The bridge's library (native/shaders/rtxpt), compiled as
// the game compiles it and once more without next-event estimation
// (PT_NEE_ENABLED=0), traces scenes the renderer's own packers build
// (scene/section_hit_blob.h, the texture store's records) through NVRHI on a
// Vulkan device of the test's own, and accumulates as reference mode does.
// Next-event estimation draws the sky's lights as NEE-AT cuts them from its
// cube, and the emitters as two triangles each of their quads (src/rtxpt,
// shaders/rtxpt/minecraft_emitters.hlsl), baked again before every sample
// from the last one's feedback. Every scene is lit by a sky of two halves, A
// above the horizon and B below, and seen by a camera so narrow that all its
// pixels look one way. The mean of its image after kSamplesPerPixel samples
// of every pixel is held against the analytic answer, with next-event
// estimation and without, which changes only the noise:
// - a ray that meets nothing sees the sky, a mirror reflects it, and a
//   cut-out's clear texels let it through: exactly;
// - a white face reflects its directional albedo of the sky above, the
//   integral of RTXPT's lobes worked out here;
// - water and glass split the sky by the Fresnel equations, a slab with its
//   inner reflections summed; under water the light is absorbed on its way
//   to the camera, and past the critical angle all of it reflects;
// - an emitter shines its level's luminance through the pre-exposure from
//   its front, within RTXPT's packing of emission, and nothing from its
//   back;
// - a white face under a square of emitters reflects the integral of
//   RTXPT's lobes over the square, seen from near, where NEE-AT draws the
//   square's triangles one by one, and from far, where it draws them as a
//   cluster;
// - and no sample is non-finite.
// Three of the rows are traced again through the game's own frame
// (rtxpt/rtxpt_frame.h) as the renderer drives it: its pipeline over the
// texture store's set (texture/texture_heap.h), its bake before every frame,
// the running mean of its frames, and the sky cube it makes from the camera
// history for the next frame. That history's sky is the scene's sky above,
// everywhere: these rows' paths meet the sky only above the horizon. Six
// go through the frame's real-time passes, which build the denoising layers
// and fill them, a path a frame from three of every four pixels, weighed by
// 4/3 as RTXPT weighs it: the mean of the radiance they hand DLSS-RR, the
// build's stable light and the fill's noise summed, meets the
// same answers past a mirror, off a white face in air and under water,
// through a stained slab, whose faces split the path into layers, and from
// an emitter's front, which the build alone may count; and the answer off a
// white face over a ring of white faces, where the paths end at their first
// diffuse bounce, and the light the ring reflects reaches the face only out
// of SHaRC's radiance cache, which its training fills between the build and
// the fill. Their guides for
// DLSS-RR meet theirs pixel by pixel: a white face's normal, roughness,
// albedos and depth, the motion of the face and of the sky as the camera
// moves, and of a face's image in a mirror, and in a glossy metal and in
// water, whose reflections move apart from them; and the mark of an
// emitting surface the exposure meter reads, on an emitter's front alone.
// A section run through Ultra's relief surface (rtxpt/relief_surface.h) as the
// renderer runs it, its relief faces' blocks carved into geometry of their own
// beside a white face that is left, meets guides of its own: the relief face's
// depth and motion at its recessed point, found on the carving with the flat
// face's own triangles inactive and the march not made again over them, its
// texture's texel there and the face's normal, the edge between two carved
// blocks closed, and the white face intact.
// RTXPT's smooth dielectrics carry radiance across a surface without the n^2
// of the radiance theorem (BxDF.hlsli, delta transmission): the path tracer
// transports basic radiance L / n^2, which is radiance in air, as a sensor
// behind a flat port in air sees it (a diver's mask). The answers are in
// that radiance.

#include "rtxpt_optics.h"
#include "rtxpt_test_device.h"
#include "test_support.h"

#include "device/gpu_allocator.h"
#include "device/gpu_runtime.h"
#include "frame/world_rt_entities.h"
#include "frame/world_rt_frame_constants.h"
#include "frame/world_rt_particles.h"
#include "frame/world_rt_scene_selection.h"
#include "frame/world_rt_tlas.h"
#include "material/black_body_emitters.h"
#include "rtxpt/env_map_importance.h"
#include "rtxpt/lights_baker.h"
#include "rtxpt/relief_surface.h"
#include "rtxpt/rtxpt_frame.h"
#include "rtxpt_spv.hpp"
#include "scene/gpu_hit_data.h"
#include "scene/emitter_cells.h"
#include "scene/emitter_merge.h"
#include "scene/section_hit_blob.h"
#include "scene/section_store.h"
#include "scene/terrain_section_limits.h"
#include "scene/world_rt_material_layout.h"
#include "texture/texture_heap.h"
#include "texture/texture_mips.h"
#include "texture/texture_store.h"

#include <nvrhi/nvrhi.h>

// RTXPT's constants as its sample fills them (Rtxpt/Sample.cpp): its shared
// headers are written in Donut's math types.
#include <donut/core/math/math.h>
#include "SampleConstantBuffer.h"
#include "minecraft_constants.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace dm = donut::math;
namespace scene = renderer::scene;
namespace texture = renderer::texture;
using renderer::tests::fresnel_dielectric;
using renderer::tests::require;

constexpr double kPi = 3.14159265358979323846;

constexpr std::uint32_t kImageSize = 64;
constexpr std::uint32_t kSamplesPerPixel = 256;
constexpr std::uint32_t kPixels = kImageSize * kImageSize;
// The camera's vertical field of view: its pixels' rays are within 1e-4 rad
// of one another.
constexpr float kFieldOfView = 1.0e-4f;
// RTXPT's sample's bounce limits (SampleUI.h). What they cut off here is a
// slab's inner reflections past the 18th, R^18 < 1e-18 of the light.
constexpr std::uint32_t kBounces = 20;
constexpr std::uint32_t kDiffuseBounces = 2;

// The sky's halves, exact in the path state's fp16 (PathState::SetL).
const dm::double3 kAbove(0.75, 0.5, 0.25);
const dm::double3 kBelow(0.125, 0.25, 0.5);
const dm::double3 kBlack(0.0, 0.0, 0.0);

// The clouds over the rows under them (shaders/rtxpt/minecraft_clouds.hlsli),
// as the sky's map holds them every way: their own light (cd/m^2) and what
// they let through of the sky past them; the sky under them, both exact in
// fp16.
constexpr double kCloudLight = 0.25;
constexpr double kCloudThrough = 0.5;
dm::double3 under_clouds(const dm::double3 sky) {
    return dm::double3(kCloudLight, kCloudLight, kCloudLight) + sky * kCloudThrough;
}

// --- Analytic answers -----------------------------------------------------------

double srgb_to_linear(double srgb) {
    return srgb <= 0.04045 ? srgb / 12.92 : std::pow((srgb + 0.055) / 1.055, 2.4);
}

double linear_to_srgb(double linear) {
    return linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
}

// A colour as StandardBSDFData keeps it: sRGB in 8 bits (Pack_SRGB8_A8).
double bsdf_colour(double linear) {
    return srgb_to_linear(std::floor(linear_to_srgb(std::clamp(linear, 0.0, 1.0)) * 255.0 + 0.5) / 255.0);
}

// The nearest fp16 value, as ShadingData packs indices of refraction.
double fp16(double value) {
    int exponent = 0;
    const double mantissa = std::frexp(value, &exponent);
    return std::ldexp(std::nearbyint(std::ldexp(mantissa, 11)), exponent - 11);
}

double schlick(double f0, double f90, double cosine) {
    return f0 + (f90 - f0) * std::pow(std::max(1.0 - cosine, 0.0), 5.0);
}

// DiffuseReflectionFrostbite's directional albedo at incidence cosine mu
// (BxDF.hlsli, v1.9.0): the integral over the hemisphere of
// albedo / pi * S(mu) S(cos_o) * energyFactor * cos_o, S the Schlick term
// from 1 to fd90, by the midpoint rule.
double frostbite_albedo(double roughness, double mu) {
    constexpr int n = 1024;
    const double sin_i = std::sqrt(std::max(1.0 - mu * mu, 0.0));
    const double energy_bias = 0.5 * roughness;
    const double energy_factor = 1.0 + (1.0 / 1.51 - 1.0) * roughness;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double theta = (i + 0.5) / n * (0.5 * kPi);
        const double sin_o = std::sin(theta);
        const double cos_o = std::cos(theta);
        for (int j = 0; j < n; ++j) {
            const double phi = (j + 0.5) / n * (2.0 * kPi);
            const dm::double3 wo(sin_o * std::cos(phi), sin_o * std::sin(phi), cos_o);
            const dm::double3 h = dm::normalize(wo + dm::double3(sin_i, 0.0, mu));
            const double wo_h = dm::dot(wo, h);
            const double fd90 = energy_bias + 2.0 * wo_h * wo_h * roughness;
            const double weight = schlick(1.0, fd90, mu) * schlick(1.0, fd90, cos_o) * energy_factor;
            sum += weight / kPi * cos_o * sin_o;
        }
    }
    return sum * (0.5 * kPi / n) * (2.0 * kPi / n);
}

double ggx_lambda(double alpha, double cosine) {
    const double tan_sq = std::max(1.0 - cosine * cosine, 0.0) / (cosine * cosine);
    return 0.5 * (-1.0 + std::sqrt(1.0 + alpha * alpha * tan_sq));
}

// SpecularReflectionMicrofacet's directional albedo (BxDF.hlsli, v1.9.0):
// GGX with Smith's height-correlated masking, Schlick's Fresnel and
// Turquin's multiple-scattering factor 1 + F0 Ems(alpha, mu). Over half
// vectors drawn as D(h) cos(h), on a grid in their sample space, the
// integral of eval = ms F D G / (4 mu) is the mean of ms F G (wi.h) /
// (mu cos h).
double specular_albedo(double alpha, double mu, double f0) {
    constexpr int n = 2048;
    const double sin_i = std::sqrt(std::max(1.0 - mu * mu, 0.0));
    const double alpha_sq = alpha * alpha;
    const double ems = 0.2 * alpha + ((0.32 * alpha + 1.94 * alpha_sq) - 0.2 * alpha) * mu;
    const double ms = 1.0 + f0 * ems;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double xi = (i + 0.5) / n;
        const double cos_h = 1.0 / std::sqrt(1.0 + alpha_sq * xi / (1.0 - xi));
        const double sin_h = std::sqrt(std::max(1.0 - cos_h * cos_h, 0.0));
        for (int j = 0; j < n; ++j) {
            const double phi = (j + 0.5) / n * (2.0 * kPi);
            const double wi_h = sin_i * sin_h * std::cos(phi) + mu * cos_h;
            const double wo_z = 2.0 * wi_h * cos_h - mu;
            if (wi_h <= 0.0 || wo_z < 1.0e-6) {
                continue;
            }
            const double masking = 1.0 / (1.0 + ggx_lambda(alpha, mu) + ggx_lambda(alpha, wo_z));
            sum += ms * schlick(f0, 1.0, wi_h) * masking * wi_h / (mu * cos_h);
        }
    }
    return sum / (double(n) * n);
}

// An opaque white texel's directional albedo at perceptual roughness r and
// LabPBR's F0 of 0.04, as the bridge gives it to StandardBSDF.
double white_albedo(double roughness, double mu) {
    const double r = std::floor(roughness * 255.0 + 0.5) / 255.0;
    return frostbite_albedo(r, mu) + specular_albedo(r * r, mu, bsdf_colour(0.04));
}

// The same texel's BSDF for light from l seen from v, unit vectors about
// its normal n: the integrands of frostbite_albedo and specular_albedo.
double white_bsdf(double roughness, dm::double3 n, dm::double3 l, dm::double3 v) {
    const double r = std::floor(roughness * 255.0 + 0.5) / 255.0;
    const double mu_l = dm::dot(n, l);
    const double mu_v = dm::dot(n, v);
    if (mu_l <= 0.0 || mu_v <= 0.0) {
        return 0.0;
    }
    const dm::double3 h = dm::normalize(l + v);
    const double l_h = dm::dot(l, h);
    const double cos_h = dm::dot(n, h);
    const double fd90 = 0.5 * r + 2.0 * l_h * l_h * r;
    const double energy_factor = 1.0 + (1.0 / 1.51 - 1.0) * r;
    const double diffuse = schlick(1.0, fd90, mu_v) * schlick(1.0, fd90, mu_l) * energy_factor / kPi;
    const double alpha = r * r;
    const double alpha_sq = alpha * alpha;
    const double f0 = bsdf_colour(0.04);
    const double ms = 1.0 + f0 * (0.2 * alpha + ((0.32 * alpha + 1.94 * alpha_sq) - 0.2 * alpha) * mu_v);
    const double d_denominator = cos_h * cos_h * (alpha_sq - 1.0) + 1.0;
    const double d = alpha_sq / (kPi * d_denominator * d_denominator);
    const double masking = 1.0 / (1.0 + ggx_lambda(alpha, mu_v) + ggx_lambda(alpha, mu_l));
    return diffuse + ms * schlick(f0, 1.0, l_h) * d * masking / (4.0 * mu_v * mu_l);
}

// What the white face at the origin, facing up, reflects at p toward v of a
// square of unit radiance and side 1 facing down 1 m above the origin: the
// integral over the square of f cos_l cos_e / d^2, by the midpoint rule.
double square_reflection(double roughness, dm::double3 p, dm::double3 v) {
    constexpr int n = 256;
    const dm::double3 up(0.0, 1.0, 0.0);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const dm::double3 q = dm::double3((i + 0.5) / n - 0.5, 1.0, (j + 0.5) / n - 0.5) - p;
            const double d_sq = dm::dot(q, q);
            sum += white_bsdf(roughness, up, q / std::sqrt(d_sq), v) * q.y * q.y / (d_sq * d_sq);
        }
    }
    return sum / (double(n) * n);
}

// The same as a camera at eye, looking at the origin along x, sees it: the
// mean over its image's footprint on the face, w = |eye| tan(fov / 2) to
// either side along z and w / cos along x, cos the view's from the
// vertical, by Gauss-Legendre's 3-point rule on each. From 400 m it is
// 7.3e-4 less than at the origin.
double square_reflection_seen(double roughness, dm::double3 eye) {
    const double distance = dm::length(eye);
    const double half_z = distance * std::tan(0.5 * double(kFieldOfView));
    const double half_x = half_z * distance / eye.y;
    const double nodes[3] = {-std::sqrt(0.6), 0.0, std::sqrt(0.6)};
    const double weights[3] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
    double mean = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const dm::double3 p(nodes[i] * half_x, 0.0, nodes[j] * half_z);
            mean += weights[i] * weights[j] * square_reflection(roughness, p, dm::normalize(eye - p));
        }
    }
    return mean;
}

// What the white face 1 m above a ring of white faces, facing down (the
// scene "face over a ring"), reflects seen head on of a sky of unit
// radiance all round: its directional albedo, less over the ring
// f cos (1 - A(mu)), what the ring keeps of the sky it hides, A its
// directional albedo toward the face, mu = 1 / r at both, parallel 1 m
// apart. A is within 3e-3 of flat over the ring's mu: through Chebyshev's 5
// nodes there, white_albedo at each in a thread of its own, it holds within
// 1e-6. The ring's squares by the midpoint rule, an edge's and a corner's,
// each 4 times.
double ring_reflection(double roughness) {
    constexpr int kNodes = 5;
    const double lo = 1.0 / std::sqrt(1.0 + 2.0 * 0.75 * 0.75);
    const double hi = 1.0 / std::sqrt(1.0 + 0.25 * 0.25);
    double nodes[kNodes];
    std::future<double> albedos[kNodes];
    for (int k = 0; k < kNodes; ++k) {
        nodes[k] = 0.5 * (lo + hi) + 0.5 * (hi - lo) * std::cos((2 * k + 1) * kPi / (2 * kNodes));
        albedos[k] = std::async(std::launch::async, white_albedo, roughness, nodes[k]);
    }
    const double head_on = white_albedo(roughness, 1.0);
    double values[kNodes];
    for (int k = 0; k < kNodes; ++k) {
        values[k] = albedos[k].get();
    }
    const auto albedo = [&](double mu) {
        double sum = 0.0;
        double weights = 0.0;
        for (int k = 0; k < kNodes; ++k) {
            if (mu == nodes[k]) {
                return values[k];
            }
            const double weight = (k % 2 == 0 ? 1.0 : -1.0) * std::sin((2 * k + 1) * kPi / (2 * kNodes)) / (mu - nodes[k]);
            sum += weight * values[k];
            weights += weight;
        }
        return sum / weights;
    };
    constexpr int n = 256;
    const dm::double3 face(0.0, 1.0, 0.0);
    const dm::double3 down(0.0, -1.0, 0.0);
    double hidden = 0.0;
    for (const dm::double2 centre : {dm::double2(0.5, 0.0), dm::double2(0.5, 0.5)}) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const dm::double3 q =
                    dm::double3(centre.x + ((i + 0.5) / n - 0.5) * 0.5, 0.0, centre.y + ((j + 0.5) / n - 0.5) * 0.5)
                    - face;
                const double r = dm::length(q);
                const double mu = 1.0 / r;
                hidden += white_bsdf(roughness, down, q / r, down) * mu * (1.0 - albedo(mu)) * mu / (r * r);
            }
        }
    }
    return head_on - hidden * 4.0 * 0.25 / (double(n) * n);
}

// --- Scenes ---------------------------------------------------------------------

// The texture store's slots the scenes' quads name.
enum Slot : std::int32_t {
    kWhite, kWhiteFace, kMirror, kGlossyMetal, kGlass, kStainedGlass, kCutout, kGlassBlock, kFlame, kQuadrantFlame,
    kRelief, kReliefStep, kRoughGlassBlock, kSlotCount
};

constexpr std::uint32_t kPageSize = 16;
// Page 0, sRGB colour: layer 0 white; layer 1 white at alpha 128, a glass
// pane's texel; layer 2 white, clear where u < 0.5, a cut-out; layer 3
// kStain at alpha 128, stained glass; layer 4 a vanilla glass block's face,
// which 26.x draws translucent (glass.json, force_translucent): clear
// texels in a frame a texel wide, opaque, of one of glass.png's frame
// colours; layer 5 red where u < 0.5 and green where u >= 0.5, for the
// relief row.
// Page 1, linear (LabPBR specular / normal maps): layer 0 smoothness 128 and F0 code
// 0, which reads 0.04; layer 1 smoothness 255 and F0 code 255, a metal of
// its albedo's F0; layer 2 the same metal at smoothness 240, rough enough
// at 15/255 not to be a mirror (BxDF.hlsli, kMinRoughness 0.04); layer 3
// RADSER2's own map of a texel that glows in full, as its torch_s.png
// marks the flame's (mod/src/main/resources/pbr); layer 4 the same where
// u >= 1/2 and v < 1/2 alone, the rest of it glowing not at all; layer 5
// flat LabPBR normal at full depth (alpha 0, 25 cm below the face).
// Page 2, linear with its mips: the relief bounds of page 1's layer 5
// (texture/texture_mips.h, build_relief_bounds), which Ultra's carving
// marches through, as the loader gives a pack's heights them.
constexpr std::uint32_t kColourPage = 0;
constexpr std::uint32_t kDataPage = 1;
constexpr std::uint32_t kBoundsPage = 2;
constexpr std::uint32_t kBoundsLevels = 5;
constexpr std::uint32_t kBoundsLayers = 2;
constexpr std::uint32_t kColourLayers = 6;
constexpr std::uint32_t kDataLayers = 7;
constexpr std::uint8_t kStain[3] = {255, 128, 64};
constexpr std::uint8_t kPaneAlpha = 128;
constexpr std::uint8_t kGlassFrame[3] = {208, 234, 233};

std::uint32_t page_layer(std::uint32_t page, std::uint32_t layer) {
    return page | (layer << 12u);
}

texture::GpuTextureRecord texture_record(std::uint32_t albedo, std::uint32_t specular, std::uint32_t flags) {
    texture::GpuTextureRecord record{};
    record.albedo.page_layer = albedo;
    record.specular.page_layer = specular;
    record.flags = flags;
    return record;
}

std::array<texture::GpuTextureRecord, kSlotCount> texture_records() {
    std::array<texture::GpuTextureRecord, kSlotCount> records{};
    records[kWhite] = texture_record(page_layer(kColourPage, 0), texture::kNoPageLayer, 0);
    records[kWhiteFace] = texture_record(page_layer(kColourPage, 0), page_layer(kDataPage, 0), 0);
    records[kMirror] = texture_record(page_layer(kColourPage, 0), page_layer(kDataPage, 1), 0);
    records[kGlossyMetal] = texture_record(page_layer(kColourPage, 0), page_layer(kDataPage, 2), 0);
    records[kGlass] = texture_record(page_layer(kColourPage, 1), texture::kNoPageLayer, texture::kTextureFlagTranslucent);
    records[kStainedGlass] =
        texture_record(page_layer(kColourPage, 3), texture::kNoPageLayer, texture::kTextureFlagTranslucent);
    records[kCutout] = texture_record(page_layer(kColourPage, 2), texture::kNoPageLayer, texture::kTextureFlagCutout);
    records[kGlassBlock] =
        texture_record(page_layer(kColourPage, 4), texture::kNoPageLayer, texture::kTextureFlagTranslucent);
    records[kRoughGlassBlock] =
        texture_record(page_layer(kColourPage, 4), page_layer(kDataPage, 0), texture::kTextureFlagTranslucent);
    records[kFlame] =
        texture_record(page_layer(kColourPage, 0), page_layer(kDataPage, 3), texture::kTextureFlagRadser2Specular);
    records[kQuadrantFlame] =
        texture_record(page_layer(kColourPage, 0), page_layer(kDataPage, 4), texture::kTextureFlagRadser2Specular);
    records[kRelief] = texture_record(page_layer(kColourPage, 5), texture::kNoPageLayer, 0);
    records[kRelief].normal.page_layer = page_layer(kDataPage, 5);
    records[kRelief].relief_depth = 255;
    records[kRelief].relief_bounds = page_layer(kBoundsPage, 0);
    records[kReliefStep] = texture_record(page_layer(kColourPage, 5), texture::kNoPageLayer, 0);
    records[kReliefStep].normal.page_layer = page_layer(kDataPage, 6);
    records[kReliefStep].relief_depth = 255;
    records[kReliefStep].relief_bounds = page_layer(kBoundsPage, 1);
    return records;
}

std::vector<std::uint8_t> colour_page_texels(std::uint32_t layer) {
    std::vector<std::uint8_t> texels(std::size_t(kPageSize) * kPageSize * 4, 255);
    for (std::uint32_t y = 0; y < kPageSize; ++y) {
        for (std::uint32_t x = 0; x < kPageSize; ++x) {
            std::uint8_t* texel = &texels[(std::size_t(y) * kPageSize + x) * 4];
            if (layer == 1) {
                texel[3] = kPaneAlpha;
            } else if (layer == 2 && x < kPageSize / 2) {
                texel[3] = 0;
            } else if (layer == 3) {
                std::copy(std::begin(kStain), std::end(kStain), texel);
                texel[3] = kPaneAlpha;
            } else if (layer == 4) {
                if (x == 0 || y == 0 || x == kPageSize - 1 || y == kPageSize - 1) {
                    std::copy(std::begin(kGlassFrame), std::end(kGlassFrame), texel);
                } else {
                    texel[3] = 0;
                }
            } else if (layer == 5) {
                texel[0] = x < kPageSize / 2 ? 255 : 0;
                texel[1] = x < kPageSize / 2 ? 0 : 255;
                texel[2] = 0;
                texel[3] = 255;
            }
        }
    }
    return texels;
}

std::vector<std::uint8_t> data_page_texels(std::uint32_t layer) {
    const std::uint8_t texel[kDataLayers][4] = {
        {128, 0, 0, 255}, {255, 255, 0, 255}, {240, 255, 0, 255}, {0, 10, 0, 254}, {0, 10, 0, 254},
        {128, 128, 255, 0}, {128, 128, 255, 0}};
    std::vector<std::uint8_t> texels(std::size_t(kPageSize) * kPageSize * 4);
    for (std::size_t i = 0; i < texels.size(); ++i) {
        texels[i] = texel[layer][i % 4];
    }
    if (layer == 4) {
        for (std::uint32_t y = 0; y < kPageSize; ++y) {
            for (std::uint32_t x = 0; x < kPageSize; ++x) {
                if (x < kPageSize / 2 || y >= kPageSize / 2) {
                    texels[(std::size_t(y) * kPageSize + x) * 4 + 3] = 255;
                }
            }
        }
    } else if (layer == 6) {
        // Per-texel vertical step: u < 0.5 recessed 25 cm (alpha 0), u >= 0.5 flush (alpha 255).
        for (std::uint32_t y = 0; y < kPageSize; ++y) {
            for (std::uint32_t x = kPageSize / 2; x < kPageSize; ++x) {
                texels[(std::size_t(y) * kPageSize + x) * 4 + 3] = 255;
            }
        }
    }
    return texels;
}

// The part of its UVs a masked emitter's texture glows over, (u0, v0, u1, v1):
// all of the flame's, a quadrant of the other's.
std::array<double, 4> glowing_uvs(const std::int32_t slot) {
    return slot == kQuadrantFlame ? std::array<double, 4>{0.5, 0.0, 1.0, 0.5} : std::array<double, 4>{0.0, 0.0, 1.0, 1.0};
}

scene::GpuMaterial material(Slot slot, std::int32_t flags, std::int32_t layer) {
    scene::GpuMaterial m;
    m.sprite_index = slot;
    m.flags = flags;
    m.layer = layer;
    // Opaque white: on an entity's row, vanilla's overlay at nothing.
    m.color = -1;
    return m;
}

// A square of side 2 half_size about `center`, its corners winding
// counter-clockwise seen from the side `normal` points to: a face's outside.
// Its texture's u runs along cross(normal, along_v), v against along_v.
struct Quad {
    dm::double3 center;
    dm::double3 normal;
    dm::double3 along_v;
    double half_size;
    scene::GpuMaterial material;
};

struct Scene {
    const char* name;
    std::vector<Quad> quads;
    dm::double3 above;
    dm::double3 below;
    // Its row: a section's at 0, or the frame's own of its entities or its
    // particles (scene::kEntityFrameCustomIndex, kParticleFrameCustomIndex),
    // whose quads were `motion` away the frame before.
    std::uint32_t row = 0;
    dm::double3 motion = dm::double3(0.0, 0.0, 0.0);
    // Its section run through Ultra's relief surface (rtxpt/relief_surface.h)
    // before it is traced: the blocks whose faces' textures have heights are
    // carved into geometry of their own, as the renderer does it.
    bool displaced = false;
    renderer::rtxpt::RtxptReliefFilter relief_filter = renderer::rtxpt::RtxptReliefFilter::automatic;
    int before_edit = -1;  // Replace this already carved scene before the first trace.
};

// What the renderer uploads for a section: the BLAS positions, three float3
// per triangle, its two triangles of a quad corners 0, 1, 2 and 0, 2, 3;
// then the hit blob, with a light of each emitting quad. The frame's own
// rows have each quad's record after the blob instead
// (frame/world_rt_entities.h, frame/world_rt_particles.h), `records_offset`
// from its materials.
struct PackedScene {
    std::vector<std::uint8_t> bytes;
    std::uint32_t vertex_count = 0;
    scene::SectionHitBlobLayout layout;
    std::uint32_t records_offset = 0;
};

// An emitting quad's light as the renderer makes it of a white quad
// (scene/section_proxy_resources.cpp, append_emitter), its corners in the
// order of its triangles: white, its texels' mean luminance the part of it
// that glows.
scene::GpuSectionEmitter quad_emitter(
    const Quad& quad, const dm::double3 (&corners)[4], std::int32_t index, const double glowing) {
    const double area = 4.0 * quad.half_size * quad.half_size;
    const double intensity = area * scene::emitter_luminance(quad.material.light_emission) * glowing;
    scene::GpuSectionEmitter emitter{};
    double radius = 0.0;
    for (int corner = 0; corner < 4; ++corner) {
        const dm::double3 offset = corners[corner] - quad.center;
        radius = std::max(radius, dm::length(offset));
        for (int axis = 0; axis < 3; ++axis) {
            emitter.corners[corner][axis] = float(offset[axis]);
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        emitter.center_area[axis] = float(quad.center[axis]);
        emitter.normal_power[axis] = float(quad.normal[axis]);
    }
    emitter.center_area[3] = float(area);
    emitter.normal_power[3] = float(intensity);
    emitter.corners[0][3] = float(radius);
    emitter.corners[1][3] = 1.0f;
    emitter.corners[2][3] = float(intensity);
    emitter.corners[3][3] = 1.0f;
    emitter.merge[3] = quad.material.light_emission;
    emitter.material[0] = quad.material.flags;
    emitter.material[1] = 0xFFFFFF;
    emitter.material[2] = quad.material.sprite_index;
    emitter.material[3] = index;
    return emitter;
}

PackedScene pack_scene(const Scene& s, std::uint64_t texture_records_address) {
    std::vector<float> positions;
    std::vector<scene::GpuMaterial> materials;
    std::vector<scene::GpuQuadUv> uvs;
    std::vector<scene::GpuSectionEmitter> emitters;
    std::vector<std::byte> emitter_cells;
    std::vector<dm::double3> first_corners;
    for (const Quad& quad : s.quads) {
        const dm::double3 u_axis = dm::cross(quad.normal, quad.along_v) * quad.half_size;
        const dm::double3 v_axis = quad.along_v * quad.half_size;
        const dm::double3 corners[4] = {
            quad.center - u_axis - v_axis,
            quad.center - u_axis + v_axis,
            quad.center + u_axis + v_axis,
            quad.center + u_axis - v_axis,
        };
        first_corners.push_back(corners[0]);
        for (const int corner : {0, 1, 2, 0, 2, 3}) {
            positions.push_back(float(corners[corner].x));
            positions.push_back(float(corners[corner].y));
            positions.push_back(float(corners[corner].z));
        }
        const double corner_uvs[4][2] = {{0.0, 1.0}, {0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}};
        if ((quad.material.flags & scene::kWorldRtFlagLight) != 0 && quad.material.light_emission > 0) {
            // A masked emitter's cells as the renderer cuts them, white at
            // its level.
            const bool masked = (quad.material.flags & scene::kWorldRtFlagEmissionMasked) != 0;
            const std::array<double, 4> glow = masked ? glowing_uvs(quad.material.sprite_index)
                                                      : std::array<double, 4>{0.0, 0.0, 1.0, 1.0};
            emitters.push_back(quad_emitter(quad, corners, static_cast<std::int32_t>(materials.size()),
                (glow[2] - glow[0]) * (glow[3] - glow[1])));
            if (masked) {
                const scene::EmitterGlowRectangle rectangle{glow[0], glow[1], glow[2], glow[3], 0xFFFFFF,
                    scene::emitter_luminance(quad.material.light_emission)};
                const std::vector<std::byte> block =
                    scene::emitter_cell_block(corner_uvs, std::span<const scene::EmitterGlowRectangle>(&rectangle, 1));
                emitters.back().merge[2] = static_cast<std::int32_t>(emitter_cells.size());
                emitter_cells.insert(emitter_cells.end(), block.begin(), block.end());
                emitter_cells.resize((emitter_cells.size() + 15) / 16 * 16);
            }
        }
        materials.push_back(quad.material);
        uvs.push_back(scene::GpuQuadUv{{float(corner_uvs[0][0]), float(corner_uvs[0][1]), float(corner_uvs[1][0]),
            float(corner_uvs[1][1]), float(corner_uvs[2][0]), float(corner_uvs[2][1]), float(corner_uvs[3][0]),
            float(corner_uvs[3][1])}});
    }
    const std::size_t position_bytes = positions.size() * sizeof(float);
    // As the mesher packs a section (scene/section_proxy_resources.cpp):
    // with its emitters merged, where whole faces merge.
    const scene::MergedEmitters merged = scene::merge_emitters(emitters);
    for (std::size_t index = 0; index < merged.light_of.size(); ++index) {
        emitters[index].merge[1] = merged.light_of[index];
    }
    scene::SectionHitBlob blob =
        scene::pack_section_hit_blob(position_bytes, materials, uvs, emitters, {}, merged.lights, emitter_cells);
    blob.layout.texture_records = texture_records_address;

    PackedScene packed;
    packed.vertex_count = static_cast<std::uint32_t>(positions.size() / 3);
    packed.layout = blob.layout;
    packed.bytes.resize(blob.layout.positions_offset + blob.bytes.size());
    std::memcpy(packed.bytes.data(), positions.data(), position_bytes);
    std::memcpy(packed.bytes.data() + blob.layout.positions_offset, blob.bytes.data(), blob.bytes.size());
    if (s.row != 0) {
        // Each quad moved without turning: its motion the same all over it.
        const bool entity = s.row == scene::kEntityFrameCustomIndex;
        const std::size_t record_size = entity ? sizeof(renderer::frame::WorldRtEntityQuadGpuData)
                                               : sizeof(renderer::frame::WorldRtParticleQuadGpuData);
        const std::size_t records = (packed.bytes.size() + 15) / 16 * 16;
        packed.records_offset =
            static_cast<std::uint32_t>(records - blob.layout.positions_offset - blob.layout.materials_offset);
        packed.bytes.resize(records + s.quads.size() * record_size);
        for (std::size_t index = 0; index < s.quads.size(); ++index) {
            std::uint8_t* const to = packed.bytes.data() + records + index * record_size;
            if (entity) {
                renderer::frame::WorldRtEntityQuadGpuData record{};
                for (int axis = 0; axis < 3; ++axis) {
                    record.corner[axis] = float(first_corners[index][axis]);
                }
                record.motion_x[3] = float(s.motion.x);
                record.motion_y[3] = float(s.motion.y);
                record.motion_z[3] = float(s.motion.z);
                std::memcpy(to, &record, sizeof(record));
            } else {
                renderer::frame::WorldRtParticleQuadGpuData record{};
                const dm::double3 motion =
                    s.quads[index].material.fluid_kind != 0 ? dm::double3(0.0, 0.0, 0.0) : s.motion;
                for (int axis = 0; axis < 3; ++axis) {
                    record.centre_sky[axis] = float(s.quads[index].center[axis]);
                    record.motion_block[axis] = float(motion[axis]);
                }
                record.centre_sky[3] = 15.0f;
                std::memcpy(to, &record, sizeof(record));
            }
        }
    }
    return packed;
}

// One measurement: a camera in a scene, and what its image should hold.
struct Row {
    const char* name;
    int scene;
    dm::double3 eye;
    dm::double3 direction;
    dm::double3 expected;
    // Allowed besides 4 sigma, per channel and of the answer.
    double tolerance;
    std::uint32_t camera_medium = MINECRAFT_MATERIAL_OPAQUE;
    dm::double3 water_absorption = dm::double3(0.0, 0.0, 0.0);
    double pre_exposure = 1.0;
    // The path's bounces (PathTracerConstants::bounceCount).
    std::uint32_t bounces = kBounces;
    // The light clusters NEE-AT draws as one in the row's last bake, or -1
    // where the row leaves them be.
    std::int32_t active_clusters = -1;
    // The path's diffuse bounces (PathTracerConstants::diffuseBounceCount).
    std::uint32_t diffuse_bounces = kDiffuseBounces;
    // The real-time frames traced before those measured, over which SHaRC's
    // cache fills, and the exposure they are shown at where it is not the
    // row's (0).
    std::uint32_t warmup = 0;
    double warmup_exposure = 0.0;
    // The camera's flashlight, none at 0: its white intensity (cd) at the
    // eye, along flashlight_axis, its beam flashlight_degrees wide, as the
    // frame makes it (frame/world_rt_frame_constants.cpp): full within 0.8
    // of that, faded smoothly to nothing at its edge.
    double flashlight = 0.0;
    dm::double3 flashlight_axis = dm::double3(0.0, -1.0, 0.0);
    double flashlight_degrees = 40.0;
    // What the lightmap never goes below on a white surface, as the frame gives it.
    dm::double3 ambient_light = dm::double3(0.0, 0.0, 0.0);
    // Minecraft's fog (MinecraftConstants::fogColour, fogDistances).
    dm::float4 fog_colour = dm::float4(0.0f, 0.0f, 0.0f, 0.0f);
    dm::float4 fog_distances = dm::float4(0.0f, 0.0f, 0.0f, 0.0f);
    // How far from the camera a row's merged emitters stand in for its own
    // (rtxpt/lights_baker.h), the game's by default.
    double merged_light_distance = 64.0;
    // The LabPBR maps the packs carry (MinecraftConstants::materialFeatures):
    // both, or none as vanilla's packs and RADSER2's own carry
    // (renderer_runtime.cpp, pack_material_features).
    std::uint32_t material_features = MINECRAFT_FEATURE_NORMAL_MAPS | MINECRAFT_FEATURE_SPECULAR_MAPS;
    // Under the clouds (kCloudLight, kCloudThrough), which no body lights.
    bool clouds = false;
    // Inside a boat's water mask (MinecraftConstants::waterMasks): a box 3 m
    // tall about the water's surface at 0, wider than any scene.
    bool water_mask = false;
};

// Where every sample is the answer: fp32's rounding in the running mean.
constexpr double kExact = 1.0e-5;
// Where the samples vary: the path state holds each in fp16
// (PathState::SetThp, SetL), whose rounding need not average out; 8e-5 of
// the answer at most, measured at 1024 samples per pixel.
constexpr double kSampled = 2.0e-4;
// Where a throughput holds a value fp16 cannot (a stain's square root
// through each face): two fp16 steps.
constexpr double kRounded = 1.0e-3;
// Where next-event estimation takes a triangle light's radiance, which
// RTXPT keeps in 16 bits of its log2 over [2^-8, 2^40], rounded up
// (PolymorphicLight.hlsli, PackColor): up to 2^(48 / 65534) - 1 = 5.1e-4 of
// it more, besides kSampled.
constexpr double kNeePacked = 7.1e-4;
// Where light comes out of SHaRC's cache, which the pixels share. A voxel a
// face's edge cuts small meets few of the training's paths, and a path of
// the fill's that meets it empty ends with nothing: over four windows of
// 256 frames the ring's row read 3.0e-4 of its answer dark. Their spread,
// 3.9e-4, is near the pixels' 3.4e-4: the shared cache adds little noise.
constexpr double kCached = 1.0e-3;

// --- The path tracer ------------------------------------------------------------

template <typename T>
T zeroed() {
    T value;
    std::memset(&value, 0, sizeof(T));
    return value;
}

dm::float3 to_float(dm::double3 v) {
    return dm::float3(float(v.x), float(v.y), float(v.z));
}

dm::double3 camera_up(dm::double3 direction) {
    return std::abs(direction.y) > 0.9 ? dm::double3(0.0, 0.0, 1.0) : dm::double3(0.0, 1.0, 0.0);
}

SampleConstants sample_constants(const Row& row) {
    SampleConstants constants = zeroed<SampleConstants>();
    const dm::double3 direction = dm::normalize(row.direction);
    const dm::double3 up = camera_up(direction);
    PathTracerConstants& pt = constants.ptConsts;
    pt.imageWidth = kImageSize;
    pt.imageHeight = kImageSize;
    pt.bounceCount = row.bounces;
    pt.diffuseBounceCount = row.diffuse_bounces;
    pt.invSubSampleCount = 1.0f;
    pt.preExposedGrayLuminance = 1.0f;
    pt.camera = BridgeCamera(kImageSize, kImageSize, 1.0f, to_float(row.eye), to_float(direction), to_float(up),
        kFieldOfView, 0.0f, 1.0e6f, 1.0f, 0.0f, dm::float2(0.0f, 0.0f));
    pt.prevCamera = pt.camera;
    constants.envMapSceneParams.Transform = dm::float3x4::identity();
    constants.envMapSceneParams.InvTransform = dm::float3x4::identity();
    constants.envMapSceneParams.ColorMultiplier = dm::float3(1.0f, 1.0f, 1.0f);
    constants.envMapSceneParams.Enabled = 1.0f;
    constants.debug.pickX = -1;
    constants.debug.pickY = -1;
    constants.debug.imageWidth = int(kImageSize);
    constants.debug.imageHeight = int(kImageSize);
    return constants;
}

MinecraftConstants minecraft_constants(const Row& row, std::uint32_t accumulated) {
    MinecraftConstants constants = zeroed<MinecraftConstants>();
    constants.emitterGroups[0].w = 1.0f;
    constants.waterAbsorption = dm::float4(to_float(row.water_absorption), 0.0f);
    constants.materialFeatures = row.material_features;
    constants.accumulatedSamples = accumulated;
    constants.cameraMedium = row.camera_medium;
    constants.preExposure = float(row.pre_exposure);
    constants.ambientLight = dm::float4(to_float(row.ambient_light * row.pre_exposure), 0.0f);
    constants.fogColour = row.fog_colour;
    constants.fogDistances = row.fog_distances;
    constants.textureLodScale = 1.0f;
    constants.fillScaleX = 1;
    constants.fillScaleY = 1;
    constants.fillRateNum = 1;
    constants.lowDiscrepancyBounces = 1;
    // A row under clouds: the cloud images trace() binds, the layer far
    // above the scenes; no body lights them.
    constants.cloudBody = dm::float4(0.0f, 1.0f, 0.0f, 2.0f);
    if (row.clouds) {
        constants.cloudShadow = dm::float4(0.0f, 12800.0f, 0.0f, 1.0f);
        constants.cloudFarShadow = dm::float4(0.0f, 131072.0f, 0.0f, 0.0f);
        constants.cloudLayer = dm::float4(1000.0f, 2000.0f, 9000.0f, 0.0f);
    }
    // The box from (-2000, -2, -2000), its edges 4000 m, 3 m and 4000 m
    // along x, y and z, each over its squared length with the corner's
    // coordinate along it.
    if (row.water_mask) {
        constants.waterMaskCount = dm::uint4(1u, 0u, 0u, 0u);
        constants.waterMaskBounds[0] = dm::float4(-2000.0f, -2.0f, -2000.0f, 0.0f);
        constants.waterMaskBounds[1] = dm::float4(2000.0f, 1.0f, 2000.0f, 0.0f);
        constants.waterMasks[0] = dm::float4(1.0f / 4000.0f, 0.0f, 0.0f, -2000.0f);
        constants.waterMasks[1] = dm::float4(0.0f, 1.0f / 3.0f, 0.0f, -2.0f);
        constants.waterMasks[2] = dm::float4(0.0f, 0.0f, 1.0f / 4000.0f, -2000.0f);
    }
    return constants;
}

void copy3(float (&to)[3], dm::double3 from) {
    to[0] = float(from.x);
    to[1] = float(from.y);
    to[2] = float(from.z);
}

// NEE-AT's bake before a sample: the row's camera, still, whose feedback
// starts over with the row, and the scene's emitters.
renderer::rtxpt::LightsBakeSettings bake_settings(
    const Row& row, std::uint32_t sample, std::span<const renderer::rtxpt::EmitterRow> emitter_rows) {
    renderer::rtxpt::LightsBakeSettings settings;
    const dm::double3 direction = dm::normalize(row.direction);
    copy3(settings.camera_position, row.eye);
    copy3(settings.camera_direction, direction);
    copy3(settings.camera_up, camera_up(direction));
    settings.vertical_fov_radians = kFieldOfView;
    settings.viewport[0] = settings.previous_viewport[0] = kImageSize;
    settings.viewport[1] = settings.previous_viewport[1] = kImageSize;
    settings.reset_feedback = sample == 0;
    settings.environment = true;
    settings.emitter_rows = emitter_rows;
    settings.frame_index = sample;
    return settings;
}

// A side face of the sky's cube holds A in its upper row and B in its lower;
// +Y is A and -Y is B. Faces in Vulkan's order: +X, -X, +Y, -Y, +Z, -Z.
std::vector<float> sky_face(int face, dm::double3 above, dm::double3 below) {
    std::vector<float> texels;
    for (int y = 0; y < 2; ++y) {
        const dm::double3 colour = face == 2 ? above : face == 3 ? below : y == 0 ? above : below;
        for (int x = 0; x < 2; ++x) {
            texels.insert(texels.end(), {float(colour.x), float(colour.y), float(colour.z), 1.0f});
        }
    }
    return texels;
}

struct Measured {
    dm::double3 mean = dm::double3(0.0, 0.0, 0.0);
    dm::double3 sigma = dm::double3(0.0, 0.0, 0.0);
    std::uint32_t non_finite = 0;
    // NEE-AT's, in the row's last bake.
    std::uint32_t active_clusters = 0;
    double seconds = 0.0;
};

// The guides the game's frame hands DLSS-RR in real time
// (rtxpt/rtxpt_frame.h), after a frame from previous_eye and one from eye,
// both looking along direction, fov wide: every pixel's depth along the
// camera's forward axis, its motion in pixels (current + motion = previous)
// and its reflections' motion, and where it sees a surface, the surface's
// normal, roughness and albedos. Where the reflections' motion comes of
// the paths the fill samples, only its mean over the image has an answer.
// Every pixel's diffuse albedo has alpha 1 where it sees an emitting
// surface, else 0 (shaders/world_rt_exposure_meter.comp).
struct GuideRow {
    const char* name;
    int scene;
    dm::double3 previous_eye;
    dm::double3 eye;
    dm::double3 direction;
    double fov;
    double depth;
    dm::double2 motion;
    dm::double2 specular_motion;
    bool surface = false;
    dm::double3 normal = dm::double3(0.0, 0.0, 0.0);
    double roughness = 0.0;
    dm::double3 diffuse = dm::double3(0.0, 0.0, 0.0);
    dm::double3 specular = dm::double3(0.0, 0.0, 0.0);
    bool reflections_sampled = false;
    bool emits = false;
    // A frame between the two, from here, recorded and never submitted, as
    // the game drops a frame whose record failed.
    std::optional<dm::double3> dropped_eye;
    // When true, the face is tilted against the view, so depth and motion vary
    // linearly across the 64 pixels and their image means are checked against
    // the centre ray's values (and diffuse albedo at every pixel).
    bool tilted = false;
};

// What they held: the depth's, the motions' and the specular albedo's
// means, and each guide's largest deviation from its answer.
struct GuidesMeasured {
    double depth = 0.0;
    dm::double2 motion = dm::double2(0.0, 0.0);
    dm::double2 specular_motion = dm::double2(0.0, 0.0);
    dm::double3 specular = dm::double3(0.0, 0.0, 0.0);
    double depth_error = 0.0;
    double motion_error = 0.0;
    double specular_motion_error = 0.0;
    double normal_error = 0.0;
    double roughness_error = 0.0;
    double diffuse_error = 0.0;
    double specular_error = 0.0;
    double emission_error = 0.0;
};

// Where the frame's camera at eye looking along direction (trace_game_frames:
// its right and up from camera_up), field of view fov and aspect 1, sees p:
// in the image's pixels, y down.
dm::double2 window(dm::double3 eye, dm::double3 direction, double fov, dm::double3 p) {
    const dm::double3 forward = dm::normalize(direction);
    const dm::double3 right = dm::normalize(dm::cross(forward, camera_up(forward)));
    const dm::double3 up = dm::cross(right, forward);
    const dm::double3 d = p - eye;
    const double scale = dm::dot(d, forward) * std::tan(0.5 * fov);
    return dm::double2((dm::dot(d, right) / scale + 1.0) * 0.5 * kImageSize,
        (1.0 - dm::dot(d, up) / scale) * 0.5 * kImageSize);
}

// A half float's value (IEEE 754 binary16).
double from_fp16(const std::uint16_t bits) {
    const int exponent = (bits >> 10) & 0x1F;
    const int mantissa = bits & 0x3FF;
    const double magnitude = exponent == 0 ? std::ldexp(double(mantissa), -24)
        : exponent == 31                   ? (mantissa == 0 ? INFINITY : NAN)
                                           : std::ldexp(double(mantissa + 1024), exponent - 25);
    return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

// The libraries each row is traced with: without next-event estimation and
// with it.
enum Technique : std::size_t { kWithoutNee, kWithNee, kTechniqueCount };
constexpr const char* kTechniqueNames[kTechniqueCount] = {"without NEE", "with NEE"};
using RowMeasured = std::array<Measured, kTechniqueCount>;

struct TracingPipeline {
    nvrhi::ShaderLibraryHandle library;
    nvrhi::ShaderLibraryHandle intersect_library;
    nvrhi::rt::PipelineHandle pipeline;
    nvrhi::rt::ShaderTableHandle shader_table;
};

TracingPipeline create_pipeline(
    nvrhi::IDevice* device, const std::string& spirv_path, const nvrhi::BindingLayoutVector& layouts) {
    TracingPipeline p;
    const std::vector<char> spirv = renderer::tests::read_file(spirv_path, "the path tracer's SPIR-V");
    p.library = device->createShaderLibrary(spirv.data(), spirv.size());
    require(static_cast<bool>(p.library), "createShaderLibrary");
    p.intersect_library = device->createShaderLibrary(
        rtxpt_shaders::MinecraftReliefIntersection, rtxpt_shaders::MinecraftReliefIntersection_size);
    require(static_cast<bool>(p.intersect_library), "createShaderLibrary relief intersection");
    nvrhi::rt::PipelineDesc pipeline_desc;
    pipeline_desc.shaders = {
        nvrhi::rt::PipelineShaderDesc().setExportName("RayGen").setShader(
            p.library->getShader("RayGen", nvrhi::ShaderType::RayGeneration)),
        nvrhi::rt::PipelineShaderDesc().setExportName("Miss").setShader(
            p.library->getShader("Miss", nvrhi::ShaderType::Miss)),
        nvrhi::rt::PipelineShaderDesc().setExportName("ShadowMiss").setShader(
            p.library->getShader("ShadowMiss", nvrhi::ShaderType::Miss)),
    };
    pipeline_desc.hitGroups = {
        nvrhi::rt::PipelineHitGroupDesc()
            .setExportName("HitGroup")
            .setClosestHitShader(p.library->getShader("ClosestHit", nvrhi::ShaderType::ClosestHit))
            .setAnyHitShader(p.library->getShader("AnyHit", nvrhi::ShaderType::AnyHit)),
        // A carved block's box (rtxpt/relief_surface.h), whose instance's
        // hit records start after the triangles'.
        nvrhi::rt::PipelineHitGroupDesc()
            .setExportName("ReliefHitGroup")
            .setClosestHitShader(p.library->getShader("ClosestHit", nvrhi::ShaderType::ClosestHit))
            .setAnyHitShader(p.library->getShader("ReliefAnyHit", nvrhi::ShaderType::AnyHit))
            .setIntersectionShader(p.intersect_library->getShader("ReliefIntersection", nvrhi::ShaderType::Intersection))
            .setIsProceduralPrimitive(true),
        nvrhi::rt::PipelineHitGroupDesc()
            .setExportName("ShadowHitGroup")
            .setClosestHitShader(p.library->getShader("ShadowClosestHit", nvrhi::ShaderType::ClosestHit))
            .setAnyHitShader(p.library->getShader("ShadowAnyHit", nvrhi::ShaderType::AnyHit)),
        nvrhi::rt::PipelineHitGroupDesc()
            .setExportName("ShadowReliefHitGroup")
            .setClosestHitShader(p.library->getShader("ShadowClosestHit", nvrhi::ShaderType::ClosestHit))
            .setAnyHitShader(p.library->getShader("ShadowReliefAnyHit", nvrhi::ShaderType::AnyHit))
            .setIntersectionShader(
                p.intersect_library->getShader("ReliefVisibilityIntersection", nvrhi::ShaderType::Intersection))
            .setIsProceduralPrimitive(true),
        nvrhi::rt::PipelineHitGroupDesc()
            .setExportName("WaterHitGroup")
            .setClosestHitShader(p.library->getShader("WaterSurfaceClosestHit", nvrhi::ShaderType::ClosestHit))
            .setAnyHitShader(p.library->getShader("ShadowAnyHit", nvrhi::ShaderType::AnyHit)),
        nvrhi::rt::PipelineHitGroupDesc()
            .setExportName("WaterReliefHitGroup")
            .setClosestHitShader(p.library->getShader("WaterBlockedClosestHit", nvrhi::ShaderType::ClosestHit))
            .setAnyHitShader(p.library->getShader("ShadowReliefAnyHit", nvrhi::ShaderType::AnyHit))
            .setIntersectionShader(p.intersect_library->getShader("ReliefIntersection", nvrhi::ShaderType::Intersection))
            .setIsProceduralPrimitive(true),
    };
    pipeline_desc.globalBindingLayouts = layouts;
    pipeline_desc.maxPayloadSize = PATH_TRACER_MAX_PAYLOAD_SIZE;
    pipeline_desc.maxAttributeSize = 8;
    pipeline_desc.maxRecursionDepth = 2;
    p.pipeline = device->createRayTracingPipeline(pipeline_desc);
    require(static_cast<bool>(p.pipeline), "createRayTracingPipeline");
    p.shader_table = p.pipeline->createShaderTable();
    p.shader_table->setRayGenerationShader("RayGen");
    p.shader_table->addMissShader("Miss");
    p.shader_table->addMissShader("ShadowMiss");
    p.shader_table->addHitGroup("HitGroup");
    p.shader_table->addHitGroup("ReliefHitGroup");
    p.shader_table->addHitGroup("ShadowHitGroup");
    p.shader_table->addHitGroup("ShadowReliefHitGroup");
    p.shader_table->addHitGroup("WaterHitGroup");
    p.shader_table->addHitGroup("WaterReliefHitGroup");
    return p;
}

nvrhi::BufferHandle create_buffer(nvrhi::IDevice* device, nvrhi::BufferDesc desc, const char* name) {
    desc.debugName = name;
    desc.keepInitialState = true;
    nvrhi::BufferHandle buffer = device->createBuffer(desc);
    require(static_cast<bool>(buffer), name);
    return buffer;
}

nvrhi::TextureHandle create_texture(nvrhi::IDevice* device, nvrhi::TextureDesc desc, const char* name) {
    desc.debugName = name;
    desc.keepInitialState = true;
    nvrhi::TextureHandle texture = device->createTexture(desc);
    require(static_cast<bool>(texture), name);
    return texture;
}

// The image's mean and its error from its pixels' means, rgb each. Each
// pixel's mean is an independent estimate: their spread is the image mean's
// error.
Measured image_statistics(std::span<const double> pixels, double seconds) {
    Measured m;
    m.seconds = seconds;
    double sum[3] = {};
    double sum_sq[3] = {};
    for (std::uint32_t pixel = 0; pixel < kPixels; ++pixel) {
        for (int c = 0; c < 3; ++c) {
            const double value = pixels[std::size_t(pixel) * 3 + std::size_t(c)];
            sum[c] += value;
            sum_sq[c] += value * value;
        }
    }
    double mean[3] = {};
    double sigma[3] = {};
    for (int c = 0; c < 3; ++c) {
        mean[c] = sum[c] / kPixels;
        const double variance = std::max(sum_sq[c] / kPixels - mean[c] * mean[c], 0.0);
        sigma[c] = std::sqrt(variance / (kPixels - 1));
    }
    m.mean = dm::double3(mean[0], mean[1], mean[2]);
    m.sigma = dm::double3(sigma[0], sigma[1], sigma[2]);
    return m;
}

// The image's mean and its error after a row's samples, from the running
// mean the image holds.
Measured read_image(nvrhi::IDevice* device, nvrhi::IStagingTexture* staging, double seconds) {
    std::size_t row_pitch = 0;
    const auto* image = static_cast<const std::uint8_t*>(
        device->mapStagingTexture(staging, nvrhi::TextureSlice(), nvrhi::CpuAccessMode::Read, &row_pitch));
    require(image != nullptr, "mapStagingTexture");
    std::vector<double> pixels(std::size_t(kPixels) * 3);
    for (std::uint32_t y = 0; y < kImageSize; ++y) {
        const auto* line = reinterpret_cast<const float*>(image + std::size_t(y) * row_pitch);
        for (std::uint32_t x = 0; x < kImageSize; ++x) {
            for (int c = 0; c < 3; ++c) {
                pixels[(std::size_t(y) * kImageSize + x) * 3 + std::size_t(c)] = line[x * 4 + std::uint32_t(c)];
            }
        }
    }
    device->unmapStagingTexture(staging);
    return image_statistics(pixels, seconds);
}

// Each scene: its section's buffer, BLAS and TLAS, section table row,
// emitters and sky, and the bindings over them.
struct SceneResources {
    nvrhi::BufferHandle geometry;
    // Its rows, its own last: at 0, or at an entity's row.
    nvrhi::BufferHandle section_table;
    std::uint32_t section_rows = 1;
    // What the renderer's slot for the section holds of it: the blob's layout
    // and address, which the section's row is made of.
    scene::SectionHitBlobLayout layout{};
    std::uint64_t hit_blob_address = 0;
    std::uint32_t quad_count = 0;
    nvrhi::rt::AccelStructHandle blas;
    nvrhi::rt::AccelStructHandle tlas;
    std::vector<renderer::rtxpt::EmitterRow> emitter_rows;
    nvrhi::TextureHandle sky;
    std::array<nvrhi::BindingSetHandle, kTechniqueCount> bindings;
};

void begin_commands(const VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    require(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS, "vkBeginCommandBuffer");
}

void submit_commands(const renderer::tests::RtxptTestDevice& test_device, const VkCommandBuffer cmd) {
    require(vkEndCommandBuffer(cmd) == VK_SUCCESS, "vkEndCommandBuffer");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    require(vkQueueSubmit(test_device.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "vkQueueSubmit");
    require(vkQueueWaitIdle(test_device.queue) == VK_SUCCESS, "vkQueueWaitIdle");
}

// A scene's section as Ultra's relief makes it (rtxpt/relief_surface.h): the
// surface's passes run over the section's geometry a frame at a time, as the
// renderer runs them, until the selection the section's slot is in overrides
// the section, and then the TLAS the renderer records from that selection,
// which names the carved BLAS. `row` is the section's row in the selection,
// which the scene's table is given.
struct DisplacedScene {
    renderer::frame::WorldRtTlasDevice device;
    renderer::rtxpt::ReliefSurface surface;
    renderer::frame::WorldRtSceneSelection selection;
    renderer::frame::WorldRtTlas tlas;
    scene::GpuSectionHitEntry row{};
};

std::unique_ptr<DisplacedScene> displace_scene(const renderer::tests::RtxptTestDevice& test_device,
    const renderer::device::GpuRuntimeContext& runtime, const texture::TextureHeap& heap, const VkCommandBuffer cmd,
    const Scene& s, const SceneResources& r, const dm::double3& camera,
    const Scene& prior_scene, const SceneResources& prior_resources) {
    auto displaced = std::make_unique<DisplacedScene>();
    const VkDevice vk = test_device.device;
    renderer::frame::WorldRtTlasDevice& device = displaced->device;
    device.runtime = runtime;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &acceleration;
    vkGetPhysicalDeviceProperties2(test_device.physical_device, &properties);
    device.scratch_alignment = acceleration.minAccelerationStructureScratchOffsetAlignment;
    device.create_acceleration_structure = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
        vkGetDeviceProcAddr(vk, "vkCreateAccelerationStructureKHR"));
    device.destroy_acceleration_structure = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(vk, "vkDestroyAccelerationStructureKHR"));
    device.get_build_sizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        vkGetDeviceProcAddr(vk, "vkGetAccelerationStructureBuildSizesKHR"));
    device.cmd_build_acceleration_structures = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
        vkGetDeviceProcAddr(vk, "vkCmdBuildAccelerationStructuresKHR"));
    device.get_acceleration_structure_address = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
        vkGetDeviceProcAddr(vk, "vkGetAccelerationStructureDeviceAddressKHR"));

    // The slot the renderer holds the section in: its BLAS, its blob and its
    // bounds.
    const auto make_slot = [](const Scene& scene_data, const SceneResources& res) {
        scene::NativeSectionProxySlot slot{};
        slot.active = true;
        slot.non_empty = true;
        // The faces lie on y = 0, the tops of blocks at y = -1: the section
        // below the origin's.
        slot.section_y = -1;
        slot.quad_count = static_cast<int>(res.quad_count);
        slot.bounds_valid = true;
        slot.min_x = slot.min_y = slot.min_z = std::numeric_limits<float>::max();
        slot.max_x = slot.max_y = slot.max_z = std::numeric_limits<float>::lowest();
        for (const Quad& quad : scene_data.quads) {
            slot.min_x = std::min(slot.min_x, float(quad.center.x - quad.half_size));
            slot.min_y = std::min(slot.min_y, float(quad.center.y - quad.half_size));
            slot.min_z = std::min(slot.min_z, float(quad.center.z - quad.half_size));
            slot.max_x = std::max(slot.max_x, float(quad.center.x + quad.half_size));
            slot.max_y = std::max(slot.max_y, float(quad.center.y + quad.half_size));
            slot.max_z = std::max(slot.max_z, float(quad.center.z + quad.half_size));
        }
        slot.blas.built = true;
        slot.blas.handle = res.blas->getNativeObject(nvrhi::ObjectTypes::VK_AccelerationStructureKHR);
        slot.blas.address = res.blas->getDeviceAddress();
        slot.blas.triangle_count = slot.quad_count * 2;
        slot.blas.hit_blob_address = res.hit_blob_address;
        slot.blas.hit_blob = res.layout;
        slot.hit_data.built = true;
        slot.hit_data.material_count = slot.quad_count;
        slot.hit_data.uv_count = slot.quad_count;
        return slot;
    };
    std::vector<scene::NativeSectionProxySlot> slots;
    slots.push_back(make_slot(prior_scene, prior_resources));
    displaced->selection.rebuild(slots);
    require(displaced->selection.contains(0), "the section is not in the selection");

    std::string error;
    require(displaced->surface.create(device, heap.layout(), false, error),
        ("ReliefSurface::create: " + error).c_str());
    // Ultra at the settings' own depth.
    const renderer::rtxpt::RtxptSettings settings{};
    renderer::rtxpt::ReliefSurfaceInput input{};
    input.cmd = cmd;
    input.slot = 0;
    input.texture_set = heap.set();
    for (int axis = 0; axis < 3; ++axis) {
        input.camera[axis] = camera[axis];
    }
    input.active = true;
    input.depth = settings.relief_depth;
    input.filter = s.relief_filter;
    // Classified, built, and overridden once the frame that built it retires,
    // each a frame of its own, the queue idle between them.
    renderer::device::GpuRuntimeContext context = runtime;
    const auto release_retired = [&](renderer::frame::FrameRetireBatch& retired) {
        for (renderer::device::BufferResource& buffer : retired.buffers) {
            renderer::device::destroy_buffer(context, buffer);
        }
        for (renderer::frame::FrameRetireAccelerationResource& structure : retired.acceleration_structures) {
            device.destroy_acceleration_structure(vk, structure.handle, nullptr);
            if (structure.storage.buffer != VK_NULL_HANDLE) {
                renderer::device::destroy_buffer(context, structure.storage);
            }
        }
    };
    for (int frame = 0; frame < 8 && displaced->selection.override_count() == 0; ++frame) {
        begin_commands(cmd);
        renderer::frame::FrameRetireBatch retired;
        displaced->surface.update(device, input, displaced->selection, retired);
        submit_commands(test_device, cmd);
        release_retired(retired);
    }
    if (displaced->selection.override_count() != 1) {
        const renderer::rtxpt::ReliefSurfaceStatus status = displaced->surface.status();
        require(false, ("the surface did not carve the section: pending " + std::to_string(status.pending)
            + ", memory " + std::to_string(status.omitted_memory) + ", lost " + std::to_string(status.lost)).c_str());
    }
    renderer::frame::WorldRtFrameInstances frame_instances{};
    renderer::frame::WorldRtTlasBuilds tlas_builds{};
    std::uint64_t allocation_generation = 0;
    begin_commands(cmd);
    // Replace the section with a different, already uploaded mesh. Trace
    // the very first submission after the edit: the existing depth and motion
    // probes must see the new relief immediately, including its flat neighbour.
    renderer::frame::FrameRetireBatch replaced;
    if (&prior_resources != &r) {
        slots[0] = make_slot(s, r);
        displaced->selection.apply(slots, std::array<std::uint32_t, 1>{0});
        displaced->surface.update(device, input, displaced->selection, replaced);
    }
    const renderer::frame::WorldRtTlasRecord record = renderer::frame::prepare_world_rt_tlas(
        device, displaced->tlas, displaced->selection, frame_instances, tlas_builds, allocation_generation);
    renderer::frame::record_world_rt_tlas_builds(tlas_builds, cmd);
    submit_commands(test_device, cmd);
    release_retired(replaced);
    renderer::frame::commit_world_rt_tlas(displaced->tlas);
    require(record.built, "the TLAS was not built over the carved section");
    displaced->row = displaced->selection.row(0);
    return displaced;
}

// The rows through the game's frame in a mode, a frame of each row's own
// made as the renderer makes it: with the device's ray tracing functions,
// the renderer's allocator, and the texture store's set, which holds the
// suite's pages at the slots their records name. Its first frame has no sky
// cube yet and adds no sample; the frames after it are the samples, after
// the row's warm-up in real time, and one more tallies the last one's
// counters. Reference mode keeps their mean in
// its image; each real-time frame's image is read back, the radiance its
// passes hand DLSS-RR, and their mean taken here. The guide rows' two
// real-time frames are read back whole, every pixel's guides measured.
std::vector<Measured> trace_game_frames(const renderer::tests::RtxptTestDevice& test_device,
    const std::vector<Scene>& scenes, const std::vector<SceneResources>& resources, const std::vector<Row>& rows,
    const std::vector<GuideRow>& guide_rows, std::vector<GuidesMeasured>& guides_measured,
    const renderer::rtxpt::RtxptMode mode, nvrhi::ITexture* colour_page, nvrhi::ITexture* data_page,
    nvrhi::ITexture* bounds_page, nvrhi::ITexture* output, nvrhi::IStagingTexture* staging, nvrhi::ICommandList* commands,
    const renderer::rtxpt::RtxptClouds& clouds) {
    nvrhi::IDevice* device = test_device.nvrhi();
    const VkDevice vk = test_device.device;
    renderer::device::GpuAllocatorCreateInfo allocator_info;
    allocator_info.instance = test_device.instance;
    allocator_info.physical_device = test_device.physical_device;
    allocator_info.device = vk;
    allocator_info.api_version = VK_API_VERSION_1_3;
    allocator_info.get_instance_proc_addr = &vkGetInstanceProcAddr;
    allocator_info.get_device_proc_addr = &vkGetDeviceProcAddr;
    const std::unique_ptr<renderer::device::GpuAllocator> allocator =
        renderer::device::create_gpu_allocator(allocator_info);
    std::recursive_mutex submit_mutex;
    renderer::device::GpuRuntimeContext runtime;
    runtime.physical_device = test_device.physical_device;
    runtime.device = vk;
    runtime.queue = test_device.queue;
    runtime.queue_family = test_device.queue_family;
    runtime.allocator = allocator.get();
    runtime.queue_submit_mutex = &submit_mutex;

    renderer::rtxpt::RtxptPipelineFunctions functions;
    functions.create_ray_tracing_pipelines = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
        vkGetDeviceProcAddr(vk, "vkCreateRayTracingPipelinesKHR"));
    functions.get_ray_tracing_shader_group_handles = reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(
        vkGetDeviceProcAddr(vk, "vkGetRayTracingShaderGroupHandlesKHR"));
    functions.cmd_trace_rays =
        reinterpret_cast<PFN_vkCmdTraceRaysKHR>(vkGetDeviceProcAddr(vk, "vkCmdTraceRaysKHR"));
    functions.properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &functions.properties;
    vkGetPhysicalDeviceProperties2(test_device.physical_device, &properties);

    // The pages in the layout NVRHI keeps them in; the store's own stay in
    // GENERAL (TextureHeap::acquire).
    texture::TextureHeap heap;
    require(heap.create(vk, 16.0f), "TextureHeap::create");
    const std::array<VkDescriptorImageInfo, 3> pages{{
        {VK_NULL_HANDLE, colour_page->getNativeView(nvrhi::ObjectTypes::VK_ImageView),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, data_page->getNativeView(nvrhi::ObjectTypes::VK_ImageView),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, bounds_page->getNativeView(nvrhi::ObjectTypes::VK_ImageView),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    }};
    const std::array<std::uint32_t, 3> page_slots{kColourPage, kDataPage, kBoundsPage};
    std::array<VkWriteDescriptorSet, 3> page_writes{};
    for (std::size_t page = 0; page < pages.size(); ++page) {
        page_writes[page].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        page_writes[page].dstSet = heap.set();
        page_writes[page].dstBinding = 1;
        page_writes[page].dstArrayElement = page_slots[page];
        page_writes[page].descriptorCount = 1;
        page_writes[page].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        page_writes[page].pImageInfo = &pages[page];
    }
    vkUpdateDescriptorSets(vk, static_cast<std::uint32_t>(page_writes.size()), page_writes.data(), 0, nullptr);

    renderer::frame::WorldRtCameraHistoryGpuData history{};
    renderer::device::BufferResource history_buffer = renderer::device::create_buffer(runtime, sizeof(history),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = test_device.queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    require(vkCreateCommandPool(vk, &pool_info, nullptr, &pool) == VK_SUCCESS, "vkCreateCommandPool");
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    require(vkAllocateCommandBuffers(vk, &allocate, &cmd) == VK_SUCCESS, "vkAllocateCommandBuffers");
    // Every real-time sample's image, RGBA32F.
    const bool realtime = mode == renderer::rtxpt::RtxptMode::realtime;
    constexpr VkDeviceSize kImageBytes = VkDeviceSize{kPixels} * 4 * sizeof(float);
    renderer::device::BufferResource readback{};
    if (realtime) {
        readback = renderer::device::create_buffer(runtime, kImageBytes * kSamplesPerPixel,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        require(readback.mapped != nullptr, "the readback is not mapped");
    }
    // Every real-time frame's guides, in the frame's formats
    // (frame/world_rt_frame_resources.cpp), and staging for each.
    struct GuideImage {
        nvrhi::Format format;
        const char* name;
        nvrhi::TextureHandle image;
        nvrhi::StagingTextureHandle staging;
    };
    enum GuideIndex : std::size_t {
        kDiffuse, kSpecular, kNormalRoughness, kMotion, kDepth, kSpecularMotion, kGuideCount
    };
    std::array<GuideImage, kGuideCount> guides{{
        {nvrhi::Format::RGBA16_FLOAT, "diffuse albedo"},
        {nvrhi::Format::RGBA16_FLOAT, "specular albedo"},
        {nvrhi::Format::RGBA16_FLOAT, "normal and roughness"},
        {nvrhi::Format::RG32_FLOAT, "motion vectors"},
        {nvrhi::Format::R32_FLOAT, "linear depth"},
        {nvrhi::Format::RG32_FLOAT, "specular motion vectors"},
    }};
    if (realtime) {
        for (GuideImage& guide : guides) {
            nvrhi::TextureDesc desc;
            desc.width = kImageSize;
            desc.height = kImageSize;
            desc.format = guide.format;
            desc.isUAV = true;
            desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
            guide.image = create_texture(device, desc, guide.name);
            desc.isUAV = false;
            desc.initialState = nvrhi::ResourceStates::CopyDest;
            desc.keepInitialState = true;
            guide.staging = device->createStagingTexture(desc, nvrhi::CpuAccessMode::Read);
            require(static_cast<bool>(guide.staging), "createStagingTexture");
        }
        // In GENERAL before the frame writes them, as the renderer puts its
        // own (renderer_runtime.cpp, record_rtxpt_frame): NVRHI moves an
        // image to its first state when one of its lists first uses it.
        commands->open();
        for (GuideImage& guide : guides) {
            commands->clearTextureFloat(guide.image, nvrhi::AllSubresources, nvrhi::Color(0.0f));
        }
        commands->close();
        device->executeCommandList(commands);
        require(device->waitForIdle(), "waitForIdle");
    }

    // The scenes Ultra's relief displaces, which a row or a guide row looks at:
    // their sections made as the renderer makes them from the camera of the
    // first to look, and their tables given the section's row.
    std::vector<std::unique_ptr<DisplacedScene>> displaced(scenes.size());
    for (std::size_t index = 0; index < scenes.size(); ++index) {
        if (!scenes[index].displaced) {
            continue;
        }
        std::optional<dm::double3> camera;
        for (const Row& row : rows) {
            if (!camera && std::size_t(row.scene) == index) {
                camera = row.eye;
            }
        }
        for (const GuideRow& row : guide_rows) {
            if (!camera && std::size_t(row.scene) == index) {
                camera = row.eye;
            }
        }
        if (!camera) {
            continue;
        }
        const int previous = scenes[index].before_edit;
        const std::size_t prior = previous < 0 ? index : static_cast<std::size_t>(previous);
        displaced[index] = displace_scene(test_device, runtime, heap, cmd, scenes[index], resources[index], *camera,
            scenes[prior], resources[prior]);
        commands->open();
        commands->writeBuffer(resources[index].section_table, &displaced[index]->row, sizeof(displaced[index]->row));
        commands->close();
        device->executeCommandList(commands);
        require(device->waitForIdle(), "waitForIdle");
    }

    // A frame of the row's, from its eye, as the renderer gives it.
    const auto frame_input = [&](const Row& row, const double fov) {
        const SceneResources& r = resources[std::size_t(row.scene)];
        // The sky without the Prague model: its background alone.
        const dm::double3 sky = scenes[std::size_t(row.scene)].above;
        for (int c = 0; c < 3; ++c) {
            history.sky.background[c] = float(sky[c]);
        }
        history.sky.background[3] = 0.0f;
        renderer::device::upload_host_visible(runtime, history_buffer, &history, sizeof(history));

        renderer::rtxpt::RtxptFrameInput input;
        input.output = output->getNativeView(nvrhi::ObjectTypes::VK_ImageView);
        if (realtime) {
            const auto view = [&](const GuideIndex index) {
                return guides[index].image->getNativeView(nvrhi::ObjectTypes::VK_ImageView);
            };
            input.diffuse_albedo = view(kDiffuse);
            input.specular_albedo = view(kSpecular);
            input.normal_roughness = view(kNormalRoughness);
            input.motion_vectors = view(kMotion);
            input.linear_depth = view(kDepth);
            input.specular_motion_vectors = view(kSpecularMotion);
        }
        input.width = kImageSize;
        input.height = kImageSize;
        if (const DisplacedScene* const ultra = displaced[std::size_t(row.scene)].get()) {
            input.tlas = ultra->tlas.handle;
            input.settings.relief = renderer::rtxpt::RtxptRelief::ultra;
            input.settings.relief_filter = scenes[std::size_t(row.scene)].relief_filter;
        } else {
            input.tlas = r.tlas->getNativeObject(nvrhi::ObjectTypes::VK_AccelerationStructureKHR);
        }
        input.section_table = r.section_table->getNativeObject(nvrhi::ObjectTypes::VK_Buffer);
        input.section_table_range = VkDeviceSize{r.section_rows} * sizeof(scene::GpuSectionHitEntry);
        input.section_rows = r.section_rows;
        input.texture_set = heap.set();
        input.camera_history = history_buffer.buffer;
        input.camera_history_range = sizeof(history);
        input.sky = &history.sky;
        const dm::double3 forward = dm::normalize(row.direction);
        const dm::double3 right = dm::normalize(dm::cross(forward, camera_up(forward)));
        copy3(input.origin, row.eye);
        copy3(input.right, right);
        copy3(input.up, dm::cross(right, forward));
        copy3(input.forward, forward);
        input.vertical_fov_radians = float(fov);
        input.aspect = 1.0f;
        input.emitter_groups[0][3] = 1.0f;
        copy3(input.water_absorption, row.water_absorption);
        input.material_features = row.material_features;
        input.camera_in_water = row.camera_medium == MINECRAFT_MATERIAL_WATER;
        std::memcpy(input.fog.colour, &row.fog_colour, sizeof(input.fog.colour));
        std::memcpy(input.fog.distances, &row.fog_distances, sizeof(input.fog.distances));
        if (row.flashlight > 0.0) {
            for (int c = 0; c < 3; ++c) {
                input.flashlight_intensity[c] = float(row.flashlight);
            }
            copy3(input.flashlight_position, row.eye);
            copy3(input.flashlight_direction, dm::normalize(row.flashlight_axis));
            input.flashlight_cos_edge = float(std::cos(row.flashlight_degrees * kPi / 360.0));
            input.flashlight_cos_full = float(std::cos(row.flashlight_degrees * 0.8 * kPi / 360.0));
        }
        input.merged_light_distance = float(row.merged_light_distance);
        input.exposure = float(row.pre_exposure);
        input.settings.bounces = row.bounces;
        input.settings.diffuse_bounces = row.diffuse_bounces;
        input.settings.fill_rate = renderer::rtxpt::RtxptFillRate::three_quarters;
        input.texture_lod_bias = 0.0f;
        input.emitter_rows = r.emitter_rows;
        input.cmd = cmd;
        if (row.clouds) {
            input.clouds = clouds;
        }
        return input;
    };

    std::vector<Measured> measured(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const Row& row = rows[index];
        const renderer::rtxpt::RtxptFrameInput input = frame_input(row, kFieldOfView);
        renderer::rtxpt::RtxptFrameInput warmup_input = input;
        if (row.warmup_exposure > 0.0) {
            warmup_input.exposure = float(row.warmup_exposure);
        }

        renderer::rtxpt::RtxptFrame frame;
        std::string error;
        const bool created = frame.create(*device, runtime, functions, heap.layout(), mode, 1, nullptr, error);
        require(created, ("RtxptFrame::create: " + error).c_str());
        std::uint32_t samples = 0;
        const auto start = std::chrono::steady_clock::now();
        for (std::uint32_t frame_index = 0; frame_index <= row.warmup + kSamplesPerPixel + 1; ++frame_index) {
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            require(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS, "vkBeginCommandBuffer");
            const renderer::rtxpt::RtxptFrameResult traced =
                frame.record(runtime, frame_index <= row.warmup ? warmup_input : input);
            require(traced.traced, "RtxptFrame::record");
            // The frame's writes before the image is read.
            VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
            if (realtime && frame_index > row.warmup && frame_index <= row.warmup + kSamplesPerPixel) {
                require(traced.samples == 1, "a real-time frame without its sample");
                VkBufferImageCopy region{};
                region.bufferOffset = kImageBytes * (frame_index - 1 - row.warmup);
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {kImageSize, kImageSize, 1};
                vkCmdCopyImageToBuffer(cmd, output->getNativeObject(nvrhi::ObjectTypes::VK_Image),
                    VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);
                VkMemoryBarrier2 to_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                to_host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                to_host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                to_host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                to_host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                VkDependencyInfo copied{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                copied.memoryBarrierCount = 1;
                copied.pMemoryBarriers = &to_host;
                vkCmdPipelineBarrier2(cmd, &copied);
            }
            require(vkEndCommandBuffer(cmd) == VK_SUCCESS, "vkEndCommandBuffer");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            require(vkQueueSubmit(test_device.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "vkQueueSubmit");
            frame.commit();
            require(vkQueueWaitIdle(test_device.queue) == VK_SUCCESS, "vkQueueWaitIdle");
            if (!realtime && frame_index == kSamplesPerPixel) {
                samples = traced.samples;
                commands->open();
                commands->copyTexture(staging, nvrhi::TextureSlice(), output, nvrhi::TextureSlice());
                commands->close();
                device->executeCommandList(commands);
                require(device->waitForIdle(), "waitForIdle");
            }
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        require((realtime || samples == kSamplesPerPixel) && frame.counts().frames_skipped == 0,
            "the game's frame left samples out of its mean");
        Measured& m = measured[index];
        if (realtime) {
            std::vector<double> pixels(std::size_t(kPixels) * 3, 0.0);
            const auto* images = static_cast<const float*>(readback.mapped);
            for (std::uint32_t sample = 0; sample < kSamplesPerPixel; ++sample) {
                const float* image = images + std::size_t(sample) * kPixels * 4;
                for (std::uint32_t pixel = 0; pixel < kPixels; ++pixel) {
                    for (int c = 0; c < 3; ++c) {
                        pixels[std::size_t(pixel) * 3 + std::size_t(c)] += image[std::size_t(pixel) * 4 + std::size_t(c)];
                    }
                }
            }
            for (double& value : pixels) {
                value /= kSamplesPerPixel;
            }
            m = image_statistics(pixels, seconds);
        } else {
            m = read_image(device, staging, seconds);
        }
        m.non_finite = static_cast<std::uint32_t>(frame.counts().non_finite_samples);
        // In cd/m^2, the answers pre-exposed.
        m.mean *= row.pre_exposure;
        m.sigma *= row.pre_exposure;
        frame.destroy(runtime);
    }

    guides_measured.assign(guide_rows.size(), GuidesMeasured{});
    for (std::size_t index = 0; index < guide_rows.size(); ++index) {
        const GuideRow& guide_row = guide_rows[index];
        renderer::rtxpt::RtxptFrame frame;
        std::string error;
        const bool created = frame.create(*device, runtime, functions, heap.layout(), mode, 1, nullptr, error);
        require(created, ("RtxptFrame::create: " + error).c_str());
        std::vector<std::pair<dm::double3, bool>> eyes = {{guide_row.previous_eye, true}};
        if (guide_row.dropped_eye) {
            eyes.emplace_back(*guide_row.dropped_eye, false);
        }
        eyes.emplace_back(guide_row.eye, true);
        for (const auto& [eye, submitted] : eyes) {
            const Row row = {guide_row.name, guide_row.scene, eye, guide_row.direction, kBlack, 0.0};
            const renderer::rtxpt::RtxptFrameInput input = frame_input(row, guide_row.fov);
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            require(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS, "vkBeginCommandBuffer");
            const renderer::rtxpt::RtxptFrameResult traced = frame.record(runtime, input);
            require(traced.traced, "RtxptFrame::record");
            VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
            require(vkEndCommandBuffer(cmd) == VK_SUCCESS, "vkEndCommandBuffer");
            if (!submitted) {
                // Then, as in the game, the next frame begins, and one RTXPT
                // did not record is submitted.
                require(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS, "vkResetCommandBuffer");
                frame.abort();
                frame.commit();
                continue;
            }
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            require(vkQueueSubmit(test_device.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "vkQueueSubmit");
            frame.commit();
            require(vkQueueWaitIdle(test_device.queue) == VK_SUCCESS, "vkQueueWaitIdle");
        }
        commands->open();
        for (GuideImage& guide : guides) {
            commands->copyTexture(guide.staging, nvrhi::TextureSlice(), guide.image, nvrhi::TextureSlice());
        }
        commands->close();
        device->executeCommandList(commands);
        require(device->waitForIdle(), "waitForIdle");
        std::array<const std::uint8_t*, kGuideCount> texels{};
        std::array<std::size_t, kGuideCount> pitches{};
        for (std::size_t guide = 0; guide < kGuideCount; ++guide) {
            texels[guide] = static_cast<const std::uint8_t*>(device->mapStagingTexture(
                guides[guide].staging, nvrhi::TextureSlice(), nvrhi::CpuAccessMode::Read, &pitches[guide]));
            require(texels[guide] != nullptr, "mapStagingTexture");
        }
        GuidesMeasured& m = guides_measured[index];
        const auto line = [&](const GuideIndex guide, const std::uint32_t y) { return texels[guide] + y * pitches[guide]; };
        for (std::uint32_t y = 0; y < kImageSize; ++y) {
            for (std::uint32_t x = 0; x < kImageSize; ++x) {
                const double depth = reinterpret_cast<const float*>(line(kDepth, y))[x];
                const float* motion = reinterpret_cast<const float*>(line(kMotion, y)) + x * 2;
                const float* specular_motion = reinterpret_cast<const float*>(line(kSpecularMotion, y)) + x * 2;
                m.depth += depth / kPixels;
                m.motion += dm::double2(motion[0], motion[1]) / double(kPixels);
                m.specular_motion += dm::double2(specular_motion[0], specular_motion[1]) / double(kPixels);
                m.depth_error = std::max(m.depth_error, std::abs(depth - guide_row.depth));
                m.motion_error = std::max({m.motion_error, std::abs(motion[0] - guide_row.motion.x),
                    std::abs(motion[1] - guide_row.motion.y)});
                m.specular_motion_error =
                    std::max({m.specular_motion_error, std::abs(specular_motion[0] - guide_row.specular_motion.x),
                        std::abs(specular_motion[1] - guide_row.specular_motion.y)});
                const auto* diffuse = reinterpret_cast<const std::uint16_t*>(line(kDiffuse, y)) + x * 4;
                m.emission_error =
                    std::max(m.emission_error, std::abs(from_fp16(diffuse[3]) - (guide_row.emits ? 1.0 : 0.0)));
                if (guide_row.tilted) {
                    for (int c = 0; c < 3; ++c) {
                        m.diffuse_error = std::max(m.diffuse_error, std::abs(from_fp16(diffuse[c]) - guide_row.diffuse[c]));
                    }
                }
                if (!guide_row.surface) {
                    continue;
                }
                const auto* specular = reinterpret_cast<const std::uint16_t*>(line(kSpecular, y)) + x * 4;
                const auto* normal_roughness = reinterpret_cast<const std::uint16_t*>(line(kNormalRoughness, y)) + x * 4;
                for (int c = 0; c < 3; ++c) {
                    m.specular[c] += from_fp16(specular[c]) / kPixels;
                    m.normal_error =
                        std::max(m.normal_error, std::abs(from_fp16(normal_roughness[c]) - guide_row.normal[c]));
                    m.diffuse_error = std::max(m.diffuse_error, std::abs(from_fp16(diffuse[c]) - guide_row.diffuse[c]));
                    m.specular_error =
                        std::max(m.specular_error, std::abs(from_fp16(specular[c]) - guide_row.specular[c]));
                }
                m.roughness_error =
                    std::max(m.roughness_error, std::abs(from_fp16(normal_roughness[3]) - guide_row.roughness));
            }
        }
        for (const GuideImage& guide : guides) {
            device->unmapStagingTexture(guide.staging);
        }
        frame.destroy(runtime);
    }
    for (const std::unique_ptr<DisplacedScene>& ultra : displaced) {
        if (ultra) {
            ultra->surface.destroy(ultra->device, &ultra->selection);
            renderer::frame::destroy_world_rt_tlas(ultra->device, ultra->tlas);
        }
    }
    vkDestroyCommandPool(vk, pool, nullptr);
    if (readback.buffer != VK_NULL_HANDLE) {
        renderer::device::destroy_buffer(runtime, readback);
    }
    renderer::device::destroy_buffer(runtime, history_buffer);
    heap.destroy();
    return measured;
}

// What the rows measured, with each technique, and what the game's frame
// measured of its rows in reference mode and in real time.
struct Traced {
    std::vector<RowMeasured> rows;
    std::vector<Measured> frame_rows;
    std::vector<Measured> realtime_rows;
    std::vector<GuidesMeasured> guide_rows;
};

Traced trace(const std::array<std::string, kTechniqueCount>& spirv_paths, const std::vector<Scene>& scenes,
    const std::vector<Row>& rows, const std::vector<Row>& frame_rows, const std::vector<Row>& realtime_rows,
    const std::vector<GuideRow>& guide_rows) {
    renderer::tests::RtxptTestDevice test_device;
    renderer::tests::create_rtxpt_test_device(test_device, "rtxpt_path_tests", true);
    std::cout << "device: " << test_device.name << "\n";
    nvrhi::IDevice* device = test_device.nvrhi();

    // The bindings of minecraft_bindings.hlsli the libraries use, by
    // register.
    nvrhi::BindingLayoutDesc layout_desc;
    layout_desc.visibility = nvrhi::ShaderType::AllRayTracing;
    layout_desc.bindings = {
        nvrhi::BindingLayoutItem::RayTracingAccelStruct(0),
        nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1),
        nvrhi::BindingLayoutItem::TypedBuffer_SRV(2),
        nvrhi::BindingLayoutItem::Texture_SRV(10),
        nvrhi::BindingLayoutItem::StructuredBuffer_SRV(12),
        nvrhi::BindingLayoutItem::StructuredBuffer_SRV(13),
        nvrhi::BindingLayoutItem::StructuredBuffer_SRV(14),
        nvrhi::BindingLayoutItem::TypedBuffer_SRV(15),
        nvrhi::BindingLayoutItem::TypedBuffer_SRV(16),
        nvrhi::BindingLayoutItem::TypedBuffer_SRV(17),
        nvrhi::BindingLayoutItem::Texture_SRV(18),
        nvrhi::BindingLayoutItem::TypedBuffer_SRV(19),
        nvrhi::BindingLayoutItem::Sampler(1),
        nvrhi::BindingLayoutItem::ConstantBuffer(0),
        nvrhi::BindingLayoutItem::PushConstants(1, sizeof(SampleMiniConstants)),
        nvrhi::BindingLayoutItem::ConstantBuffer(2),
        nvrhi::BindingLayoutItem::Texture_UAV(0),
        nvrhi::BindingLayoutItem::Texture_UAV(1),
        nvrhi::BindingLayoutItem::RawBuffer_UAV(2),
        nvrhi::BindingLayoutItem::Texture_UAV(20),
        nvrhi::BindingLayoutItem::Texture_UAV(21),
        nvrhi::BindingLayoutItem::StructuredBuffer_UAV(51),
        // The clouds' (minecraft_clouds.hlsli).
        nvrhi::BindingLayoutItem::Texture_SRV(20),
        nvrhi::BindingLayoutItem::Texture_SRV(21),
        nvrhi::BindingLayoutItem::Texture_SRV(23),
        nvrhi::BindingLayoutItem::Texture_SRV(24),
        nvrhi::BindingLayoutItem::Sampler(4),
        nvrhi::BindingLayoutItem::Sampler(6),
    };
    nvrhi::BindingLayoutHandle layout = device->createBindingLayout(layout_desc);
    require(static_cast<bool>(layout), "createBindingLayout");
    // Set 1, the texture store's (texture/texture_heap.h): its three
    // samplers, then its pages, at the bindings the store's own layout gives
    // them.
    nvrhi::BindingLayoutDesc pages_layout_desc;
    pages_layout_desc.visibility = nvrhi::ShaderType::AllRayTracing;
    pages_layout_desc.bindingOffsets = nvrhi::VulkanBindingOffsets().setShaderResourceOffset(0).setSamplerOffset(0);
    pages_layout_desc.bindings = {
        nvrhi::BindingLayoutItem::Sampler(0).setSize(3),
        nvrhi::BindingLayoutItem::Texture_SRV(1).setSize(3),
    };
    nvrhi::BindingLayoutHandle pages_layout = device->createBindingLayout(pages_layout_desc);
    require(static_cast<bool>(pages_layout), "createBindingLayout");
    std::array<TracingPipeline, kTechniqueCount> pipelines;
    for (std::size_t technique = 0; technique < kTechniqueCount; ++technique) {
        pipelines[technique] = create_pipeline(device, spirv_paths[technique], {layout, pages_layout});
    }

    // NEE-AT's lights: the sky's importance map, and the baker over the
    // image's feedback and a section table of one row.
    renderer::rtxpt::EnvMapImportance env_importance;
    require(env_importance.create(*device), "EnvMapImportance::create");
    renderer::rtxpt::LightsBaker baker;
    require(baker.create(*device, kImageSize, kImageSize, renderer::rtxpt::EnvMapImportance::resolution(), 1),
        "LightsBaker::create");

    // The texture store: its records and its two pages.
    const auto records = texture_records();
    nvrhi::BufferDesc records_desc;
    records_desc.byteSize = sizeof(records);
    records_desc.initialState = nvrhi::ResourceStates::ShaderResource;
    nvrhi::BufferHandle records_buffer = create_buffer(device, records_desc, "texture records");
    nvrhi::TextureDesc page_desc;
    page_desc.width = kPageSize;
    page_desc.height = kPageSize;
    page_desc.dimension = nvrhi::TextureDimension::Texture2DArray;
    page_desc.initialState = nvrhi::ResourceStates::ShaderResource;
    page_desc.arraySize = kColourLayers;
    page_desc.format = nvrhi::Format::SRGBA8_UNORM;
    nvrhi::TextureHandle colour_page = create_texture(device, page_desc, "colour page");
    page_desc.arraySize = kDataLayers;
    page_desc.format = nvrhi::Format::RGBA8_UNORM;
    nvrhi::TextureHandle data_page = create_texture(device, page_desc, "data page");
    page_desc.arraySize = kBoundsLayers;
    page_desc.mipLevels = kBoundsLevels;
    nvrhi::TextureHandle bounds_page = create_texture(device, page_desc, "bounds page");
    // The store's samplers clamp but the last (texture/texture_heap.h). The
    // sky's takes its texels as they are: A or B, never a blend at the
    // horizon.
    nvrhi::SamplerHandle nearest = device->createSampler(
        nvrhi::SamplerDesc().setAllFilters(false).setAllAddressModes(nvrhi::SamplerAddressMode::Clamp));
    nvrhi::SamplerHandle filtered = device->createSampler(nvrhi::SamplerDesc()
            .setAllFilters(true)
            .setMaxAnisotropy(16.0f)
            .setAllAddressModes(nvrhi::SamplerAddressMode::Clamp));
    nvrhi::SamplerHandle filtered_repeat = device->createSampler(
        nvrhi::SamplerDesc().setAllFilters(true).setAllAddressModes(nvrhi::SamplerAddressMode::Repeat));
    require(nearest && filtered && filtered_repeat, "createSampler");
    nvrhi::BindingSetDesc pages_desc;
    pages_desc.bindings = {
        nvrhi::BindingSetItem::Sampler(0, filtered).setArrayElement(0),
        nvrhi::BindingSetItem::Sampler(0, nearest).setArrayElement(1),
        nvrhi::BindingSetItem::Sampler(0, filtered_repeat).setArrayElement(2),
        nvrhi::BindingSetItem::Texture_SRV(1, colour_page).setArrayElement(kColourPage),
        nvrhi::BindingSetItem::Texture_SRV(1, data_page).setArrayElement(kDataPage),
        nvrhi::BindingSetItem::Texture_SRV(1, bounds_page).setArrayElement(kBoundsPage),
    };
    nvrhi::BindingSetHandle pages = device->createBindingSet(pages_desc, pages_layout);
    require(static_cast<bool>(pages), "createBindingSet");

    // The clouds of the rows under them, a texel each: the sky's map, whose
    // clouds give off kCloudLight and let kCloudThrough of the sky through
    // every way, at no height; the shadows', which no row
    // reads. In GENERAL between lists, as the renderer keeps its own, in
    // which the game's frame binds them.
    nvrhi::TextureDesc cloud_desc;
    cloud_desc.isUAV = true;
    cloud_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    cloud_desc.keepInitialState = true;
    cloud_desc.dimension = nvrhi::TextureDimension::Texture3D;
    cloud_desc.format = nvrhi::Format::RG32_FLOAT;
    nvrhi::TextureHandle cloud_shadow = create_texture(device, cloud_desc, "cloud shadow");
    cloud_desc.format = nvrhi::Format::RGBA32_FLOAT;
    cloud_desc.dimension = nvrhi::TextureDimension::Texture2D;
    nvrhi::TextureHandle cloud_environment = create_texture(device, cloud_desc, "cloud environment");
    nvrhi::TextureHandle cloud_far_shadow = create_texture(device, cloud_desc, "cloud far shadow");
    cloud_desc.format = nvrhi::Format::RG32_FLOAT;
    nvrhi::TextureHandle cloud_height = create_texture(device, cloud_desc, "cloud environment height");
    renderer::frame::WorldRtCloudGpuData cloud_data{};
    cloud_data.optics2[2] = 9000.0f;
    cloud_data.optics2[3] = 1.0f;
    cloud_data.shadow[1] = 12800.0f;
    cloud_data.far_shadow[1] = 131072.0f;
    cloud_data.air[2] = 1000.0f;
    cloud_data.air[3] = 2000.0f;
    renderer::rtxpt::RtxptClouds clouds;
    clouds.shadow = cloud_shadow->getNativeView(nvrhi::ObjectTypes::VK_ImageView);
    clouds.far_shadow = cloud_far_shadow->getNativeView(nvrhi::ObjectTypes::VK_ImageView);
    clouds.environment = cloud_environment->getNativeView(nvrhi::ObjectTypes::VK_ImageView);
    clouds.environment_height = cloud_height->getNativeView(nvrhi::ObjectTypes::VK_ImageView);
    clouds.clamp_sampler = filtered->getNativeObject(nvrhi::ObjectTypes::VK_Sampler);
    clouds.environment_sampler = filtered_repeat->getNativeObject(nvrhi::ObjectTypes::VK_Sampler);
    clouds.data = &cloud_data;

    // What the library without next-event estimation reads in place of
    // lights and their feedback, no light of any hit's, and the debug
    // feedback.
    nvrhi::BufferDesc lights_desc;
    lights_desc.byteSize = 4096;
    lights_desc.structStride = 16;
    lights_desc.canHaveTypedViews = true;
    lights_desc.format = nvrhi::Format::R32_UINT;
    lights_desc.initialState = nvrhi::ResourceStates::ShaderResource;
    nvrhi::BufferHandle no_lights = create_buffer(device, lights_desc, "no lights");
    nvrhi::BufferDesc debug_desc;
    debug_desc.byteSize = sizeof(DebugFeedbackStruct);
    debug_desc.structStride = sizeof(DebugFeedbackStruct);
    debug_desc.canHaveUAVs = true;
    debug_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    nvrhi::BufferHandle debug_feedback = create_buffer(device, debug_desc, "debug feedback");
    nvrhi::TextureDesc lookup_desc;
    lookup_desc.format = nvrhi::Format::R32_UINT;
    lookup_desc.initialState = nvrhi::ResourceStates::ShaderResource;
    nvrhi::TextureHandle env_lookup = create_texture(device, lookup_desc, "environment light lookup");
    nvrhi::TextureDesc feedback_desc;
    feedback_desc.isUAV = true;
    feedback_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    feedback_desc.format = nvrhi::Format::R32_FLOAT;
    nvrhi::TextureHandle feedback_weight = create_texture(device, feedback_desc, "light feedback weight");
    feedback_desc.format = nvrhi::Format::R32_UINT;
    nvrhi::TextureHandle feedback_candidates = create_texture(device, feedback_desc, "light feedback candidates");

    // The frame's images and counters, and the constants.
    nvrhi::TextureDesc image_desc;
    image_desc.width = kImageSize;
    image_desc.height = kImageSize;
    image_desc.format = nvrhi::Format::RGBA32_FLOAT;
    image_desc.isUAV = true;
    image_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    nvrhi::TextureHandle output = create_texture(device, image_desc, "output colour");
    nvrhi::TextureHandle accumulation = create_texture(device, image_desc, "accumulation");
    nvrhi::TextureDesc staging_desc = image_desc;
    staging_desc.isUAV = false;
    staging_desc.initialState = nvrhi::ResourceStates::CopyDest;
    staging_desc.keepInitialState = true;
    nvrhi::StagingTextureHandle staging = device->createStagingTexture(staging_desc, nvrhi::CpuAccessMode::Read);
    require(static_cast<bool>(staging), "createStagingTexture");
    nvrhi::BufferDesc counters_desc;
    counters_desc.byteSize = 16;
    counters_desc.canHaveUAVs = true;
    counters_desc.canHaveRawViews = true;
    counters_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    nvrhi::BufferHandle counters = create_buffer(device, counters_desc, "counters");
    nvrhi::BufferDesc counters_readback_desc;
    counters_readback_desc.byteSize = 16;
    counters_readback_desc.cpuAccess = nvrhi::CpuAccessMode::Read;
    counters_readback_desc.initialState = nvrhi::ResourceStates::CopyDest;
    nvrhi::BufferHandle counters_readback = create_buffer(device, counters_readback_desc, "counters readback");
    counters_readback_desc.byteSize = sizeof(NEEAT::ControlData);
    nvrhi::BufferHandle control_readback = create_buffer(device, counters_readback_desc, "NEE-AT control readback");
    nvrhi::BufferDesc constants_desc;
    constants_desc.isConstantBuffer = true;
    constants_desc.initialState = nvrhi::ResourceStates::ConstantBuffer;
    constants_desc.byteSize = sizeof(SampleConstants);
    nvrhi::BufferHandle sample_constants_buffer = create_buffer(device, constants_desc, "sample constants");
    constants_desc.byteSize = sizeof(MinecraftConstants);
    nvrhi::BufferHandle minecraft_constants_buffer = create_buffer(device, constants_desc, "minecraft constants");

    nvrhi::CommandListHandle commands = device->createCommandList();
    commands->open();
    commands->clearBufferUInt(no_lights, NEEAT_INVALID_LIGHT_INDEX);
    commands->writeBuffer(records_buffer, records.data(), sizeof(records));
    for (std::uint32_t layer = 0; layer < kColourLayers; ++layer) {
        const std::vector<std::uint8_t> texels = colour_page_texels(layer);
        commands->writeTexture(colour_page, layer, 0, texels.data(), kPageSize * 4);
    }
    for (std::uint32_t layer = 0; layer < kDataLayers; ++layer) {
        const std::vector<std::uint8_t> texels = data_page_texels(layer);
        commands->writeTexture(data_page, layer, 0, texels.data(), kPageSize * 4);
    }
    for (std::uint32_t layer = 0; layer < kBoundsLayers; ++layer) {
        const texture::MipChain bounds =
            texture::build_relief_bounds(texture::Rgba8Image{kPageSize, kPageSize, data_page_texels(5 + layer)}, true);
        require(bounds.size() == kBoundsLevels, "the relief bounds' levels");
        for (std::uint32_t level = 0; level < kBoundsLevels; ++level) {
            commands->writeTexture(bounds_page, layer, level, bounds[level].texels.data(), bounds[level].width * 4);
        }
    }
    // The clouds' texels: the map's light and what it lets through; no
    // height; no optical depth, all light through.
    const float cloud_light[4] = {float(kCloudLight), float(kCloudLight), float(kCloudLight), float(kCloudThrough)};
    const float cloud_clear[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    const float cloud_nothing[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    commands->writeTexture(cloud_environment, 0, 0, cloud_light, sizeof(cloud_light));
    commands->writeTexture(cloud_height, 0, 0, cloud_nothing, 2 * sizeof(float));
    commands->writeTexture(cloud_shadow, 0, 0, cloud_clear, 2 * sizeof(float), 2 * sizeof(float));
    commands->writeTexture(cloud_far_shadow, 0, 0, cloud_clear, sizeof(cloud_clear));
    commands->close();
    device->executeCommandList(commands);
    require(device->waitForIdle(), "waitForIdle");

    std::vector<SceneResources> resources(scenes.size());
    for (std::size_t index = 0; index < scenes.size(); ++index) {
        SceneResources& r = resources[index];
        const PackedScene packed = pack_scene(scenes[index], records_buffer->getGpuVirtualAddress());
        nvrhi::BufferDesc geometry_desc;
        geometry_desc.byteSize = packed.bytes.size();
        geometry_desc.isAccelStructBuildInput = true;
        geometry_desc.initialState = nvrhi::ResourceStates::ShaderResource;
        r.geometry = create_buffer(device, geometry_desc, "section geometry");
        scene::GpuSectionHitEntry entry =
            scene::section_hit_entry(r.geometry->getGpuVirtualAddress() + packed.layout.positions_offset, packed.layout);
        r.layout = packed.layout;
        r.hit_blob_address = r.geometry->getGpuVirtualAddress() + packed.layout.positions_offset;
        r.quad_count = static_cast<std::uint32_t>(scenes[index].quads.size());
        // The frame's own rows, as the frame makes them
        // (frame/world_rt_entities.cpp, frame/world_rt_particles.cpp): their
        // quads' records where a section's emitters would be.
        const std::uint32_t custom_index = scenes[index].row;
        if (custom_index != 0) {
            require(packed.layout.emitter_count == 0, "the frame's own rows hold no emitters");
            entry.emitters_offset = packed.records_offset;
        }
        r.section_rows = custom_index + 1;
        if (packed.layout.emitter_count > 0) {
            renderer::rtxpt::EmitterRow& lights = r.emitter_rows.emplace_back(renderer::rtxpt::EmitterRow{0,
                static_cast<std::uint32_t>(packed.layout.emitter_count),
                r.geometry->getGpuVirtualAddress() + packed.layout.positions_offset + packed.layout.emitters_offset,
                index + 1});
            if (packed.layout.merged_light_count > 0) {
                lights.merged = lights.emitters + (packed.layout.merged_lights_offset - packed.layout.emitters_offset);
                lights.merged_count = static_cast<std::uint32_t>(packed.layout.merged_light_count);
            }
        }
        nvrhi::BufferDesc table_desc;
        table_desc.byteSize = std::uint64_t{r.section_rows} * sizeof(entry);
        table_desc.structStride = sizeof(entry);
        table_desc.initialState = nvrhi::ResourceStates::ShaderResource;
        r.section_table = create_buffer(device, table_desc, "section table");

        // Non-opaque, so the any-hit shader tests every candidate as the
        // game's cut-out geometry is tested.
        nvrhi::rt::GeometryDesc geometry;
        geometry.setTriangles(nvrhi::rt::GeometryTriangles()
                .setVertexBuffer(r.geometry)
                .setVertexFormat(nvrhi::Format::RGB32_FLOAT)
                .setVertexCount(packed.vertex_count)
                .setVertexStride(12));
        nvrhi::rt::AccelStructDesc blas_desc;
        blas_desc.bottomLevelGeometries = {geometry};
        blas_desc.debugName = scenes[index].name;
        r.blas = device->createAccelStruct(blas_desc);
        nvrhi::rt::AccelStructDesc tlas_desc;
        tlas_desc.isTopLevel = true;
        tlas_desc.topLevelMaxInstances = 1;
        r.tlas = device->createAccelStruct(tlas_desc);
        require(r.blas && r.tlas, "createAccelStruct");

        nvrhi::TextureDesc sky_desc;
        sky_desc.width = 2;
        sky_desc.height = 2;
        sky_desc.arraySize = 6;
        sky_desc.dimension = nvrhi::TextureDimension::TextureCube;
        sky_desc.format = nvrhi::Format::RGBA32_FLOAT;
        sky_desc.initialState = nvrhi::ResourceStates::ShaderResource;
        r.sky = create_texture(device, sky_desc, "sky");

        for (std::size_t technique = 0; technique < kTechniqueCount; ++technique) {
            const bool nee = technique == kWithNee;
            const auto lights = [&](nvrhi::IBuffer* light_buffer) { return nee ? light_buffer : no_lights.Get(); };
            nvrhi::BindingSetDesc set_desc;
            set_desc.bindings = {
                nvrhi::BindingSetItem::RayTracingAccelStruct(0, r.tlas),
                nvrhi::BindingSetItem::StructuredBuffer_SRV(1, r.section_table),
                nvrhi::BindingSetItem::TypedBuffer_SRV(2, lights(baker.emitter_light_bases()), nvrhi::Format::R32_UINT),
                nvrhi::BindingSetItem::Texture_SRV(10, r.sky),
                nvrhi::BindingSetItem::StructuredBuffer_SRV(12, lights(baker.control())),
                nvrhi::BindingSetItem::StructuredBuffer_SRV(13, lights(baker.lights())),
                nvrhi::BindingSetItem::StructuredBuffer_SRV(14, lights(baker.lights_ex())),
                nvrhi::BindingSetItem::TypedBuffer_SRV(15, lights(baker.proxy_counters()), nvrhi::Format::R32_UINT),
                nvrhi::BindingSetItem::TypedBuffer_SRV(16, lights(baker.proxy_indices()), nvrhi::Format::R32_UINT),
                nvrhi::BindingSetItem::TypedBuffer_SRV(17, lights(baker.local_sampling()), nvrhi::Format::R32_UINT),
                nvrhi::BindingSetItem::Texture_SRV(18, nee ? baker.env_lookup_map() : env_lookup.Get()),
                nvrhi::BindingSetItem::TypedBuffer_SRV(19, lights(baker.weights_boost()), nvrhi::Format::R32_FLOAT),
                nvrhi::BindingSetItem::Sampler(1, nearest),
                nvrhi::BindingSetItem::ConstantBuffer(0, sample_constants_buffer),
                nvrhi::BindingSetItem::PushConstants(1, sizeof(SampleMiniConstants)),
                nvrhi::BindingSetItem::ConstantBuffer(2, minecraft_constants_buffer),
                nvrhi::BindingSetItem::Texture_UAV(0, output),
                nvrhi::BindingSetItem::Texture_UAV(1, accumulation),
                nvrhi::BindingSetItem::RawBuffer_UAV(2, counters),
                nvrhi::BindingSetItem::Texture_UAV(20, nee ? baker.feedback_total_weight() : feedback_weight.Get()),
                nvrhi::BindingSetItem::Texture_UAV(21, nee ? baker.feedback_candidates() : feedback_candidates.Get()),
                nvrhi::BindingSetItem::StructuredBuffer_UAV(51, debug_feedback),
                nvrhi::BindingSetItem::Texture_SRV(20, cloud_shadow),
                nvrhi::BindingSetItem::Texture_SRV(21, cloud_far_shadow),
                nvrhi::BindingSetItem::Texture_SRV(23, cloud_environment),
                nvrhi::BindingSetItem::Texture_SRV(24, cloud_height),
                nvrhi::BindingSetItem::Sampler(4, filtered),
                nvrhi::BindingSetItem::Sampler(6, filtered_repeat),
            };
            r.bindings[technique] = device->createBindingSet(set_desc, layout);
            require(static_cast<bool>(r.bindings[technique]), "createBindingSet");
        }

        commands->open();
        commands->writeBuffer(r.geometry, packed.bytes.data(), packed.bytes.size());
        commands->writeBuffer(r.section_table, &entry, sizeof(entry), std::uint64_t{custom_index} * sizeof(entry));
        for (int face = 0; face < 6; ++face) {
            const std::vector<float> texels = sky_face(face, scenes[index].above, scenes[index].below);
            commands->writeTexture(r.sky, std::uint32_t(face), 0, texels.data(), 2 * 4 * sizeof(float));
        }
        commands->buildBottomLevelAccelStruct(r.blas, &geometry, 1);
        nvrhi::rt::InstanceDesc instance;
        instance.setBLAS(r.blas).setInstanceID(custom_index).setInstanceMask(0x01);
        commands->buildTopLevelAccelStruct(r.tlas, &instance, 1);
        commands->close();
        device->executeCommandList(commands);
        require(device->waitForIdle(), "waitForIdle");
    }

    std::vector<RowMeasured> measured(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const Row& row = rows[index];
        const SceneResources& r = resources[std::size_t(row.scene)];
        const SampleConstants constants = sample_constants(row);
        for (std::size_t technique = 0; technique < kTechniqueCount; ++technique) {
            const bool nee = technique == kWithNee;
            nvrhi::rt::State state;
            state.shaderTable = pipelines[technique].shader_table;
            state.bindings = {r.bindings[technique], pages};

            commands->open();
            commands->clearBufferUInt(counters, 0);
            commands->writeBuffer(sample_constants_buffer, &constants, sizeof(constants));
            if (nee) {
                env_importance.update(*commands, r.sky);
            }
            for (std::uint32_t sample = 0; sample < kSamplesPerPixel; ++sample) {
                // The reference mode's running mean restarts at sample 0
                // (rtxpt_minecraft.hlsl); the sample's index seeds RTXPT's
                // sample generators (Bridge::getSampleIndex). The bake gives
                // the emitters' lights the same pre-exposure.
                const MinecraftConstants minecraft = minecraft_constants(row, sample);
                commands->writeBuffer(minecraft_constants_buffer, &minecraft, sizeof(minecraft));
                if (nee) {
                    baker.upload(*commands, bake_settings(row, sample, r.emitter_rows),
                        env_importance.radiance_and_importance_map(), minecraft_constants_buffer);
                    baker.update_begin(*commands);
                    baker.update_end(*commands, nullptr, nullptr);
                }
                commands->setRayTracingState(state);
                SampleMiniConstants mini = zeroed<SampleMiniConstants>();
                mini.params.x = sample;
                commands->setPushConstants(&mini, sizeof(mini));
                commands->dispatchRays(nvrhi::rt::DispatchRaysArguments().setDimensions(kImageSize, kImageSize));
            }
            commands->copyTexture(staging, nvrhi::TextureSlice(), accumulation, nvrhi::TextureSlice());
            commands->copyBuffer(counters_readback, 0, counters, 0, 16);
            if (nee) {
                commands->copyBuffer(control_readback, 0, baker.control(), 0, sizeof(NEEAT::ControlData));
            }
            commands->close();
            const auto start = std::chrono::steady_clock::now();
            device->executeCommandList(commands);
            require(device->waitForIdle(), "waitForIdle");
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            Measured& m = measured[index][technique];
            m = read_image(device, staging, seconds);
            const auto* counter_words =
                static_cast<const std::uint32_t*>(device->mapBuffer(counters_readback, nvrhi::CpuAccessMode::Read));
            require(counter_words != nullptr, "mapBuffer");
            m.non_finite = counter_words[MINECRAFT_COUNTER_NON_FINITE_SAMPLES / 4];
            device->unmapBuffer(counters_readback);
            // The mean is in cd/m^2, the answers in the radiance the path
            // state holds, pre-exposed.
            m.mean *= row.pre_exposure;
            m.sigma *= row.pre_exposure;
            if (nee) {
                const auto* control =
                    static_cast<const NEEAT::ControlData*>(device->mapBuffer(control_readback, nvrhi::CpuAccessMode::Read));
                require(control != nullptr, "mapBuffer");
                m.active_clusters = control->ActiveLightClusterCount;
                device->unmapBuffer(control_readback);
            }
        }
    }
    Traced traced;
    traced.rows = std::move(measured);
    std::vector<GuidesMeasured> no_guides;
    traced.frame_rows = trace_game_frames(test_device, scenes, resources, frame_rows, {}, no_guides,
        renderer::rtxpt::RtxptMode::reference, colour_page, data_page, bounds_page, output, staging, commands, clouds);
    traced.realtime_rows = trace_game_frames(test_device, scenes, resources, realtime_rows, guide_rows,
        traced.guide_rows, renderer::rtxpt::RtxptMode::realtime, colour_page, data_page, bounds_page, output, staging, commands,
        clouds);
    device->waitForIdle();
    return traced;
}

// --- The rows -------------------------------------------------------------------

int run(const std::array<std::string, kTechniqueCount>& spirv_paths) {
    const dm::double3 up(0.0, 1.0, 0.0);
    const dm::double3 down(0.0, -1.0, 0.0);
    const dm::double3 north(0.0, 0.0, -1.0);
    const dm::double3 south(0.0, 0.0, 1.0);
    // Down or up at 60 degrees from the vertical, cos 0.5, toward +x.
    const dm::double3 down_60(std::sqrt(0.75), -0.5, 0.0);
    const dm::double3 up_60(std::sqrt(0.75), 0.5, 0.0);
    // Up at cos 0.8 from the vertical.
    const dm::double3 up_37(0.6, 0.8, 0.0);

    using scene::kWorldRtFlagCutout;
    using scene::kWorldRtFlagFluid;
    using scene::kWorldRtFlagLight;
    using scene::kWorldRtFlagTranslucent;
    using scene::kWorldRtLayerCutout;
    using scene::kWorldRtLayerSolid;
    using scene::kWorldRtLayerTranslucent;
    scene::GpuMaterial water = material(kWhite, kWorldRtFlagTranslucent | kWorldRtFlagFluid, kWorldRtLayerTranslucent);
    water.fluid_kind = scene::kWorldRtFluidWater;
    scene::GpuMaterial emitter = material(kWhite, kWorldRtFlagLight, kWorldRtLayerSolid);
    emitter.light_emission = 15;
    // An emitter that glows only where RADSER2's own maps mark (a torch),
    // marked all over.
    scene::GpuMaterial masked_emitter =
        material(kFlame, kWorldRtFlagLight | scene::kWorldRtFlagEmissionMasked, kWorldRtLayerSolid);
    masked_emitter.light_emission = 15;
    // One whose map marks a quadrant of it alone.
    scene::GpuMaterial quadrant_emitter =
        material(kQuadrantFlame, kWorldRtFlagLight | scene::kWorldRtFlagEmissionMasked, kWorldRtLayerSolid);
    quadrant_emitter.light_emission = 15;
    // An entity's material Minecraft draws at full brightness (an EMISSIVE
    // layer, frame/world_rt_entities.cpp): it glows, and as no entity it has
    // no light of NEE-AT's.
    scene::GpuMaterial glowing_entity = material(kWhite, 0, kWorldRtLayerSolid);
    glowing_entity.light_emission = 15;
    scene::GpuMaterial hurt_entity = glowing_entity;
    hurt_entity.color = static_cast<std::int32_t>(0xB2FF0000u);
    // A fire's card: a cut-out that glows from its front where it is opaque.
    scene::GpuMaterial fire_card = material(kCutout, kWorldRtFlagLight | kWorldRtFlagCutout, kWorldRtLayerCutout);
    fire_card.light_emission = 15;
    // A flame of level 1, white, its black-body group the flames'.
    scene::GpuMaterial dim_flame = material(kWhite, kWorldRtFlagLight, kWorldRtLayerSolid);
    dim_flame.light_emission = 1;
    dim_flame.emitter_group = renderer::material::kEmitterGroupFlame;

    // A thin non-block particle billboard with SuspendedParticle's underwater
    // sRGB tint (102, 102, 179): two-sided diffuse scattering.
    scene::GpuMaterial thin_particle =
        material(kWhite, kWorldRtFlagCutout | scene::kWorldRtFlagParticleThin, kWorldRtLayerCutout);
    thin_particle.tint_color = 0x6666B3;

    enum SceneIndex : int {
        kMirrorScene,
        kWhiteFaceScene,
        kCutoutScene,
        kWaterScene,
        kGlassScene,
        kStainedGlassScene,
        kEmitterScene,
        kFaceUnderEmittersScene,
        kMirrorUnderFaceScene,
        kGlossyMetalUnderFaceScene,
        kWaterUnderFaceScene,
        kFaceOverRingScene,
        kGlassBlocksScene,
        kRoughGlassBlocksScene,
        kEntityFaceScene,
        kParticleFaceScene,
        kDarkFaceScene,
        kGlowingCeilingScene,
        kMaskedEmitterScene,
        kGlowingEntityScene,
        kHurtEntityScene,
        kFireCardScene,
        kFlameUnderLampScene,
        kFaceUnderMaskedEmitterScene,
        kFarWhiteFaceScene,
        kFaceUnderWaterScene,
        kReliefScene,
        kReliefStepScene,
        kDisplacedReliefScene,
        kDisplacedReliefColumnsScene,
        kDisplacedShadowClearScene,
        kDisplacedShadowBlockedScene,
        kThinParticleScene,
        kParticleBehindVerticalWaterScene,
        kParticleUnderHorizontalWaterScene,
    };
    // A slab 1 m thick: its top faces up and its bottom down.
    const auto slab = [&](Slot slot) {
        const scene::GpuMaterial pane = material(slot, kWorldRtFlagTranslucent, kWorldRtLayerTranslucent);
        return std::vector<Quad>{
            {dm::double3(0.0, 0.0, 0.0), up, south, 1000.0, pane},
            {dm::double3(0.0, -1.0, 0.0), down, south, 1000.0, pane},
        };
    };
    // The white face under a square of emitters facing down, 1 m on a side
    // and 1 m above its middle: one 3/4 m on a side in a corner and seven of
    // 1/4 m around it, whose triangles NEE-AT draws at odds of their power
    // to the 0.8 (LightsBaker.hlsl, ComputeWeight). A hit that named
    // another's light would weigh its emission by the wrong odds. A triangle
    // light keeps its edges in fp16 (TriangleLight::Store), which holds
    // these sides as it holds the 1/16 m grid of Minecraft's models; one of
    // 1/3 m it shrinks by 4.9e-4 of its area.
    std::vector<Quad> face_under_emitters = {
        {dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)},
        {dm::double3(-0.125, 1.0, -0.125), down, south, 0.375, emitter},
    };
    const int quarters[7][2] = {{3, 0}, {3, 1}, {3, 2}, {3, 3}, {0, 3}, {1, 3}, {2, 3}};
    for (const auto& quarter : quarters) {
        face_under_emitters.push_back(
            {dm::double3(quarter[0] * 0.25 - 0.375, 1.0, quarter[1] * 0.25 - 0.375), down, south, 0.125, emitter});
    }
    // A floor under the white face 10 m above it, facing down.
    const auto under_face = [&](const scene::GpuMaterial& floor) {
        return std::vector<Quad>{
            {dm::double3(0.0, 0.0, 0.0), up, south, 100.0, floor},
            {dm::double3(0.0, 10.0, 0.0), down, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)},
        };
    };
    // A white face 1/64 m on a side, small not to hide the sky from the
    // ring, 1 m above a ring of white faces, facing down: the 3 x 3 squares
    // of 0.5 m about the origin but the middle one, a hole to see the face
    // through.
    std::vector<Quad> face_over_ring = {
        {dm::double3(0.0, 1.0, 0.0), down, south, 1.0 / 128.0, material(kWhiteFace, 0, kWorldRtLayerSolid)},
    };
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i != 0 || j != 0) {
                face_over_ring.push_back(
                    {dm::double3(0.5 * i, 0.0, 0.5 * j), up, south, 0.25, material(kWhiteFace, 0, kWorldRtLayerSolid)});
            }
        }
    }
    // The white face under 16 whole faces of glowing blocks facing down, 4 m
    // above it, a square 4 m on a side: the square of emitters 1 m above it
    // four times as large and as far.
    std::vector<Quad> glowing_ceiling = {
        {dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)},
    };
    for (int i = -2; i < 2; ++i) {
        for (int j = -2; j < 2; ++j) {
            glowing_ceiling.push_back({dm::double3(i + 0.5, 4.0, j + 0.5), down, south, 0.5, emitter});
        }
    }
    // A layer of vanilla glass blocks 12 m wide over a white floor: their
    // top faces up at y 2, their bottom faces down at y 1, the layer's edges
    // open.
    std::vector<Quad> glass_blocks = {
        {dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhite, 0, kWorldRtLayerSolid)},
    };
    const scene::GpuMaterial glass_block = material(kGlassBlock, kWorldRtFlagTranslucent, kWorldRtLayerTranslucent);
    for (int i = -6; i < 6; ++i) {
        for (int j = -6; j < 6; ++j) {
            glass_blocks.push_back({dm::double3(i + 0.5, 2.0, j + 0.5), up, south, 0.5, glass_block});
            glass_blocks.push_back({dm::double3(i + 0.5, 1.0, j + 0.5), down, south, 0.5, glass_block});
        }
    }
    // Same geometry and clear/painted texels, but a LabPBR map makes
    // the transmissive lobe non-delta, as on filtered glass in the mall.
    auto rough_glass_blocks = glass_blocks;
    for (auto& quad : rough_glass_blocks) {
        if (quad.material.sprite_index == kGlassBlock) quad.material.sprite_index = kRoughGlassBlock;
    }
    const std::vector<Scene> scenes = {
        {"mirror", {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kMirror, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow},
        {"white face", {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow},
        {"cut-out",
            {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kCutout, kWorldRtFlagCutout, kWorldRtLayerCutout)}},
            kAbove, kBelow},
        {"water", {{dm::double3(0.0, 0.0, 0.0), up, south, 1000.0, water}}, kAbove, kBelow},
        {"glass slab", slab(kGlass), kAbove, kBelow},
        {"stained glass slab", slab(kStainedGlass), kAbove, kBelow},
        {"emitter", {{dm::double3(0.0, 0.0, 0.0), south, up, 1.0, emitter}}, kBlack, kBlack},
        {"face under emitters", face_under_emitters, kBlack, kBlack},
        {"mirror under a face", under_face(material(kMirror, 0, kWorldRtLayerSolid)), kAbove, kBelow},
        {"glossy metal under a face", under_face(material(kGlossyMetal, 0, kWorldRtLayerSolid)), kAbove, kBelow},
        {"water under a face", under_face(water), kAbove, kBelow},
        {"face over a ring", face_over_ring, kAbove, kBelow},
        {"glass blocks over a floor", glass_blocks, kAbove, kBelow},
        {"rough glass over a floor", rough_glass_blocks, kAbove, kBelow},
        // The white face as an entity's, then as a particle's, which was
        // 0.25 m along x the frame before.
        {"entity's face", {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow, scene::kEntityFrameCustomIndex, dm::double3(0.25, 0.0, 0.0)},
        {"particle's face", {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow, scene::kParticleFrameCustomIndex, dm::double3(0.25, 0.0, 0.0)},
        {"white face in the dark",
            {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)}}, kBlack, kBlack},
        {"white face under a glowing ceiling", glowing_ceiling, kBlack, kBlack},
        {"masked emitter", {{dm::double3(0.0, 0.0, 0.0), south, up, 1.0, masked_emitter}}, kBlack, kBlack},
        {"entity's glowing face", {{dm::double3(0.0, 0.0, 0.0), south, up, 1.0, glowing_entity}}, kBlack, kBlack,
            scene::kEntityFrameCustomIndex},
        {"entity's hurt glowing face", {{dm::double3(0.0, 0.0, 0.0), south, up, 1.0, hurt_entity}}, kBlack, kBlack,
            scene::kEntityFrameCustomIndex},
        // The fire's card facing south under the sky, its u running toward
        // -x: opaque where x < 0.
        {"fire's card", {{dm::double3(0.0, 0.0, 0.0), south, up, 1.0, fire_card}}, kAbove, kBelow},
        // The dim flame facing south in the dark, and a lamp 1.5 m on a side
        // over the space before it, 2.5 m up, facing down.
        {"flame under a lamp",
            {{dm::double3(0.0, 0.0, 0.0), south, up, 1.0, dim_flame},
                {dm::double3(0.0, 2.5, 1.0), down, south, 0.75, emitter}},
            kBlack, kBlack},
        // The white face under a face 2 m on a side facing down, whose map
        // marks the quadrant over the face's middle to glow (u from -x, v
        // against +z): the square of emitters, cut by the face's diagonal.
        {"face under a masked emitter",
            {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(0.5, 1.0, -0.5), down, south, 1.0, quadrant_emitter}},
            kBlack, kBlack},
        // The white face 20 000 m out along x and z, where a float's step is
        // 1/512 m.
        {"white face far out",
            {{dm::double3(20000.0, 0.0, 20000.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow},
        // The white face 1 m under the water's surface, a boat's floor.
        {"white face under water",
            {{dm::double3(0.0, 0.0, 0.0), up, south, 1000.0, water},
                {dm::double3(0.0, -1.0, 0.0), up, south, 100.0, material(kWhiteFace, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow},
        // A 1 m block face recessed 25 cm by its LabPBR height map, red on
        // u < 0.5 and green on u >= 0.5 (u along +x).
        {"relief face",
            {{dm::double3(0.0, 0.0, 0.0), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow},
        // Same 1 m face with a per-texel step at u = 0.5: red recessed 25 cm,
        // green flush at the top, creating a crisp vertical wall facing -x.
        {"relief vertical step",
            {{dm::double3(0.0, 0.0, 0.0), up, south, 0.5, material(kReliefStep, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow},
        // One section of three block faces on the lattice, whose corners are at
        // whole metres: two adjacent coplanar relief faces (x from 0 to 1 and
        // 1 to 2, z from 0 to 1) and a white face beside them (x from 2 to 3),
        // whose texture has no heights. Ultra's relief surface carves the first
        // two blocks into geometry of their own, closed against each other
        // along x = 1, and leaves the third flat.
        {"displaced relief face and a white face",
            {{dm::double3(0.5, 0.0, 0.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(1.5, 0.0, 0.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(2.5, 0.0, 0.5), up, south, 0.5, material(kWhiteFace, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow, 0, dm::double3(0.0, 0.0, 0.0), true,
            renderer::rtxpt::RtxptReliefFilter::automatic, kDisplacedReliefColumnsScene},
        // Same carved relief in columns mode (exercises MinecraftReliefIntersectionColumns),
        // plus a vertical-step block separated along z. A path top 1/16 m
        // down meets the recessed floor and front at x=1. Two small faces
        // behind the path catch views above it through each carving.
        {"displaced relief columns and vertical step",
            {{dm::double3(0.5, 0.0, 0.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(0.5, -0.5, 0.0), north, down, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(1.5, -0.0625, 0.5), up, south, 0.5, material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(2.5, -0.03125, 0.125), dm::double3(-1.0, 0.0, 0.0), down, 0.025,
                    material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(2.5, -0.03125, 0.5), dm::double3(-1.0, 0.0, 0.0), down, 0.025, material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(0.5, 0.0, 2.5), up, south, 0.5, material(kReliefStep, 0, kWorldRtLayerSolid)},
                // A horizontal cutout 0.4 model units above ground meets
                // the front of a log. The adjacent block has a solid shelf.
                {dm::double3(8.5, -0.5, 6.0), north, down, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(8.5, -0.975, 5.5), up, south, 0.5, material(kCutout, kWorldRtFlagCutout, kWorldRtLayerCutout)},
                {dm::double3(10.5, -0.5, 6.0), north, down, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(10.5, -0.975, 5.5), up, south, 0.5, material(kWhiteFace, 0, kWorldRtLayerSolid)},
                // Three sand blocks around an open cell. Only the diagonal
                // block's top shows. Each exposed face cuts back by 25 cm.
                {dm::double3(4.5, -0.5, 5.0), north, down, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(5.0, -0.5, 4.5), dm::double3(-1.0, 0.0, 0.0), down, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(4.5, 0.0, 5.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(5.5, 0.0, 4.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(5.5, 0.0, 5.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(4.5, -1.0, 4.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)}},
            kAbove, kBelow, 0, dm::double3(0.0, 0.0, 0.0), true, renderer::rtxpt::RtxptReliefFilter::columns},
        // Shadow visibility through a carved shell box (columns mode): receiver at x=0.5 facing +x,
        // emitter at x=4.5 facing -x, standalone carved block at x in [2,3] y in [-1,0] (with its
        // flat -x/+x sides so both sides open onto air and are cut away by the top carving). With
        // kRelief recessed 25 cm, y=-0.125 is clear air inside the shell AABB -> unblocked direct light.
        {"displaced shadow clear through recessed shell",
            {{dm::double3(0.5, -0.125, 0.5), dm::double3(1.0, 0.0, 0.0), down, 0.0625,
                 material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(2.5, 0.0, 0.5), up, south, 0.5, material(kRelief, 0, kWorldRtLayerSolid)},
                {dm::double3(2.0, -0.5, 0.5), dm::double3(-1.0, 0.0, 0.0), down, 0.5,
                    material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(3.0, -0.5, 0.5), dm::double3(1.0, 0.0, 0.0), down, 0.5,
                    material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(4.5, -0.125, 0.5), dm::double3(-1.0, 0.0, 0.0), down, 0.0625, emitter}},
            kBlack, kBlack, 0, dm::double3(0.0, 0.0, 0.0), true, renderer::rtxpt::RtxptReliefFilter::columns},
        // Same geometry with kReliefStep (x in [2.5, 3] flush solid to y=0): shadow ray passes the
        // cut-away -x flat face and recessed half, then hits the carved step at x=2.5 -> blocked (0).
        {"displaced shadow blocked by carved step",
            {{dm::double3(0.5, -0.125, 0.5), dm::double3(1.0, 0.0, 0.0), down, 0.0625,
                 material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(2.5, 0.0, 0.5), up, south, 0.5, material(kReliefStep, 0, kWorldRtLayerSolid)},
                {dm::double3(2.0, -0.5, 0.5), dm::double3(-1.0, 0.0, 0.0), down, 0.5,
                    material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(3.0, -0.5, 0.5), dm::double3(1.0, 0.0, 0.0), down, 0.5,
                    material(kWhiteFace, 0, kWorldRtLayerSolid)},
                {dm::double3(4.5, -0.125, 0.5), dm::double3(-1.0, 0.0, 0.0), down, 0.0625, emitter}},
            kBlack, kBlack, 0, dm::double3(0.0, 0.0, 0.0), true, renderer::rtxpt::RtxptReliefFilter::columns},
        // Thin downward-facing tinted particle viewed from below against a dark
        // lower hemisphere and lit sky above: transmits half the sky radiance
        // multiplied by its single-decoded sRGB tint.
        {"thin particle, backlit",
            {{dm::double3(0.0, 0.0, 0.0), down, south, 100.0, thin_particle}},
            kAbove, kBlack, scene::kParticleFrameCustomIndex},
        // Rising bubble inside a vertical waterfall column (z = 1 water front,
        // z = 0 particle moving up by 1/128 m -> toPrevPosW = (0, -1/128, 0),
        // exact in fp16 as DenoisingLayer packs world motion).
        {"particle behind vertical water",
            {{dm::double3(0.0, 0.0, 1.0), south, up, 100.0, water},
                {dm::double3(0.0, 0.0, 0.0), south, up, 100.0, thin_particle}},
            kAbove, kBelow, scene::kParticleFrameCustomIndex, dm::double3(0.0, -1.0 / 128.0, 0.0)},
        // Moving particle under a horizontal water top (y = 0 water, y = -1
        // particle moving along x by -1/128 m -> toPrevPosW = (1/128, 0, 0)).
        {"particle under horizontal water",
            {{dm::double3(0.0, 0.0, 0.0), up, south, 100.0, water},
                {dm::double3(0.0, -1.0, 0.0), up, south, 100.0, thin_particle}},
            kAbove, kBelow, scene::kParticleFrameCustomIndex, dm::double3(1.0 / 128.0, 0.0, 0.0)},
    };

    // The cut-out's u runs along x (cross(up, south)): from -100 at u 0 to
    // 100 at u 1, clear below u 0.5. A ray down at 60 degrees from 10 m up
    // meets the quad sqrt(3) * 10 m further along x.
    const double reach = std::sqrt(3.0) * 10.0;

    const double n_water = fp16(1.333);  // kWaterIor, as ShadingData packs it
    const double n_glass = fp16(1.5);    // DielectricIor of LabPBR's F0 0.04
    const double r_water = fresnel_dielectric(1.0 / n_water, 0.5);
    const double r_water_inside = fresnel_dielectric(n_water, 0.8);
    const double r_glass = fresnel_dielectric(1.0 / n_glass, 0.5);
    // A slab's inner reflections summed, both faces meeting the same
    // angles: R + (1 - R)^2 t R / (1 - R^2) reflected and
    // (1 - R)^2 t / (1 - R^2) through, where t is what a pass through the
    // slab keeps of its stain. RTXPT lets sqrt(t) through each face
    // (FalcorBSDF::__init), and the bridge's t is a pass through a pane as
    // vanilla blends it, 1 - alpha (1 - colour) (TranslucentPass).
    const auto slab_answer = [&](dm::double3 t, dm::double3 below) {
        const double inner = (1.0 - r_glass) / (1.0 + r_glass);
        return kAbove * (dm::double3(r_glass, r_glass, r_glass) + t * (r_glass * inner)) + below * t * inner;
    };
    const double alpha = kPaneAlpha / 255.0;
    dm::double3 stain;
    for (int c = 0; c < 3; ++c) {
        stain[c] = bsdf_colour(1.0 - alpha * (1.0 - srgb_to_linear(kStain[c] / 255.0)));
    }
    // Under water, 10 m deep and looking up at cos 0.8, 12.5 m to the
    // surface: absorption coefficients that keep 1/4, 1/2 and 3/4 of the
    // light, which the throughput holds exactly.
    const double depth = 12.5;
    const dm::double3 kept(0.25, 0.5, 0.75);
    const dm::double3 absorption(-std::log(kept.x) / depth, -std::log(kept.y) / depth, -std::log(kept.z) / depth);
    // And as much again 10 m down to the white face. The face is lit by the
    // sky above as it is in air: neither a path that misses inside water nor
    // a ray of NEE's is absorbed (PathTracer::HandleMiss, PathTracerNEE.hlsli).
    const double face_depth = 10.0;
    const dm::double3 face_absorption(
        -std::log(kept.x) / face_depth, -std::log(kept.y) / face_depth, -std::log(kept.z) / face_depth);
    // A white texel at level 15 (scene/section_hit_blob.h), pre-exposed to
    // 100. ShadingData keeps emission in 10 bits of log2(1 + e) over
    // [0, 1e6] (Packing.hlsli, PackEmissionRGB10Log): within half a step.
    const double level_15 = scene::emitter_luminance(15);
    const double emission_precision = std::exp2(19.931570012018494 / 1023.0 / 2.0) - 1.0;
    // The face under the emitters, which shine e, a value of that packing,
    // lit by them directly: from 20 m, where NEE-AT draws their 16
    // triangles one by one, and from 400 m, where it draws them as one
    // cluster. It does so past 141 m (LightsBaker.hlsl,
    // IsLightClusterActive): 3000 (0.71 m / distance)^2 b^0.5 < 1, where b,
    // 2828 / 16, is how much brighter the cluster's lights are than the mean
    // of all 2828, the sky's 2812 black.
    const double e = std::exp2(51.0 * 19.931570012018494 / 1023.0) - 1.0;
    const dm::double3 near_eye = down_60 * -20.0;
    const dm::double3 far_eye = down_60 * -400.0;

    const auto start = std::chrono::steady_clock::now();
    const double white_face = white_albedo(1.0 - 128.0 / 255.0, 1.0);
    const double white_rough = white_albedo(1.0, 0.5);
    const double square_near = square_reflection_seen(1.0 - 128.0 / 255.0, near_eye);
    const double square_far = square_reflection_seen(1.0 - 128.0 / 255.0, far_eye);
    const double ring = ring_reflection(1.0 - 128.0 / 255.0);
    const double quadrature_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    // Rows the game's frame traces again.
    const Row sky_above = {"sky above", kMirrorScene, dm::double3(0.0, 1.0, 0.0), up_60, kAbove, kExact};
    const Row white_face_from_above = {"white face, rough 0.5, cos 1.0", kWhiteFaceScene, dm::double3(0.0, 10.0, 0.0),
        down, kAbove * white_face, kSampled};
    const Row under_emitters_near = {"white face under emitters, 20 m", kFaceUnderEmittersScene, near_eye, down_60,
        dm::double3(1.0, 1.0, 1.0) * (e * square_near), kNeePacked, MINECRAFT_MATERIAL_OPAQUE,
        dm::double3(0.0, 0.0, 0.0), e / level_15, 1, 0};
    // The same light from a face whose map marks the square's place alone:
    // drawn over its cells, and its glow met where they are, its answer is
    // the square's.
    Row under_masked_near = under_emitters_near;
    under_masked_near.name = "white face under a masked emitter, 20 m";
    under_masked_near.scene = kFaceUnderMaskedEmitterScene;
    // The white face in the dark under the flashlight alone, 100 cd 2 m
    // above it, pointing down, its beam 40 degrees wide: seen from the
    // flashlight at the beam's middle, and at the angle where the beam has
    // half faded in, smoothstep(cos 20, cos 16, cos t) = 1/2. The paths take
    // the beam's edge from the frame's float cosines (minecraft_nee.hlsli,
    // FlashlightBeam), NEE-AT's half-float cone holding the whole beam, and
    // RTXPT keeps the light's radiance as it keeps a triangle light's
    // (kNeePacked). The face sends back f cos I s / d^2.
    const dm::double3 lamp_eye(0.0, 2.0, 0.0);
    const double lamp = 100.0;
    const double beam_edge_cos = float(std::cos(40.0 * kPi / 360.0));
    const double beam_full_cos = float(std::cos(40.0 * 0.8 * kPi / 360.0));
    const double beam_edge = beam_edge_cos;
    const double beam_softness = beam_full_cos - beam_edge_cos;
    const auto lit_by_lamp = [&](const dm::double3 p, const double beam) {
        const dm::double3 to_lamp = lamp_eye - p;
        const double distance_sq = dm::dot(to_lamp, to_lamp);
        const dm::double3 l = to_lamp / std::sqrt(distance_sq);
        return dm::double3(1.0, 1.0, 1.0)
            * (white_bsdf(127.0 / 255.0, up, l, l) * dm::dot(up, l) * lamp * beam / distance_sq);
    };
    const double half_lit = std::acos(beam_edge + 0.5 * beam_softness);
    const dm::double3 half_lit_point(2.0 * std::tan(half_lit), 0.0, 0.0);
    // The same light 4 times as large and as far: the white face under a
    // ceiling of 16 whole faces 4 m above it, from 80 m. Merged into one
    // rectangle (scene/emitter_merge.h) or drawn face by face, its answer
    // is the square's; a hit on the ceiling names the light holding it.
    Row ceiling_merged = {"white face under 16 faces, merged", kGlowingCeilingScene, near_eye * 4.0, down_60,
        dm::double3(1.0, 1.0, 1.0) * (e * square_near), kNeePacked, MINECRAFT_MATERIAL_OPAQUE,
        dm::double3(0.0, 0.0, 0.0), e / level_15, 1, 0};
    ceiling_merged.merged_light_distance = 0.0;
    Row ceiling_by_face = ceiling_merged;
    ceiling_by_face.name = "white face under 16 faces, by face";
    ceiling_by_face.merged_light_distance = 1.0e9;
    Row flashlight_middle = {"white face, flashlight, middle", kDarkFaceScene, lamp_eye, down,
        lit_by_lamp(dm::double3(0.0, 0.0, 0.0), 1.0), kNeePacked};
    flashlight_middle.flashlight = lamp;
    Row flashlight_half_lit = {"white face, flashlight, half lit", kDarkFaceScene, lamp_eye,
        half_lit_point - lamp_eye, lit_by_lamp(half_lit_point, 0.5), kNeePacked};
    flashlight_half_lit.flashlight = lamp;
    // In the dark, a white face shows the lightmap's floor and nothing else lights it.
    Row in_ambient_light = {"white face in ambient light", kDarkFaceScene, dm::double3(0.0, 2.0, 0.0), down,
        dm::double3(100.0, 50.0, 25.0), emission_precision};
    in_ambient_light.ambient_light = dm::double3(100.0, 50.0, 25.0);
    // And through its real-time passes.
    const Row mirror = {"mirror, cos 0.5", kMirrorScene, dm::double3(0.0, 1.0, 0.0), down_60, kAbove, kExact};
    // The camera's ray goes 2 m to the mirror, half of a fog 4 m deep (Minecraft's
    // linear_fog_value).
    Row mirror_in_fog = mirror;
    mirror_in_fog.name = "mirror, half in fog";
    mirror_in_fog.expected = (kAbove + dm::double3(50.0, 40.0, 30.0)) * 0.5;
    mirror_in_fog.fog_colour = dm::float4(50.0f, 40.0f, 30.0f, 1.0f);
    mirror_in_fog.fog_distances = dm::float4(0.0f, 4.0f, 0.0f, 0.0f);
    mirror_in_fog.tolerance = kRounded;
    // The white face from above at a chunks' edge twice as far as it: half of it fades into
    // the sky behind it, which a frame's cube holds alike all around (the sky above).
    Row face_at_the_edge = white_face_from_above;
    face_at_the_edge.name = "white face from above, at the chunks' edge";
    face_at_the_edge.expected = (white_face_from_above.expected + kAbove) * 0.5;
    face_at_the_edge.fog_distances = dm::float4(0.0f, 0.0f, 0.0f, float(2.0 * white_face_from_above.eye.y));
    face_at_the_edge.tolerance = kRounded;
    const Row white_face_under_water = {"white face under water, 10 m", kWhiteFaceScene, dm::double3(0.0, 10.0, 0.0),
        down, kept * kAbove * white_face, kSampled, MINECRAFT_MATERIAL_WATER, face_absorption};
    // The face 1 m under water inside a boat's water mask, which no water's
    // surface shows in: it lies as in air, the camera's ray, the paths from
    // the face and NEE's shadow rays passing the surface alike.
    Row face_in_a_boat = white_face_from_above;
    face_in_a_boat.name = "white face under water, inside a boat's water mask";
    face_in_a_boat.scene = kFaceUnderWaterScene;
    face_in_a_boat.water_mask = true;
    const Row emitter_front = {"emitter, front", kEmitterScene, dm::double3(0.0, 0.0, 10.0), north,
        dm::double3(100.0, 100.0, 100.0), emission_precision, MINECRAFT_MATERIAL_OPAQUE, dm::double3(0.0, 0.0, 0.0),
        100.0 / level_15};
    // The same light from an emitter whose glow its map marks, with no pack
    // carrying specular maps, as in vanilla.
    Row masked_front = emitter_front;
    masked_front.name = "masked emitter, front, vanilla's packs";
    masked_front.scene = kMaskedEmitterScene;
    masked_front.material_features = 0;
    // And from an entity's face Minecraft draws at full brightness.
    Row glowing_entity_front = emitter_front;
    glowing_entity_front.name = "entity's glowing face, front";
    glowing_entity_front.scene = kGlowingEntityScene;
    // Hurt, its white texel keeps its share 178/255 of its sRGB value over
    // vanilla's red (entity.fsh: mix(overlay.rgb, color.rgb, overlay.a)).
    Row hurt_entity_front = emitter_front;
    hurt_entity_front.name = "entity's glowing face, hurt";
    hurt_entity_front.scene = kHurtEntityScene;
    hurt_entity_front.expected =
        dm::double3(100.0, 100.0 * srgb_to_linear(178.0 / 255.0), 100.0 * srgb_to_linear(178.0 / 255.0));
    // A fire's card from behind, through an opaque texel and looking down a
    // little: the ray passes the card's back and meets the sky below it.
    const Row fire_card_back = {"fire's card, back", kFireCardScene, dm::double3(-0.5, 0.5, -10.0),
        dm::double3(0.0, -0.05, 1.0) * (1.0 / std::sqrt(1.0025)), kBelow, kExact};
    // The dim flame under the lamp gives off its own light alone.
    Row flame_under_lamp = emitter_front;
    flame_under_lamp.name = "flame under a lamp, front";
    flame_under_lamp.scene = kFlameUnderLampScene;
    flame_under_lamp.pre_exposure = 100.0 / scene::emitter_luminance(1);
    // Under the clouds (minecraft_clouds.hlsli): the camera's own ray meets
    // the sky as the cube holds it, which in the game the overlay lays the
    // clouds over; a ray past it, off the mirror, meets the clouds' light and
    // what they let through of the sky; and the white face's light, NEE's
    // samples of the sky and its paths' misses alike, is the clouded sky's.
    Row sky_above_clouds = sky_above;
    sky_above_clouds.name = "sky above, under clouds";
    sky_above_clouds.clouds = true;
    Row mirror_clouds = mirror;
    mirror_clouds.name = "mirror under clouds, cos 0.5";
    mirror_clouds.expected = under_clouds(kAbove);
    mirror_clouds.clouds = true;
    Row white_face_clouds = white_face_from_above;
    white_face_clouds.name = "white face under clouds, rough 0.5, cos 1.0";
    white_face_clouds.expected = under_clouds(kAbove) * white_face;
    white_face_clouds.clouds = true;
    std::vector<Row> rows = {
        sky_above,
        {"sky below, past the mirror", kMirrorScene, dm::double3(300.0, 1.0, 0.0), down_60, kBelow, kExact},
        mirror,
        white_face_from_above,
        white_face_under_water,
        face_in_a_boat,
        {"cut-out, clear texels, cos 0.5", kCutoutScene, dm::double3(-50.0 - reach, 10.0, 0.0), down_60, kBelow,
            kExact},
        {"cut-out, opaque texels, cos 0.5", kCutoutScene, dm::double3(50.0 - reach, 10.0, 0.0), down_60,
            kAbove * white_rough, kSampled},
        {"water from above, cos 0.5", kWaterScene, dm::double3(0.0, 10.0, 0.0), down_60,
            kAbove * r_water + kBelow * (1.0 - r_water), kSampled},
        {"water from below, cos 0.8", kWaterScene, dm::double3(0.0, -10.0, 0.0), up_37,
            kept * (kBelow * r_water_inside + kAbove * (1.0 - r_water_inside)), kSampled, MINECRAFT_MATERIAL_WATER,
            absorption},
        {"water from below, cos 0.5 (TIR)", kWaterScene, dm::double3(0.0, -10.0, 0.0), up_60, kBelow, kExact,
            MINECRAFT_MATERIAL_WATER},
        {"glass slab, cos 0.5", kGlassScene, dm::double3(0.0, 10.0, 0.0), down_60,
            slab_answer(dm::double3(1.0, 1.0, 1.0), kBelow), kSampled},
        {"stained glass slab, cos 0.5", kStainedGlassScene, dm::double3(0.0, 10.0, 0.0), down_60,
            slab_answer(stain, kBelow), kRounded},
        emitter_front,
        masked_front,
        glowing_entity_front,
        hurt_entity_front,
        fire_card_back,
        flame_under_lamp,
        in_ambient_light,
        {"emitter, back", kEmitterScene, dm::double3(0.0, 0.0, -10.0), south, kBlack, kExact,
            MINECRAFT_MATERIAL_OPAQUE, dm::double3(0.0, 0.0, 0.0), 100.0 / level_15},
        under_emitters_near,
        under_masked_near,
        {"white face under emitters, 400 m", kFaceUnderEmittersScene, far_eye, down_60,
            dm::double3(1.0, 1.0, 1.0) * (e * square_far), kNeePacked, MINECRAFT_MATERIAL_OPAQUE,
            dm::double3(0.0, 0.0, 0.0), e / level_15, 1, 1},
        sky_above_clouds,
        mirror_clouds,
        white_face_clouds,
        {"thin particle, backlit, tinted", kThinParticleScene, dm::double3(0.0, -2.0, 0.0), up,
            kAbove * dm::double3(bsdf_colour(srgb_to_linear(102.0 / 255.0)),
                         bsdf_colour(srgb_to_linear(102.0 / 255.0)), bsdf_colour(srgb_to_linear(179.0 / 255.0)))
                * 0.5,
            kRounded},
    };
    // Direct NEE shadow visibility through a carved shell AABB in columns mode
    // (ReliefVisibilityIntersectionColumns): 0.125 x 0.125 m emitter 4 m away
    // along +x at normal incidence (solid angle 1/1024 sr).
    const dm::double3 east(1.0, 0.0, 0.0);
    const dm::double3 west(-1.0, 0.0, 0.0);
    const double displaced_shadow_radiance = e * white_bsdf(127.0 / 255.0, east, east, east) * (1.0 / 1024.0);
    const Row displaced_shadow_clear = {"displaced relief shadow, clear", kDisplacedShadowClearScene,
        dm::double3(1.0, -0.125, 0.5), west,
        dm::double3(1.0, 1.0, 1.0) * displaced_shadow_radiance, kNeePacked, MINECRAFT_MATERIAL_OPAQUE,
        dm::double3(0.0, 0.0, 0.0), e / level_15, 1, 0};
    const Row displaced_shadow_blocked = {"displaced relief shadow, blocked", kDisplacedShadowBlockedScene,
        dm::double3(1.0, -0.125, 0.5), west, kBlack, kExact, MINECRAFT_MATERIAL_OPAQUE,
        dm::double3(0.0, 0.0, 0.0), e / level_15, 1, 0};
    const std::vector<Row> frame_rows = {sky_above, white_face_from_above, under_emitters_near, flashlight_middle,
        flashlight_half_lit, ceiling_merged, ceiling_by_face, white_face_clouds, displaced_shadow_clear,
        displaced_shadow_blocked};
    // The white face over the ring, seen head on from 5 m under the ring
    // through its hole: its paths end at their first diffuse bounce, and
    // what the ring reflects of the sky reaches the face only out of SHaRC's
    // cache. The fill takes the cache's light where a path's cone is wider
    // than 3.5 of its voxels (SharcQueryHit): on the ring, about 5 m from
    // the camera, voxels of 4/35 m (HashGridGetVoxelSize), where the cone
    // the face's bounce opens, 0.6 rad or more toward the ring, is 0.63 m
    // wide or more. The training's paths, 256 a frame, fill the ring's
    // voxels over the 64 frames before those measured. A voxel holds the
    // mean of what the ring reflects toward the face along the paths that
    // met it, as the fill's paths meet it, and the ring's albedo is within
    // 3e-3 of flat over its directions: their mean is the answer. The
    // pre-exposure of 64 makes the training's rounding down of each deposit
    // to 1e-3 (SharcAddVoxelData) 2.3e-5 of the dimmest channel's answer.
    Row face_over_ring_row = {"white face over a ring, SHaRC", kFaceOverRingScene, dm::double3(0.0, -5.0, 0.0), up,
        kAbove * (64.0 * ring), kCached, MINECRAFT_MATERIAL_OPAQUE, dm::double3(0.0, 0.0, 0.0), 64.0};
    face_over_ring_row.diffuse_bounces = 0;
    face_over_ring_row.warmup = 64;
    // The same, its warm-up shown 2 stops brighter: the cache, filled at
    // that pre-exposure, rescaled to the row's before its first frame reads
    // it. Two stops move the pre-exposure, which holds within one, and keep
    // the warm-up's light under the training's firefly filter, 1178 in the
    // frame's units (preExposedGrayLuminance 1), which four would reach.
    Row exposure_step_row = face_over_ring_row;
    exposure_step_row.name = "white face over a ring, SHaRC, 2 stops down";
    exposure_step_row.warmup_exposure = 4.0 * 64.0;
    // The white floor 7 m below, seen through a clear texel of a glass
    // block's top face and the one under it, 64 frames into the cache, with
    // the game's 14 bounces. The blocks' clear texels are delta glass, their
    // frames' opaque texels a paint of albedo about 0.8, and both meet the
    // training's paths in the same voxels. The fill's 2 diffuse bounces cut
    // the light the floor and the blocks reflect between them; the cache
    // gives some of it back and never more: the floor's light lies between
    // its light at 2 diffuse bounces and its light converged, at 20 (a round
    // trip between floor and blocks keeps about a quarter of the light),
    // both as reference mode traces them with the rows below.
    Row floor_under_glass = {"floor under glass blocks, SHaRC", kGlassBlocksScene, dm::double3(0.5, 7.0, 0.5), down,
        kBlack, 0.0, MINECRAFT_MATERIAL_OPAQUE, dm::double3(0.0, 0.0, 0.0), 64.0, 14};
    floor_under_glass.warmup = 64;
    Row floor_under_glass_converged = floor_under_glass;
    floor_under_glass_converged.bounces = 20;
    floor_under_glass_converged.diffuse_bounces = 20;
    Row rough_glass = floor_under_glass;
    rough_glass.scene = kRoughGlassBlocksScene;
    rough_glass.name = "floor under rough glass, SHaRC";
    Row rough_glass_converged = floor_under_glass_converged;
    rough_glass_converged.scene = rough_glass.scene;
    rough_glass_converged.name = rough_glass.name;
    // The frame's sky is the scene's above everywhere (trace_game_frames):
    // the slab lets it through from below too.
    const std::vector<Row> realtime_rows = {mirror, mirror_in_fog, face_at_the_edge, white_face_from_above,
        {"stained glass slab, cos 0.5", kStainedGlassScene, dm::double3(0.0, 10.0, 0.0), down_60,
            slab_answer(stain, kAbove), kRounded},
        white_face_under_water, emitter_front, face_over_ring_row, exposure_step_row, flashlight_middle,
        mirror_clouds, white_face_clouds, floor_under_glass, rough_glass};
    // The real-time guides. A white face 10 m below, seen head on: its
    // normal up, its texel's roughness (white_albedo's), white's diffuse
    // albedo and GGX's specular albedo at F0 0.04. The same face 60 degrees
    // wide, the camera moved 0.25 m along x between its frames: every pixel
    // at a depth of 10 m, moved -0.25 m * 64 px / (2 * 10 m * tan 30
    // degrees) = -1.386 px along the image's x (window). The sky above, the
    // camera moved as much: at the sky's depth, 65504 (ngx/dlss_rr.h), and
    // moved only as the camera turns. In these the reflections move as the
    // pixel: no layer reflects sharply.
    // A mirror and a glossy metal 5 m below, the white face 10 m above them,
    // the camera moved as much. Through the mirror the camera sees the
    // face's image 15 m away, at that depth, which moves -0.924 px. The
    // metal, seen 0.1 rad wide, where its specular hit distances differ by
    // less than 0.3% across the image, moves -31.97 px at 5 m, and its
    // reflection, the face's image, -10.66 px. The fill samples one path a
    // pixel off it about the mirror direction, whose length GGX's tail
    // draws out by 4.4e-4 on average (quadrature, at V = N): 2.9e-4 of the
    // image's motion, under the 0.1% its mean is held to. Water there moves
    // at its surface, -2.771 px, and its reflection, the face's image, as
    // the mirror's. The emitter's front, 10 m away and still: the one
    // surface that emits.
    const dm::double3 face_eye(0.0, 10.0, 0.0);
    const dm::double3 sky_eye(0.0, 1.0, 0.0);
    const dm::double3 under_face_eye(0.0, 5.0, 0.0);
    const dm::double3 moved(0.25, 0.0, 0.0);
    const double wide = kPi / 3.0;
    const double narrow = 0.1;
    const double face_roughness = 127.0 / 255.0;
    const dm::double3 face_point = face_eye + down * 10.0;
    const dm::double3 floor_point = under_face_eye + down * 5.0;
    const dm::double3 face_image = under_face_eye + down * 15.0;
    const auto motion = [&](dm::double3 eye, double fov, dm::double3 p) {
        return window(eye - moved, down, fov, p) - window(eye, down, fov, p);
    };
    const dm::double2 still(0.0, 0.0);
    // A face that moved, as the still camera sees it: where it was less
    // where it is.
    const auto face_motion = [&](const SceneIndex face) {
        return window(face_eye, down, wide, face_point + scenes[face].motion) - window(face_eye, down, wide, face_point);
    };
    GuideRow glossy_metal = {"glossy metal under a face, camera moved", kGlossyMetalUnderFaceScene,
        under_face_eye - moved, under_face_eye, down, narrow, 5.0, motion(under_face_eye, narrow, floor_point),
        motion(under_face_eye, narrow, face_image)};
    glossy_metal.reflections_sampled = true;
    GuideRow emitter_still = {"emitter, front", kEmitterScene, emitter_front.eye, emitter_front.eye, north,
        kFieldOfView, 10.0, still, still};
    emitter_still.emits = true;
    // The floor under the glass blocks, seen through a block's clear texels
    // 0.01 rad wide, the camera moved 1 cm along x. Past the metre of glass
    // (n 1.5) the camera sees the floor's image at its apparent depth, the
    // glass shortened to 1 / 1.5 of its thickness (Hecht, Optics, 5.2.3:
    // paraxial, within 2.5e-5 over a field 5e-3 rad wide): 5 + 1 / 1.5 + 1 m
    // away, where the frame before saw the same floor. Its reflections lie
    // on the floor's rough face, so they move as it does.
    const dm::double3 glass_eye(0.5, 7.0, 0.5);
    const dm::double3 nudged(0.01, 0.0, 0.0);
    const double glass_fov = 0.01;
    const double apparent_depth = 5.0 + 1.0 / 1.5 + 1.0;
    const dm::double3 floor_image = glass_eye + down * apparent_depth;
    const dm::double2 floor_image_motion =
        window(glass_eye - nudged, down, glass_fov, floor_image) - window(glass_eye, down, glass_fov, floor_image);
    // The face, the camera moved as before, a frame 3 m away dropped
    // between: the motion runs to the frame submitted.
    GuideRow face_after_dropped_frame = {"white face, a frame between dropped", kWhiteFaceScene, face_eye - moved,
        face_eye, down, wide, 10.0, motion(face_eye, wide, face_point), motion(face_eye, wide, face_point)};
    face_after_dropped_frame.dropped_eye = face_eye + dm::double3(3.0, 0.0, 0.0);
    const GuideRow floor_under_glass_guides = {"floor under glass blocks, camera moved", kGlassBlocksScene,
        glass_eye - nudged, glass_eye, down, glass_fov, apparent_depth, floor_image_motion, floor_image_motion};
    // The far face 2 m below the camera, moved as before: both eyes are
    // floats, so the answer is the frame's own. Projected through the
    // world's coordinates, the motion there is off by rounding at 1/512 m.
    const dm::double3 far_out_eye(20000.0, 2.0, 20000.0);
    const dm::double3 far_out_point = far_out_eye + down * 2.0;
    const GuideRow far_face = {"white face 20 km out, camera moved", kFarWhiteFaceScene, far_out_eye - moved,
        far_out_eye, down, wide, 2.0, motion(far_out_eye, wide, far_out_point), motion(far_out_eye, wide, far_out_point)};
    // A 1 m relief face recessed 25 cm, seen at 45 degrees toward +x hitting
    // the flat face at x = -0.1 (u = 0.4, red): relief marches +0.25 m along
    // +x to x = +0.15 (u = 0.65, green) and 0.25 * sqrt(2) further along the
    // ray, so the depth and the motion vector follow the recessed point, as
    // they follow Ultra's carved floor there (below).
    const dm::double3 down_45 = dm::normalize(dm::double3(1.0, -1.0, 0.0));
    const dm::double3 relief_eye(-2.1, 2.0, 0.0);
    const dm::double3 relief_step(0.0, 0.0, 1.0 / 512.0);
    const double relief_fov = 1.0e-3;
    const double relief_depth = 2.25 * std::sqrt(2.0);
    const dm::double3 relief_point = relief_eye + down_45 * relief_depth;
    const dm::double2 relief_motion = window(relief_eye - relief_step, down_45, relief_fov, relief_point)
        - window(relief_eye, down_45, relief_fov, relief_point);
    GuideRow relief_guides = {"relief face, 45 deg, camera moved", kReliefScene, relief_eye - relief_step,
        relief_eye, down_45, relief_fov, relief_depth, relief_motion, relief_motion, false, up, 1.0,
        dm::double3(0.0, 1.0, 0.0)};
    relief_guides.tilted = true;
    // Per-texel vertical wall: ray at 45 deg hits flat plane at x = -0.1 (u = 0.4),
    // marches +0.10 m into the recessed half and strikes the green wall at u = 0.5,
    // depth 0.10 m -> exact side normal (-1, 0, 0), pure green (0, 1, 0), depth and motion at 2.10*sqrt(2).
    const double wall_depth = 2.10 * std::sqrt(2.0);
    const dm::double3 wall_point = relief_eye + down_45 * wall_depth;
    const dm::double2 wall_motion = window(relief_eye - relief_step, down_45, relief_fov, wall_point)
        - window(relief_eye, down_45, relief_fov, wall_point);
    GuideRow relief_wall_guides = {"relief vertical wall, 45 deg, moved", kReliefStepScene, relief_eye - relief_step,
        relief_eye, down_45, relief_fov, wall_depth, wall_motion, wall_motion, false,
        dm::double3(-1.0, 0.0, 0.0), 1.0, dm::double3(0.0, 1.0, 0.0)};
    relief_wall_guides.tilted = true;
    // The relief face again in Ultra, as geometry: its block carved by the
    // relief surface, the face a metre on a side from 0 to 1 in x and z,
    // recessed 25 cm, and the camera at 45 degrees from x = -1.6. Its rays
    // meet the carving's floor at the recessed point, 2.25 * sqrt(2) along
    // the view, which the depth and the motion follow, and the march is not
    // made over them again (it would put both another 0.25 m on). The flat
    // face's own triangles are inactive in the BLAS: were they met, at 2 *
    // sqrt(2), the depth would show it. The texture is read where the face
    // lies over the hit (u = 0.65, green), with the face's own normal.
    const dm::double3 ultra_eye(-1.6, 2.0, 0.5);
    const double ultra_depth = 2.25 * std::sqrt(2.0);
    const dm::double3 ultra_point = ultra_eye + down_45 * ultra_depth;
    const dm::double2 ultra_motion = window(ultra_eye - relief_step, down_45, relief_fov, ultra_point)
        - window(ultra_eye, down_45, relief_fov, ultra_point);
    GuideRow ultra_guides = {"displaced relief face, 45 deg, camera moved", kDisplacedReliefScene,
        ultra_eye - relief_step, ultra_eye, down_45, relief_fov, ultra_depth, ultra_motion, ultra_motion, false, up, 1.0,
        dm::double3(0.0, 1.0, 0.0)};
    ultra_guides.tilted = true;
    // Same carved floor and a carved vertical step in columns mode (specialized
    // non-smooth intersection shader): identical depth, normal and albedo.
    GuideRow ultra_columns_guides = ultra_guides;
    ultra_columns_guides.name = "displaced relief face, 45 deg, columns";
    ultra_columns_guides.scene = kDisplacedReliefColumnsScene;
    const dm::double3 ultra_wall_eye(-1.6, 2.0, 2.5);
    const double ultra_wall_depth = 2.10 * std::sqrt(2.0);
    const dm::double3 ultra_wall_point = ultra_wall_eye + down_45 * ultra_wall_depth;
    const dm::double2 ultra_wall_motion = window(ultra_wall_eye - relief_step, down_45, relief_fov, ultra_wall_point)
        - window(ultra_wall_eye, down_45, relief_fov, ultra_wall_point);
    GuideRow ultra_columns_wall_guides = {"displaced relief wall, 45 deg, columns", kDisplacedReliefColumnsScene,
        ultra_wall_eye - relief_step, ultra_wall_eye, down_45, relief_fov, ultra_wall_depth, ultra_wall_motion,
        ultra_wall_motion, false, dm::double3(-1.0, 0.0, 0.0), 1.0, dm::double3(0.0, 1.0, 0.0)};
    ultra_columns_wall_guides.tilted = true;
    // Looking straight down across the shared edge x = 1.0 between the two
    // carved blocks, whose floors meet there at the same depth: every pixel
    // straddling x = 1.0 stays recessed at y = -0.25 (depth 2.25 m), no wall
    // between them and no crack.
    const dm::double3 seam_eye(1.0, 2.0, 0.5);
    const dm::double3 seam_point(1.0, -0.25, 0.5);
    const dm::double2 seam_motion = window(seam_eye - relief_step, down, relief_fov, seam_point)
        - window(seam_eye, down, relief_fov, seam_point);
    const GuideRow ultra_seam_guides = {"displaced coplanar edge, camera moved", kDisplacedReliefScene,
        seam_eye - relief_step, seam_eye, down, relief_fov, 2.25, seam_motion, seam_motion};
    // This floor is uniformly 25 cm deep right up to the solid neighbour at x=2.
    // Each narrow view fits inside one of the two 1/16 m columns that used
    // to rise into a staircase. A horizontal ray in the recess must still
    // meet the neighbour's exposed side, halfway between floor and rim.
    const dm::double3 rim_eye(2.0 - 0.5 / kPageSize, 0.5, 0.5);
    const dm::double3 inner_eye(2.0 - 1.5 / kPageSize, 0.5, 0.5);
    const dm::double3 side_eye(1.5, -0.125, 0.5);
    const dm::double3 above_path(0.5, -0.03125, 0.5);
    const dm::double3 below_path(0.5, -0.125, 0.5);
    // The first ray is in both shells. The second is below the top
    // shell and must still hit the side through the front shell alone.
    const dm::double3 front_above(0.5, -0.03125, 0.125);
    const dm::double3 front_below(0.5, -0.375, 0.125);
    const dm::double3 litter_eye(8.5, -0.5, 5.5);
    const dm::double3 shelf_eye(10.5, -0.5, 5.5);
    const dm::double3 corner_x(4.5, -0.5, 5.125);
    const dm::double3 corner_z(5.125, -0.5, 4.5);
    const dm::double3 corner_open(5.125, 0.5, 5.125);
    const dm::double3 corner_solid(5.375, 0.5, 5.125);
    // The white face beside it in the same section, seen from 0.5 m above,
    // 0.1 rad wide (so its specular albedo, a function of the view's angle,
    // is the head-on one within the 1e-3 the guide is read to): the BLAS holds
    // it still, at its own quad's primitive, whose row is the section's.
    const dm::double3 beside_eye(2.5, 0.5, 0.5);
    const dm::double3 beside_point = beside_eye + down * 0.5;
    const GuideRow beside_guides = {"white face beside a displaced face, camera moved", kDisplacedReliefScene,
        beside_eye - moved, beside_eye, down, narrow, 0.5, motion(beside_eye, narrow, beside_point),
        motion(beside_eye, narrow, beside_point), true, up, face_roughness, dm::double3(1.0, 1.0, 1.0),
        dm::double3(1.0, 1.0, 1.0) * specular_albedo(face_roughness * face_roughness, 1.0, bsdf_colour(0.04))};
    // Moving particles refracted through vertical and horizontal water faces:
    // seen at their paraxial apparent depth 5 + 1 / n_water with their own
    // refracted screen-space motion instead of the still water surface's 0.
    const double water_particle_depth = 5.0 + 1.0 / n_water;
    const dm::double3 vertical_water_eye(0.0, 0.0, 6.0);
    const dm::double3 vertical_bubble_image = vertical_water_eye + north * water_particle_depth;
    const dm::double2 vertical_bubble_motion =
        window(vertical_water_eye, north, glass_fov, vertical_bubble_image + dm::double3(0.0, -1.0 / 128.0, 0.0))
        - window(vertical_water_eye, north, glass_fov, vertical_bubble_image);
    const GuideRow bubble_behind_vertical_water = {"particle behind vertical water, moved",
        kParticleBehindVerticalWaterScene, vertical_water_eye, vertical_water_eye, north, glass_fov,
        water_particle_depth, vertical_bubble_motion, vertical_bubble_motion};
    const dm::double3 horizontal_particle_image = under_face_eye + down * water_particle_depth;
    const dm::double2 horizontal_particle_motion =
        window(under_face_eye, down, glass_fov, horizontal_particle_image + dm::double3(1.0 / 128.0, 0.0, 0.0))
        - window(under_face_eye, down, glass_fov, horizontal_particle_image);
    const GuideRow particle_under_horizontal_water = {"particle under horizontal water, moved",
        kParticleUnderHorizontalWaterScene, under_face_eye, under_face_eye, down, glass_fov,
        water_particle_depth, horizontal_particle_motion, horizontal_particle_motion};
    const std::vector<GuideRow> guide_rows = {
        {"white face, still", kWhiteFaceScene, face_eye, face_eye, down, kFieldOfView, 10.0, still, still, true, up,
            face_roughness, dm::double3(1.0, 1.0, 1.0),
            dm::double3(1.0, 1.0, 1.0) * specular_albedo(face_roughness * face_roughness, 1.0, bsdf_colour(0.04))},
        {"white face, camera moved", kWhiteFaceScene, face_eye - moved, face_eye, down, wide, 10.0,
            motion(face_eye, wide, face_point), motion(face_eye, wide, face_point)},
        {"sky, camera moved", kMirrorScene, sky_eye - moved, sky_eye, up, wide, 65504.0, still, still},
        {"mirror under a face, camera moved", kMirrorUnderFaceScene, under_face_eye - moved, under_face_eye, down,
            wide, 15.0, motion(under_face_eye, wide, face_image), motion(under_face_eye, wide, face_image)},
        glossy_metal,
        {"water under a face, camera moved", kWaterUnderFaceScene, under_face_eye - moved, under_face_eye, down, wide,
            5.0, motion(under_face_eye, wide, floor_point), motion(under_face_eye, wide, face_image)},
        emitter_still,
        floor_under_glass_guides,
        face_after_dropped_frame,
        {"entity's face moved, camera still", kEntityFaceScene, face_eye, face_eye, down, wide, 10.0,
            face_motion(kEntityFaceScene), face_motion(kEntityFaceScene)},
        {"particle's face moved, camera still", kParticleFaceScene, face_eye, face_eye, down, wide, 10.0,
            face_motion(kParticleFaceScene), face_motion(kParticleFaceScene)},
        bubble_behind_vertical_water,
        particle_under_horizontal_water,
        far_face,
        relief_guides,
        relief_wall_guides,
        ultra_guides,
        ultra_columns_guides,
        ultra_columns_wall_guides,
        ultra_seam_guides,
        {"floor at wall, last column", kDisplacedReliefScene, rim_eye, rim_eye, down, 0.02, 0.75, still, still},
        {"floor at wall, inner column", kDisplacedReliefScene, inner_eye, inner_eye, down, 0.02, 0.75, still, still},
        {"solid wall below rim", kDisplacedReliefScene, side_eye, side_eye, east, 0.02, 0.5, still, still},
        {"wall beside litter", kDisplacedReliefColumnsScene, litter_eye, litter_eye, south, 0.02, 0.75, still, still},
        {"wall supporting shelf", kDisplacedReliefColumnsScene, shelf_eye, shelf_eye, south, 0.02, 0.50, still, still},
        {"inside corner, x wall", kDisplacedReliefColumnsScene, corner_x, corner_x, east, 0.02, 0.75, still, still},
        {"inside corner, z wall", kDisplacedReliefColumnsScene, corner_z, corner_z, south, 0.02, 0.75, still, still},
        {"inside corner, open to floor", kDisplacedReliefColumnsScene, corner_open, corner_open, down, 0.02, 1.75, still, still},
        {"inside corner, solid cap", kDisplacedReliefColumnsScene, corner_solid, corner_solid, down, 0.02, 0.75, still, still},
        {"open above path", kDisplacedReliefColumnsScene, above_path, above_path, east, 0.01, 2.0, still, still},
        {"closed below path", kDisplacedReliefColumnsScene, below_path, below_path, east, 0.01, 0.5, still, still},
        {"open above path at front edge", kDisplacedReliefColumnsScene, front_above, front_above, east, 0.01, 2.0, still, still},
        {"solid path at front edge", kDisplacedReliefColumnsScene, front_below, front_below, east, 0.01, 0.5, still, still},
        beside_guides,
    };

    // The floor under the glass blocks' bounds, traced after the rows.
    std::vector<Row> traced_rows = rows;
    traced_rows.push_back(floor_under_glass);
    traced_rows.push_back(floor_under_glass_converged);
    traced_rows.push_back(rough_glass);
    traced_rows.push_back(rough_glass_converged);
    const Traced traced = trace(spirv_paths, scenes, traced_rows, frame_rows, realtime_rows, guide_rows);
    // The floor under the glass blocks in real time: expected the mean of
    // its bounds, pre-exposed as the frame is, and allowed half their width,
    // the widest channel's.
    std::vector<Row> realtime_answers = realtime_rows;
    for (std::size_t i = 0; i < 2; ++i) {
        Row& row = realtime_answers[realtime_answers.size() - 2 + i];
        const dm::double3 low = traced.rows[rows.size() + 2 * i][kWithNee].mean * row.pre_exposure;
        const dm::double3 high = traced.rows[rows.size() + 2 * i + 1][kWithNee].mean * row.pre_exposure;
        row.expected = (low + high) * 0.5;
        for (int c = 0; c < 3; ++c) {
            row.tolerance = std::max(row.tolerance, (high[c] - low[c]) / (high[c] + low[c]));
        }
    }

    double gpu_seconds[kTechniqueCount] = {};
    for (const RowMeasured& row : traced.rows) {
        for (std::size_t technique = 0; technique < kTechniqueCount; ++technique) {
            gpu_seconds[technique] += row[technique].seconds;
        }
    }
    double frame_seconds = 0.0;
    for (const Measured& m : traced.frame_rows) {
        frame_seconds += m.seconds;
    }
    double realtime_seconds = 0.0;
    for (const Measured& m : traced.realtime_rows) {
        realtime_seconds += m.seconds;
    }
    std::printf("traced: %zu rows x %u pixels x %u samples in %.3f s without NEE, %.3f s with NEE and its bakes,"
                " %zu again through the game's frame in %.3f s and %zu through its real-time passes in %.3f s;"
                " quadrature %.3f s\n",
        traced_rows.size(), kPixels, kSamplesPerPixel, gpu_seconds[kWithoutNee], gpu_seconds[kWithNee],
        frame_rows.size(), frame_seconds, realtime_rows.size(), realtime_seconds, quadrature_seconds);
    // margin: the largest deviation of a channel over what it is allowed,
    // 4 sigma plus the row's tolerance; a row passes at 1 or less, with
    // NEE-AT's active clusters where it names them (but through the game's
    // frame, whose bakes are its own). sigma: the largest channel's.
    std::printf("\n  %-32s %-12s %-32s %-32s %7s %9s %10s\n", "row", "", "measured", "expected", "margin", "sigma",
        "non-finite");
    int failed = 0;
    const auto report = [&](const Row& row, const char* name, const char* technique, const Measured& m,
                            const bool clusters) {
        double margin = 0.0;
        for (int c = 0; c < 3; ++c) {
            const double allowed = 4.0 * m.sigma[c] + row.tolerance * std::abs(row.expected[c]);
            const double deviation = std::abs(m.mean[c] - row.expected[c]);
            margin = std::max(margin, allowed > 0.0 ? deviation / allowed : deviation > 0.0 ? 1.0e9 : 0.0);
        }
        const double sigma = std::max({m.sigma.x, m.sigma.y, m.sigma.z});
        const bool pass = margin <= 1.0 && m.non_finite == 0
            && (!clusters || m.active_clusters == static_cast<std::uint32_t>(row.active_clusters));
        char note[32] = "";
        if (clusters) {
            std::snprintf(note, sizeof(note), "  active clusters %u", m.active_clusters);
        }
        std::printf("  %-32s %-12s %10.6f %10.6f %10.6f %10.6f %10.6f %10.6f %7.3f %9.2e %10u%s%s\n", name, technique,
            m.mean.x, m.mean.y, m.mean.z, row.expected.x, row.expected.y, row.expected.z, margin, sigma, m.non_finite,
            note, pass ? "" : "  FAILS");
        failed += pass ? 0 : 1;
    };
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const Row& row = rows[index];
        for (std::size_t technique = 0; technique < kTechniqueCount; ++technique) {
            report(row, technique == 0 ? row.name : "", kTechniqueNames[technique], traced.rows[index][technique],
                technique == kWithNee && row.active_clusters >= 0);
        }
    }
    for (std::size_t index = 0; index < frame_rows.size(); ++index) {
        report(frame_rows[index], frame_rows[index].name, "game frame", traced.frame_rows[index], false);
    }
    for (std::size_t index = 0; index < realtime_answers.size(); ++index) {
        report(realtime_answers[index], realtime_answers[index].name, "real time", traced.realtime_rows[index], false);
    }

    // The guides: the depth's, the motions' and the specular albedo's means,
    // and each guide's largest deviation over the image, against what
    // rounding allows: fp32's of the depth, 1e-5 of it, and of the motions,
    // 1e-3 px; fp16's of the normal, roughness and albedos, 1e-3, and for the
    // specular albedo 2% of it besides, as RTXPT's fit of GGX's albedo
    // (Microfacet.hlsli, approxSpecularIntegralGGX) is 1.7% under the
    // integral here. Sampled reflections' motion: its mean, within 0.1%. The
    // emitting surface's mark: exact.
    std::printf("\n  %-40s %21s %43s %43s %9s %9s %9s %21s %9s %7s\n", "guides", "depth (expected)",
        "motion (expected)", "reflections' motion (expected)", "normal", "roughness", "diffuse",
        "specular (expected)", "emits", "margin");
    for (std::size_t index = 0; index < guide_rows.size(); ++index) {
        const GuideRow& row = guide_rows[index];
        const GuidesMeasured& m = traced.guide_rows[index];
        const double depth_err = row.tilted ? std::abs(m.depth - row.depth) : m.depth_error;
        const double motion_err = row.tilted ? dm::length(m.motion - row.motion) : m.motion_error;
        const double specular_motion_margin = row.reflections_sampled
            ? dm::length(m.specular_motion - row.specular_motion) / (1.0e-3 * dm::length(row.specular_motion))
            : (row.tilted ? dm::length(m.specular_motion - row.specular_motion) : m.specular_motion_error) / 1.0e-3;
        double margin = std::max({depth_err / (1.0e-5 * row.depth), motion_err / 1.0e-3,
            specular_motion_margin, m.emission_error / 1.0e-3});
        if (row.tilted) {
            margin = std::max({margin, m.diffuse_error / 1.0e-3, m.normal_error / 1.0e-2});
        }
        if (row.surface) {
            margin = std::max({margin, m.normal_error / 1.0e-3, m.roughness_error / 1.0e-3,
                m.diffuse_error / 1.0e-3, m.specular_error / (1.0e-3 + 0.02 * row.specular.x)});
        }
        const bool pass = margin <= 1.0;
        std::printf("  %-40s %10.4f %10.4f %10.6f %10.6f %10.6f %10.6f %10.6f %10.6f %10.6f %10.6f", row.name,
            m.depth, row.depth, m.motion.x, m.motion.y, row.motion.x, row.motion.y, m.specular_motion.x,
            m.specular_motion.y, row.specular_motion.x, row.specular_motion.y);
        if (row.surface) {
            std::printf(" %9.1e %9.1e %9.1e %10.6f %10.6f", m.normal_error, m.roughness_error, m.diffuse_error,
                m.specular.x, row.specular.x);
        } else {
            std::printf(" %9s %9s %9s %10s %10s", "", "", "", "", "");
        }
        std::printf(" %9.1e %7.3f%s\n", m.emission_error, margin, pass ? "" : "  FAILS");
        failed += pass ? 0 : 1;
    }
    return failed;
}

}  // namespace

int main(int argc, char** argv) {
    const auto start = std::chrono::steady_clock::now();
    int failed = 0;
    try {
        require(argc >= 3, "usage: native_rtxpt_path_tests <rtxpt_minecraft_bsdf.spv> <rtxpt_minecraft.spv>");
        failed = run({argv[1], argv[2]});
    } catch (const std::exception& error) {
        std::cerr << "rtxpt_path_tests failed: " << error.what() << "\n";
        failed = 1;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "\nrtxpt_path_tests " << (failed == 0 ? "passed" : "failed") << " in " << seconds << " s\n";
    return failed == 0 ? 0 : 1;
}
