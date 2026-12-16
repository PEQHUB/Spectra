#include "world_rt_present_pass.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "../device/gpu_labels.h"
#include "../diag/engine_log.h"
#include "world_rt_spv.hpp"

namespace renderer::frame {
namespace {

// std430 mirror of WorldRtExposureMeterPush in shaders/world_rt_exposure_meter.comp.
struct MeterPush {
    VkDeviceAddress histogram = 0;
    VkDeviceAddress state = 0;
    std::uint32_t source_extent[2]{};
    std::uint32_t target_extent[2]{};
    std::uint32_t guide_extent[2]{};
    std::uint32_t stride = 0;
    float centre_sigma = 0.0f;
    float centre_floor = 0.0f;
    // 1 to lay the transparency layer over the source, as the present pass
    // does.
    std::uint32_t overlay = 0;
    VkDeviceAddress adopted = 0;
    // The ring's focal length in pixels, for each sample's solid angle.
    float focal = 0.0f;
    // The eye's field weighting (WorldRtEyeSettings::field_weighting).
    std::uint32_t field_weighting = 0;
};

// std430 mirror of WorldRtExposureResolvePush in shaders/world_rt_exposure_resolve.comp.
struct ResolvePush {
    VkDeviceAddress histogram = 0;
    VkDeviceAddress state = 0;
    float key = 0.0f;
    float min_log2_exposure = 0.0f;
    float max_log2_exposure = 0.0f;
    float darken_seconds = 0.0f;
    float brighten_seconds = 0.0f;
    float frame_seconds = 0.0f;
    float low_percentile = 0.0f;
    float high_percentile = 0.0f;
    float environment_cap = 0.0f;
    float emissive_cap = 0.0f;
    float law_reference_ev100 = 0.0f;
    float law_slope = 0.0f;
    float law_floor_ev = 0.0f;
    float ev100_offset = 0.0f;
    std::uint32_t reset_sequence = 0;
    // WorldRtExposureMode.
    std::uint32_t mode = 0;
    float manual_log2_exposure = 0.0f;
    float compensation = 0.0f;
    std::uint32_t eye = 0;
    float eye_field_deg2 = 0.0f;
    float eye_seconds = 0.0f;
    float eye_slope = 0.0f;
    float eye_reference_ev100 = 0.0f;
    float eye_floor_ev = 0.0f;
    float eye_neural_seconds = 0.0f;
    float eye_after_effect = 0.0f;
    float eye_pigment_seconds = 0.0f;
    float eye_age = 0.0f;
    float eye_rod_scale = 0.0f;
    float eye_dark_slope = 0.0f;
    float eye_speed = 0.0f;
    std::uint32_t eye_colour_adaptation = 0;
    VkDeviceAddress adopted = 0;
    std::uint32_t meter_groups = 0;
    // The meter's samples' solid angle, in the centre pixel's.
    float meter_solid_angle = 0.0f;
    std::uint32_t eye_reset_sequence = 0;
    // The viewer's white luminance for the colour adaptation (cd/m^2); 0 for
    // the scene's.
    float eye_viewer_white = 0.0f;
    // The slow adaptation stage's weight.
    float eye_slow_weight = 0.0f;
};

// std430 mirror of WorldRtPresentPush in shaders/world_rt_present.comp.
struct PresentPush {
    VkDeviceAddress state = 0;
    std::uint32_t source_extent[2]{};
    std::uint32_t target_extent[2]{};
    // kEyeNightVision and kEyeGlare, PsychoVisual's eye, and kPresentOverlay,
    // to lay the transparency layer over the source.
    std::uint32_t flags = 0;
    // The level a glare pass writes.
    std::uint32_t level = 0;
    // The white balance's rows, each a vec4; the first's w, the light the
    // viewer sees under the picture (cd/m^2).
    float white_balance[3][4]{};
    // The tone mapper the eye works against (WorldRtEyeInput): ring units to
    // display units, SDR shaping (1 on), the peak (display units) and cd/m^2
    // per display unit.
    float display[4]{};
    float glare_control[4]{};
    float glare_near[4]{};
    // 1 where the tone mapper fits BT.2020, else 0; night vision's colour
    // loss and rod tint strengths, and the luminance below which colour stops
    // fading (cd/m^2).
    float eye_control[4]{};
    float glare_core[4]{};
    float glare_tint[4]{};
    // Bright adaptation: its strength, onset (display units), its grid's cell
    // (level 0 texels square) and the sigma of the grid's blur (cells).
    float bright_adaptation[4]{};
    // The tone mapper's response to grey: the input anchor's reciprocal, the
    // logit of its weight, its exponent and its compression's reciprocal.
    float display_response[4]{};
    // The slot's night detail records (WorldRtGlarePyramid::detail_records),
    // which the decision writes and the present reads; 0 without a pyramid.
    VkDeviceAddress detail_records = 0;
};

// std430 mirror of FrameGenerationPush in shaders/world_rt_frame_generation.comp.
struct FrameGenerationPush {
    std::uint32_t extent[2]{};
    float near_plane = 0.0f;
};

static_assert(offsetof(FrameGenerationPush, near_plane) == 8 && sizeof(FrameGenerationPush) == 12,
    "frame generation push constants changed");
static_assert(offsetof(MeterPush, stride) == 40 && offsetof(MeterPush, centre_floor) == 48
        && offsetof(MeterPush, overlay) == 52 && offsetof(MeterPush, adopted) == 56 && offsetof(MeterPush, focal) == 64
        && offsetof(MeterPush, field_weighting) == 68
        && sizeof(MeterPush) == 72,
    "exposure meter push constants changed");
static_assert(offsetof(ResolvePush, key) == 16 && offsetof(ResolvePush, ev100_offset) == 68
        && offsetof(ResolvePush, reset_sequence) == 72 && offsetof(ResolvePush, compensation) == 84
        && offsetof(ResolvePush, eye_seconds) == 96 && offsetof(ResolvePush, eye_age) == 124
        && offsetof(ResolvePush, eye_speed) == 136 && offsetof(ResolvePush, adopted) == 144
        && offsetof(ResolvePush, eye_reset_sequence) == 160 && offsetof(ResolvePush, eye_viewer_white) == 164
        && offsetof(ResolvePush, eye_slow_weight) == 168 && sizeof(ResolvePush) == 176,
    "exposure resolve push constants changed");
static_assert(offsetof(PresentPush, target_extent) == 16 && offsetof(PresentPush, white_balance) == 32
        && offsetof(PresentPush, display) == 80 && offsetof(PresentPush, glare_near) == 112
        && offsetof(PresentPush, eye_control) == 128 && offsetof(PresentPush, glare_core) == 144
        && offsetof(PresentPush, glare_tint) == 160 && offsetof(PresentPush, bright_adaptation) == 176
        && offsetof(PresentPush, display_response) == 192 && offsetof(PresentPush, detail_records) == 208
        && sizeof(PresentPush) == 216,
    "present pass push constants changed");

constexpr std::uint32_t kPushBytes = static_cast<std::uint32_t>(
    std::max({sizeof(MeterPush), sizeof(ResolvePush), sizeof(PresentPush)}));
constexpr std::uint32_t kMeterGroupSize = 16;
constexpr std::uint32_t kPresentGroupSize = 16;
constexpr std::uint32_t kFrameGenerationGroupSize = 8;
// Binding 0 the radiance shown, 1 the ring image, 2 the linear depth, 3 the
// diffuse albedo, 4 the motion vectors, 5 and 6 the ring image's frame
// generation depth and motion, 7 Ray Reconstruction's transparency layer,
// all storage images; 8 the glare pyramid's levels and 9 its veil levels,
// kWorldRtGlareLevels of each; 10 the veil levels with the bilinear sampler,
// kWorldRtGlareLevels of them; 11 the excess mask; 12 the core levels, kWorldRtGlareLevels of them; 13 night
// detail's levels, as many, and 14 its band-0 energy; 15 the specular albedo;
// 16 night detail's chroma levels, kWorldRtGlareLevels, and 17 its band-0
// chroma gains; 18 the primary hit's normal and roughness; 19 bright
// adaptation's grid and 20 its blur across; 21 the near Gaussians' excess at
// each ring pixel; 22 the glare pyramid's levels and 23 bright adaptation's
// grid with the bilinear sampler.
constexpr std::uint32_t kBindings = 24;
constexpr std::uint32_t kGlareBinding = 8;
constexpr std::uint32_t kVeilBinding = 9;
constexpr std::uint32_t kVeilFilteredBinding = 10;
constexpr std::uint32_t kMaskBinding = 11;
constexpr std::uint32_t kCoreBinding = 12;
constexpr std::uint32_t kDetailBinding = 13;
constexpr std::uint32_t kDetailEnergyBinding = 14;
constexpr std::uint32_t kSpecularAlbedoBinding = 15;
constexpr std::uint32_t kChromaBinding = 16;
constexpr std::uint32_t kDetailChromaBinding = 17;
constexpr std::uint32_t kNormalRoughnessBinding = 18;
constexpr std::uint32_t kBrightGridBinding = 19;
constexpr std::uint32_t kBrightGridAcrossBinding = 20;
constexpr std::uint32_t kNearHeldBinding = 21;
constexpr std::uint32_t kGlareFilteredBinding = 22;
constexpr std::uint32_t kBrightGridFilteredBinding = 23;
// Each binding's first image info: the levels' arrays follow binding 7's.
constexpr std::array<std::uint32_t, kBindings> kFirstImage{
    0, 1, 2, 3, 4, 5, 6, 7, 8, 8 + kWorldRtGlareLevels, 8 + 2 * kWorldRtGlareLevels,
    8 + 3 * kWorldRtGlareLevels, 9 + 3 * kWorldRtGlareLevels, 9 + 4 * kWorldRtGlareLevels,
    9 + 5 * kWorldRtGlareLevels, 10 + 5 * kWorldRtGlareLevels, 11 + 5 * kWorldRtGlareLevels,
    11 + 6 * kWorldRtGlareLevels, 12 + 6 * kWorldRtGlareLevels, 13 + 6 * kWorldRtGlareLevels,
    14 + 6 * kWorldRtGlareLevels, 15 + 6 * kWorldRtGlareLevels, 16 + 6 * kWorldRtGlareLevels,
    16 + 7 * kWorldRtGlareLevels};
constexpr std::uint32_t kImagesPerSet = 17 + 7 * kWorldRtGlareLevels;
constexpr std::uint32_t kSampledDescriptorsPerSet = 1 + 2 * kWorldRtGlareLevels;
// The bindings the exposure and present pipelines use, and the frame
// generation pipeline's besides.
constexpr std::array<std::uint32_t, 21> kPresentBindings{0, 1, 2, 3, 7, kGlareBinding, kVeilBinding,
    kVeilFilteredBinding, kMaskBinding, kCoreBinding, kDetailBinding, kDetailEnergyBinding, kSpecularAlbedoBinding,
    kChromaBinding, kDetailChromaBinding, kNormalRoughnessBinding, kBrightGridBinding, kBrightGridAcrossBinding,
    kNearHeldBinding, kGlareFilteredBinding, kBrightGridFilteredBinding};

bool is_sampled_binding(const std::uint32_t binding) noexcept {
    return binding == kVeilFilteredBinding || binding == kGlareFilteredBinding
        || binding == kBrightGridFilteredBinding;
}

std::uint32_t descriptor_count(const std::uint32_t binding) noexcept {
    return binding == kGlareBinding || binding == kVeilBinding || binding == kVeilFilteredBinding
            || binding == kCoreBinding || binding == kDetailBinding || binding == kChromaBinding
            || binding == kGlareFilteredBinding
        ? kWorldRtGlareLevels
        : 1;
}
constexpr std::array<std::uint32_t, 3> kFrameGenerationBindings{4, 5, 6};
// The present shader's kStage values and flags (shaders/world_rt_present.comp).
constexpr std::uint32_t kStageGlareFirst = 1;
constexpr std::uint32_t kStageGlareDown = 2;
constexpr std::uint32_t kStageGlareVeil = 3;
constexpr std::uint32_t kStagePresentNear = 4;
constexpr std::uint32_t kStageGlareFirstDetail = 5;
constexpr std::uint32_t kStageDetail = 6;
constexpr std::uint32_t kStagePresentNearWide = 7;
constexpr std::uint32_t kStageChromaDown = 8;
constexpr std::uint32_t kStageBrightSplat = 9;
constexpr std::uint32_t kStageBrightBlur = 10;
constexpr std::uint32_t kStageDetailDecide = 11;
constexpr std::uint32_t kEyeNightDetail = 32;
// Night detail's dispatch records (world_rt_present.comp, DetailRecords), a
// VkDispatchIndirectCommand each in 16 bytes: the first glare pass without
// night detail, then level k's at kDetailLevelRecord + k, level 0's the first
// pass with night detail, each level's chroma down and detail pass. The
// frame's decision (detailDecide) writes them all before any dispatch reads
// them.
constexpr VkDeviceSize kDetailRecordBytes = 16;
constexpr std::uint32_t kDetailPlainRecord = 0;
constexpr std::uint32_t kDetailLevelRecord = 1;
constexpr std::uint32_t kDetailRecords = kDetailLevelRecord + kWorldRtGlareLevels;
// A pyramid pass that takes its tiles from the host, not from a record.
constexpr std::uint32_t kDirectDispatch = UINT32_MAX;
// Night detail's bands for these filters (world_rt_present.comp): band k peaks at
// kDetailNu[k] cycles per ring pixel, its contrast calibrated by kDetailBeta[k]
// (psychov-research research/data/contrast_csf/radser2_band_calibration.py).
constexpr std::array<float, kWorldRtGlareLevels> kDetailNu{
    0.49426f, 0.12090f, 0.05390f, 0.02635f, 0.01303f, 0.006487f, 0.003236f, 0.001616f, 0.000808f, 0.000404f};
constexpr std::array<float, kWorldRtGlareLevels> kDetailBeta{
    1.0f, 1.3482f, 1.6135f, 1.6769f, 1.6927f, 1.697f, 1.698f, 1.698f, 1.698f, 1.698f};
constexpr std::uint32_t kEyeNightVision = 1;
constexpr std::uint32_t kEyeGlare = 2;
constexpr std::uint32_t kPresentOverlay = 4;
constexpr std::uint32_t kGlareVeilLevels = 8;
constexpr std::uint32_t kEyeColourAdaptation = 16;
// Which Gaussians take the scatter's colour (glare_tint): a veil pass's, and
// the ring's; which of the ring's blur the limited excess light.
constexpr std::uint32_t kGlareTinted = 64;
constexpr std::uint32_t kNearTintedA = 128;
constexpr std::uint32_t kNearTintedB = 256;
constexpr std::uint32_t kNearTintedDirect = 512;
constexpr std::uint32_t kNearCoreA = 1024;
constexpr std::uint32_t kNearCoreB = 2048;
constexpr std::uint32_t kNearCoreDirect = 4096;
// The first pass stores the excess the ring's Gaussians blur, for a present
// with them.
constexpr std::uint32_t kNearHeld = 8192;

constexpr double kPi = 3.14159265358979323846;

// The width (sigma, ring pixels) of each level's alpha as the present samples
// it straight from the level: measured on the GPU's exact filters
// (psychov-research harness/probe_local_sigma.py). Each further level doubles.
constexpr std::array<double, 9> kGlareLocalSigma{
    1.225, 2.915, 6.042, 12.186, 24.423, 48.872, 97.757, 195.521, 385.867};

double level_sigma(const std::array<double, 9>& table, const std::uint32_t level) noexcept {
    return level < table.size() ? table[level] : table.back() * std::ldexp(1.0, static_cast<int>(level - 8));
}

// The local adaptation's level, fractional: where the level widths, in log,
// reach the Gaussian of Vangorp et al. 2015's model 7, `degrees` wide.
float local_adaptation_level(
    const std::uint32_t levels, const double degrees_per_pixel, const double degrees) noexcept {
    const double wanted = degrees / degrees_per_pixel;
    if (levels == 0 || wanted <= level_sigma(kGlareLocalSigma, 0)) {
        return 0.0f;
    }
    for (std::uint32_t level = 0; level + 1 < levels; ++level) {
        const double low = level_sigma(kGlareLocalSigma, level);
        const double high = level_sigma(kGlareLocalSigma, level + 1);
        if (wanted < high) {
            return static_cast<float>(level + std::log(wanted / low) / std::log(high / low));
        }
    }
    return static_cast<float>(levels - 1);
}

// The solid angle of the camera's rectangular field, in square degrees.
float field_square_degrees(const float fov_degrees, const VkExtent2D ring) noexcept {
    const double half_vertical = 0.5 * fov_degrees * kPi / 180.0;
    const double aspect = static_cast<double>(ring.width) / std::max(ring.height, 1u);
    const double half_horizontal = std::atan(std::tan(half_vertical) * aspect);
    const double steradians = 4.0 * std::asin(std::sin(half_vertical) * std::sin(half_horizontal));
    return static_cast<float>(steradians * (180.0 / kPi) * (180.0 / kPi));
}

// A glare level's stored extent: its texels, ceil(ring / 2^(level + 1)), and
// two more each side, past the screen's edge, where the filters down to the
// level spread its excess light (world_rt_present.comp, kBorder).
constexpr std::uint32_t kGlareBorder = 2;

VkExtent2D glare_level_extent(const VkExtent2D ring, const std::uint32_t level) noexcept {
    const std::uint32_t scale = 1u << (level + 1);
    return {(ring.width + scale - 1) / scale + 2 * kGlareBorder, (ring.height + scale - 1) / scale + 2 * kGlareBorder};
}

std::uint32_t groups(const std::uint32_t extent, const std::uint32_t group_size) {
    return (extent + group_size - 1) / group_size;
}

// Night detail's exposure bound (world_rt_present.comp, detailDecide): at or
// below it no pixel takes any of night detail, whose strength is 0 wherever
// the display shows a pixel no brighter than its scene (detailStrength). With
// no light under the picture and no SDR shaping the display shows x display
// units as T(x) = peak sigma^(1/h), sigma the logistic of logit + n ln(x / a)
// (world_rt_eye.glsl, eyeDisplayTone), and T(x) / x peaks where its log-log
// slope (n / h)(1 - sigma) is 1, at sigma* = 1 - h / n: at exposure e a pixel
// of y cd/m^2 shows at most y e r nits T(x*) / x*. The bound is half the
// exposure at which that reaches y, so that no rounding of the shader's curve
// can lift a pixel to its own light. -1, below every exposure, where the
// light under the picture lifts the darkest pixels above theirs, with SDR
// shaping, or where T(x) / x has no peak (n <= h).
float detail_exposure_bound(const PresentPush& present, const float viewer_light) noexcept {
    // The pushed values, as the shader reads them.
    const double ring_to_display = present.display[0];
    const double peak = present.display[2];
    const double nits = present.display[3];
    const double anchor_reciprocal = present.display_response[0];
    const double logit_weight = present.display_response[1];
    const double exponent = present.display_response[2];
    const double compression_reciprocal = present.display_response[3];
    const double slope = exponent * compression_reciprocal;
    if (viewer_light != 0.0f || present.display[1] != 0.0f || !(exponent > 0.0) || !(compression_reciprocal > 0.0)
        || !(slope > 1.0)) {
        return -1.0f;
    }
    const double sigma = 1.0 - 1.0 / slope;
    const double input_at_peak =
        std::exp((std::log(sigma / (1.0 - sigma)) - logit_weight) / exponent) / anchor_reciprocal;
    const double most = peak * std::pow(sigma, compression_reciprocal) / input_at_peak;
    const double bound = 0.5 / (ring_to_display * nits * most);
    return bound > 0.0 && bound <= std::numeric_limits<float>::max() ? static_cast<float>(bound) : -1.0f;
}

// Bright adaptation's grid (world_rt_present.comp, brightAdaptationGain): its
// bins (kGridBins there), and its cells, 2 degrees square and blurred by a
// Gaussian of 2 cells, so its local light gathers over a Gaussian of 4
// degrees, wide enough for a sunlit cloud's shading. A cell is at least a
// 64th of level 0's height, which bounds the grid's size, and at most 128
// texels, which bounds the splat's fixed-point sums.
constexpr std::uint32_t kBrightGridBins = 49;
constexpr double kBrightCellDegrees = 2.0;
constexpr float kBrightBlurCells = 2.0f;
constexpr std::uint32_t kBrightLargestCell = 128;

std::uint32_t bright_smallest_cell(const VkExtent2D ring) noexcept {
    return std::max(4u, ((ring.height + 1) / 2 + 63) / 64);
}

// The grid's cells across and down level 0 at a cell.
VkExtent2D bright_grid_cells(const VkExtent2D ring, const std::uint32_t cell) noexcept {
    return {((ring.width + 1) / 2 + cell - 1) / cell, ((ring.height + 1) / 2 + cell - 1) / cell};
}

void destroy_glare_pyramid(device::GpuRuntimeContext& runtime, WorldRtGlarePyramid& pyramid) {
    for (auto* images : {&pyramid.levels, &pyramid.veil}) {
        for (device::ImageResource& level : *images) {
            if (level.image != VK_NULL_HANDLE) {
                device::destroy_image(runtime, level);
            }
            level = {};
        }
    }
    for (auto* images : {&pyramid.core, &pyramid.detail, &pyramid.chroma}) {
        for (device::ImageResource& level : *images) {
            if (level.image != VK_NULL_HANDLE) {
                device::destroy_image(runtime, level);
            }
            level = {};
        }
    }
    for (device::ImageResource* image : {&pyramid.detail_energy, &pyramid.detail_chroma, &pyramid.bright_grid,
             &pyramid.bright_grid_across, &pyramid.near_held}) {
        if (image->image != VK_NULL_HANDLE) {
            device::destroy_image(runtime, *image);
        }
        *image = {};
    }
    pyramid.bright_cell = 0;
    if (pyramid.mask.image != VK_NULL_HANDLE) {
        device::destroy_image(runtime, pyramid.mask);
    }
    pyramid.mask = {};
    if (pyramid.detail_records.buffer != VK_NULL_HANDLE) {
        device::destroy_buffer(runtime, pyramid.detail_records);
    }
    pyramid.detail_records = {};
    pyramid.detail_records_address = 0;
    pyramid.count = 0;
}

// The slot's pyramid at this ring extent, made if needed: its level count, or
// 0 when it cannot be made (logged once per extent). The slot's previous
// frame has retired, so its old images can go.
std::uint32_t ensure_glare_pyramid(
    device::GpuRuntimeContext& runtime,
    WorldRtGlarePyramid& pyramid,
    const VkExtent2D ring) noexcept {
    const bool same_ring = pyramid.ring.width == ring.width && pyramid.ring.height == ring.height;
    if (same_ring && (pyramid.count > 0 || pyramid.failed)) {
        return pyramid.count;
    }
    try {
        destroy_glare_pyramid(runtime, pyramid);
        pyramid.ring = ring;
        pyramid.failed = false;
        const std::uint32_t levels = world_rt_glare_levels(ring.width, ring.height);
        // Full float: a sun seen from a cave is some 10^7 ring units, and the
        // veil's far tail of a torch at night a few millionths of one
        // (psychov-research research/10 §11).
        for (std::uint32_t level = 0; level < levels; ++level) {
            const VkExtent2D extent = glare_level_extent(ring, level);
            pyramid.levels[level] = device::create_storage_image(runtime, extent.width, extent.height,
                VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            pyramid.veil[level] = device::create_storage_image(runtime, extent.width, extent.height,
                VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        }
        for (std::uint32_t level = 0; level < levels; ++level) {
            const VkExtent2D extent = glare_level_extent(ring, level);
            pyramid.core[level] = device::create_storage_image(
                runtime, extent.width, extent.height, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
            pyramid.detail[level] = device::create_storage_image(
                runtime, extent.width, extent.height, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
            // Chroma in cd/m^2, as wide in range as the light.
            pyramid.chroma[level] = device::create_storage_image(
                runtime, extent.width, extent.height, VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        }
        if (levels > 0) {
            const VkExtent2D extent = glare_level_extent(ring, 0);
            pyramid.detail_energy = device::create_storage_image(
                runtime, extent.width, extent.height, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
            pyramid.detail_chroma = device::create_storage_image(
                runtime, extent.width, extent.height, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        }
        if (levels > 0) {
            // One texel per tile of the first pass.
            const VkExtent2D first = glare_level_extent(ring, 0);
            pyramid.mask = device::create_storage_image(runtime,
                (first.width + kPresentGroupSize - 1) / kPresentGroupSize,
                (first.height + kPresentGroupSize - 1) / kPresentGroupSize, VK_FORMAT_R32G32B32A32_SFLOAT,
                VK_IMAGE_USAGE_STORAGE_BIT);
            // The grid at its smallest cell: the most cells it takes.
            pyramid.bright_cell = bright_smallest_cell(ring);
            const VkExtent2D cells = bright_grid_cells(ring, pyramid.bright_cell);
            for (device::ImageResource* grid : {&pyramid.bright_grid, &pyramid.bright_grid_across}) {
                *grid = device::create_storage_image(runtime, cells.width, kBrightGridBins * cells.height,
                    VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            }
            // Night detail's records, made holding the whole chain (the first
            // pass with night detail and every level's passes) at this ring,
            // which each frame's decision rewrites before any dispatch reads
            // them. Mapped for life, written once here, in order: the memory
            // is write-combined.
            pyramid.detail_records = device::create_buffer(runtime, kDetailRecords * kDetailRecordBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            pyramid.detail_records_address = device::buffer_address(runtime, pyramid.detail_records);
            std::array<std::uint32_t, 4 * kDetailRecords> records{};
            for (std::uint32_t record = 0; record < kDetailRecords; ++record) {
                const VkExtent2D extent = glare_level_extent(
                    ring, record == kDetailPlainRecord ? 0u : record - kDetailLevelRecord);
                records[4 * record] = groups(extent.width, kPresentGroupSize);
                records[4 * record + 1] = groups(extent.height, kPresentGroupSize);
                records[4 * record + 2] = record == kDetailPlainRecord ? 0u : 1u;
            }
            std::memcpy(pyramid.detail_records.mapped, records.data(), sizeof(records));
            // The near Gaussians' excess, a texel per ring pixel.
            pyramid.near_held = device::create_storage_image(
                runtime, ring.width, ring.height, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
        }
        pyramid.count = levels;
        if (levels == 0) {
            pyramid.failed = true;
        }
    } catch (const std::exception& error) {
        try {
            destroy_glare_pyramid(runtime, pyramid);
            diag::engine_log_line(std::string("world-rt-glare pyramid unavailable: ") + error.what());
        } catch (...) {
        }
        pyramid.count = 0;
        pyramid.failed = true;
    } catch (...) {
        pyramid.count = 0;
        pyramid.failed = true;
    }
    return pyramid.count;
}

// The log2 exposure of a camera at `ev100`: the one that renders a scene
// metered at that EV100 with its average at `key` (world_rt_exposure.h).
float log2_exposure_at_ev100(const float key, const float ev100) noexcept {
    return std::log2(key) + kWorldRtExposureEv100Offset - ev100;
}

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

VkImageMemoryBarrier2 image_barrier(
    VkImage image, VkImageLayout before, VkImageLayout after,
    VkPipelineStageFlags2 source_stage, VkAccessFlags2 source_access,
    VkPipelineStageFlags2 destination_stage, VkAccessFlags2 destination_access) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = source_stage;
    barrier.srcAccessMask = source_access;
    barrier.dstStageMask = destination_stage;
    barrier.dstAccessMask = destination_access;
    barrier.oldLayout = before;
    barrier.newLayout = after;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return barrier;
}

void image_barriers(VkCommandBuffer cmd, const VkImageMemoryBarrier2* barriers, const std::uint32_t count) {
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = count;
    dependency.pImageMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

template <std::size_t N>
void image_barriers(VkCommandBuffer cmd, const std::array<VkImageMemoryBarrier2, N>& barriers) {
    image_barriers(cmd, barriers.data(), static_cast<std::uint32_t>(N));
}

// Orders one compute dispatch's buffer writes before the next one's accesses,
// and with the draw indirect stage before a dispatch's read of its record.
void compute_barrier(VkCommandBuffer cmd, VkAccessFlags2 destination_access,
    VkPipelineStageFlags2 destination_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = destination_stage;
    barrier.dstAccessMask = destination_access;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

VkPipeline create_compute_pipeline(
    const VkDevice device,
    const VkPipelineLayout layout,
    const VkShaderModule module,
    const VkSpecializationInfo* specialization) {
    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = module;
    pipeline_info.stage.pName = "main";
    pipeline_info.stage.pSpecializationInfo = specialization;
    pipeline_info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    check(
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline),
        "vkCreateComputePipelines world_rt_present");
    return pipeline;
}

}  // namespace

void create_world_rt_present_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtPresentPass& pass,
    const std::size_t slot_count) {
    destroy_world_rt_present_pass(runtime, pass);
    const std::array<std::pair<const std::uint8_t*, std::size_t>, 4> code{{
        {renderer_shaders::world_rt_exposure_meter_comp, renderer_shaders::world_rt_exposure_meter_comp_size},
        {renderer_shaders::world_rt_exposure_resolve_comp, renderer_shaders::world_rt_exposure_resolve_comp_size},
        {renderer_shaders::world_rt_present_comp, renderer_shaders::world_rt_present_comp_size},
        {renderer_shaders::world_rt_frame_generation_comp, renderer_shaders::world_rt_frame_generation_comp_size}}};
    for (std::size_t index = 0; index < code.size(); ++index) {
        VkShaderModuleCreateInfo module_info{};
        module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        module_info.codeSize = code[index].second;
        module_info.pCode = reinterpret_cast<const std::uint32_t*>(code[index].first);
        check(
            vkCreateShaderModule(runtime.device, &module_info, nullptr, &pass.modules[index]),
            "vkCreateShaderModule world_rt_present");
    }

    std::array<VkDescriptorSetLayoutBinding, kBindings> bindings{};
    for (std::uint32_t binding = 0; binding < bindings.size(); ++binding) {
        bindings[binding].binding = binding;
        bindings[binding].descriptorType = is_sampled_binding(binding)
            ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[binding].descriptorCount = descriptor_count(binding);
        bindings[binding].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_layout_info{};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
    set_layout_info.pBindings = bindings.data();
    check(
        vkCreateDescriptorSetLayout(runtime.device, &set_layout_info, nullptr, &pass.set_layout),
        "vkCreateDescriptorSetLayout world_rt_present");

    VkPushConstantRange push_range{};
    push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push_range.size = kPushBytes;
    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &pass.set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push_range;
    check(
        vkCreatePipelineLayout(runtime.device, &layout_info, nullptr, &pass.layout),
        "vkCreatePipelineLayout world_rt_present");

    pass.meter_pipeline = create_compute_pipeline(runtime.device, pass.layout, pass.modules[0], nullptr);
    pass.resolve_pipeline = create_compute_pipeline(runtime.device, pass.layout, pass.modules[1], nullptr);
    pass.present_pipeline = create_compute_pipeline(runtime.device, pass.layout, pass.modules[2], nullptr);
    pass.frame_generation_pipeline =
        create_compute_pipeline(runtime.device, pass.layout, pass.modules[3], nullptr);
    const VkSpecializationMapEntry stage_entry{0, 0, sizeof(std::uint32_t)};
    const std::array<std::pair<std::uint32_t, VkPipeline*>, 11> glare_stages{{
        {kStageGlareFirst, &pass.glare_first_pipeline},
        {kStageGlareDown, &pass.glare_down_pipeline},
        {kStageGlareVeil, &pass.glare_veil_pipeline},
        {kStagePresentNear, &pass.present_near_pipeline}, {kStageGlareFirstDetail, &pass.glare_first_detail_pipeline},
        {kStageDetail, &pass.detail_pipeline}, {kStagePresentNearWide, &pass.present_near_wide_pipeline},
        {kStageChromaDown, &pass.chroma_down_pipeline}, {kStageBrightSplat, &pass.bright_splat_pipeline},
        {kStageBrightBlur, &pass.bright_blur_pipeline}, {kStageDetailDecide, &pass.detail_decide_pipeline}}};
    for (const auto& [stage, pipeline] : glare_stages) {
        const VkSpecializationInfo specialization{1, &stage_entry, sizeof(stage), &stage};
        *pipeline = create_compute_pipeline(runtime.device, pass.layout, pass.modules[2], &specialization);
    }

    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.maxLod = 0.0f;
    check(vkCreateSampler(runtime.device, &sampler_info, nullptr, &pass.veil_sampler),
        "vkCreateSampler world_rt_present");
    pass.fallback_mask =
        device::create_storage_image(runtime, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
    pass.fallback_chroma = device::create_storage_image(
        runtime, 1, 1, VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    pass.fallback_detail_chroma =
        device::create_storage_image(runtime, 1, 1, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
    pass.fallback_held =
        device::create_storage_image(runtime, 1, 1, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT);

    pass.glare.resize(slot_count);
    if (slot_count == 0) {
        return;
    }
    const std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            static_cast<std::uint32_t>((kImagesPerSet - kSampledDescriptorsPerSet) * slot_count)},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            static_cast<std::uint32_t>(kSampledDescriptorsPerSet * slot_count)}}};
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = static_cast<std::uint32_t>(slot_count);
    pool_info.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
    pool_info.pPoolSizes = pool_sizes.data();
    check(
        vkCreateDescriptorPool(runtime.device, &pool_info, nullptr, &pass.descriptor_pool),
        "vkCreateDescriptorPool world_rt_present");
    const std::vector<VkDescriptorSetLayout> layouts(slot_count, pass.set_layout);
    pass.sets.assign(slot_count, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocation.descriptorPool = pass.descriptor_pool;
    allocation.descriptorSetCount = static_cast<std::uint32_t>(slot_count);
    allocation.pSetLayouts = layouts.data();
    check(
        vkAllocateDescriptorSets(runtime.device, &allocation, pass.sets.data()),
        "vkAllocateDescriptorSets world_rt_present");
}

void destroy_world_rt_present_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtPresentPass& pass) {
    if (runtime.device != VK_NULL_HANDLE) {
        for (WorldRtGlarePyramid& pyramid : pass.glare) {
            destroy_glare_pyramid(runtime, pyramid);
        }
        if (pass.descriptor_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(runtime.device, pass.descriptor_pool, nullptr);
        }
        for (const VkPipeline pipeline : {pass.meter_pipeline, pass.resolve_pipeline, pass.present_pipeline,
                 pass.frame_generation_pipeline, pass.glare_first_pipeline, pass.glare_down_pipeline,
                 pass.glare_veil_pipeline, pass.present_near_pipeline, pass.glare_first_detail_pipeline,
                 pass.detail_pipeline, pass.present_near_wide_pipeline, pass.chroma_down_pipeline,
                 pass.bright_splat_pipeline, pass.bright_blur_pipeline, pass.detail_decide_pipeline}) {
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(runtime.device, pipeline, nullptr);
            }
        }
        if (pass.veil_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(runtime.device, pass.veil_sampler, nullptr);
        }
        for (device::ImageResource* image :
                {&pass.fallback_mask, &pass.fallback_chroma, &pass.fallback_detail_chroma, &pass.fallback_held}) {
            if (image->image != VK_NULL_HANDLE) {
                device::destroy_image(runtime, *image);
            }
        }
        if (pass.layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(runtime.device, pass.layout, nullptr);
        }
        if (pass.set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(runtime.device, pass.set_layout, nullptr);
        }
        for (const VkShaderModule module : pass.modules) {
            if (module != VK_NULL_HANDLE) {
                vkDestroyShaderModule(runtime.device, module, nullptr);
            }
        }
    }
    pass = {};
}

VkImageLayout record_world_rt_present_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtPresentPass& pass,
    const std::size_t slot_index,
    const VkCommandBuffer cmd,
    const WorldRtPresentPassInput& input) noexcept {
    if (pass.present_pipeline == VK_NULL_HANDLE || slot_index >= pass.sets.size() || cmd == VK_NULL_HANDLE
        || input.source == VK_NULL_HANDLE || input.source_view == VK_NULL_HANDLE
        || input.linear_depth == VK_NULL_HANDLE || input.linear_depth_view == VK_NULL_HANDLE
        || input.diffuse_albedo == VK_NULL_HANDLE || input.diffuse_albedo_view == VK_NULL_HANDLE
        || input.specular_albedo == VK_NULL_HANDLE || input.specular_albedo_view == VK_NULL_HANDLE
        || input.normal_roughness == VK_NULL_HANDLE || input.normal_roughness_view == VK_NULL_HANDLE
        || input.transparency == VK_NULL_HANDLE || input.transparency_view == VK_NULL_HANDLE
        || input.source_extent.width == 0 || input.source_extent.height == 0
        || input.guide_extent.width == 0 || input.guide_extent.height == 0
        || input.source_stage == VK_PIPELINE_STAGE_2_NONE
        || input.target == VK_NULL_HANDLE || input.target_view == VK_NULL_HANDLE
        || input.target_extent.width == 0 || input.target_extent.height == 0
        || input.exposure.histogram == 0 || input.exposure.state == 0) {
        return VK_IMAGE_LAYOUT_UNDEFINED;
    }
    const WorldRtExposureSettings& settings = input.exposure_settings;
    const WorldRtEyeSettings& eye_settings = input.eye.settings;
    // PsychoVisual's eye adapts the automatic exposure only; manual mode keeps
    // the camera. Night vision and glare need the slot's pyramid.
    const bool eye = input.eye.on && settings.mode == WorldRtExposureMode::automatic;
    const std::uint32_t eye_flags = eye
        ? (eye_settings.night_vision ? kEyeNightVision : 0u) | (eye_settings.glare ? kEyeGlare : 0u)
        : 0u;
    WorldRtGlarePyramid& pyramid = pass.glare[slot_index];
    // Bright adaptation reads the pyramid's log luminance.
    const bool bright = eye && eye_settings.bright_adaptation > 0.0f;
    const std::uint32_t glare_levels = eye_flags != 0 || (eye && eye_settings.night_detail) || bright
        ? ensure_glare_pyramid(runtime, pyramid, input.target_extent)
        : 0;

    const VkDescriptorSet set = pass.sets[slot_index];
    const bool frame_generation = pass.frame_generation_pipeline != VK_NULL_HANDLE
        && input.motion_vector != VK_NULL_HANDLE && input.motion_vector_view != VK_NULL_HANDLE
        && input.frame_generation_depth != VK_NULL_HANDLE && input.frame_generation_depth_view != VK_NULL_HANDLE
        && input.frame_generation_motion != VK_NULL_HANDLE && input.frame_generation_motion_view != VK_NULL_HANDLE
        && input.near_plane > 0.0f;
    std::array<VkDescriptorImageInfo, kImagesPerSet> images{
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.source_view, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.target_view, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.linear_depth_view, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.diffuse_albedo_view, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.motion_vector_view, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.frame_generation_depth_view, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.frame_generation_motion_view, VK_IMAGE_LAYOUT_GENERAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.transparency_view, VK_IMAGE_LAYOUT_GENERAL}};
    // Levels the pyramid lacks repeat its top level, or the source, a float
    // image like them, when it has none; the shaders read only real levels.
    for (std::uint32_t level = 0; level < kWorldRtGlareLevels; ++level) {
        const std::uint32_t real = glare_levels > 0 ? std::min(level, glare_levels - 1) : 0;
        images[kFirstImage[kGlareBinding] + level] = VkDescriptorImageInfo{VK_NULL_HANDLE,
            glare_levels > 0 ? pyramid.levels[real].view : input.source_view, VK_IMAGE_LAYOUT_GENERAL};
        images[kFirstImage[kVeilBinding] + level] = VkDescriptorImageInfo{VK_NULL_HANDLE,
            glare_levels > 0 ? pyramid.veil[real].view : input.source_view, VK_IMAGE_LAYOUT_GENERAL};
    }
    // Without a pyramid, the ring image (which the composite samples) and a
    // 1 x 1 mask stand in; no pass reads them then.
    for (std::uint32_t level = 0; level < kWorldRtGlareLevels; ++level) {
        const std::uint32_t real = glare_levels > 0 ? std::min(level, glare_levels - 1) : 0;
        images[kFirstImage[kVeilFilteredBinding] + level] = VkDescriptorImageInfo{pass.veil_sampler,
            glare_levels > 0 ? pyramid.veil[real].view : input.target_view, VK_IMAGE_LAYOUT_GENERAL};
    }
    images[kFirstImage[kMaskBinding]] = VkDescriptorImageInfo{VK_NULL_HANDLE,
        glare_levels > 0 ? pyramid.mask.view : pass.fallback_mask.view, VK_IMAGE_LAYOUT_GENERAL};
    // Core levels the pyramid lacks repeat its last, or the ring image (also
    // RGBA16F); the shaders read only real ones.
    for (std::uint32_t level = 0; level < kWorldRtGlareLevels; ++level) {
        images[kFirstImage[kCoreBinding] + level] = VkDescriptorImageInfo{VK_NULL_HANDLE,
            glare_levels > 0 ? pyramid.core[std::min(level, glare_levels - 1)].view : input.target_view,
            VK_IMAGE_LAYOUT_GENERAL};
        images[kFirstImage[kDetailBinding] + level] = VkDescriptorImageInfo{VK_NULL_HANDLE,
            glare_levels > 0 ? pyramid.detail[std::min(level, glare_levels - 1)].view : input.target_view,
            VK_IMAGE_LAYOUT_GENERAL};
    }
    images[kFirstImage[kDetailEnergyBinding]] = VkDescriptorImageInfo{VK_NULL_HANDLE,
        glare_levels > 0 ? pyramid.detail_energy.view : input.target_view, VK_IMAGE_LAYOUT_GENERAL};
    images[kFirstImage[kSpecularAlbedoBinding]] =
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.specular_albedo_view, VK_IMAGE_LAYOUT_GENERAL};
    images[kFirstImage[kNormalRoughnessBinding]] =
        VkDescriptorImageInfo{VK_NULL_HANDLE, input.normal_roughness_view, VK_IMAGE_LAYOUT_GENERAL};
    // Chroma levels the pyramid lacks repeat its last, or a 1 x 1 image of
    // their format; the shaders read only real ones.
    for (std::uint32_t level = 0; level < kWorldRtGlareLevels; ++level) {
        images[kFirstImage[kChromaBinding] + level] = VkDescriptorImageInfo{VK_NULL_HANDLE,
            glare_levels > 0 ? pyramid.chroma[std::min(level, glare_levels - 1)].view : pass.fallback_chroma.view,
            VK_IMAGE_LAYOUT_GENERAL};
    }
    images[kFirstImage[kDetailChromaBinding]] = VkDescriptorImageInfo{VK_NULL_HANDLE,
        glare_levels > 0 ? pyramid.detail_chroma.view : pass.fallback_detail_chroma.view, VK_IMAGE_LAYOUT_GENERAL};
    images[kFirstImage[kBrightGridBinding]] = VkDescriptorImageInfo{VK_NULL_HANDLE,
        glare_levels > 0 ? pyramid.bright_grid.view : pass.fallback_chroma.view, VK_IMAGE_LAYOUT_GENERAL};
    images[kFirstImage[kBrightGridAcrossBinding]] = VkDescriptorImageInfo{VK_NULL_HANDLE,
        glare_levels > 0 ? pyramid.bright_grid_across.view : pass.fallback_chroma.view, VK_IMAGE_LAYOUT_GENERAL};
    images[kFirstImage[kNearHeldBinding]] = VkDescriptorImageInfo{VK_NULL_HANDLE,
        glare_levels > 0 ? pyramid.near_held.view : pass.fallback_held.view, VK_IMAGE_LAYOUT_GENERAL};
    for (std::uint32_t level = 0; level < kWorldRtGlareLevels; ++level) {
        const std::uint32_t real = glare_levels > 0 ? std::min(level, glare_levels - 1) : 0;
        images[kFirstImage[kGlareFilteredBinding] + level] = VkDescriptorImageInfo{pass.veil_sampler,
            glare_levels > 0 ? pyramid.levels[real].view : input.target_view, VK_IMAGE_LAYOUT_GENERAL};
    }
    images[kFirstImage[kBrightGridFilteredBinding]] = VkDescriptorImageInfo{pass.veil_sampler,
        glare_levels > 0 ? pyramid.bright_grid.view : pass.fallback_chroma.view, VK_IMAGE_LAYOUT_GENERAL};
    // Without frame generation only the bindings the exposure and present
    // pipelines use are written; the frame generation pipeline does not run.
    std::array<VkWriteDescriptorSet, kBindings> writes{};
    std::uint32_t write_count = 0;
    const auto write = [&](const std::uint32_t binding) {
        VkWriteDescriptorSet& entry = writes[write_count++];
        entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        entry.dstSet = set;
        entry.dstBinding = binding;
        entry.descriptorCount = descriptor_count(binding);
        entry.descriptorType = is_sampled_binding(binding)
            ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        entry.pImageInfo = &images[kFirstImage[binding]];
    };
    for (const std::uint32_t binding : kPresentBindings) {
        write(binding);
    }
    if (frame_generation) {
        for (const std::uint32_t binding : kFrameGenerationBindings) {
            write(binding);
        }
    }
    vkUpdateDescriptorSets(runtime.device, write_count, writes.data(), 0, nullptr);

    constexpr auto compute_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    // The pass writes every ring pixel, so the composite's previous read
    // needs only to finish, and the old contents are discarded.
    image_barriers(cmd, std::array{
        image_barrier(input.source, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            input.source_stage, VK_ACCESS_2_SHADER_WRITE_BIT,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        image_barrier(input.linear_depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            input.source_stage, VK_ACCESS_2_SHADER_WRITE_BIT,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        image_barrier(input.diffuse_albedo, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            input.source_stage, VK_ACCESS_2_SHADER_WRITE_BIT,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        image_barrier(input.specular_albedo, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            input.source_stage, VK_ACCESS_2_SHADER_WRITE_BIT,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        image_barrier(input.normal_roughness, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            input.source_stage, VK_ACCESS_2_SHADER_WRITE_BIT,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        // The trace's overlay writes the layer from its ray tracing stage,
        // RTXPT's sheets pass from its compute stage.
        image_barrier(input.transparency, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT, compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        image_barrier(input.target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)});
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, 1, &set, 0, nullptr);
    // The output's stamps, in order; those of passes that do not run close
    // empty spans.
    std::uint32_t stamped = static_cast<std::uint32_t>(FrameGpuTimestamp::OutputMeterEnd);
    const auto stamp_through = [&](const FrameGpuTimestamp last) {
        for (; stamped <= static_cast<std::uint32_t>(last); ++stamped) {
            if (input.timestamps != nullptr) {
                write_frame_gpu_timestamp(*input.timestamps, cmd, input.timestamp_slot,
                    static_cast<FrameGpuTimestamp>(stamped));
            }
        }
    };

    // The output's stages as profilers name them (device/gpu_labels.h).
    device::GpuLabelSequence labels(cmd);
    labels.next("Output: meter");
    MeterPush meter{};
    meter.histogram = input.exposure.histogram;
    meter.state = input.exposure.state;
    meter.source_extent[0] = input.source_extent.width;
    meter.source_extent[1] = input.source_extent.height;
    meter.target_extent[0] = input.target_extent.width;
    meter.target_extent[1] = input.target_extent.height;
    meter.guide_extent[0] = input.guide_extent.width;
    meter.guide_extent[1] = input.guide_extent.height;
    meter.stride = world_rt_exposure_stride(input.target_extent);
    meter.centre_sigma = settings.centre_sigma;
    meter.centre_floor = settings.centre_floor;
    meter.overlay = input.overlay ? 1u : 0u;
    meter.adopted = input.exposure.adopted;
    // The ring's pinhole: a pixel at r from the centre spans cos^3 of its
    // angle times the centre pixel's solid angle.
    const double fov = input.eye.fov_degrees > 0.0f && input.eye.fov_degrees < 180.0f ? input.eye.fov_degrees : 70.0;
    const double focal = 0.5 * input.target_extent.height / std::tan(0.5 * fov * kPi / 180.0);
    meter.focal = static_cast<float>(focal);
    meter.field_weighting = eye_settings.field_weighting;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.meter_pipeline);
    vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(meter), &meter);
    vkCmdDispatch(
        cmd,
        groups(groups(input.target_extent.width, meter.stride), kMeterGroupSize),
        groups(groups(input.target_extent.height, meter.stride), kMeterGroupSize),
        1);
    compute_barrier(cmd, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    ResolvePush resolve{};
    resolve.histogram = input.exposure.histogram;
    resolve.state = input.exposure.state;
    resolve.key = settings.key;
    // The brightest scene's camera bounds the exposure from below, the
    // darkest's from above.
    resolve.min_log2_exposure = log2_exposure_at_ev100(settings.key, settings.max_ev100);
    resolve.max_log2_exposure = log2_exposure_at_ev100(settings.key, settings.min_ev100);
    resolve.darken_seconds = settings.darken_seconds;
    resolve.brighten_seconds = settings.brighten_seconds;
    resolve.frame_seconds = input.exposure.frame_seconds;
    resolve.low_percentile = settings.low_percentile;
    resolve.high_percentile = settings.high_percentile;
    resolve.environment_cap = settings.environment_cap;
    resolve.emissive_cap = settings.emissive_cap;
    resolve.law_reference_ev100 = settings.law_reference_ev100;
    resolve.law_slope = settings.law_slope;
    resolve.law_floor_ev = settings.law_floor_ev;
    resolve.ev100_offset = kWorldRtExposureEv100Offset;
    resolve.reset_sequence = input.exposure.reset_sequence;
    resolve.eye_reset_sequence = input.exposure.eye_reset_sequence;
    resolve.mode = static_cast<std::uint32_t>(settings.mode);
    resolve.manual_log2_exposure = log2_exposure_at_ev100(settings.key, settings.manual_ev100);
    resolve.compensation = settings.compensation_ev;
    resolve.eye = eye ? 1u : 0u;
    resolve.eye_field_deg2 = field_square_degrees(input.eye.fov_degrees, input.target_extent);
    resolve.eye_seconds = input.eye.held ? 0.0f : input.eye.seconds;
    resolve.eye_slope = eye_settings.brightness_slope;
    // The EV100 of a scene whose mean is the key times the reference white; a
    // key of 0 leaves the target at the range's bound.
    resolve.eye_reference_ev100 = settings.key > 0.0f
        ? std::log2(settings.key * eye_settings.reference_white) + kWorldRtExposureEv100Offset
        : 0.0f;
    resolve.eye_floor_ev = eye_settings.floor_ev;
    resolve.eye_neural_seconds = eye_settings.neural_seconds;
    resolve.eye_after_effect = eye_settings.after_effect;
    resolve.eye_pigment_seconds = eye_settings.pigment_seconds;
    resolve.eye_age = eye_settings.age;
    resolve.eye_rod_scale = eye_settings.rod_scale;
    resolve.eye_dark_slope = eye_settings.dark_slope;
    // Realism r: every time constant divided by 10^(3 (1 - r)) (audit I §5).
    resolve.eye_speed = static_cast<float>(std::pow(10.0, 3.0 * (1.0 - std::clamp(eye_settings.realism, 0.0f, 1.0f))));
    resolve.eye_colour_adaptation = eye && eye_settings.colour_adaptation && input.exposure.adopted != 0 ? 1u : 0u;
    resolve.adopted = input.exposure.adopted;
    // The screen's paper white: a ring unit as the display shows it.
    resolve.eye_viewer_white = eye_settings.viewer_white ? input.eye.ring_to_display * input.eye.display_nits : 0.0f;
    resolve.eye_slow_weight = eye_settings.slow_weight;
    {
        const std::uint32_t samples_x = groups(input.target_extent.width, meter.stride);
        const std::uint32_t samples_y = groups(input.target_extent.height, meter.stride);
        resolve.meter_groups = groups(samples_x, kMeterGroupSize) * groups(samples_y, kMeterGroupSize);
        // The view's solid angle, 4 atan(a b / (f sqrt(f^2 + a^2 + b^2)))
        // for half-extents a and b, in the centre pixel's (1 / f^2 sr), a
        // sample every stride^2 pixels.
        const double a = 0.5 * input.target_extent.width;
        const double b = 0.5 * input.target_extent.height;
        const double view = 4.0 * std::atan(a * b / (focal * std::sqrt(focal * focal + a * a + b * b)));
        resolve.meter_solid_angle = static_cast<float>(view * focal * focal / (static_cast<double>(meter.stride) * meter.stride));
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.resolve_pipeline);
    vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(resolve), &resolve);
    vkCmdDispatch(cmd, 1, 1, 1);
    compute_barrier(cmd, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    stamp_through(FrameGpuTimestamp::OutputMeterEnd);
    labels.next("Output: glare pyramid");

    PresentPush present{};
    present.state = input.exposure.state;
    present.source_extent[0] = input.source_extent.width;
    present.source_extent[1] = input.source_extent.height;
    present.target_extent[0] = input.target_extent.width;
    present.target_extent[1] = input.target_extent.height;
    present.flags = (input.overlay ? kPresentOverlay : 0u) | (resolve.eye_colour_adaptation != 0 ? kEyeColourAdaptation : 0u);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            present.white_balance[row][column] = input.white_balance.rows[row][column];
        }
    }
    if (glare_levels > 0) {
        // The ring's angular pixel size at its centre, for a pinhole camera.
        const double degrees_per_pixel = 180.0 / (kPi * focal);
        // The ring's focal length (pixels): each source pixel's solid angle.
        present.glare_tint[3] = static_cast<float>(focal);
        const WorldRtGlarePlan plan = (eye_flags & kEyeGlare) != 0
            ? world_rt_glare_plan(glare_levels, static_cast<float>(degrees_per_pixel), eye_settings.age,
                  eye_settings.pigmentation, eye_settings.glare_strength)
            : WorldRtGlarePlan{};
        present.flags |= eye_flags | (plan.top_level >= 0 ? kGlareVeilLevels : 0u);
        // The ring's Gaussians (the present's nearVeil): which take the
        // scatter's colour, and which blur the limited excess light, which also
        // picks the present's pipeline. With any of them the first pass stores
        // each ring pixel's excess as their tiles hold it (kNearHeld); set
        // here, before it, so that the two see the same bits.
        const bool near_gaussians = (eye_flags & kEyeGlare) != 0
            && (plan.near_weight[0] > 0.0f || plan.near_weight[1] > 0.0f || plan.direct_weight > 0.0f);
        present.flags |= (plan.near_tinted[0] ? kNearTintedA : 0u) | (plan.near_tinted[1] ? kNearTintedB : 0u)
            | (plan.direct_tinted ? kNearTintedDirect : 0u)
            | (plan.near_core[0] || !(plan.near_weight[0] > 0.0f) ? kNearCoreA : 0u)
            | (plan.near_core[1] || !(plan.near_weight[1] > 0.0f) ? kNearCoreB : 0u)
            | (plan.direct_core || !(plan.direct_weight > 0.0f) ? kNearCoreDirect : 0u)
            | (near_gaussians ? kNearHeld : 0u);
        present.display[0] = input.eye.ring_to_display;
        present.display[1] = input.eye.sdr_shaping ? 1.0f : 0.0f;
        present.display[2] = input.eye.peak;
        present.display[3] = input.eye.display_nits;
        present.display_response[0] = 1.0f / input.eye.anchor;
        present.display_response[1] = input.eye.logit_weight;
        present.display_response[2] = input.eye.exponent;
        present.display_response[3] = 1.0f / input.eye.compression;
        present.eye_control[0] = input.eye.target_bt2020 ? 1.0f : 0.0f;
        present.eye_control[1] = eye_settings.colour_loss;
        present.eye_control[2] = eye_settings.rod_tint;
        present.eye_control[3] = eye_settings.colour_floor;
        present.glare_core[0] = eye_settings.glare_core;
        present.glare_core[1] = static_cast<float>(plan.core_levels);
        present.detail_records = pyramid.detail_records_address;
        if (bright) {
            // Bright adaptation (world_rt_present.comp, brightAdaptationGain):
            // from half the display's peak, its grid's cells 2 degrees square
            // in level 0 texels, 2 ring pixels each, blurred over 2 cells.
            const auto cell = static_cast<std::uint32_t>(std::lround(kBrightCellDegrees / (2.0 * degrees_per_pixel)));
            present.bright_adaptation[0] = std::min(eye_settings.bright_adaptation, 1.0f);
            present.bright_adaptation[1] = 0.5f * input.eye.peak;
            present.bright_adaptation[2] =
                static_cast<float>(std::max(pyramid.bright_cell, std::min(cell, kBrightLargestCell)));
            present.bright_adaptation[3] = kBrightBlurCells;
        }

        // Every level is rewritten, so its old contents are discarded.
        const auto veil_levels = static_cast<std::uint32_t>(plan.top_level + 1);
        std::array<VkImageMemoryBarrier2, 5 * kWorldRtGlareLevels + 6> discard{};
        for (std::uint32_t level = 0; level < glare_levels; ++level) {
            discard[level] = image_barrier(pyramid.levels[level].image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        for (std::uint32_t level = 0; level < veil_levels; ++level) {
            discard[glare_levels + level] = image_barrier(pyramid.veil[level].image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        // The first pass rewrites every mask texel, and for the ring's
        // Gaussians every ring pixel's excess.
        std::uint32_t discards = glare_levels + veil_levels;
        discard[discards++] = image_barrier(pyramid.mask.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if ((present.flags & kNearHeld) != 0u) {
            discard[discards++] = image_barrier(pyramid.near_held.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        for (std::uint32_t level = 0; level < plan.core_levels; ++level) {
            discard[discards++] = image_barrier(pyramid.core[level].image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        // Night detail rewrites its levels and band 0's energy whole.
        const bool night_detail = eye_settings.night_detail;
        if (night_detail) {
            for (std::uint32_t level = 0; level < glare_levels; ++level) {
                discard[discards++] = image_barrier(pyramid.detail[level].image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                    compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }
            discard[discards++] = image_barrier(pyramid.detail_energy.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            for (std::uint32_t level = 0; level < glare_levels; ++level) {
                discard[discards++] = image_barrier(pyramid.chroma[level].image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                    compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }
            discard[discards++] = image_barrier(pyramid.detail_chroma.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        // Bright adaptation rewrites the grid's cells the ring takes.
        if (bright) {
            for (const device::ImageResource* grid : {&pyramid.bright_grid, &pyramid.bright_grid_across}) {
                discard[discards++] = image_barrier(grid->image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                    compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }
        }
        image_barriers(cmd, discard.data(), discards);
        // The light the viewer sees under the picture: the screen's black and
        // the room's light it sends back (cd/m^2); night detail's passes and
        // the present's pixels take it.
        const float viewer_light =
            eye_settings.screen_black + eye_settings.screen_reflectance * eye_settings.screen_lux / static_cast<float>(kPi);
        if (night_detail) {
            // Night detail's decision (world_rt_present.comp, detailDecide),
            // from the exposure the resolve left, which every later pass
            // reads: its records launch the first pass with night detail or
            // without, and the levels' passes or none, and tell the present.
            PresentPush decide = present;
            decide.glare_control[0] = detail_exposure_bound(present, viewer_light);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.detail_decide_pipeline);
            vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(decide), &decide);
            vkCmdDispatch(cmd, 1, 1, 1);
            compute_barrier(cmd, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | compute_stage);
        }
        // The pyramid's passes, each with the push constants it takes, laid
        // into steps with one barrier before each, not one each: the chains
        // down from level 0 (the excess, the limited excess, night detail's
        // chroma, and bright adaptation's grid and its blurs) each read and
        // write images of their own, and so do the two up to level 0 (night
        // detail's change and the veil), so that no dispatch of a step reads
        // or writes what another of its step writes, and each sees what it
        // saw behind a barrier of its own. Their small levels had each
        // drained the GPU and filled it again.
        struct OutputDispatch {
            VkPipeline pipeline = VK_NULL_HANDLE;
            PresentPush push{};
            std::uint32_t groups_x = 0;
            std::uint32_t groups_y = 0;
            // Its record in detail_records, whose launch the frame's decision
            // sets, or kDirectDispatch.
            std::uint32_t record = kDirectDispatch;
        };
        struct OutputStep {
            std::array<OutputDispatch, 4> dispatches{};
            std::uint32_t count = 0;
        };
        // Down, step k holds each chain's level k (the first pass made level
        // 0) and bright adaptation's k-th pass; up, step i each chain's i-th
        // pass from its top: the veil's levels with the top's wide Gaussians
        // after the top, night detail's levels.
        std::array<OutputStep, kWorldRtGlareLevels + 1> down{};
        std::array<OutputStep, kWorldRtGlareLevels + kWorldRtGlareComponents + 1> up{};
        std::uint32_t down_steps = 0;
        std::uint32_t up_steps = 0;
        // While set, the passes added launch by the frame's decision, each
        // from its level's record (night detail's levels).
        bool decided = false;
        const auto add = [&](auto& steps, std::uint32_t& used, const std::uint32_t step, const VkPipeline pipeline,
                             const std::uint32_t groups_x, const std::uint32_t groups_y) {
            OutputStep& at = steps[std::min<std::size_t>(step, steps.size() - 1)];
            at.dispatches[std::min<std::size_t>(at.count, at.dispatches.size() - 1)] = OutputDispatch{
                pipeline, present, groups_x, groups_y, decided ? kDetailLevelRecord + present.level : kDirectDispatch};
            at.count = std::min<std::uint32_t>(at.count + 1, static_cast<std::uint32_t>(at.dispatches.size()));
            used = std::max(used, step + 1);
        };
        const auto add_level = [&](auto& steps, std::uint32_t& used, const std::uint32_t step,
                                   const VkPipeline pipeline, const std::uint32_t level) {
            present.level = level;
            const VkExtent2D extent = glare_level_extent(input.target_extent, level);
            add(steps, used, step, pipeline, groups(extent.width, kPresentGroupSize),
                groups(extent.height, kPresentGroupSize));
        };
        const auto record_steps = [&](const auto& steps, const std::uint32_t first, const std::uint32_t used) {
            for (std::uint32_t step = first; step < used; ++step) {
                compute_barrier(cmd,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                        | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                for (std::uint32_t i = 0; i < steps[step].count; ++i) {
                    const OutputDispatch& dispatch = steps[step].dispatches[i];
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dispatch.pipeline);
                    vkCmdPushConstants(
                        cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dispatch.push), &dispatch.push);
                    if (dispatch.record != kDirectDispatch) {
                        vkCmdDispatchIndirect(
                            cmd, pyramid.detail_records.buffer, dispatch.record * kDetailRecordBytes);
                    } else {
                        vkCmdDispatch(cmd, dispatch.groups_x, dispatch.groups_y, 1);
                    }
                }
            }
        };
        static_assert(kWorldRtGlareLevels >= 3, "bright adaptation's three passes take the first down steps");
        // With night detail the first pass also takes band 0's energy.
        if (night_detail) {
            present.glare_control[1] = kDetailBeta[0];
        }
        {
            present.level = 0;
            const VkExtent2D extent = glare_level_extent(input.target_extent, 0);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.glare_first_pipeline);
            vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(present), &present);
            if (night_detail) {
                // The decision launches strictly one of the two (the other has
                // z = 0 workgroups), so no barrier is needed between them.
                vkCmdDispatchIndirect(cmd, pyramid.detail_records.buffer, kDetailPlainRecord * kDetailRecordBytes);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.glare_first_detail_pipeline);
                vkCmdDispatchIndirect(cmd, pyramid.detail_records.buffer, kDetailLevelRecord * kDetailRecordBytes);
            } else {
                vkCmdDispatch(cmd, groups(extent.width, kPresentGroupSize), groups(extent.height, kPresentGroupSize), 1);
            }
        }
        for (std::uint32_t level = 1; level < glare_levels; ++level) {
            add_level(down, down_steps, level, pass.glare_down_pipeline, level);
        }
        // The limited excess down to the last core level.
        present.glare_core[2] = 1.0f;
        for (std::uint32_t level = 1; level < plan.core_levels; ++level) {
            add_level(down, down_steps, level, pass.glare_down_pipeline, level);
        }
        present.glare_core[2] = 0.0f;
        if (bright) {
            // Bright adaptation's grid from level 0, a workgroup a cell; then
            // blurred across the cells and down them.
            const auto cell = static_cast<std::uint32_t>(present.bright_adaptation[2]);
            const VkExtent2D cells = bright_grid_cells(input.target_extent, cell);
            add(down, down_steps, 1, pass.bright_splat_pipeline, cells.width, cells.height);
            for (std::uint32_t direction = 0; direction < 2; ++direction) {
                present.level = direction;
                add(down, down_steps, 2 + direction, pass.bright_blur_pipeline, groups(cells.width, kPresentGroupSize),
                    groups(kBrightGridBins * cells.height, kPresentGroupSize));
            }
        }
        std::uint32_t detail_step = 0;
        if (night_detail) {
            // Night detail (world_rt_present.comp, detailPass): the bands of
            // 0.5 cpd or more anywhere on the ring, band k on level k - 1, as
            // far up as the pyramid reaches; from the coarsest band down,
            // each level's gains and change. A band's frequency in the scene
            // grows off axis, as the pixels per degree do, 1 / cos^1.5 of the
            // angle (detailScenePpd), so the corners reach the most bands;
            // each texel takes only those of 0.5 cpd or more where it lies.
            const double ppd_centre = focal * kPi / 180.0;
            const double corner = std::hypot(0.5 * input.target_extent.width, 0.5 * input.target_extent.height);
            const double corner_cosine = focal / std::hypot(focal, corner);
            const double ppd_corner = ppd_centre / (corner_cosine * std::sqrt(corner_cosine));
            const double ppd_viewer = input.target_extent.width / std::max(static_cast<double>(eye_settings.screen_degrees), 1.0);
            std::uint32_t bands = 0;
            for (std::uint32_t band = 1; band < glare_levels; ++band) {
                if (kDetailNu[band] * ppd_corner >= 0.5) {
                    bands = band;
                }
            }
            const std::array<float, 3> core = {present.glare_core[0], present.glare_core[1], present.glare_core[2]};
            present.glare_near[0] = static_cast<float>(ppd_centre);
            present.glare_near[1] = static_cast<float>(focal);
            present.glare_near[2] = static_cast<float>(ppd_viewer);
            present.glare_near[3] = local_adaptation_level(glare_levels, degrees_per_pixel, eye_settings.local_degrees);
            present.glare_core[0] = kDetailNu[0];
            present.glare_core[1] = kDetailNu[0] * ppd_corner >= 0.5 ? 1.0f : 0.0f;
            present.glare_core[2] = static_cast<float>(glare_levels);
            present.white_balance[0][3] = viewer_light;
            const std::uint32_t detail_levels = std::max(bands, 1u);
            decided = true;
            // The chroma's levels up to the coarsest band's next; the first
            // pass made level 0.
            for (std::uint32_t level = 1; level <= detail_levels; ++level) {
                add_level(down, down_steps, level, pass.chroma_down_pipeline, level);
            }
            for (std::uint32_t level = detail_levels; level-- > 0;) {
                const std::uint32_t band = level + 1;
                present.glare_control[0] = kDetailNu[band];
                present.glare_control[1] = kDetailBeta[band];
                present.glare_control[2] = band <= bands ? 1.0f : 0.0f;
                present.glare_control[3] = level + 1 < detail_levels ? 1.0f : 0.0f;
                add_level(up, up_steps, detail_step++, pass.detail_pipeline, level);
            }
            decided = false;
            for (std::size_t i = 0; i < core.size(); ++i) {
                present.glare_core[i] = core[i];
            }
            present.flags |= kEyeNightDetail;
        }
        // The scatter's colour at 1.6 degrees and wider; the rest is white.
        const std::array<float, 3> tint = world_rt_glare_tint(eye_settings.pigmentation);
        for (std::size_t channel = 0; channel < 3; ++channel) {
            present.glare_tint[channel] = tint[channel];
        }
        const auto set_tint = [&](const bool tinted) {
            present.flags = tinted ? present.flags | kGlareTinted : present.flags & ~kGlareTinted;
        };
        // The veil sums down from the highest level that holds a Gaussian;
        // night vision reads the levels' log luminance as the down passes
        // left it.
        std::uint32_t veil_step = 0;
        for (std::uint32_t level = veil_levels; level-- > 0;) {
            present.glare_control[0] = plan.level_weight[level];
            present.glare_control[1] = plan.level_sigma[level];
            present.glare_control[2] = level + 1 < veil_levels ? 1.0f : 0.0f;
            present.glare_control[3] = 0.0f;
            set_tint(plan.level_tinted[level]);
            add_level(up, up_steps, veil_step++, pass.glare_veil_pipeline, level);
            // The top level's Gaussians too wide for the apron, each over the
            // whole level.
            for (std::uint32_t wide = 0; level + 1 == veil_levels && wide < plan.wide_count; ++wide) {
                present.glare_control[0] = plan.wide_weight[wide];
                present.glare_control[1] = plan.wide_sigma[wide];
                present.glare_control[2] = wide < plan.wide_core ? 1.0f : 0.0f;
                present.glare_control[3] = 1.0f;
                set_tint(plan.wide_tinted[wide]);
                add_level(up, up_steps, veil_step++, pass.glare_veil_pipeline, level);
            }
        }
        record_steps(down, 1, down_steps);
        stamp_through(FrameGpuTimestamp::OutputBrightEnd);
        labels.next("Output: night detail and veil");
        record_steps(up, 0, up_steps);
        // The present reads veil level 0 through the sampler, and the excess
        // the first pass stored at each ring pixel (no step may lie between
        // them).
        compute_barrier(cmd, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        stamp_through(FrameGpuTimestamp::OutputVeilEnd);
        present.level = 0;
        present.glare_control[0] = local_adaptation_level(glare_levels, degrees_per_pixel, eye_settings.local_degrees);
        present.glare_control[1] = static_cast<float>(glare_levels);
        present.glare_control[2] = plan.direct_weight;
        present.glare_control[3] = plan.direct_sigma;
        present.glare_near[0] = plan.near_weight[0];
        present.glare_near[1] = plan.near_sigma[0];
        present.glare_near[2] = plan.near_weight[1];
        present.glare_near[3] = plan.near_sigma[1];
        set_tint(false);
    }
    stamp_through(FrameGpuTimestamp::OutputVeilEnd);
    labels.next("Output: present");
    // With Gaussians under four ring pixels wide, the present blurs them too,
    // where excess light lies within their reach, from the excess the first
    // pass stored for them.
    const bool near = (present.flags & kNearHeld) != 0u;
    constexpr std::uint32_t kNearCore = kNearCoreA | kNearCoreB | kNearCoreDirect;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, !near ? pass.present_pipeline
        : (present.flags & kNearCore) == kNearCore ? pass.present_near_pipeline : pass.present_near_wide_pipeline);
    vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(present), &present);
    vkCmdDispatch(
        cmd,
        groups(input.target_extent.width, kPresentGroupSize),
        groups(input.target_extent.height, kPresentGroupSize),
        1);

    if (frame_generation) {
        labels.next("Output: frame generation inputs");
        // The ring image's depth and motion are rewritten whole at the render
        // extent. The presenter copies them in Minecraft's submit, which the
        // composite_done gate orders before this ring image's next trace.
        image_barriers(cmd, std::array{
            image_barrier(input.motion_vector, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                input.source_stage, VK_ACCESS_2_SHADER_WRITE_BIT,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
            image_barrier(input.frame_generation_depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            image_barrier(input.frame_generation_motion, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)});
        FrameGenerationPush push{};
        push.extent[0] = input.guide_extent.width;
        push.extent[1] = input.guide_extent.height;
        push.near_plane = input.near_plane;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.frame_generation_pipeline);
        vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd,
            groups(input.guide_extent.width, kFrameGenerationGroupSize),
            groups(input.guide_extent.height, kFrameGenerationGroupSize),
            1);
        // Read by a copy in Minecraft's submit, after its timeline wait.
        image_barriers(cmd, std::array{
            image_barrier(input.frame_generation_depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
            image_barrier(input.frame_generation_motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT)});
    }

    image_barriers(cmd, std::array{
        image_barrier(input.target, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            compute_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)});
    return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

}  // namespace renderer::frame
