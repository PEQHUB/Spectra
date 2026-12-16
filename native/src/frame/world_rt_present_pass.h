#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"
#include "frame_gpu_timestamps.h"
#include "world_rt_exposure.h"
#include "world_rt_glare.h"

namespace renderer::frame {

// One submit slot's glare pyramid: level k is a pair of RGBA32F storage images
// at ceil(ring / 2^(k + 1)) and two texels more each side, the excess light
// filtered down to it and the veil summed up to it; with them the excess mask
// (RGBA32F, one texel per 32 x 32 ring pixels: the most excess light and the
// least light they show), and
// the levels again (RGBA16F) of the excess limited at the glare core. Made
// when the eye first needs them at that ring extent, and remade only when the
// slot's previous frame has retired.
struct WorldRtGlarePyramid {
    std::array<device::ImageResource, kWorldRtGlareLevels> levels{};
    std::array<device::ImageResource, kWorldRtGlareLevels> veil{};
    std::array<device::ImageResource, kWorldRtGlareLevels> core{};
    // Night detail (RGBA16F): each level's change to log luminance and
    // chroma, and band 0's energies at level 0; its chroma levels (RG32F),
    // and band 0's chroma gains at level 0 (RG16F).
    std::array<device::ImageResource, kWorldRtGlareLevels> detail{};
    device::ImageResource detail_energy{};
    std::array<device::ImageResource, kWorldRtGlareLevels> chroma{};
    device::ImageResource detail_chroma{};
    device::ImageResource mask{};
    // The excess light the present's Gaussians under four ring pixels wide
    // blur, at each ring pixel (RG32UI, half pairs as their tiles hold it):
    // the first pass stores it, the present's tiles read it
    // (world_rt_present.comp, nearHeld).
    device::ImageResource near_held{};
    // Bright adaptation's bilateral grid (RG32F), and its blur across the
    // cells: the cells its smallest cell (bright_cell level 0 texels square)
    // leaves on level 0, its bins stacked down (world_rt_present.comp,
    // brightAdaptationGain).
    device::ImageResource bright_grid{};
    device::ImageResource bright_grid_across{};
    std::uint32_t bright_cell = 0;
    // Night detail's dispatch records (world_rt_present_pass.cpp,
    // kDetailRecords), which each frame's decision rewrites, and their
    // address.
    device::BufferResource detail_records{};
    VkDeviceAddress detail_records_address = 0;
    std::uint32_t count = 0;
    VkExtent2D ring{};
    bool failed = false;
};

// The present pass: the exposure meter (shaders/world_rt_exposure_meter.comp),
// the exposure resolve (shaders/world_rt_exposure_resolve.comp) and the
// present (shaders/world_rt_present.comp), which writes the frame's radiance
// times the auto exposure into the host ring image the composite tone maps;
// with PsychoVisual's eye on, three specializations of the present shader
// first build the glare pyramid and its veil, and a fourth adds the glare's
// narrowest Gaussians after it; then, for DLSS Frame Generation, the ring
// image's own depth and motion (shaders/world_rt_frame_generation.comp). All
// share one pipeline layout. Each submit slot has its own descriptor set and
// pyramid, rewritten only after the slot's previous frame retired.
struct WorldRtPresentPass {
    std::array<VkShaderModule, 4> modules{};
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline meter_pipeline = VK_NULL_HANDLE;
    VkPipeline resolve_pipeline = VK_NULL_HANDLE;
    VkPipeline present_pipeline = VK_NULL_HANDLE;
    VkPipeline frame_generation_pipeline = VK_NULL_HANDLE;
    VkPipeline glare_first_pipeline = VK_NULL_HANDLE;
    VkPipeline glare_down_pipeline = VK_NULL_HANDLE;
    VkPipeline glare_veil_pipeline = VK_NULL_HANDLE;
    // The present with the Gaussians under four ring pixels wide, all within
    // 0.4 degrees, or some wider (a wide field of view on a small ring).
    VkPipeline present_near_pipeline = VK_NULL_HANDLE;
    VkPipeline present_near_wide_pipeline = VK_NULL_HANDLE;
    // The first glare pass with night detail's band-0 energy, and night
    // detail's level passes.
    VkPipeline glare_first_detail_pipeline = VK_NULL_HANDLE;
    VkPipeline detail_pipeline = VK_NULL_HANDLE;
    // Night detail's chroma levels from level 1 up.
    VkPipeline chroma_down_pipeline = VK_NULL_HANDLE;
    // Night detail's decision, after the exposure resolve: whether the
    // frame's exposure leaves any pixel some of it.
    VkPipeline detail_decide_pipeline = VK_NULL_HANDLE;
    // Bright adaptation's grid: its splat from level 0, and its blurs.
    VkPipeline bright_splat_pipeline = VK_NULL_HANDLE;
    VkPipeline bright_blur_pipeline = VK_NULL_HANDLE;
    // Bilinear, clamped: the present's read of veil level 0.
    VkSampler veil_sampler = VK_NULL_HANDLE;
    // A 1 x 1 RGBA32F image for the excess mask's binding while no slot has
    // a pyramid; no pass reads it then.
    device::ImageResource fallback_mask{};
    // 1 x 1 RG32F, RG16F and RG32UI images for the chroma, grid and near
    // held bindings while no slot has a pyramid; no pass reads them then.
    device::ImageResource fallback_chroma{};
    device::ImageResource fallback_detail_chroma{};
    device::ImageResource fallback_held{};
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    std::vector<WorldRtGlarePyramid> glare;
};

// The present's white balance: a linear Rec.709 matrix (rows) applied to the
// exposed radiance. The identity balances nothing.
struct WorldRtWhiteBalance {
    float rows[3][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
};

// PsychoVisual's eye (shaders/world_rt_eye.glsl): Spectra's PsychoVisual
// section, which the settings packet sets (contracts/include/r2/r2_settings.h;
// domains in seam/renderer_settings.cpp). The defaults are the human data's.
struct WorldRtEyeSettings {
    // Night and day: the display EV per scene EV below the reference, 0.165 /
    // 0.41 = 0.40. Brightness grows 0.165 log per log of white luminance (LUTCHI
    // R-VL, Luo et al. 1993, Color Res. Appl. 18(2):98-113, data at Zenodo
    // 4394536) and a viewer at fixed adaptation sees it grow with exponent 0.41
    // (Stevens & Stevens 1963, JOSA 53(3):375-385: 0.33 dark-adapted, 0.44 at
    // 3,183 cd/m^2), so equal brightness ratios take 0.40; a hypothesis from
    // public data, not a fitted law. The reference white (cd/m^2): a scene
    // whose mean is the key times it shows its mean at the key, and brighter
    // ones stay there; 843, LUTCHI's brightest, since no data say more. The
    // floor (EV): the most the law takes away, -10, which its slope reaches
    // at EV100 -14.6, so the slope sets every night's darkness.
    float brightness_slope = 0.165f / 0.41f;
    float reference_white = 843.0f;
    float floor_ev = -10.0f;
    // Neural light adaptation's time constant (s): gain settles within
    // 50-150 ms (Hayhoe, Benimoff & Hood 1987, Vision Res. 27(11):1981-1996;
    // Pattanaik et al. 2000 use 80 ms for cones and 150 ms for rods).
    float neural_seconds = 0.1f;
    // The bleaching after-effect's strength (1 the Dowling-Rushton data, 0
    // off, the default: at 1 a look from sunlit ground into shade dimmed the
    // picture by up to 2.5 EV) and the cone pigment's regeneration time (s):
    // 105, Hollins & Alpern 1973, J. Gen. Physiol. 62(4):430-447.
    float after_effect = 0.0f;
    float pigment_seconds = 105.0f;
    // The observer's age (years), for the pupil (Watson & Yellott 2012) and the
    // glare (CIE 135/1999): 30.
    float age = 30.0f;
    // Dark adaptation (psychov-research research/audit/I-dark-adaptation.md):
    // the rods' loss times rod_scale (1 the thresholds'; van den Brink 1962's
    // brightness matches suggest 0.8); the display EV per EV of the eye's
    // deficit, 0.4 the night/day law's own slope (adaptation trades time for
    // level as light level does) to 1 (no compensation); and the realism r,
    // every time constant divided by 10^(3 (1 - r)): 1 real time, 0.38 the
    // game's (its day 72 times shorter than a real one), so the eye adapts
    // over the game's dusk as a real one over a real dusk.
    float rod_scale = 1.0f;
    float dark_slope = 0.4f;
    float realism = 0.38f;
    // The slow subtractive stage (audit I §3: 10-15 s to steady state,
    // Hayhoe, Levin & Koshel 1992; a 4-second time constant): the display EV
    // per EV it has still to follow. Its brightness was never measured, so 0.
    float slow_weight = 0.0f;
    // Colour adaptation (psychov-research research/audit/E-chromatic-
    // adaptation.md, B4): the eye adapts, partly, to the colour of the light on
    // what it sees, less under light warmer than 2856 K, and that replaces the
    // camera's white balance. Off by default, the owner's choice in game.
    bool colour_adaptation = false;
    // The eye's field weighting (shaders/world_rt_exposure.glsl,
    // kExposureField*): 0 the camera's default centre Gaussian, 1 every sample
    // alike, 2 Watson 2014's retinal ganglion cell density about the centre
    // (experimental; psychov-research research/13 and 14 P2). None has
    // observer data; 2, the owner's choice in game, by default.
    std::uint32_t field_weighting = 2;
    // Its viewer adapts as bright as the screen's paper white, not the
    // scene's white (audit E §4's switch: the viewer's own luminance term,
    // which tints a noon scene 0.014 u'v' bluish); off by default.
    bool viewer_white = false;
    // Night detail (psychov-research research/audit/H-contrast-csf-night.md):
    // remove the detail a dark-adapted eye cannot see; and the angle the
    // screen's width spans at the viewer's eyes (degrees), which sets the
    // frequencies the viewer sees it at (a 27-inch screen at 60 cm, 53).
    bool night_detail = true;
    float screen_degrees = 50.0f;
    // The viewing room (psychov-research research/10 §7, research/08 R1): the
    // screen's own black (cd/m^2) and the light falling
    // on it (lux) times the share it sends back as a white surface would,
    // which the viewer sees under the picture (night detail, audit H §3). A
    // dark room by default (an OLED, no light on the screen), which leaves
    // every term as without them.
    float screen_black = 0.0f;
    float screen_lux = 0.0f;
    float screen_reflectance = 0.01f;
    // The screen's white (cd/m^2), at which an SDR picture's white shows.
    float screen_white = 100.0f;
    // Glare: on, its strength (1 the CIE function), and the eye's
    // pigmentation, the CIE p: 0 very dark, 0.5 brown, 1.0 blue-green, 1.21
    // light blue (Vos & van den Berg; research/05 §4). A quarter of the CIE
    // function's veil for a very dark eye, the owner's choice in game.
    bool glare = true;
    float glare_strength = 0.25f;
    float pigmentation = 0.0f;
    // The most light the glare's Gaussians within 0.4 degrees scatter, in
    // multiples of the display's peak: E_s E / (E + E_s) of the excess E.
    // Displayed glare stops making a light look brighter by about 10x the
    // peak and is seen as a bright ring around it from 7x to 45x (Yoshida,
    // Ihrke, Mantiuk & Seidel 2008, APGV, and Yoshida's thesis, ch. 7), at
    // 10 the near glow ends at the light's own edge (psychov-research
    // research/audit/J-glare-appearance.md §6). 1, the owner's choice in game.
    float glare_core = 1.0f;
    // Night vision: on, its colour loss and rod tint strengths (1 Wanat &
    // Mantiuk 2014's data), the luminance below which colour stops fading
    // (cd/m^2; 0.062, their lowest match), and the local adaptation's width
    // (degrees; 0.131, Vangorp et al. 2015's model 7).
    bool night_vision = true;
    float colour_loss = 1.0f;
    float rod_tint = 1.0f;
    float colour_floor = 0.062f;
    float local_degrees = 0.131f;
    // Bright adaptation (shaders/world_rt_present.comp, brightAdaptationGain):
    // the display EV taken off per stop a region's light stands above half
    // the display's peak, 0 off. 0.6 keeps a sunlit cloud's shading on SDR,
    // whose tone curve holds some 3 stops above mid grey, where the sky and
    // sunlit clouds stand 3 to 4.5 stops above the land's mean.
    float bright_adaptation = 0.6f;
};

// PsychoVisual's eye for one frame. The display terms are the selected
// PsychoV's (present::eye_display).
struct WorldRtEyeInput {
    bool on = false;
    // The exposure is held (bench reference, burst): the eye does not advance.
    bool held = false;
    // The time the eye adapts over since the last frame (seconds): the
    // game's, which stops while a singleplayer game is paused (audit E §5:
    // adaptation is frozen in menus) and keeps a stall's time.
    float seconds = 0.0f;
    // Ring units to the tone mapper's input (display units, 1 its reference
    // white), its peak there, cd/m^2 per unit, and its response to grey
    // (present::EyeDisplay).
    float ring_to_display = 1.0f;
    float peak = 1.0f;
    float display_nits = 100.0f;
    bool sdr_shaping = false;
    bool target_bt2020 = false;
    float anchor = 0.18f;
    float logit_weight = 0.0f;
    float exponent = 1.0f;
    float compression = 1.0f;
    // The camera's vertical field of view (degrees).
    float fov_degrees = 70.0f;
    WorldRtEyeSettings settings{};
};

struct WorldRtPresentPassInput {
    // The radiance the frame shows: unexposed (cd/m^2), RGBA32F, finite and
    // nonnegative, at `source_extent`. The present scales it bilinearly to
    // `target_extent` when the two differ, and the meter reads it there.
    // The primary hit's linear depth (R32F) and diffuse albedo (RGBA8), which
    // classify the meter's samples, its specular albedo (RGBA8), which with
    // the diffuse gives the light a lit surface reflects, and its normal and
    // linear roughness (RGBA16F), are at `guide_extent`. All five are in
    // GENERAL, last written by `source_stage`.
    VkImage source = VK_NULL_HANDLE;
    VkImageView source_view = VK_NULL_HANDLE;
    VkImage linear_depth = VK_NULL_HANDLE;
    VkImageView linear_depth_view = VK_NULL_HANDLE;
    VkImage diffuse_albedo = VK_NULL_HANDLE;
    VkImageView diffuse_albedo_view = VK_NULL_HANDLE;
    VkImage specular_albedo = VK_NULL_HANDLE;
    VkImageView specular_albedo_view = VK_NULL_HANDLE;
    VkImage normal_roughness = VK_NULL_HANDLE;
    VkImageView normal_roughness_view = VK_NULL_HANDLE;
    VkExtent2D source_extent{};
    VkExtent2D guide_extent{};
    VkPipelineStageFlags2 source_stage = VK_PIPELINE_STAGE_2_NONE;
    // Ray Reconstruction's transparency layer (RGBA32F, premultiplied, at
    // `source_extent`, GENERAL, last written by the trace's ray tracing),
    // laid over the source when `overlay` is set: on a frame whose trace drew
    // its particles, weather and air there for Ray Reconstruction, which then
    // did not run, so the source is the bare trace.
    VkImage transparency = VK_NULL_HANDLE;
    VkImageView transparency_view = VK_NULL_HANDLE;
    bool overlay = false;
    // The host ring image, RGBA16F; its previous contents are discarded.
    VkImage target = VK_NULL_HANDLE;
    VkImageView target_view = VK_NULL_HANDLE;
    VkExtent2D target_extent{};
    // Optional, for DLSS Frame Generation: the frame's motion vectors (RG32F,
    // at `guide_extent`, GENERAL, last written by `source_stage`), and the
    // ring image's depth (R32F) and motion (RG16F) at least that large, which
    // the pass leaves in GENERAL. `near_plane` is the raygen's, in blocks.
    VkImage motion_vector = VK_NULL_HANDLE;
    VkImageView motion_vector_view = VK_NULL_HANDLE;
    VkImage frame_generation_depth = VK_NULL_HANDLE;
    VkImageView frame_generation_depth_view = VK_NULL_HANDLE;
    VkImage frame_generation_motion = VK_NULL_HANDLE;
    VkImageView frame_generation_motion_view = VK_NULL_HANDLE;
    float near_plane = 0.0f;
    // begin_world_rt_exposure's.
    WorldRtExposureFrame exposure{};
    WorldRtExposureSettings exposure_settings{};
    WorldRtWhiteBalance white_balance{};
    WorldRtEyeInput eye{};
    // The frame's stamps (OutputMeterEnd to OutputVeilEnd), each written
    // once in a recorded pass; none without them.
    const FrameGpuTimestamps* timestamps = nullptr;
    std::uint32_t timestamp_slot = 0;
};

void create_world_rt_present_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtPresentPass& pass,
    std::size_t slot_count);

// After the device is idle.
void destroy_world_rt_present_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtPresentPass& pass);

// Records the pass into `cmd` for its idle submit slot. Returns the ring
// image's layout afterwards, SHADER_READ_ONLY_OPTIMAL for the composite, or
// UNDEFINED when the input is incomplete and nothing was recorded. The frame
// generation images are written when all of them are given.
VkImageLayout record_world_rt_present_pass(
    device::GpuRuntimeContext& runtime,
    WorldRtPresentPass& pass,
    std::size_t slot_index,
    VkCommandBuffer cmd,
    const WorldRtPresentPassInput& input) noexcept;

}  // namespace renderer::frame
