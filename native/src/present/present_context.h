#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "../device/gpu_resources.h"
#include "streamline.h"

namespace renderer::device {
struct CommandContext;
class GpuAllocator;
}

namespace renderer::present {

// Byte-for-byte float4 push records in shaders/output_modes.hlsl. Committed SDR
// defaults until SpectraSettings supplies the snapshot.
struct alignas(16) OutputControls {
    std::array<float, 4> tone{1, 1, 1, 1};
    std::array<float, 4> contrast{1, 0, 1, 1};
    // w: SDR shaping (sdr_eotf_emulation), 1 on; off, the owner's choice in game.
    std::array<float, 4> colour{1, 1, 0, 0};
    // w: gamut compression; 0, the owner's choice in game.
    std::array<float, 4> adaptive{0.18f, 0.18f, 0.18f, 0};
    // w: the HDR10 gamut mode; SDR always targets BT.709 (output_modes.hlsl CompositeColour).
    std::array<float, 4> background{0.18f, 0.18f, 0.18f, 1};
    std::array<float, 4> shoulder{1.5f, 1, 0.5f, 0};
    // z: the composite's count (mod 65536), set at each draw, which the output dither turns with
    // (output_modes.hlsl, TriangularDither). w: PsychoVisual, 1 on: the eye of
    // shaders/world_rt_eye.glsl in the present pass (frame/world_rt_present_pass.h) before the
    // selected PsychoV.
    std::array<float, 4> source{0, 1, 1, 1};
    // PsychoV's version: x 35 PsychoV35 (test35.hlsl), 31 PsychoV31 (customtest31.hlsli), 32 the
    // experimental PsychoV32 (psychov32.hlsli). PsychoV32's own controls: y hue retention; z
    // shadow grade range (stops); w highlight grade range (stops, 0 automatic).
    std::array<float, 4> psychov32{35, 0.5f, 4, 0};
    // x: cone response exponent; y: neutral chroma; z: hue cancel radius; w: roll-off power
    // (0 automatic).
    std::array<float, 4> psychov32_response{1, 0.001f, 0.001f, 1};
    // PsychoV35's own controls (output_modes.hlsl PsychoV35). x: response compression (0
    // automatic, the owner's choice in game); y: cone response exponent; z: target fit, 0 none, 1 RGB
    // clip, 2 exact, 3 smooth, 4 contrast trade, plus kPsychoV35Conditioning and kPsychoV35GamutFill; w:
    // fit power (0 exact).
    std::array<float, 4> psychov35{0, 1, 2, 0};
};
static_assert(sizeof(OutputControls) == 160 && alignof(OutputControls) == 16);
static_assert(offsetof(OutputControls, tone) == 0 && offsetof(OutputControls, contrast) == 16
    && offsetof(OutputControls, colour) == 32 && offsetof(OutputControls, adaptive) == 48
    && offsetof(OutputControls, background) == 64 && offsetof(OutputControls, shoulder) == 80
    && offsetof(OutputControls, source) == 96 && offsetof(OutputControls, psychov32) == 112
    && offsetof(OutputControls, psychov32_response) == 128 && offsetof(OutputControls, psychov35) == 144);

// PsychoV35's target fit flags above its mode (OutputControls::psychov35 z).
constexpr int kPsychoV35Conditioning = 8;
constexpr int kPsychoV35GamutFill = 16;

// The display PsychoVisual's eye compares the scene's observer with: the selected PsychoV
// (output_modes.hlsl CompositeColour), whose response to grey it takes as PsychoV35's for every
// version (test35.hlsl psychotm_test35 on equal cones, its grades left out; about the anchors,
// where night vision works, every version is near the identity). Display units are the tone
// mapper's, 1 its reference white: y of them show as peak (k q^n / (k q^n + 1 - k))^(1/h),
// q = y / anchor, then through SDR shaping where that is on. Their cd/m^2 are 203 a unit in HDR
// (BT.2408) and the screen's white in SDR.
struct EyeDisplay {
    float ring_to_display = 1.0f;
    float peak = 1.0f;
    float display_nits = 100.0f;
    bool sdr_shaping = false;
    // The tone mapper fits BT.2020 (HDR10 with a wide target), else BT.709.
    bool target_bt2020 = false;
    float anchor = 0.18f;
    float logit_weight = 0.0f;
    float exponent = 1.0f;
    float compression = 1.0f;
};

// The display of these controls for an SDR or HDR10 output whose screen's white is screen_white
// cd/m^2: the input anchor's and output anchor's luminance stand for their cones'.
inline EyeDisplay eye_display(const OutputControls& controls, const bool hdr, const float screen_white) noexcept {
    constexpr float kReferenceWhite = 203.0f;
    // output_modes.hlsl kSdrDisplayMatch.
    constexpr float kSdrDisplayMatch = 0.101273f / 0.18f;
    const auto luminance = [](const std::array<float, 4>& rgb) {
        return 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
    };
    EyeDisplay display;
    display.sdr_shaping = !hdr && controls.colour[3] != 0.0f;
    display.target_bt2020 = hdr && controls.background[3] != 0.0f;
    display.ring_to_display = controls.tone[1] * (display.sdr_shaping ? kSdrDisplayMatch : 1.0f);
    display.peak = controls.tone[0];
    display.display_nits = hdr ? kReferenceWhite : screen_white;
    display.anchor = luminance(controls.adaptive);
    const float out = luminance(controls.background);
    // test35's automatic compression: the eye's 3.7 log10 of simultaneous range, half above the
    // output anchor, up to the grey the peak leaves the input anchor.
    const float largest = std::max({controls.adaptive[0], controls.adaptive[1], controls.adaptive[2]});
    const float h = controls.psychov35[0] != 0.0f ? controls.psychov35[0]
        : std::max(1.85f / std::log10(display.peak * display.anchor / largest / out), 1.0f);
    const float k = std::pow(out / display.peak, h);
    display.compression = h;
    display.logit_weight = std::log(k) - std::log1p(-k);
    display.exponent = controls.contrast[0] * controls.psychov35[1] * h / (1.0f - k);
    return display;
}

// Whether the version and the versions' own records hold values they accept: PsychoV32's as
// test32_frontend.hlsl psycho32_ValidConfig does (output_modes.hlsl holds the controls it shares
// with PsychoV31 to its domains), and PsychoV35's in Spectra's domains, a fit mode test35.hlsl
// names with its two flags.
inline bool psychov_controls_valid(const OutputControls& controls) noexcept {
    const auto inside = [](const float value, const float low, const float high) {
        return value >= low && value <= high;
    };
    const std::array<float, 4>& version = controls.psychov32;
    const std::array<float, 4>& response = controls.psychov32_response;
    const std::array<float, 4>& v35 = controls.psychov35;
    const float fit = v35[2];
    return (version[0] == 31 || version[0] == 32 || version[0] == 35) && inside(version[1], 0, 1)
        && inside(version[2], 0.25f, 32) && (version[3] == 0 || inside(version[3], 0.25f, 32))
        && inside(response[0], 0.125f, 8) && inside(response[1], 1e-6f, 0.25f) && inside(response[2], 1e-6f, 0.25f)
        && (response[3] == 0 || inside(response[3], 0.125f, 32))
        && (v35[0] == 0 || inside(v35[0], 0.125f, 32)) && inside(v35[1], 0.125f, 8)
        && inside(fit, 0, 31) && fit == std::floor(fit) && static_cast<int>(fit) % kPsychoV35Conditioning <= 4
        && (v35[3] == 0 || inside(v35[3], 0.25f, 32));
}

struct SwapchainImageState {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    std::uint64_t last_submitted_frame_retire_signal_value = 0;
    // Native-owned image memory and the composite_done value of the last
    // Minecraft submit that reads this image.
    renderer::device::GpuAllocation host_memory = VK_NULL_HANDLE;
    std::uint64_t composite_done_value = 0;
    VkDescriptorSet composite_set = VK_NULL_HANDLE;
    // Reads frame_generation_depth for vanilla's weather (WeatherDepthPush).
    VkDescriptorSet weather_depth_set = VK_NULL_HANDLE;
    // DLSS Frame Generation (streamline.h) and vanilla's weather over the
    // composite: the depth (R32F) and motion (RG16F) of the frame traced into
    // this image, sized to its render extent, and that frame's camera. Valid
    // only when the trace wrote them.
    renderer::device::ImageResource frame_generation_depth{};
    renderer::device::ImageResource frame_generation_motion{};
    VkExtent2D frame_generation_extent{};
    bool frame_generation_valid = false;
    streamline::Camera frame_generation_camera{};
};

// Host composite (GOAL.md): Minecraft owns the window, swapchain and
// present. The "swapchain" is a ring of native images; Minecraft's frame waits
// on the frame-retire timeline, samples the latest image into its main target and
// signals composite_done, which gates reuse of that image.
struct HostCompositeState {
    VkSemaphore composite_done = VK_NULL_HANDLE;
    std::uint64_t composite_done_next_value = 0;
    std::uint32_t next_image = 0;
    bool latest_valid = false;
    std::uint32_t latest_image = 0;
    std::uint64_t latest_retire_value = 0;
};

// The composite pipelines of a PsychoV version other than PsychoV31 (output_modes.hlsl,
// composite_psychov), made the first time it is chosen for their output; the HUD-less ones stay
// null where they cannot be made.
struct CompositeVersionPipelines {
    VkPipeline sdr = VK_NULL_HANDLE;
    VkPipeline hdr = VK_NULL_HANDLE;
    VkPipeline sdr_hudless = VK_NULL_HANDLE;
    VkPipeline hdr_hudless = VK_NULL_HANDLE;
    // An output's pipelines that could not be made, which are not tried
    // again: each try compiles a pipeline.
    bool sdr_failed = false;
    bool hdr_failed = false;
};

// The push constants of shaders/weather_depth.hlsl: the traced depth's extent
// and near plane, and Minecraft's depth at a distance d, clip_a + clip_b / d.
struct WeatherDepthPush {
    std::uint32_t extent[2]{};
    float near_plane = 0.0f;
    float clip_a = 0.0f;
    float clip_b = 0.0f;
};

struct PresentContext {
    VkSampler composite_sampler = VK_NULL_HANDLE;
    // The traced depth into Minecraft's main depth texture (D32), for vanilla's
    // weather; without the pipeline no weather is drawn.
    VkDescriptorSetLayout weather_depth_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout weather_depth_layout = VK_NULL_HANDLE;
    VkPipeline weather_depth_pipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout composite_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout composite_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline composite_pipeline = VK_NULL_HANDLE;
    // composite_pipeline is the selected alias; these own PsychoV31's handles.
    VkPipeline composite_sdr_pipeline = VK_NULL_HANDLE;
    VkPipeline composite_hdr_pipeline = VK_NULL_HANDLE;
    OutputControls composite_controls{};
    // The composite pipelines with a second target, the world alone for DLSS
    // Frame Generation's HUD-less input (dxgi_hudless_target), in the main
    // target's format; null where they could not be made.
    VkPipeline composite_hudless_pipeline = VK_NULL_HANDLE;
    VkPipeline composite_sdr_hudless_pipeline = VK_NULL_HANDLE;
    VkPipeline composite_hdr_hudless_pipeline = VK_NULL_HANDLE;
    // PsychoV32's and PsychoV35's pipelines.
    CompositeVersionPipelines composite_v32;
    CompositeVersionPipelines composite_v35;
    // The selected composite's target format: RGBA16F for HDR10, RGBA8 for SDR.
    VkFormat composite_format = VK_FORMAT_R8G8B8A8_UNORM;
    VkDescriptorPool composite_descriptor_pool = VK_NULL_HANDLE;
    VkFormat swapchain_format = VK_FORMAT_UNDEFINED;
    std::string swapchain_format_name;
    VkExtent2D swapchain_extent{0, 0};
    std::uint64_t swapchain_generation = 0;
    std::vector<SwapchainImageState> swapchain_images;
    std::int32_t window_width = 0;
    std::int32_t window_height = 0;
    std::uint64_t resize_count = 0;
    bool recreate_requested = false;
    std::string recreate_reason;
    std::uint64_t recreate_request_count = 0;
    bool command_buffer_retire_blocked = false;
    std::uint64_t command_buffer_retire_skip_count = 0;
    std::uint32_t command_buffer_retire_blocked_image_index = 0;
    std::uint64_t command_buffer_retire_required_value = 0;
    std::uint64_t command_buffer_retire_completed_value = 0;
    bool timing_available = false;
    std::uint64_t previous_present_frame_index = 0;
    double last_present_seconds = 0.0;
    double previous_present_seconds = 0.0;
    double present_delta_seconds = 0.0;
    HostCompositeState host;
};

void on_window_resize(
    PresentContext& context,
    std::int32_t requested_width,
    std::int32_t requested_height,
    bool renderer_ready);

void create_swapchain(
    PresentContext& context,
    VkDevice device,
    renderer::device::GpuAllocator& allocator);
VkResult create_composite_pipeline(PresentContext& context, VkDevice device) noexcept;
// A fullscreen pass with one target per format (at most four).
VkResult create_output_pipeline(VkDevice device, VkPipelineLayout layout, const VkFormat* formats,
    std::uint32_t format_count, const std::uint8_t* fragment, std::size_t fragment_size, const char* entry,
    VkPipeline& output, const VkSpecializationInfo* specialization = nullptr) noexcept;
bool set_composite_hdr(PresentContext& context, VkPhysicalDevice physical_device,
    VkDevice device, bool hdr, float peak) noexcept;
// Selects the composite of a PsychoV version (31, 32 or 35) for the current output, making its
// pipelines the first time; false where they cannot be made, and PsychoV31's are selected.
bool set_composite_psychov(PresentContext& context, VkDevice device, int version) noexcept;
// Whether the selected composite is the HDR10 one.
inline bool composite_hdr(const PresentContext& context) noexcept {
    return context.composite_format == VK_FORMAT_R16G16B16A16_SFLOAT;
}
// Points the image's weather_depth_set at its frame_generation_depth.
void write_weather_depth_set(VkDevice device, SwapchainImageState& image);

void destroy_composite_pipeline(PresentContext& context, VkDevice device) noexcept;
void destroy_swapchain(
    PresentContext& context,
    VkDevice device,
    renderer::device::GpuAllocator* allocator);
void allocate_swapchain_command_buffers(
    PresentContext& context,
    VkDevice device,
    renderer::device::CommandContext& commands);
void free_swapchain_command_buffers(
    PresentContext& context,
    VkDevice device,
    renderer::device::CommandContext& commands);

VkResult acquire_next_image(
    PresentContext& context,
    VkDevice device,
    std::uint32_t* image_index);

void present_image(PresentContext& context, std::uint32_t image_index);

// True when no pending host submit still reads any host composite image.
// Writes the VkResult of the counter query into *status when non-null.
bool host_composite_images_released(
    const PresentContext& context,
    VkDevice device,
    VkResult* status = nullptr);

void request_swapchain_recreate(PresentContext& context, std::string reason);
bool swapchain_recreate_requested(const PresentContext& context);
void clear_swapchain_recreate_request(PresentContext& context);
void reset_present_timing(PresentContext& context);
void record_present_timing(PresentContext& context, std::uint64_t frame_index, double present_seconds);

}  // namespace renderer::present
