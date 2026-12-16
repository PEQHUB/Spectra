#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "diag/status_json.h"
#include "frame/frame_retire_queue.h"

// DLSS Ray Reconstruction through NVIDIA NGX. "PG" cites the DLSS Programming
// Guide and "RR" the DLSS-RR Integration Guide, both from the DLSS SDK of
// 31 March 2026. The SDK is found at build time (cmake/dlss.cmake) and never
// copied into the repository; without it this module omits Ray Reconstruction.
// On a device made for OpenRR (ngx/openrr.h: GPUs NGX does not serve, such as
// AMD's) every rr_* call below hands over to OpenRR, which runs the same
// network from the same nvngx_dlssd.dll and takes the same inputs.
namespace renderer::ngx {

// PG §2.3.1: the Vulkan instance and device extensions NGX needs for Ray
// Reconstruction, queried before the host creates each object; NGX need not
// be initialized for either query (nvsdk_ngx_vk.h). nullopt omits Ray
// Reconstruction: the SDK was absent at build, nvngx_dlssd.dll is not in the
// NGX search path, the data path cannot be created, or NGX failed the query.
// Allocation failures throw; the seam catches them.
std::optional<std::vector<std::string>> rr_instance_extensions();
std::optional<std::vector<std::string>> rr_device_extensions(
    VkInstance instance,
    VkPhysicalDevice physical_device);

// True when Ray Reconstruction is built in but nvngx_dlssd.dll is in none of
// the directories NGX is pointed at, so the mod can install it before
// Minecraft starts. It looks afresh each call and resolves nothing: the
// extension lists, resolved once as the game creates its instance, find a DLL
// installed before then. Any thread; never throws.
bool rr_feature_dll_missing() noexcept;

// The nvngx_dlssd.dll NGX loads (RR §2.1), which OpenRR builds its weights
// from; empty without the SDK at build. Any thread; never throws.
std::wstring rr_feature_dll_path() noexcept;

// A DLL's file version as its version resource gives it (VS_FIXEDFILEINFO):
// major, minor, build and revision, 16 bits each from the top. NVIDIA's
// releases of nvngx_dlssd.dll differ there, not always in size: 310.9.1's
// and 310.9.16's are both 48,343,664 bytes; Streamline's DLLs carry their
// SDK's release. 0 when it has none or cannot be read. Any thread; never
// throws.
std::uint64_t dll_version(const std::wstring& dll) noexcept;
constexpr std::uint64_t dll_release(std::uint16_t major, std::uint16_t minor, std::uint16_t build) noexcept {
    return std::uint64_t{major} << 48 | std::uint64_t{minor} << 32 | std::uint64_t{build} << 16;
}
// The release the renderer is built and measured with (.tmp/sdk/dlss), which
// the mod installs on GPUs NGX serves.
constexpr std::uint64_t kRrRelease = dll_release(310, 9, 16);

// True when NGX loads the copy beside this DLL, the one the mod installs (a
// directory RADSER2_NGX_DLL_DIR names is the user's), and it is older than
// kRrRelease: the mod replaces it before Minecraft starts. Looks afresh each
// call, as rr_feature_dll_missing. Any thread; never throws.
bool rr_feature_dll_outdated() noexcept;

// PG §5.2, §5.2.6: initializes NGX on the adopted shared device and checks
// that Ray Reconstruction is available there; on a device made for OpenRR,
// OpenRR instead (ngx/openrr.h). `extensions_enabled` says the instance and
// the device were both created with NGX's lists
// (SharedDeviceRecord::dlss_rr_extensions). Never throws: an omission is
// reported by rr_counters().state and engine.log. Render thread, under the
// renderer mutex, like every rr_* call below unless it says otherwise.
void rr_init(
    VkInstance instance,
    std::uint32_t instance_api_version,
    VkPhysicalDevice physical_device,
    VkDevice device,
    bool extensions_enabled) noexcept;

// PG §5.5-§5.7: releases the live and the retired features, the capability
// parameters and NGX's instance for the device. Teardown only, after the
// queues are idle and the frame-retire queue released what it held.
bool rr_initialized() noexcept;
void rr_shutdown() noexcept;

// The device is terminal or the renderer init was abandoned: NGX state is
// forgotten without NGX calls, as the renderer's other Vulkan objects are
// retained until process exit.
void rr_abandon() noexcept;

// The "DLSS Ray Reconstruction" setting from Java: 0 Off, 1 Ultra
// Performance, 2 Performance, 3 Balanced, 4 Quality (the default), 5 DLAA.
// Any thread, without the renderer mutex: only the request is stored, and
// the next rr_begin_frame applies it. Anything else is ignored, counted, and
// returns false.
bool rr_request_quality(std::int32_t quality) noexcept;

// Ray Reconstruction's model, as rr_request_quality: 0 NVIDIA's default, 1
// preset D, 2 preset E, 3 preset F (nvsdk_ngx_defs_dlssd.h), F before Java
// asks for one. A new model retires the live feature at the next
// rr_begin_frame. Anything else is ignored and returns false.
bool rr_request_model(std::uint32_t model) noexcept;

// True when the feature NGX evaluates runs preset F, the one model that takes
// a responsivity mask (RR §3.4.14: "compatible with Preset F only"): not
// NVIDIA's default, which an update may change, nor OpenRR's. Render thread.
bool rr_takes_responsivity() noexcept;

// Puts a batch of retired features into the frame-retire queue. False when
// the queue could not take it; the queue then does not hold the batch.
using RrRetireEnqueue = bool (*)(frame::FrameRetireBatch&& batch) noexcept;

// beginFrame, while no frame is recorded (hand_retired_gpu_owners_to_retire_
// thread). The setting requested last is applied; a changed setting retires
// the live feature. A feature created in a frame that was then dropped
// unsubmitted is never reused: it retires and the next evaluate creates a new
// one. An evaluate dropped that way makes the next one reset the history.
//
// The retired features go through `enqueue` in one batch keyed on
// `last_submitted`, the last submitted frame's retire value: PG §5.5 releases
// a feature only once no command buffer that used it is in flight. They stay
// with this module until the queue holds them; a hand-over without memory or
// queue room is counted (retireDeferrals) and retried at the next beginFrame.
// The release runs on the frame-retire thread and holds NGX's own mutex.
void rr_begin_frame(std::uint64_t last_submitted, RrRetireEnqueue enqueue) noexcept;

// True when this frame traces at rr_render_extent(O) and evaluates Ray
// Reconstruction into an O-sized output: NGX is ready, the setting is not
// Off, O is at least 64x32 (PG §5.3), and NGX has a render size for the
// setting at O. Once NGX refuses to create a feature for O and the setting,
// it has none until either changes (GOAL.md G4: without Ray Reconstruction R
// equals O). A size NGX could not be asked for, because the frame-retire
// thread was releasing a feature, counts as none until the next beginFrame
// (ngxBusySkips): the frame never waits for NGX. The frame also renders at O
// while a feature it cannot use (created for another R, O or setting, or
// marked for retirement) has no room to retire, because the retired list is
// full after failed hand-overs (retireDeferrals); a beginFrame whose hand-over
// succeeds ends that.
bool rr_active(VkExtent2D output_extent) noexcept;

// PG §5.2.8.1, RR §5.5: the render extent R that NGX picks for output extent
// O and the setting, cached per (O, setting); O itself when rr_active(O) is
// false.
VkExtent2D rr_render_extent(VkExtent2D output_extent) noexcept;

// One image Ray Reconstruction reads or writes, wrapped for NGX as PG §5.4.1
// describes. A single mip level and array layer (checked); `extent` is the
// image's own size.
struct RrImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    // The image's usage. NGX does not read it; OpenRR reads an input through
    // its view only with SAMPLED usage, and copies its output in with
    // TRANSFER_DST unless it is RGBA16F with STORAGE.
    VkImageUsageFlags usage = 0;
};

// One frame's inputs (RR §3.4). The render-resolution images are at least R
// and read from (0,0) to R; RR §3.4.1-§3.4.4 give the values for sky pixels.
struct RrEvaluateInputs {
    // R from rr_render_extent(O), and O.
    VkExtent2D render_extent{};
    VkExtent2D output_extent{};
    // RR §3.4.5: noisy linear HDR radiance (created with IsHDR, PG §3.1.2),
    // pre-exposure 1: RR §3.7 supports no exposure input.
    RrImage color;
    // RR §3.4.1, §3.4.2: no sRGB formats.
    RrImage diffuse_albedo;
    RrImage specular_albedo;
    // RR §3.4.3, §3.4.4.2: normalized world-space shading normal in xyz,
    // linear roughness in w (NVSDK_NGX_DLSS_Roughness_Mode_Packed).
    RrImage normal_roughness;
    // PG §3.6, §3.6.1, §3.6.2: RG16 or RG32 float, in render pixels with
    // [0,0] at the upper left, current + motion = previous, without jitter
    // (created with MVLowRes and without MVJittered); scale 1.
    RrImage motion_vectors;
    // RR §3.4.7: linear view-space depth (NVSDK_NGX_DLSS_Depth_Type_Linear).
    RrImage depth;
    // RR §3.4.9: world-space distance from the primary surface to the
    // specular hit, FP16 or FP32; 65504 for the sky. Read only without
    // specular motion vectors.
    RrImage specular_hit_distance;
    // RR §3.4.8: the motion of what the surfaces reflect, RG16 or RG32 float
    // on the motion vectors' axes and scale. When its image is set, Ray
    // Reconstruction takes it in place of the specular hit distance, as
    // RTXPT hands it (Sample.cpp: the hit distance "is buggy").
    RrImage specular_motion_vectors;
    // RR §3.4.10: the particle sheets, premultiplied RGBA; none when its
    // image is null. And their motion where they show, the pixel's own
    // elsewhere, on the motion vectors' axes and scale
    // (pInTransparencyLayerMvecs, which the guide does not document yet);
    // none when its image is null.
    RrImage transparency_layer;
    RrImage transparency_motion;
    // RR §3.4.14: the responsivity mask, one channel at R in [-1, 1], +1
    // following the frame's input at once, 0 no hint; preset F alone takes it
    // (rr_takes_responsivity). None when its image is null.
    RrImage responsivity;
    // RR §3.4.16: the O-sized result, written as a storage image.
    RrImage output;
    // PG §3.7.3: this frame's sub-pixel jitter in render pixels, each in
    // [-0.5, 0.5], on the motion vectors' axes.
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    // The real time since the previous frame (InFrameTimeDeltaInMsec).
    float frame_time_delta_ms = 0.0f;
    // RR §3.4.9: both matrices are stored row-major and multiply from the
    // left, relative to a frame-stable origin (absolute world for now); a
    // rebase of that origin comes with reset. That multiplying from the left
    // means the row vector on the left (v' = v * M) is UNVERIFIED.
    std::array<float, 16> world_to_view{};
    std::array<float, 16> view_to_clip{};
    // PG §3.13: the first frame after a scene change, a camera cut or an
    // origin rebase.
    bool reset = false;
};

// RR §5.3, §5.4: records Ray Reconstruction into `cmd`, the frame's open
// command buffer, creating the feature first when none matches (R, O,
// setting); call it only when rr_active(O).
//
// Before the call the integrator transitions every input to
// SHADER_READ_ONLY_OPTIMAL (images created with SAMPLED usage) and the output
// to GENERAL (STORAGE usage), as PG §3.4 asks for read and storage access; the
// exact Vulkan layouts are UNVERIFIED. The integrator records every other
// transition itself. NGX changes the command buffer's bound state: rebind
// pipelines, descriptor sets and push constants after the call, whatever it
// returns (PG §5.2.5, §5.4).
//
// Returns false when nothing usable was recorded: inputs that break this
// contract, NGX failing creation or evaluation (counted; each new NGX result
// is logged once), or NGX busy releasing a feature on the frame-retire thread
// (counted as ngxBusySkips; the frame never waits). A refused creation also
// turns rr_active(O) false until O or the setting changes. NGX may have
// recorded commands into `cmd` before failing (UNVERIFIED); the frame is
// submitted as usual. On false the integrator presents the raw colour
// bilinearly from R to O and sets reset on the next evaluate; this module
// resets it then as well.
bool rr_evaluate(VkCommandBuffer cmd, const RrEvaluateInputs& inputs) noexcept;

// Whether rr_prepare(O) would make a feature: Ray Reconstruction is wanted at
// O, by the setting as last asked for, and no live feature serves it.
bool rr_wants_feature(VkExtent2D output_extent) noexcept;

// The feature for O and the setting as last asked for, made ahead of
// the frames that evaluate it, its creation recorded into `cmd`, a one-time
// command buffer the caller submits and waits for before any frame records.
// A load's first traced frame otherwise makes it. False when nothing was made:
// none is wanted, NGX is busy, or NGX refused (counted and logged as an
// evaluate's refusal is).
bool rr_prepare(VkCommandBuffer cmd, VkExtent2D output_extent) noexcept;

// What this frame's evaluate asked NGX for, for the hitch log: it created
// the feature, and it reset the history. Both false until it evaluates.
struct RrFrameFacts {
    bool created = false;
    bool reset = false;
};
RrFrameFacts rr_frame_facts() noexcept;

diag::DlssRrCounters rr_counters() noexcept;

}  // namespace renderer::ngx
