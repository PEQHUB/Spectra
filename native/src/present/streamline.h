#pragma once

#include <array>
#include <cstdint>
#include <string>

struct ID3D12Device;
struct ID3D12Resource;

// NVIDIA Streamline on the DXGI presenter (dxgi_presenter.h): DLSS Frame
// Generation, Reflex and PC Latency stats, through Streamline's manual hooking
// on the presenter's D3D12 device. Citations, all Streamline SDK 2.14.1 docs:
// "SL" ProgrammingGuide.md, "MH" ProgrammingGuideManualHooking.md, "FG"
// ProgrammingGuideDLSS_G.md, "RX" ProgrammingGuideReflex.md, "PCL"
// ProgrammingGuidePCL.md.
//
// The presenter traces with Vulkan but presents with DXGI, so Streamline sees
// only the D3D12 side: the presenter's device, its direct queue and its
// swapchain. Frame generation reads Vulkan-written inputs that the presenter
// shares into D3D12 (the ring's slots).
//
// Render thread only unless a function says otherwise. Nothing here throws;
// every failure is counted, logged once and leaves the feature omitted.
namespace renderer::present::streamline {

// RX §4.0: Off, On, On + Boost.
enum class ReflexMode : std::uint32_t { off = 0, low_latency = 1, low_latency_boost = 2 };

// FG §6.1-§6.3: Off; On with a fixed multiplier; Auto, which turns itself off
// when generating frames would lower the frame rate; Dynamic, which picks the
// multiplier for a target frame rate (D3D12 only, driver 595.41 or later).
enum class FrameGenerationMode : std::uint32_t { off = 0, on = 1, automatic = 2, dynamic = 3 };

// What Java asks for (Spectra › Frame Generation & Latency). Any thread; the
// presenter applies it on the render thread at its next frame.
struct Settings {
    ReflexMode reflex = ReflexMode::low_latency;
    FrameGenerationMode frame_generation = FrameGenerationMode::off;
    // FG §6.2: generated frames per rendered frame, 1 (2x) to 5 (6x), capped
    // at DLSSGState::numFramesToGenerateMax.
    std::uint32_t frames_to_generate = 1;
    // FG §6.3: the Dynamic target in frames per second; 0 is the display's
    // refresh rate.
    float dynamic_target_fps = 0.0f;
    // FG §6.6: HUD and scene interpolated apart and composited after.
    bool ui_recomposition = true;
    // DLSSGFlags::eShowOnlyInterpolatedFrame: only generated frames reach the
    // display, so their quality can be judged.
    bool show_only_generated = false;
};
void request(const Settings& settings) noexcept;
Settings requested() noexcept;
// The settings ask for Reflex's low latency, which frame generation forces
// on (RX §4.0); with or without Streamline, frames are then paced just in
// time (frame_pacer.h).
bool low_latency_requested() noexcept;

// --- lifetime

// SL §2.1.1, §2.2: loads sl.interposer.dll from RADSER2_STREAMLINE_DLL_DIR,
// else this DLL's directory when it holds one, else the SDK's bin/x64, after checking its NVIDIA signature, and calls slInit
// for DLSS-G, Reflex and PCL with manual hooking. False leaves Streamline
// omitted for the process; report() says why.
bool load() noexcept;
// SL §2.15: before the D3D12 device is released; the proxies must already be
// released. The DLL stays loaded.
void unload(ID3D12Device* device = nullptr) noexcept;
void finish_deferred_unload() noexcept;
bool loaded() noexcept;

// SL §2.5, MH §5.1: binds Streamline to the presenter's device, then asks
// which features this adapter supports. False omits all three.
bool attach_device(ID3D12Device* device, const void* adapter_luid, std::uint32_t luid_size) noexcept;
// MH §4.1: replaces a base D3D12 device or DXGI factory with its Streamline
// proxy (AddRef'd), and the reverse.
bool upgrade(void** base_interface) noexcept;
// The base interface behind a proxy, AddRef'd; nullptr on failure.
void* base(void* proxy) noexcept;

// --- what this system supports

struct Support {
    bool reflex = false;         // sl.reflex runs on this adapter
    bool low_latency = false;    // ReflexState::lowLatencyAvailable (UI only, RX §2.0)
    bool pcl = false;            // sl.pcl runs on this adapter
    bool frame_generation = false;
    std::uint32_t max_frames_to_generate = 0;  // DLSSGState::numFramesToGenerateMax
    bool dynamic = false;        // DLSSGState::bIsDynamicMFGSupported
    bool vsync = false;          // DLSSGState::bIsVsyncSupportAvailable
    bool vsync_off_required = false;  // FeatureRequirementFlags::eVSyncOffRequired
    std::uint32_t min_dimension = 0;  // DLSSGState::minWidthOrHeight
};
Support support() noexcept;

// FG §18: frame generation is unloaded (and the swapchain made without its
// proxy) while the setting is Off, and loaded again before a swapchain is
// made for it. Call only with no swapchain alive and both queues idle.
bool set_frame_generation_loaded(bool loaded) noexcept;
bool frame_generation_loaded() noexcept;

// --- per frame

// Minecraft's frame opens at the top of its loop, before it pumps its
// messages: a new frame token (SL §2.10), which names the PCL pings of that
// pump and of the frame's second pump (begin_frame).
void open_frame() noexcept;
// After the frame's packets and ticks, before Minecraft polls input for it
// again (RX §5.0, the Reflex SDK integration guide's sleep placement): the
// Reflex sleep, then SIMULATION_START; the frame opens first when open_frame
// did not open it. The sleep is called whatever the mode (RX §8.0:
// "slReflexSleep is called regardless of Reflex Low Latency mode").
void begin_frame() noexcept;
// True while Reflex's low-latency mode runs on an attached adapter (asked
// for, or forced on by frame generation): begin_frame's sleep then paces
// the frame.
bool reflex_paces() noexcept;

// PCL §3.0 markers of the frame open_frame opened.
enum class Marker : std::uint32_t {
    // Minecraft's update and extraction end and its rendering begins.
    render_submit_start = 0,
    // Minecraft's last queue submit of the frame returned.
    render_submit_end = 1,
    present_start = 2,
    present_end = 3,
    // RX §8.0: a left click, for the Reflex Flash Indicator.
    trigger_flash = 4,
};
void mark(Marker marker) noexcept;

// RX §4.0: Minecraft's frame limit (its max fps, or its inactivity limit)
// through Reflex's limiter; 0 is unlimited. True when Reflex limits frames,
// so Minecraft's own limiter must not sleep as well.
bool limit_frame_rate(std::uint32_t fps) noexcept;

// The camera of the frame whose inputs are tagged (SL §2.11.1). Row-major,
// row vectors (v' = v M), without jitter.
struct Camera {
    std::array<float, 16> view_to_clip{};
    std::array<float, 16> clip_to_view{};
    std::array<float, 16> clip_to_prev_clip{};
    std::array<float, 16> prev_clip_to_clip{};
    std::array<float, 2> jitter{};        // render pixels
    std::array<float, 2> mvec_scale{};    // to normalised [-1, 1] screen units
    std::array<float, 3> position{};
    std::array<float, 3> up{};
    std::array<float, 3> right{};
    std::array<float, 3> forward{};
    float near_plane = 0.0f;
    float far_plane = 0.0f;
    float vertical_fov = 0.0f;  // radians
    float aspect = 0.0f;
    bool reset = false;
};

// One frame's inputs, D3D12 resources in COMMON (FG §5.1).
struct Inputs {
    ID3D12Resource* depth = nullptr;    // hardware depth, 0 near, 1 at infinity
    ID3D12Resource* motion = nullptr;   // render pixels, current + motion = previous
    ID3D12Resource* hudless = nullptr;  // the back buffer's encoding, without HUD or hand
    ID3D12Resource* ui_alpha = nullptr; // 1 where the HUD or hand covers the scene
    std::uint32_t render_width = 0, render_height = 0;
    std::uint32_t output_width = 0, output_height = 0;
};

// Before the presenter's Present: options, constants and tags for the frame
// begin_frame opened, or frame generation off for it. `inputs` null turns it
// off (menus, loading, a stale frame: FG §6.4, §5.2). False when the frame
// has no generation.
bool prepare_present(const Inputs* inputs, const Camera* camera, std::uint32_t back_buffers) noexcept;
// After Present: the state for the next frame and the counters.
void after_present() noexcept;
// FG §12.0: frame generation off for the next two presents, before the
// window or swapchain changes.
void suspend_frame_generation() noexcept;
// The last present had generated frames (Streamline's pacer presents them).
bool generated_last_present() noexcept;
// DLSS-G showed generated frames after the last present (FG §13.0,
// numFramesActuallyPresented over 1); Dynamic generates none while the
// rendered rate meets its target.
bool frames_generated() noexcept;

// --- reporting

struct Counters {
    std::uint64_t frames = 0;
    std::uint64_t generated_frames = 0;   // FG §13.0: presented minus rendered
    std::uint64_t presented_frames = 0;
    std::uint64_t sleep_ns_sum = 0, sleep_ns_max = 0;
    std::uint64_t latency_samples = 0;     // Reflex reports read
    std::uint64_t sim_to_render_end_us_sum = 0;  // simStart -> gpuRenderEnd
    std::uint64_t gpu_render_us_sum = 0;   // gpuActiveRenderTimeUs
    std::uint64_t pings = 0, flashes = 0;
    std::uint64_t failures = 0;            // SL calls that failed
    std::uint32_t status = 0;              // DLSSGStatus of the last frame
    bool generating = false;               // the last frame was generated from
};
// Counts since the previous call.
Counters drain_counters() noexcept;
// Only the last frame's status and whether it generated; nothing drained.
Counters last_frame() noexcept;
std::string report();

// True when Streamline is built in but one of the DLLs DLSS-G, Reflex and PCL
// need is not where load() looks, so the mod can offer to install them. Any
// thread; never throws.
bool dlls_missing() noexcept;
// True when load() takes the interposer beside this DLL, the copy the mod
// installs (a directory RADSER2_STREAMLINE_DLL_DIR names is the user's), and
// it is older than the release built against: the mod replaces the copies
// there before Minecraft starts. Any thread; never throws.
bool dlls_outdated() noexcept;
// The Streamline SDK version built against, "2.14.16"; empty without the SDK.
std::string sdk_version();

}  // namespace renderer::present::streamline
