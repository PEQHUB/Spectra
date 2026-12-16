// NVIDIA Streamline on the DXGI presenter; see streamline.h.

#include "streamline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

#include <windows.h>

#include "../diag/engine_log.h"
#include "../ngx/dlss_rr.h"
#include "dlssg_kernels.h"

#if defined(RADSER2_STREAMLINE_SDK)
#include <d3d12.h>

#include <sl.h>
#include <sl_consts.h>
#include <sl_dlss_g.h>
#include <sl_pcl.h>
#include <sl_reflex.h>
// Defines its functions out of line: this is its only includer.
#include <sl_security.h>
#endif

namespace renderer::present::streamline {
namespace {

std::mutex g_settings_mutex;
Settings g_settings;
std::atomic<std::uint64_t> g_settings_revision{1};

std::string g_omission = "not-loaded";

#if defined(RADSER2_STREAMLINE_SDK)

// The project id NGX already knows this renderer by (ngx/dlss_rr.cpp): SL
// §2.2.2 takes an NVIDIA application id or an engine type with a project id.
constexpr const char* kProjectId = "e0a04e2a-2c54-4783-aa49-6c8fe9f89c18";
constexpr const char* kEngineVersion = "1.0";
// SL §2.7: one viewport, the whole back buffer.
const sl::ViewportHandle kViewport{0u};
// The Reflex report is read this often (RX §3.0); NvAPI_D3D_GetLatency
// fills 64 frames each call.
constexpr std::uint64_t kReportInterval = 60;
// Streamline's log lines reach engine.log at most this many per second.
constexpr std::uint32_t kLogLinesPerSecond = 8;

struct Api {
    HMODULE module = nullptr;
    PFun_slInit* init = nullptr;
    PFun_slShutdown* shutdown = nullptr;
    PFun_slIsFeatureSupported* is_supported = nullptr;
    PFun_slSetFeatureLoaded* set_loaded = nullptr;
    PFun_slSetTagForFrame* set_tag = nullptr;
    PFun_slGetFeatureRequirements* requirements = nullptr;
    PFun_slGetFeatureVersion* version = nullptr;
    PFun_slUpgradeInterface* upgrade = nullptr;
    PFun_slSetConstants* set_constants = nullptr;
    PFun_slGetNativeInterface* native = nullptr;
    PFun_slGetFeatureFunction* feature_function = nullptr;
    PFun_slGetNewFrameToken* new_token = nullptr;
    PFun_slSetD3DDevice* set_device = nullptr;
    PFun_slFreeResources* free_resources = nullptr;
    // SL §2.11.2: each feature's functions, through slGetFeatureFunction.
    PFun_slReflexGetState* reflex_get_state = nullptr;
    PFun_slReflexSleep* reflex_sleep = nullptr;
    PFun_slReflexSetOptions* reflex_set_options = nullptr;
    PFun_slPCLGetState* pcl_get_state = nullptr;
    PFun_slPCLSetMarker* pcl_set_marker = nullptr;
    PFun_slPCLSetOptions* pcl_set_options = nullptr;
    PFun_slDLSSGGetState* dlssg_get_state = nullptr;
    PFun_slDLSSGSetOptions* dlssg_set_options = nullptr;
};

// Presents in a row without generated frames before DLSS-G is judged to
// have stopped generating (frames_generated).
constexpr std::uint32_t kGeneratedHold = 8;

// Render-thread state.
struct Runtime {
    Api api;
    ID3D12Device* deferred_device = nullptr;
    bool load_attempted = false;
    bool initialized = false;   // slInit succeeded and slShutdown has not run
    bool attached = false;      // slSetD3DDevice succeeded
    Support support;
    bool fg_loaded = true;      // SL §2.14: requested features start loaded
    sl::FrameToken* token = nullptr;
    // open_frame's token, which begin_frame has not begun yet.
    bool opened = false;
    std::uint64_t frames = 0;
    // Reflex options applied last (RX §4.0); the limit Minecraft asked for.
    bool reflex_applied = false;
    ReflexMode reflex_mode = ReflexMode::off;
    std::uint32_t frame_limit_us = 0;
    std::uint64_t applied_revision = 0;
    // FG §6.0: the options applied last; reapplied only when they change.
    bool fg_options_applied = false;
    sl::DLSSGOptions fg_options{};
    bool tags_set = false;
    // suspend_frame_generation: presents still to go without generation.
    std::uint32_t suspended_presents = 0;
    // FG §14.3: the failure status DLSS-G reported while on. Generation
    // stays off, without its pink overlay, until the settings or the window
    // change.
    std::uint32_t refused_status = 0;
    std::uint64_t refused_revision = 0;
    bool generating = false;
    // refresh_fg_state: DLSS-G shows generated frames, from the first
    // present that did until kGeneratedHold in a row that did not, or until
    // it is off or unloaded.
    bool frames_generated = false;
    std::uint32_t presents_without_generated = 0;
    std::uint64_t last_report_frame = 0;
    std::uint64_t last_frame_id = 0;
    Counters counters;
    std::wstring dll_dir;
    std::wstring data_dir;
    std::string version;
};
Runtime g_rt;

// Counted from other threads: Streamline's log and API-error callbacks and
// the PCL ping hook, which runs inside SDL's message pump.
std::atomic<std::uint64_t> g_api_errors{0};
std::atomic<std::uint64_t> g_pings{0};
std::atomic<std::uint64_t> g_log_dropped{0};
std::atomic<std::int64_t> g_log_second{0};
std::atomic<std::uint32_t> g_log_lines{0};
std::atomic<std::uint32_t> g_ping_message{0};
// The token of the frame open_frame opened, for the ping hook.
std::atomic<sl::FrameToken*> g_current_token{nullptr};
std::atomic<PFun_slPCLSetMarker*> g_ping_marker{nullptr};

const char* result_text(sl::Result result) {
    switch (result) {
    case sl::Result::eOk: return "ok";
    case sl::Result::eErrorIO: return "io";
    case sl::Result::eErrorDriverOutOfDate: return "driver-out-of-date";
    case sl::Result::eErrorOSOutOfDate: return "os-out-of-date";
    case sl::Result::eErrorOSDisabledHWS: return "hardware-scheduling-off";
    case sl::Result::eErrorDeviceNotCreated: return "device-not-created";
    case sl::Result::eErrorNoSupportedAdapterFound: return "no-supported-adapter";
    case sl::Result::eErrorAdapterNotSupported: return "adapter-not-supported";
    case sl::Result::eErrorNoPlugins: return "no-plugins";
    case sl::Result::eErrorVulkanAPI: return "vulkan-api";
    case sl::Result::eErrorDXGIAPI: return "dxgi-api";
    case sl::Result::eErrorD3DAPI: return "d3d-api";
    case sl::Result::eErrorNRDAPI: return "nrd-api";
    case sl::Result::eErrorNVAPI: return "nvapi";
    case sl::Result::eErrorReflexAPI: return "reflex-api";
    case sl::Result::eErrorNGXFailed: return "ngx-failed";
    case sl::Result::eErrorJSONParsing: return "json-parsing";
    case sl::Result::eErrorMissingProxy: return "missing-proxy";
    case sl::Result::eErrorMissingResourceState: return "missing-resource-state";
    case sl::Result::eErrorInvalidIntegration: return "invalid-integration";
    case sl::Result::eErrorMissingInputParameter: return "missing-input-parameter";
    case sl::Result::eErrorNotInitialized: return "not-initialized";
    case sl::Result::eErrorComputeFailed: return "compute-failed";
    case sl::Result::eErrorInitNotCalled: return "init-not-called";
    case sl::Result::eErrorExceptionHandler: return "exception-handler";
    case sl::Result::eErrorInvalidParameter: return "invalid-parameter";
    case sl::Result::eErrorMissingConstants: return "missing-constants";
    case sl::Result::eErrorDuplicatedConstants: return "duplicated-constants";
    case sl::Result::eErrorMissingOrInvalidAPI: return "missing-or-invalid-api";
    case sl::Result::eErrorCommonConstantsMissing: return "common-constants-missing";
    case sl::Result::eErrorUnsupportedInterface: return "unsupported-interface";
    case sl::Result::eErrorFeatureMissing: return "feature-missing";
    case sl::Result::eErrorFeatureNotSupported: return "feature-not-supported";
    case sl::Result::eErrorFeatureMissingHooks: return "feature-missing-hooks";
    case sl::Result::eErrorFeatureFailedToLoad: return "feature-failed-to-load";
    case sl::Result::eErrorFeatureWrongPriority: return "feature-wrong-priority";
    case sl::Result::eErrorFeatureMissingDependency: return "feature-missing-dependency";
    case sl::Result::eErrorFeatureManagerInvalidState: return "feature-manager-invalid-state";
    case sl::Result::eErrorInvalidState: return "invalid-state";
    case sl::Result::eWarnOutOfVRAM: return "out-of-vram";
    default: return "unknown";
    }
}

void log_line(const std::string& line) noexcept {
    try {
        renderer::diag::engine_log_line(line);
    } catch (...) {
    }
}

// A failing call: counted, and logged with its result.
bool ok(sl::Result result, const char* call) noexcept {
    if (result == sl::Result::eOk) {
        return true;
    }
    ++g_rt.counters.failures;
    try {
        log_line(std::string("STREAMLINE_CALL_FAILED call=") + call + " result=" + result_text(result));
    } catch (...) {
    }
    return false;
}

// SL §2.2.2.2: Streamline logs from any thread. Warnings and errors reach
// engine.log, a few per second; info lines are left to its own log file.
void on_log(sl::LogType type, const char* message) {
    if (type == sl::LogType::eInfo || message == nullptr) {
        return;
    }
    const std::int64_t second = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (g_log_second.exchange(second, std::memory_order_relaxed) != second) {
        g_log_lines.store(0, std::memory_order_relaxed);
    }
    if (g_log_lines.fetch_add(1, std::memory_order_relaxed) >= kLogLinesPerSecond) {
        g_log_dropped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    try {
        std::string line = type == sl::LogType::eError ? "STREAMLINE_ERROR " : "STREAMLINE_WARN ";
        line += message;
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        log_line(line);
    } catch (...) {
    }
}

// FG §6.7: errors of the Present that DLSS-G runs on its own thread. Must
// return at once.
void on_api_error(const sl::APIError&) {
    g_api_errors.fetch_add(1, std::memory_order_relaxed);
}

std::wstring environment_variable(const wchar_t* name) {
    const DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
    if (size == 0) {
        return {};
    }
    std::wstring value(size, L'\0');
    const DWORD length = GetEnvironmentVariableW(name, value.data(), size);
    if (length == 0 || length >= size) {
        return {};
    }
    value.resize(length);
    return value;
}

// The directory this renderer DLL was loaded from; empty when unknown.
std::filesystem::path module_directory() {
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&g_rt), &module)) {
        return {};
    }
    std::wstring file(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(module, file.data(), static_cast<DWORD>(file.size()));
        if (length == 0) {
            return {};
        }
        if (length < file.size()) {
            file.resize(length);
            break;
        }
        if (file.size() >= 32768) {
            return {};
        }
        file.resize(file.size() * 2);
    }
    return std::filesystem::path(file).parent_path();
}

// SL §2.1: the interposer, its common plugin, and the plugins and NGX feature
// DLSS-G, Reflex and PCL load.
constexpr const wchar_t* kRequiredDlls[] = {L"sl.interposer.dll", L"sl.common.dll", L"sl.dlss_g.dll",
    L"sl.reflex.dll", L"sl.pcl.dll", L"nvngx_dlssg.dll"};

// RADSER2_STREAMLINE_DLL_DIR, else this DLL's own directory, <game>/renderer
// in a shared build. A development build falls back to the SDK's bin/x64
// when the interposer is not there; a release build names no SDK path.
std::filesystem::path dll_directory() {
    std::filesystem::path dll_dir = environment_variable(L"RADSER2_STREAMLINE_DLL_DIR");
    if (dll_dir.empty()) {
        dll_dir = module_directory();
        std::error_code directory_error;
        const auto installed = dll_dir / ("streamline-" + sdk_version());
        if (!dll_dir.empty() && std::filesystem::is_directory(installed, directory_error)) {
            return installed;
        }
#if defined(RADSER2_STREAMLINE_DEFAULT_DLL_DIR)
        std::error_code error;
        if (dll_dir.empty() || !std::filesystem::is_regular_file(dll_dir / kRequiredDlls[0], error)) {
            dll_dir = std::filesystem::path(L"" RADSER2_STREAMLINE_DEFAULT_DLL_DIR);
        }
#endif
    }
    dll_dir = dll_dir.lexically_normal();
    dll_dir.make_preferred();
    return dll_dir;
}

template <typename T>
bool resolve(T*& function, const char* name) {
    function = reinterpret_cast<T*>(GetProcAddress(g_rt.api.module, name));
    return function != nullptr;
}

template <typename T>
bool feature_function(sl::Feature feature, T*& function, const char* name) {
    void* address = nullptr;
    if (g_rt.api.feature_function(feature, name, address) != sl::Result::eOk || address == nullptr) {
        function = nullptr;
        return false;
    }
    function = reinterpret_cast<T*>(address);
    return true;
}

// PCL §0: Windows messages with ID statsWindowMessage arrive through the
// message pump; the ping marker names the frame that picks up the input
// sampled with it. SDL owns Minecraft's pump, and open_frame opens the frame
// before Minecraft's first pump of it; the second, after its ticks, is the
// frame's as well, so the ping belongs to the open frame. SDL3's
// SDL_WindowsMessageHook; true lets SDL handle the message as usual.
bool __cdecl on_windows_message(void*, MSG* message) {
    const std::uint32_t ping = g_ping_message.load(std::memory_order_relaxed);
    if (message != nullptr && ping != 0 && message->message == ping) {
        sl::FrameToken* token = g_current_token.load(std::memory_order_acquire);
        PFun_slPCLSetMarker* marker = g_ping_marker.load(std::memory_order_acquire);
        if (token != nullptr && marker != nullptr) {
            marker(sl::PCLMarker::ePCLatencyPing, *token);
            g_pings.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return true;
}

using SdlWindowsMessageHook = bool(__cdecl*)(void* userdata, MSG* message);
using SdlSetWindowsMessageHook = void(__cdecl*)(SdlWindowsMessageHook callback, void* userdata);

// SDL3 (SDL_system.h): the hook sees every message SDL_PumpEvents peeks,
// thread messages included. LWJGL loads SDL3.dll under its own name.
bool install_ping_hook(bool install) {
    HMODULE sdl = GetModuleHandleW(L"SDL3.dll");
    if (sdl == nullptr) {
        return false;
    }
    const auto set_hook = reinterpret_cast<SdlSetWindowsMessageHook>(
        GetProcAddress(sdl, "SDL_SetWindowsMessageHook"));
    if (set_hook == nullptr) {
        return false;
    }
    set_hook(install ? &on_windows_message : nullptr, nullptr);
    return true;
}

sl::float4x4 matrix(const std::array<float, 16>& m) {
    sl::float4x4 result;
    for (std::uint32_t row = 0; row < 4; ++row) {
        result[row] = sl::float4(m[row * 4], m[row * 4 + 1], m[row * 4 + 2], m[row * 4 + 3]);
    }
    return result;
}

sl::float3 vector3(const std::array<float, 3>& v) { return sl::float3(v[0], v[1], v[2]); }

// SL §2.11.1 and FG §7.0, with every field set: the matrices and camera of the
// presented frame, unjittered; the motion vectors in render pixels, scaled to
// the normalised screen; standard (not inverted) depth.
sl::Constants constants(const Camera& camera) {
    sl::Constants values{};
    values.cameraViewToClip = matrix(camera.view_to_clip);
    values.clipToCameraView = matrix(camera.clip_to_view);
    std::array<float, 16> identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    values.clipToLensClip = matrix(identity);
    values.clipToPrevClip = matrix(camera.clip_to_prev_clip);
    values.prevClipToClip = matrix(camera.prev_clip_to_clip);
    values.jitterOffset = sl::float2(camera.jitter[0], camera.jitter[1]);
    values.mvecScale = sl::float2(camera.mvec_scale[0], camera.mvec_scale[1]);
    values.cameraPinholeOffset = sl::float2(0.0f, 0.0f);
    values.cameraPos = vector3(camera.position);
    values.cameraUp = vector3(camera.up);
    values.cameraRight = vector3(camera.right);
    values.cameraFwd = vector3(camera.forward);
    values.cameraNear = camera.near_plane;
    values.cameraFar = camera.far_plane;
    values.cameraFOV = camera.vertical_fov;
    values.cameraAspectRatio = camera.aspect;
    values.motionVectorsInvalidValue = 0.0f;
    values.depthInverted = sl::Boolean::eFalse;
    values.cameraMotionIncluded = sl::Boolean::eTrue;
    values.motionVectors3D = sl::Boolean::eFalse;
    values.reset = camera.reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    values.orthographicProjection = sl::Boolean::eFalse;
    values.motionVectorsDilated = sl::Boolean::eFalse;
    values.motionVectorsJittered = sl::Boolean::eFalse;
    return values;
}

sl::DLSSGMode fg_mode(FrameGenerationMode mode) {
    switch (mode) {
    case FrameGenerationMode::on: return sl::DLSSGMode::eOn;
    case FrameGenerationMode::automatic: return sl::DLSSGMode::eAuto;
    case FrameGenerationMode::dynamic: return sl::DLSSGMode::eDynamic;
    case FrameGenerationMode::off: break;
    }
    return sl::DLSSGMode::eOff;
}

bool same_options(const sl::DLSSGOptions& a, const sl::DLSSGOptions& b) {
    return a.mode == b.mode && a.numFramesToGenerate == b.numFramesToGenerate && a.flags == b.flags
        && a.numBackBuffers == b.numBackBuffers && a.mvecDepthWidth == b.mvecDepthWidth
        && a.mvecDepthHeight == b.mvecDepthHeight && a.colorWidth == b.colorWidth
        && a.colorHeight == b.colorHeight
        && a.enableUserInterfaceRecomposition == b.enableUserInterfaceRecomposition
        && a.dynamicTargetFrameRate == b.dynamicTargetFrameRate;
}

// Whether Streamline generates frames at the present that follows: the mode
// it last accepted is not Off. Kept as the last present's state.
bool applied_generation() {
    g_rt.generating = g_rt.fg_options_applied && g_rt.fg_options.mode != sl::DLSSGMode::eOff;
    return g_rt.generating;
}

bool apply_fg_options(const sl::DLSSGOptions& options) {
    if (g_rt.fg_options_applied && same_options(options, g_rt.fg_options)) {
        return true;
    }
    if (!ok(g_rt.api.dlssg_set_options(kViewport, options), "slDLSSGSetOptions")) {
        return false;
    }
    g_rt.fg_options = options;
    g_rt.fg_options_applied = true;
    return true;
}

// FG §8.0: frame generation runs only with Reflex on, so while it is
// requested Reflex Off means On.
ReflexMode effective_reflex(const Settings& settings) {
    return settings.reflex == ReflexMode::off && settings.frame_generation != FrameGenerationMode::off
        ? ReflexMode::low_latency
        : settings.reflex;
}

// RX §4.0: the mode and the limit together, since each call sets both.
void apply_reflex(ReflexMode mode, std::uint32_t frame_limit_us) {
    if (!g_rt.support.reflex || g_rt.api.reflex_set_options == nullptr) {
        return;
    }
    if (g_rt.reflex_applied && mode == g_rt.reflex_mode && frame_limit_us == g_rt.frame_limit_us) {
        return;
    }
    sl::ReflexOptions options{};
    options.mode = mode == ReflexMode::low_latency_boost ? sl::ReflexMode::eLowLatencyWithBoost
        : mode == ReflexMode::low_latency               ? sl::ReflexMode::eLowLatency
                                                         : sl::ReflexMode::eOff;
    options.frameLimitUs = frame_limit_us;
    if (ok(g_rt.api.reflex_set_options(options), "slReflexSetOptions")) {
        g_rt.reflex_applied = true;
        g_rt.reflex_mode = mode;
        g_rt.frame_limit_us = frame_limit_us;
    }
}

void refresh_fg_state(bool after_present) {
    if (!g_rt.generating || !g_rt.fg_loaded) {
        g_rt.frames_generated = false;
        g_rt.presents_without_generated = 0;
    }
    if (!g_rt.support.frame_generation || g_rt.api.dlssg_get_state == nullptr || !g_rt.fg_loaded) {
        // A support query during attach or reload has no corresponding flip.
        if (after_present) ++g_rt.counters.presented_frames;
        return;
    }
    // FG §13.0, §14.0: without options, so no VRAM estimate is computed.
    sl::DLSSGState state{};
    if (g_rt.api.dlssg_get_state(kViewport, state, nullptr) != sl::Result::eOk) {
        ++g_rt.counters.failures;
        return;
    }
    g_rt.support.max_frames_to_generate = state.numFramesToGenerateMax;
    g_rt.support.dynamic = state.bIsDynamicMFGSupported == sl::Boolean::eTrue;
    g_rt.support.vsync = state.bIsVsyncSupportAvailable == sl::Boolean::eTrue;
    g_rt.support.min_dimension = state.minWidthOrHeight;
    if (!after_present) return;
    g_rt.counters.status = static_cast<std::uint32_t>(state.status);
    if (state.status != sl::DLSSGStatus::eOk && g_rt.generating && g_rt.refused_status == 0) {
        g_rt.refused_status = static_cast<std::uint32_t>(state.status);
        g_rt.refused_revision = g_settings_revision.load(std::memory_order_acquire);
        ++g_rt.counters.failures;
        sl::DLSSGOptions off = g_rt.fg_options;
        off.mode = sl::DLSSGMode::eOff;
        apply_fg_options(off);
    }
    // FG §13.0: numFramesActuallyPresented counts the presents since the
    // last query, and Streamline's presenter may drop a generated frame: one
    // present without generated frames does not show that it stopped.
    if (g_rt.generating && state.numFramesActuallyPresented > 1) {
        g_rt.frames_generated = true;
        g_rt.presents_without_generated = 0;
    } else if (++g_rt.presents_without_generated >= kGeneratedHold) {
        g_rt.frames_generated = false;
    }
    if (g_rt.generating) {
        g_rt.counters.presented_frames += state.numFramesActuallyPresented;
        if (state.numFramesActuallyPresented > 1) {
            g_rt.counters.generated_frames += state.numFramesActuallyPresented - 1;
        }
    } else {
        g_rt.counters.presented_frames += 1;
    }
}

// RX §3.0: the driver's per-frame latency report; frames it reports once.
void read_reflex_report() {
    if (!g_rt.support.reflex || g_rt.api.reflex_get_state == nullptr) {
        return;
    }
    sl::ReflexState state{};
    if (g_rt.api.reflex_get_state(state) != sl::Result::eOk) {
        ++g_rt.counters.failures;
        return;
    }
    g_rt.support.low_latency = state.lowLatencyAvailable;
    if (!state.latencyReportAvailable) {
        return;
    }
    // Recent slots can already have an ID while GPU work is outstanding.
    // Leave those frames eligible for the next report.
    auto newest_completed = g_rt.last_frame_id;
    for (const sl::ReflexReport& report : state.frameReport) {
        if (report.frameID <= g_rt.last_frame_id || report.gpuRenderEndTime <= report.simStartTime
            || report.simStartTime == 0) {
            continue;
        }
        newest_completed = std::max(newest_completed, report.frameID);
        ++g_rt.counters.latency_samples;
        g_rt.counters.sim_to_render_end_us_sum += report.gpuRenderEndTime - report.simStartTime;
        g_rt.counters.gpu_render_us_sum += report.gpuActiveRenderTimeUs;
    }
    g_rt.last_frame_id = newest_completed;
}

#endif  // RADSER2_STREAMLINE_SDK

}  // namespace

void request(const Settings& settings) noexcept {
    std::scoped_lock lock(g_settings_mutex);
    g_settings = settings;
    g_settings.frames_to_generate = std::clamp<std::uint32_t>(g_settings.frames_to_generate, 1, 5);
    if (!(g_settings.dynamic_target_fps >= 0.0f && g_settings.dynamic_target_fps <= 1000.0f)) {
        g_settings.dynamic_target_fps = 0.0f;
    }
    g_settings_revision.fetch_add(1, std::memory_order_release);
}

bool low_latency_requested() noexcept {
    const Settings settings = requested();
    return settings.reflex != ReflexMode::off || settings.frame_generation != FrameGenerationMode::off;
}

Settings requested() noexcept {
    std::scoped_lock lock(g_settings_mutex);
    return g_settings;
}

#if defined(RADSER2_STREAMLINE_SDK)

bool load() noexcept {
    if (g_rt.deferred_device) return false;
    if (g_rt.load_attempted) {
        return g_rt.initialized;
    }
    g_rt.load_attempted = true;
    try {
        const std::filesystem::path dll_dir = dll_directory();
        const std::filesystem::path interposer = dll_dir / L"sl.interposer.dll";
        std::error_code error;
        if (dlls_missing() || dlls_outdated()) {
            g_omission = "incomplete-or-mixed-runtime";
            log_line("STREAMLINE_INIT state=" + g_omission);
            return false;
        }
        if (!std::filesystem::is_regular_file(interposer, error)) {
            g_omission = "dll-missing";
            log_line("STREAMLINE_INIT state=dll-missing");
            return false;
        }
        // SL §2.1.1: the interposer's NVIDIA signature, checked by full path
        // before it is loaded; it then checks every plugin it loads.
        if (!sl::security::verifyEmbeddedSignature(interposer.c_str())) {
            g_omission = "signature-invalid";
            log_line("STREAMLINE_INIT state=signature-invalid");
            return false;
        }
        // Before DLSS-G can look up NVAPI's CuModule functions.
        dlssg_kernels::install();
        g_rt.api.module = LoadLibraryExW(interposer.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        Api& api = g_rt.api;
        if (api.module == nullptr || !resolve(api.init, "slInit") || !resolve(api.shutdown, "slShutdown")
            || !resolve(api.is_supported, "slIsFeatureSupported") || !resolve(api.set_loaded, "slSetFeatureLoaded")
            || !resolve(api.set_tag, "slSetTagForFrame") || !resolve(api.requirements, "slGetFeatureRequirements")
            || !resolve(api.version, "slGetFeatureVersion") || !resolve(api.upgrade, "slUpgradeInterface")
            || !resolve(api.set_constants, "slSetConstants") || !resolve(api.native, "slGetNativeInterface")
            || !resolve(api.feature_function, "slGetFeatureFunction")
            || !resolve(api.new_token, "slGetNewFrameToken") || !resolve(api.set_device, "slSetD3DDevice")
            || !resolve(api.free_resources, "slFreeResources")) {
            g_omission = "interposer-exports-missing";
            log_line("STREAMLINE_INIT state=interposer-exports-missing");
            return false;
        }
        g_rt.dll_dir = dll_dir.wstring();
        const std::filesystem::path module_dir = module_directory();
        if (!module_dir.empty()) {
            const std::filesystem::path data = module_dir / L"streamline";
            std::filesystem::create_directories(data, error);
            if (!error) g_rt.data_dir = data.wstring();
        }
        const wchar_t* plugin_dirs[] = {g_rt.dll_dir.c_str()};
        const sl::Feature features[] = {sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
        sl::Preferences preferences{};
        preferences.showConsole = false;
        preferences.logLevel = sl::LogLevel::eDefault;
        preferences.pathsToPlugins = plugin_dirs;
        preferences.numPathsToPlugins = 1;
        preferences.pathToLogsAndData = g_rt.data_dir.empty() ? nullptr : g_rt.data_dir.c_str();
        preferences.logMessageCallback = &on_log;
        // MH §3.0: manual hooking. SL §2.9: frame-based tags. OTA stays off,
        // so every run uses the SDK's binaries and none are downloaded.
        preferences.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseManualHooking
            | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
        preferences.featuresToLoad = features;
        preferences.numFeaturesToLoad = static_cast<std::uint32_t>(std::size(features));
        preferences.engine = sl::EngineType::eCustom;
        preferences.engineVersion = kEngineVersion;
        preferences.projectId = kProjectId;
        preferences.renderAPI = sl::RenderAPI::eD3D12;
        const sl::Result result = api.init(preferences, sl::kSDKVersion);
        if (result != sl::Result::eOk) {
            g_omission = std::string("init-failed:") + result_text(result);
            log_line("STREAMLINE_INIT state=" + g_omission);
            return false;
        }
        g_rt.initialized = true;
        g_omission.clear();
        sl::FeatureVersion version{};
        if (api.version(sl::kFeatureDLSS_G, version) == sl::Result::eOk) {
            char text[96];
            std::snprintf(text, sizeof(text), "sl=%u.%u.%u ngx=%u.%u.%u", version.versionSL.major,
                version.versionSL.minor, version.versionSL.build, version.versionNGX.major,
                version.versionNGX.minor, version.versionNGX.build);
            g_rt.version = text;
        }
        log_line("STREAMLINE_INIT state=loaded " + g_rt.version);
        return true;
    } catch (...) {
        g_omission = "init-failed:exception";
        return false;
    }
}

void unload(ID3D12Device* device) noexcept {
    if (!g_rt.initialized || g_rt.deferred_device) {
        return;
    }
    install_ping_hook(false);
    g_current_token.store(nullptr, std::memory_order_release);
    g_ping_marker.store(nullptr, std::memory_order_release);
    // A return to vanilla presentation can release the swapchain before
    // Vulkan RR releases NGX. Keep Streamline's callbacks and the device
    // they reference alive until RR and its retired features have shut down.
    if (device && renderer::ngx::rr_initialized()) {
        device->AddRef();
        g_rt.deferred_device = device;
        g_rt.attached = false;
        g_rt.token = nullptr;
        g_rt.generating = false;
        g_rt.frames_generated = false;
        g_rt.support = {};
        log_line("STREAMLINE_SHUTDOWN deferred until RR teardown");
        return;
    }
    ok(g_rt.api.shutdown(), "slShutdown");
    dlssg_kernels::forget();
    const Api api = g_rt.api;
    g_rt = Runtime{};
    // The interposer stays loaded for the process; a later presenter calls
    // slInit again.
    g_rt.api.module = api.module;
    g_rt.api.init = api.init;
    g_rt.load_attempted = false;
    g_omission = "not-loaded";
}

void finish_deferred_unload() noexcept {
    if (ID3D12Device* device = g_rt.deferred_device) {
        g_rt.deferred_device = nullptr;
        unload();
        device->Release();
    }
}

bool loaded() noexcept { return g_rt.initialized && !g_rt.deferred_device; }

bool attach_device(ID3D12Device* device, const void* adapter_luid, std::uint32_t luid_size) noexcept {
    if (!g_rt.initialized || device == nullptr || adapter_luid == nullptr) {
        return false;
    }
    try {
        Api& api = g_rt.api;
        // SL §2.2.1, §2.5: with manual hooking this initialises the plugins.
        if (!ok(api.set_device(device), "slSetD3DDevice")) {
            g_omission = "device-refused";
            return false;
        }
        g_rt.attached = true;
        sl::AdapterInfo info{};
        info.deviceLUID = static_cast<std::uint8_t*>(const_cast<void*>(adapter_luid));
        info.deviceLUIDSizeInBytes = luid_size;
        std::string facts;
        const auto supported = [&](sl::Feature feature, const char* name) {
            const sl::Result result = api.is_supported(feature, info);
            facts += std::string(" ") + name + "=" + result_text(result);
            return result == sl::Result::eOk;
        };
        g_rt.support.reflex = supported(sl::kFeatureReflex, "reflex")
            && feature_function(sl::kFeatureReflex, api.reflex_get_state, "slReflexGetState")
            && feature_function(sl::kFeatureReflex, api.reflex_sleep, "slReflexSleep")
            && feature_function(sl::kFeatureReflex, api.reflex_set_options, "slReflexSetOptions");
        g_rt.support.pcl = supported(sl::kFeaturePCL, "pcl")
            && feature_function(sl::kFeaturePCL, api.pcl_get_state, "slPCLGetState")
            && feature_function(sl::kFeaturePCL, api.pcl_set_marker, "slPCLSetMarker")
            && feature_function(sl::kFeaturePCL, api.pcl_set_options, "slPCLSetOptions");
        g_rt.support.frame_generation = supported(sl::kFeatureDLSS_G, "dlssg")
            && feature_function(sl::kFeatureDLSS_G, api.dlssg_get_state, "slDLSSGGetState")
            && feature_function(sl::kFeatureDLSS_G, api.dlssg_set_options, "slDLSSGSetOptions");
        // SL §2.3: what DLSS-G needs of this machine, for the report.
        sl::FeatureRequirements requirements{};
        if (api.requirements(sl::kFeatureDLSS_G, requirements) == sl::Result::eOk) {
            g_rt.support.vsync_off_required =
                (requirements.flags & sl::FeatureRequirementFlags::eVSyncOffRequired) != 0;
            char text[160];
            std::snprintf(text, sizeof(text), " dlssgDriver=%u.%u/%u.%u hwsRequired=%d vsyncOffRequired=%d",
                requirements.driverVersionDetected.major, requirements.driverVersionDetected.minor,
                requirements.driverVersionRequired.major, requirements.driverVersionRequired.minor,
                (requirements.flags & sl::FeatureRequirementFlags::eHardwareSchedulingRequired) != 0 ? 1 : 0,
                g_rt.support.vsync_off_required ? 1 : 0);
            facts += text;
        }
        if (g_rt.support.pcl) {
            // PCL §0: the pings go to the thread that pumps Minecraft's
            // messages, which is this render thread.
            sl::PCLOptions options{};
            options.idThread = GetCurrentThreadId();
            sl::PCLState state{};
            if (ok(api.pcl_set_options(options), "slPCLSetOptions")
                && ok(api.pcl_get_state(state), "slPCLGetState")) {
                g_ping_message.store(state.statsWindowMessage, std::memory_order_relaxed);
                g_ping_marker.store(api.pcl_set_marker, std::memory_order_release);
                facts += install_ping_hook(true) ? " pingHook=sdl3" : " pingHook=missing";
            }
        }
        // RX §4.0: set at least once, whatever the mode.
        apply_reflex(effective_reflex(requested()), 0);
        read_reflex_report();
        refresh_fg_state(false);
        char text[160];
        std::snprintf(text, sizeof(text), " lowLatency=%d fgMaxFrames=%u fgDynamic=%d fgVsync=%d fgMinDimension=%u",
            g_rt.support.low_latency ? 1 : 0, g_rt.support.max_frames_to_generate, g_rt.support.dynamic ? 1 : 0,
            g_rt.support.vsync ? 1 : 0, g_rt.support.min_dimension);
        facts += text;
        log_line("STREAMLINE_ATTACH" + facts);
        return true;
    } catch (...) {
        g_omission = "attach-failed:exception";
        return false;
    }
}

bool upgrade(void** base_interface) noexcept {
    return g_rt.initialized && base_interface != nullptr && *base_interface != nullptr
        && ok(g_rt.api.upgrade(base_interface), "slUpgradeInterface");
}

void* base(void* proxy) noexcept {
    void* result = nullptr;
    if (!g_rt.initialized || proxy == nullptr
        || !ok(g_rt.api.native(proxy, &result), "slGetNativeInterface")) {
        return nullptr;
    }
    return result;
}

Support support() noexcept { return g_rt.support; }

bool set_frame_generation_loaded(bool loaded) noexcept {
    if (!g_rt.attached) {
        return false;
    }
    if (g_rt.fg_loaded == loaded) {
        return true;
    }
    // SL §2.14: loaded features are hooked into presentation; nothing else
    // may call DXGI meanwhile (the caller holds no swapchain).
    if (!ok(g_rt.api.set_loaded(sl::kFeatureDLSS_G, loaded), "slSetFeatureLoaded")) {
        return false;
    }
    g_rt.fg_loaded = loaded;
    g_rt.fg_options_applied = false;
    g_rt.tags_set = false;
    g_rt.generating = false;
    g_rt.frames_generated = false;
    g_rt.presents_without_generated = 0;
    if (loaded) refresh_fg_state(false);
    return true;
}

bool frame_generation_loaded() noexcept { return g_rt.attached && g_rt.fg_loaded && g_rt.support.frame_generation; }

void open_frame() noexcept {
    if (!g_rt.attached) {
        return;
    }
    // SL §2.10: a token per frame, from Streamline's own frame count.
    sl::FrameToken* token = nullptr;
    const bool acquired = ok(g_rt.api.new_token(token, nullptr), "slGetNewFrameToken");
    if (!acquired || token == nullptr) {
        // Never attach new markers, pings or FG inputs to a previous frame.
        if (acquired) ++g_rt.counters.failures;
        g_rt.opened = false;
        g_rt.token = nullptr;
        g_current_token.store(nullptr, std::memory_order_release);
        return;
    }
    g_rt.token = token;
    g_rt.opened = true;
    g_current_token.store(token, std::memory_order_release);
    ++g_rt.frames;
    ++g_rt.counters.frames;
}

void begin_frame() noexcept {
    if (!g_rt.attached) {
        return;
    }
    if (!g_rt.opened) open_frame();
    if (!g_rt.opened) {
        return;
    }
    g_rt.opened = false;
    sl::FrameToken* token = g_rt.token;
    const std::uint64_t revision = g_settings_revision.load(std::memory_order_acquire);
    if (revision != g_rt.applied_revision) {
        g_rt.applied_revision = revision;
        apply_reflex(effective_reflex(requested()), g_rt.frame_limit_us);
    }
    if (g_rt.support.reflex) {
        const auto begin = std::chrono::steady_clock::now();
        ok(g_rt.api.reflex_sleep(*token), "slReflexSleep");
        const auto ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count());
        g_rt.counters.sleep_ns_sum += ns;
        g_rt.counters.sleep_ns_max = std::max(g_rt.counters.sleep_ns_max, ns);
    }
    if (g_rt.support.pcl) {
        ok(g_rt.api.pcl_set_marker(sl::PCLMarker::eSimulationStart, *token), "slPCLSetMarker");
    }
}

bool reflex_paces() noexcept {
    return g_rt.attached && g_rt.support.reflex && effective_reflex(requested()) != ReflexMode::off;
}

void mark(Marker marker) noexcept {
    if (!g_rt.attached || g_rt.token == nullptr || !g_rt.support.pcl) {
        return;
    }
    const auto set = [](sl::PCLMarker value) { ok(g_rt.api.pcl_set_marker(value, *g_rt.token), "slPCLSetMarker"); };
    switch (marker) {
    case Marker::render_submit_start:
        set(sl::PCLMarker::eSimulationEnd);
        set(sl::PCLMarker::eRenderSubmitStart);
        break;
    case Marker::render_submit_end: set(sl::PCLMarker::eRenderSubmitEnd); break;
    case Marker::present_start: set(sl::PCLMarker::ePresentStart); break;
    case Marker::present_end: set(sl::PCLMarker::ePresentEnd); break;
    case Marker::trigger_flash:
        set(sl::PCLMarker::eTriggerFlash);
        ++g_rt.counters.flashes;
        break;
    }
}

bool limit_frame_rate(std::uint32_t fps) noexcept {
    if (!g_rt.attached || !g_rt.support.reflex) {
        return false;
    }
    // Minecraft treats 260 and above as unlimited.
    const std::uint32_t limit_us = fps == 0 || fps >= 260 ? 0u : static_cast<std::uint32_t>(1'000'000u / fps);
    apply_reflex(effective_reflex(requested()), limit_us);
    return g_rt.reflex_applied && g_rt.frame_limit_us == limit_us;
}

bool prepare_present(const Inputs* inputs, const Camera* camera, std::uint32_t back_buffers) noexcept {
    if (!g_rt.attached || !g_rt.fg_loaded || !g_rt.support.frame_generation) {
        g_rt.generating = false;
        return false;
    }
    if (g_rt.token == nullptr) {
        // Missing tags cannot cancel a previously enabled mode by themselves.
        if (applied_generation()) {
            sl::DLSSGOptions off = g_rt.fg_options;
            off.mode = sl::DLSSGMode::eOff;
            apply_fg_options(off);
        }
        return applied_generation();
    }
    try {
        const Settings settings = requested();
        FrameGenerationMode mode = settings.frame_generation;
        // FG §6.3: Auto stands in where Dynamic is unsupported.
        if (mode == FrameGenerationMode::dynamic && !g_rt.support.dynamic) mode = FrameGenerationMode::automatic;
        const bool usable = inputs != nullptr && camera != nullptr && inputs->depth != nullptr
            && inputs->motion != nullptr && inputs->render_width != 0 && inputs->render_height != 0
            && inputs->output_width != 0 && inputs->output_height != 0
            // FG §17.0: below minWidthOrHeight it must be off.
            && std::min(inputs->output_width, inputs->output_height) >= g_rt.support.min_dimension;
        const bool suspended = g_rt.suspended_presents > 0;
        if (suspended) --g_rt.suspended_presents;
        if (g_rt.refused_status != 0
            && g_settings_revision.load(std::memory_order_acquire) != g_rt.refused_revision) {
            g_rt.refused_status = 0;
        }
        const bool generate =
            mode != FrameGenerationMode::off && usable && !suspended && g_rt.refused_status == 0;

        sl::DLSSGOptions options{};
        options.mode = generate ? fg_mode(mode) : sl::DLSSGMode::eOff;
        options.numFramesToGenerate = std::clamp<std::uint32_t>(settings.frames_to_generate, 1,
            std::max<std::uint32_t>(g_rt.support.max_frames_to_generate, 1));
        // FG §6.4: a pause or menu keeps the resources; turning the setting
        // off unloads the feature instead (set_frame_generation_loaded).
        options.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
        if (settings.show_only_generated) options.flags |= sl::DLSSGFlags::eShowOnlyInterpolatedFrame;
        options.dynamicTargetFrameRate = settings.dynamic_target_fps;
        options.numBackBuffers = back_buffers;
        if (usable) {
            options.mvecDepthWidth = inputs->render_width;
            options.mvecDepthHeight = inputs->render_height;
            options.colorWidth = inputs->output_width;
            options.colorHeight = inputs->output_height;
        } else if (g_rt.fg_options_applied) {
            options.mvecDepthWidth = g_rt.fg_options.mvecDepthWidth;
            options.mvecDepthHeight = g_rt.fg_options.mvecDepthHeight;
            options.colorWidth = g_rt.fg_options.colorWidth;
            options.colorHeight = g_rt.fg_options.colorHeight;
        }
        options.enableUserInterfaceRecomposition = settings.ui_recomposition && usable
                && inputs->hudless != nullptr && inputs->ui_alpha != nullptr
            ? sl::Boolean::eTrue
            : sl::Boolean::eFalse;
        options.onErrorCallback = &on_api_error;
        // Inputs that cannot be given turn generation off, so no frame is
        // generated from the previous frame's.
        const auto turn_off = [&options] {
            sl::DLSSGOptions off = options;
            off.mode = sl::DLSSGMode::eOff;
            apply_fg_options(off);
        };
        // A refused call keeps the mode Streamline last accepted, so the
        // state stays what Streamline will actually do.
        if (!apply_fg_options(options)) {
            return applied_generation();
        }
        const sl::FrameToken& token = *g_rt.token;
        if (!generate) {
            // FG §5.2: tags whose content is not valid are set to null.
            if (g_rt.tags_set) {
                sl::ResourceTag tags[] = {
                    sl::ResourceTag(nullptr, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent),
                    sl::ResourceTag(nullptr, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent),
                    sl::ResourceTag(nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent),
                    sl::ResourceTag(nullptr, sl::kBufferTypeUIAlpha, sl::ResourceLifecycle::eValidUntilPresent)};
                ok(g_rt.api.set_tag(token, kViewport, tags, static_cast<std::uint32_t>(std::size(tags)), nullptr),
                    "slSetTagForFrame(null)");
                g_rt.tags_set = false;
            }
            return applied_generation();
        }
        // FG §7.0: once per frame, before Present.
        if (!ok(g_rt.api.set_constants(constants(*camera), token, kViewport), "slSetConstants")) {
            turn_off();
            return applied_generation();
        }
        // FG §5.2: every input valid until Present, in COMMON; SL transitions
        // and restores them. Depth and motion use the render-sized region.
        const sl::Extent render{0, 0, inputs->render_width, inputs->render_height};
        const sl::Extent output{0, 0, inputs->output_width, inputs->output_height};
        constexpr std::uint32_t common = 0;  // D3D12_RESOURCE_STATE_COMMON
        sl::Resource depth(sl::ResourceType::eTex2d, inputs->depth, common);
        sl::Resource motion(sl::ResourceType::eTex2d, inputs->motion, common);
        sl::Resource hudless(sl::ResourceType::eTex2d, inputs->hudless, common);
        sl::Resource ui_alpha(sl::ResourceType::eTex2d, inputs->ui_alpha, common);
        sl::ResourceTag tags[] = {
            sl::ResourceTag(&depth, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, &render),
            sl::ResourceTag(&motion, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, &render),
            sl::ResourceTag(inputs->hudless != nullptr ? &hudless : nullptr, sl::kBufferTypeHUDLessColor,
                sl::ResourceLifecycle::eValidUntilPresent, &output),
            sl::ResourceTag(inputs->ui_alpha != nullptr ? &ui_alpha : nullptr, sl::kBufferTypeUIAlpha,
                sl::ResourceLifecycle::eValidUntilPresent, &output)};
        if (!ok(g_rt.api.set_tag(token, kViewport, tags, static_cast<std::uint32_t>(std::size(tags)), nullptr),
                "slSetTagForFrame")) {
            turn_off();
            return applied_generation();
        }
        g_rt.tags_set = true;
        return applied_generation();
    } catch (...) {
        ++g_rt.counters.failures;
        return applied_generation();
    }
}

void after_present() noexcept {
    if (!g_rt.attached) {
        return;
    }
    refresh_fg_state(true);
    g_rt.counters.generating = g_rt.generating;
    if (g_rt.frames - g_rt.last_report_frame >= kReportInterval) {
        g_rt.last_report_frame = g_rt.frames;
        read_reflex_report();
        dlssg_kernels::report();
    }
}

void suspend_frame_generation() noexcept {
    if (!g_rt.attached || !g_rt.fg_loaded || !g_rt.support.frame_generation) {
        return;
    }
    // FG §12.0: off for the next two presents, so one present without frame
    // generation has passed before the window or swapchain changes. The
    // change may cure a refused status (a resolution too low): it is retried.
    g_rt.suspended_presents = 2;
    g_rt.refused_status = 0;
    if (!g_rt.fg_options_applied || g_rt.fg_options.mode == sl::DLSSGMode::eOff) {
        return;
    }
    sl::DLSSGOptions options = g_rt.fg_options;
    options.mode = sl::DLSSGMode::eOff;
    apply_fg_options(options);
}

bool generated_last_present() noexcept { return g_rt.generating; }

bool frames_generated() noexcept { return g_rt.frames_generated; }

Counters drain_counters() noexcept {
    Counters drained = g_rt.counters;
    drained.pings = g_pings.exchange(0, std::memory_order_relaxed);
    drained.failures += g_api_errors.exchange(0, std::memory_order_relaxed);
    g_rt.counters = Counters{};
    g_rt.counters.status = drained.status;
    g_rt.counters.generating = drained.generating;
    return drained;
}

Counters last_frame() noexcept {
    Counters last{};
    last.status = g_rt.refused_status != 0 ? g_rt.refused_status : g_rt.counters.status;
    last.generating = g_rt.generating;
    return last;
}

bool dlls_missing() noexcept {
    try {
        const std::filesystem::path dll_dir = dll_directory();
        std::error_code error;
        for (const wchar_t* name : kRequiredDlls) {
            if (!std::filesystem::is_regular_file(dll_dir / name, error)) {
                return true;
            }
        }
        return false;
    } catch (...) {
        return false;
    }
}

bool dlls_outdated() noexcept {
    try {
        const auto directory = dll_directory();
        // The NGX plugin has its own version sequence, distinct from SL.
        // Keep this in step with RuntimeFiles.STREAMLINE_HASHES.
        const auto sdk = renderer::ngx::dll_release(SL_VERSION_MAJOR, SL_VERSION_MINOR, SL_VERSION_PATCH);
        for (const wchar_t* name : kRequiredDlls) {
            const auto expected = std::wstring_view(name) == L"nvngx_dlssg.dll"
                ? renderer::ngx::dll_release(310, 9, 16) : sdk;
            if (renderer::ngx::dll_version((directory / name).wstring()) != expected) return true;
        }
        return false;
    } catch (...) {
        return true;
    }
}

std::string sdk_version() {
    return std::to_string(SL_VERSION_MAJOR) + "." + std::to_string(SL_VERSION_MINOR) + "."
        + std::to_string(SL_VERSION_PATCH);
}

std::string report() {
    if (!g_omission.empty()) {
        return "streamline=" + g_omission;
    }
    char text[256];
    std::snprintf(text, sizeof(text),
        "streamline=loaded %s reflex=%d lowLatency=%d pcl=%d fg=%d fgLoaded=%d fgMax=%ux dynamic=%d vsync=%d "
        "fgKernels=%s logDropped=%llu",
        g_rt.version.c_str(), g_rt.support.reflex ? 1 : 0, g_rt.support.low_latency ? 1 : 0,
        g_rt.support.pcl ? 1 : 0, g_rt.support.frame_generation ? 1 : 0, g_rt.fg_loaded ? 1 : 0,
        g_rt.support.max_frames_to_generate + 1, g_rt.support.dynamic ? 1 : 0, g_rt.support.vsync ? 1 : 0,
        dlssg_kernels::state(), static_cast<unsigned long long>(g_log_dropped.load(std::memory_order_relaxed)));
    return text;
}

#else  // !RADSER2_STREAMLINE_SDK

bool load() noexcept {
    g_omission = "sdk-absent-at-build";
    return false;
}
void unload(ID3D12Device*) noexcept {}
void finish_deferred_unload() noexcept {}
bool loaded() noexcept { return false; }
bool attach_device(ID3D12Device*, const void*, std::uint32_t) noexcept { return false; }
bool upgrade(void**) noexcept { return false; }
void* base(void*) noexcept { return nullptr; }
Support support() noexcept { return {}; }
bool set_frame_generation_loaded(bool) noexcept { return false; }
bool frame_generation_loaded() noexcept { return false; }
void open_frame() noexcept {}
void begin_frame() noexcept {}
bool reflex_paces() noexcept { return false; }
void mark(Marker) noexcept {}
bool limit_frame_rate(std::uint32_t) noexcept { return false; }
bool prepare_present(const Inputs*, const Camera*, std::uint32_t) noexcept { return false; }
void after_present() noexcept {}
void suspend_frame_generation() noexcept {}
bool generated_last_present() noexcept { return false; }
bool frames_generated() noexcept { return false; }
Counters drain_counters() noexcept { return {}; }
Counters last_frame() noexcept { return {}; }
bool dlls_missing() noexcept { return false; }
bool dlls_outdated() noexcept { return false; }
std::string sdk_version() { return {}; }
std::string report() { return "streamline=" + g_omission; }

#endif  // RADSER2_STREAMLINE_SDK

}  // namespace renderer::present::streamline
