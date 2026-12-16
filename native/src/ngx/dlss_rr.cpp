#include "ngx/dlss_rr.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "diag/engine_log.h"
#include "ngx/openrr.h"

#include <windows.h>
#include <winver.h>

#if defined(RADSER2_DLSS_SDK)
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <system_error>

#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
// RR §5.5: NGX_DLSSD_GET_OPTIMAL_SETTINGS is declared in the D3D helper
// header, though it takes no D3D object.
#include <nvsdk_ngx_helpers_dlssd_d3d.h>
#endif

namespace renderer::ngx {
namespace {

// Why Ray Reconstruction runs or not, reported as dlssRr.state.
enum class RrState : std::uint8_t {
    sdk_absent_at_build,
    not_initialized,
    dll_missing,
    extensions_unavailable,
    driver_too_old,
    unsupported_gpu,
    feature_denied,
    init_failed,
    ready,
};

std::string_view state_name(RrState state) noexcept {
    switch (state) {
    case RrState::sdk_absent_at_build:
        return "sdk-absent-at-build";
    case RrState::not_initialized:
        return "not-initialized";
    case RrState::dll_missing:
        return "dll-missing";
    case RrState::extensions_unavailable:
        return "extensions-unavailable";
    case RrState::driver_too_old:
        return "driver-too-old";
    case RrState::unsupported_gpu:
        return "unsupported-gpu";
    case RrState::feature_denied:
        return "feature-denied";
    case RrState::init_failed:
        return "init-failed";
    case RrState::ready:
        return "ready";
    }
    return "init-failed";
}

// The DLSS Ray Reconstruction setting, reported as dlssRr.quality.
enum class RrQuality : std::uint8_t {
    off,
    ultra_performance,
    performance,
    balanced,
    quality,
    dlaa,
};

std::string_view quality_name(RrQuality quality) noexcept {
    switch (quality) {
    case RrQuality::off:
        return "off";
    case RrQuality::ultra_performance:
        return "ultra-performance";
    case RrQuality::performance:
        return "performance";
    case RrQuality::balanced:
        return "balanced";
    case RrQuality::quality:
        return "quality";
    case RrQuality::dlaa:
        return "dlaa";
    }
    return "quality";
}

// The applied setting. Render thread, guarded by the renderer mutex.
RrQuality g_quality = RrQuality::quality;
// The setting Java asked for last (any thread), applied by rr_begin_frame.
std::atomic<RrQuality> g_requested_quality{RrQuality::quality};
std::atomic<std::uint64_t> g_invalid_quality_requests{0};
// The applied model and the one asked for last (rr_request_model): preset
// F until Java says otherwise, as Spectra's setting starts.
std::uint32_t g_model = 3;
std::atomic<std::uint32_t> g_requested_model{3};

// rr_begin_frame: true when the applied setting or model changed.
bool apply_requested_quality() noexcept {
    const RrQuality requested = g_requested_quality.load(std::memory_order_relaxed);
    const std::uint32_t model = g_requested_model.load(std::memory_order_relaxed);
    const bool changed = requested != g_quality || model != g_model;
    g_quality = requested;
    g_model = model;
    return changed;
}

// What the status reports beyond the state; it outlives NGX's shutdown.
// Render thread, guarded by the renderer mutex.
struct RrReport {
    std::uint32_t min_driver_major = 0;
    std::uint32_t min_driver_minor = 0;
    std::uint64_t features_created = 0;
    std::uint64_t evaluations = 0;
    std::uint64_t evaluate_failures = 0;
    std::uint64_t retire_deferrals = 0;
    std::uint64_t ngx_busy_skips = 0;
};
RrReport g_report;

#if defined(RADSER2_DLSS_SDK)

// PG §5.2.1: an engine without an NVIDIA application id identifies itself with
// a GUID-like project id and NVSDK_NGX_ENGINE_TYPE_CUSTOM.
constexpr const char* kProjectId = "e0a04e2a-2c54-4783-aa49-6c8fe9f89c18";
constexpr const char* kEngineVersion = "1.0";
// RR §2.1: the Ray Reconstruction feature DLL NGX looks for.
constexpr const wchar_t* kFeatureDll = L"nvngx_dlssd.dll";

std::atomic<RrState> g_state{RrState::not_initialized};
std::atomic<std::uint32_t> g_last_ngx_error{0};

// PG §5.2.4: NGX is not thread-safe. Every NGX call, and every group of calls
// on the parameter map, holds this mutex. The frame path only tries it, so a
// frame never waits for the frame-retire thread's ReleaseFeature.
std::mutex g_ngx_mutex;

// What the discovery queries and NGX initialization share: PG §2.3.1's
// discovery info describes the Init call. Resolved once, guarded by
// g_ngx_mutex. Self-referential: common.PathListInfo points into dll_dirs.
struct NgxDiscovery {
    bool resolved = false;
    bool usable = false;
    // dll_missing or init_failed when the paths are unusable.
    RrState omission = RrState::not_initialized;
    std::wstring data_path;
    std::wstring dll_dir;
    const wchar_t* dll_dirs[1]{};
    NVSDK_NGX_FeatureCommonInfo common{};
    // NGX's lists as discovered, for the init log line.
    std::string instance_extensions;
    std::string device_extensions;
};
NgxDiscovery g_discovery;

bool same_extent(VkExtent2D a, VkExtent2D b) noexcept {
    return a.width == b.width && a.height == b.height;
}

// What a feature was created for; a frame that needs anything else retires
// it and creates another.
struct RrFeatureKey {
    VkExtent2D render{};
    VkExtent2D output{};
    RrQuality quality = RrQuality::off;
};

bool same_key(const RrFeatureKey& a, const RrFeatureKey& b) noexcept {
    return same_extent(a.render, b.render) && same_extent(a.output, b.output)
        && a.quality == b.quality;
}

// Render-thread state, guarded by the renderer mutex.
struct RrRuntime {
    bool initialized = false;
    VkDevice device = VK_NULL_HANDLE;
    // PG §5.2.6: the capability map, also the map optimal settings, creation
    // and evaluation use. Destroyed before Shutdown1.
    NVSDK_NGX_Parameter* params = nullptr;
    // The last render extent for (output, setting): NGX's optimal-settings
    // answer, or 0x0 when there is none (no answer, an output below 64x32, or
    // a creation NGX refused for that pair).
    bool optimal_known = false;
    VkExtent2D optimal_output{};
    RrQuality optimal_quality = RrQuality::off;
    VkExtent2D optimal_render{};
    // NGX's mutex was busy when this frame first asked; until the next
    // beginFrame an uncached query answers 0x0, so the frame renders at O.
    bool optimal_busy = false;
    // The live feature and what it was created for.
    NVSDK_NGX_Handle* feature = nullptr;
    RrFeatureKey feature_key{};
    // The live feature is never used again, but the retired list had no room
    // for it yet: a later beginFrame or evaluate moves it there.
    bool retire_pending = false;
    // The last submitted frame's retire value when this frame began. A frame
    // that is never submitted leaves it unchanged, which rr_begin_frame reads.
    std::uint64_t frame_baseline = 0;
    // This frame recorded NGX work, and created the live feature.
    bool frame_recorded = false;
    bool frame_created = false;
    bool frame_reset = false;
    // The next evaluate resets the history: the last one failed or never ran.
    bool force_reset = false;
    // The evaluate failure last logged; Success after an evaluate succeeds.
    NVSDK_NGX_Result evaluate_failure = NVSDK_NGX_Result_Success;
    // Features no frame recorded from now on uses. They stay here until the
    // frame-retire queue holds them. A frame retires at most two (one at
    // beginFrame, one at evaluate), so the room covers several frames whose
    // hand-over failed.
    std::array<NVSDK_NGX_Handle*, 8> retired{};
    std::size_t retired_count = 0;
};
RrRuntime g_rr;

// Counted by release_feature, on the frame-retire thread or at teardown.
std::atomic<std::uint64_t> g_features_released{0};

std::string ngx_result_text(NVSDK_NGX_Result result) {
    char text[12]{};
    std::snprintf(text, sizeof(text), "0x%08X", static_cast<unsigned>(result));
    return text;
}

// Records a failing NGX result for dlssRr.lastNgxError and engine.log. Any
// thread; never throws.
void note_ngx_failure(const char* call, NVSDK_NGX_Result result) noexcept {
    g_last_ngx_error.store(static_cast<std::uint32_t>(result), std::memory_order_relaxed);
    try {
        renderer::diag::engine_log_line(
            std::string("DLSS_RR_NGX_FAILED call=") + call + " result=" + ngx_result_text(result));
    } catch (...) {
    }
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
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&g_discovery), &module)) {
        return {};
    }
    std::wstring file(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length =
            GetModuleFileNameW(module, file.data(), static_cast<DWORD>(file.size()));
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

// RR §2.1: NGX finds nvngx_dlssd.dll through FeatureInfo's path list: here
// RADSER2_NGX_DLL_DIR, else this DLL's own directory, <game>/renderer in a
// shared build. A development build falls back to the SDK's release
// directory when the DLL is not there; a release build names no SDK path.
std::filesystem::path feature_dll_directory() {
    std::filesystem::path dll_dir = environment_variable(L"RADSER2_NGX_DLL_DIR");
    if (dll_dir.empty()) {
        dll_dir = module_directory();
#if defined(RADSER2_NGX_DEFAULT_DLL_DIR)
        std::error_code error;
        if (dll_dir.empty() || !std::filesystem::is_regular_file(dll_dir / kFeatureDll, error)) {
            dll_dir = std::filesystem::path(L"" RADSER2_NGX_DEFAULT_DLL_DIR);
        }
#endif
    }
    dll_dir.make_preferred();
    return dll_dir;
}

// The feature DLL's directory, resolved once, as the game creates its
// instance. PG §5.2: the data path for NGX's logs and temporary files needs
// write access; it sits next to this DLL. Returns false, with the omission
// recorded, when either is unavailable.
bool resolve_paths_locked() {
    if (g_discovery.resolved) {
        return g_discovery.usable;
    }
    g_discovery.resolved = true;
    std::error_code error;
    const std::filesystem::path dll_dir = feature_dll_directory();
    if (!std::filesystem::is_regular_file(dll_dir / kFeatureDll, error)) {
        g_discovery.omission = RrState::dll_missing;
        return false;
    }
    const std::filesystem::path module_dir = module_directory();
    if (module_dir.empty()) {
        g_discovery.omission = RrState::init_failed;
        return false;
    }
    const std::filesystem::path data_path = module_dir / L"ngx";
    std::filesystem::create_directories(data_path, error);
    if (error) {
        g_discovery.omission = RrState::init_failed;
        return false;
    }
    g_discovery.dll_dir = dll_dir.wstring();
    g_discovery.data_path = data_path.wstring();
    g_discovery.dll_dirs[0] = g_discovery.dll_dir.c_str();
    g_discovery.common.PathListInfo.Path = g_discovery.dll_dirs;
    g_discovery.common.PathListInfo.Length = 1;
    g_discovery.common.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
    g_discovery.usable = true;
    return true;
}

// PG §2.3.1, RR §2.1: the discovery info names the Ray Reconstruction feature
// and the same identity, data path and DLL search path as the Init call.
NVSDK_NGX_FeatureDiscoveryInfo discovery_info_locked() {
    NVSDK_NGX_FeatureDiscoveryInfo info{};
    info.SDKVersion = NVSDK_NGX_Version_API;
    info.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
    info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    info.Identifier.v.ProjectDesc.ProjectId = kProjectId;
    info.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
    info.Identifier.v.ProjectDesc.EngineVersion = kEngineVersion;
    info.ApplicationDataPath = g_discovery.data_path.c_str();
    info.FeatureInfo = &g_discovery.common;
    return info;
}

// NGX owns the returned array; the names are copied before the lock drops.
std::optional<std::vector<std::string>> extension_names(
    const char* call,
    NVSDK_NGX_Result result,
    const VkExtensionProperties* properties,
    std::uint32_t count,
    std::string& logged) {
    if (NVSDK_NGX_FAILED(result) || (count != 0 && properties == nullptr)) {
        note_ngx_failure(call, result);
        return std::nullopt;
    }
    std::vector<std::string> names;
    names.reserve(count);
    logged.clear();
    for (std::uint32_t i = 0; i < count; ++i) {
        const char* name = properties[i].extensionName;
        names.emplace_back(name, strnlen(name, VK_MAX_EXTENSION_NAME_SIZE));
        logged.append(logged.empty() ? "" : ",").append(names.back());
    }
    return names;
}

// PG §5.2.6 and its sample: Ray Reconstruction runs only when NGX reports it
// available, no driver update is needed, and the feature is not denied for
// this application. Called with g_ngx_mutex held.
RrState read_capability_locked(NVSDK_NGX_Parameter* params) {
    int needs_update = 0;
    if (NVSDK_NGX_SUCCEED(NVSDK_NGX_Parameter_GetI(
            params, NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needs_update))
        && needs_update != 0) {
        unsigned int major = 0;
        unsigned int minor = 0;
        if (NVSDK_NGX_SUCCEED(NVSDK_NGX_Parameter_GetUI(
                params, NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMajor, &major))
            && NVSDK_NGX_SUCCEED(NVSDK_NGX_Parameter_GetUI(
                params, NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMinor, &minor))) {
            g_report.min_driver_major = major;
            g_report.min_driver_minor = minor;
        }
        return RrState::driver_too_old;
    }
    int available = 0;
    if (NVSDK_NGX_FAILED(NVSDK_NGX_Parameter_GetI(
            params, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &available))
        || available == 0) {
        return RrState::unsupported_gpu;
    }
    int init_result = 0;
    if (NVSDK_NGX_FAILED(NVSDK_NGX_Parameter_GetI(
            params, NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &init_result))
        || init_result == 0
        || NVSDK_NGX_FAILED(static_cast<NVSDK_NGX_Result>(init_result))) {
        if (init_result != 0) {
            note_ngx_failure("FeatureInitResult", static_cast<NVSDK_NGX_Result>(init_result));
        }
        return RrState::feature_denied;
    }
    return RrState::ready;
}

// PG §5.6, §5.7: the capability map is destroyed, then NGX's instance for
// this device. Every feature was released before.
void shutdown_ngx() noexcept {
    NVSDK_NGX_Result destroyed = NVSDK_NGX_Result_Success;
    NVSDK_NGX_Result shut_down = NVSDK_NGX_Result_Success;
    {
        const std::scoped_lock lock(g_ngx_mutex);
        if (g_rr.params != nullptr) {
            destroyed = NVSDK_NGX_VULKAN_DestroyParameters(g_rr.params);
        }
        shut_down = NVSDK_NGX_VULKAN_Shutdown1(g_rr.device);
    }
    if (NVSDK_NGX_FAILED(destroyed)) {
        note_ngx_failure("DestroyParameters", destroyed);
    }
    if (NVSDK_NGX_FAILED(shut_down)) {
        note_ngx_failure("Shutdown1", shut_down);
    }
    g_rr = {};
}

void log_init(RrState state) noexcept {
    try {
        std::string line = "DLSS_RR_INIT state=" + std::string(state_name(state));
        {
            const std::scoped_lock lock(g_ngx_mutex);
            line += " instanceExtensions=" + g_discovery.instance_extensions
                + " deviceExtensions=" + g_discovery.device_extensions;
        }
        if (g_report.min_driver_major != 0) {
            line += " minDriver=" + std::to_string(g_report.min_driver_major) + "."
                + std::to_string(g_report.min_driver_minor);
        }
        renderer::diag::engine_log_line(line);
    } catch (...) {
    }
}

// RR §3.2: the DLSS quality value of each setting.
NVSDK_NGX_PerfQuality_Value perf_quality_value(RrQuality quality) noexcept {
    switch (quality) {
    case RrQuality::ultra_performance:
        return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
    case RrQuality::performance:
        return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    case RrQuality::balanced:
        return NVSDK_NGX_PerfQuality_Value_Balanced;
    case RrQuality::dlaa:
        return NVSDK_NGX_PerfQuality_Value_DLAA;
    case RrQuality::off:
    case RrQuality::quality:
        break;
    }
    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
}

// PG §5.5: the frame-retire queue's release for a feature, once no command
// buffer that used it is in flight. Any thread; NGX's mutex is held only for
// the call.
void release_feature(void* object) noexcept {
    NVSDK_NGX_Result result = NVSDK_NGX_Result_Success;
    {
        const std::scoped_lock lock(g_ngx_mutex);
        result = NVSDK_NGX_VULKAN_ReleaseFeature(static_cast<NVSDK_NGX_Handle*>(object));
    }
    if (NVSDK_NGX_FAILED(result)) {
        note_ngx_failure("ReleaseFeature", result);
    }
    g_features_released.fetch_add(1, std::memory_order_relaxed);
}

// No frame recorded from now on uses the live feature: it joins the retired
// list. False when the list is full: the feature stays live but unused
// (retire_pending), counted, and the move is retried.
bool retire_feature() noexcept {
    if (g_rr.feature != nullptr) {
        if (g_rr.retired_count == g_rr.retired.size()) {
            g_rr.retire_pending = true;
            ++g_report.retire_deferrals;
            return false;
        }
        g_rr.retired[g_rr.retired_count++] = g_rr.feature;
        g_rr.feature = nullptr;
        g_rr.feature_key = {};
        g_rr.frame_created = false;
    }
    g_rr.retire_pending = false;
    return true;
}

// The live feature cannot serve a frame that needs `key`: it was created for
// another key, or it is marked for retirement.
bool needs_replacement(const RrFeatureKey& key) noexcept {
    return g_rr.feature != nullptr
        && (g_rr.retire_pending || !same_key(g_rr.feature_key, key));
}

// PG §5.5: the retired features go to the frame-retire queue in one batch
// keyed on the last submitted frame. They stay with this module until
// `enqueue` reports that the queue holds the batch. Without memory for the
// batch, or when the queue cannot take it, the hand-over is counted and
// retried at the next beginFrame.
void hand_over_retired(std::uint64_t last_submitted, RrRetireEnqueue enqueue) noexcept {
    if (g_rr.retired_count == 0 || enqueue == nullptr) {
        return;
    }
    frame::FrameRetireBatch batch{};
    batch.retire_signal_value = last_submitted;
    try {
        batch.external_releases.reserve(g_rr.retired_count);
    } catch (...) {
        ++g_report.retire_deferrals;
        return;
    }
    for (std::size_t i = 0; i < g_rr.retired_count; ++i) {
        batch.external_releases.push_back(
            frame::FrameRetireExternalRelease{&release_feature, g_rr.retired[i]});
    }
    if (!enqueue(std::move(batch))) {
        ++g_report.retire_deferrals;
        return;
    }
    g_rr.retired = {};
    g_rr.retired_count = 0;
}

// Caches the render extent for `output` and the applied setting.
VkExtent2D remember_optimal(VkExtent2D output, VkExtent2D render) noexcept {
    g_rr.optimal_known = true;
    g_rr.optimal_output = output;
    g_rr.optimal_quality = g_quality;
    g_rr.optimal_render = render;
    return render;
}

// PG §5.2.8.1, RR §5.5: NGX's render extent for `output` and the applied
// setting, from NGX_DLSSD_GET_OPTIMAL_SETTINGS; 0x0 when NGX has none for
// the setting. Cached per (output, setting). While the frame-retire thread
// holds NGX's mutex the query is skipped, counted, and answers 0x0 until the
// next beginFrame.
VkExtent2D optimal_render_extent(VkExtent2D output) noexcept {
    if (g_rr.optimal_known && same_extent(g_rr.optimal_output, output)
        && g_rr.optimal_quality == g_quality) {
        return g_rr.optimal_render;
    }
    // PG §5.3: NGX creates and evaluates only for targets of at least 64x32.
    if (output.width < 64 || output.height < 32) {
        return remember_optimal(output, VkExtent2D{0, 0});
    }
    if (g_rr.optimal_busy) {
        return VkExtent2D{0, 0};
    }
    unsigned int width = 0;
    unsigned int height = 0;
    // PG §3.2.2: the render sizes an evaluate may use; this module always
    // uses the optimal one. RR §5.5: the sharpness is always ignored.
    unsigned int max_width = 0;
    unsigned int max_height = 0;
    unsigned int min_width = 0;
    unsigned int min_height = 0;
    float sharpness = 0.0f;
    NVSDK_NGX_Result result = NVSDK_NGX_Result_Fail;
    {
        const std::unique_lock lock(g_ngx_mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            g_rr.optimal_busy = true;
            ++g_report.ngx_busy_skips;
            return VkExtent2D{0, 0};
        }
        result = NGX_DLSSD_GET_OPTIMAL_SETTINGS(g_rr.params, output.width, output.height,
            perf_quality_value(g_quality), &width, &height, &max_width, &max_height, &min_width,
            &min_height, &sharpness);
    }
    if (NVSDK_NGX_FAILED(result)) {
        note_ngx_failure("NGX_DLSSD_GET_OPTIMAL_SETTINGS", result);
        width = 0;
        height = 0;
    }
    // Ray Reconstruction upscales or keeps the size, never shrinks.
    if (width > output.width || height > output.height) {
        width = 0;
        height = 0;
    }
    return remember_optimal(output, VkExtent2D{width, height});
}

// PG §5.4.1: one mip level and one array layer, at least `size` large.
bool usable_image(const RrImage& image, VkExtent2D size) noexcept {
    return image.image != VK_NULL_HANDLE && image.view != VK_NULL_HANDLE
        && image.format != VK_FORMAT_UNDEFINED && image.range.levelCount == 1
        && image.range.layerCount == 1 && image.extent.width >= size.width
        && image.extent.height >= size.height;
}

bool usable_inputs(const RrEvaluateInputs& inputs) noexcept {
    const VkExtent2D render = inputs.render_extent;
    return usable_image(inputs.color, render) && usable_image(inputs.diffuse_albedo, render)
        && usable_image(inputs.specular_albedo, render)
        && usable_image(inputs.normal_roughness, render)
        && usable_image(inputs.motion_vectors, render) && usable_image(inputs.depth, render)
        && (inputs.specular_motion_vectors.image != VK_NULL_HANDLE
                ? usable_image(inputs.specular_motion_vectors, render)
                : usable_image(inputs.specular_hit_distance, render))
        && usable_image(inputs.output, inputs.output_extent)
        && same_extent(inputs.output.extent, inputs.output_extent);
}

NVSDK_NGX_Resource_VK ngx_image(const RrImage& image, bool read_write) noexcept {
    return NVSDK_NGX_Create_ImageView_Resource_VK(image.view, image.image, image.range,
        image.format, image.extent.width, image.extent.height, read_write);
}

// RR §3.13: one preset hint per quality mode.
constexpr const char* kPresetHints[] = {
    NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
    NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
    NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
    NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
    NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
    NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality,
};

// RR §5.3: creates a feature for `key`; NGX records its setup into `cmd`.
// Called with g_ngx_mutex held.
NVSDK_NGX_Result create_feature_locked(
    VkCommandBuffer cmd,
    const RrFeatureKey& key,
    NVSDK_NGX_Handle** handle) noexcept {
    NVSDK_NGX_DLSSD_Create_Params create{};
    // RR §5.3: the only denoise mode Ray Reconstruction supports.
    create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
    // RR §3.4.4.2: roughness rides in the normals' w.
    create.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
    // RR §3.4.7: linear view-space depth, not hardware depth.
    create.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_Linear;
    create.InWidth = key.render.width;
    create.InHeight = key.render.height;
    create.InTargetWidth = key.output.width;
    create.InTargetHeight = key.output.height;
    create.InPerfQualityValue = perf_quality_value(key.quality);
    // PG §3.1.2: linear radiance needs HDR mode. PG §3.6.2: motion vectors at
    // render resolution, without jitter.
    create.InFeatureCreateFlags =
        NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
    create.InEnableOutputSubrects = false;
    // RR §3.13: one preset for every mode, the model setting's: NVIDIA's
    // default, which an update may change, or D, E or F, F the newest
    // (nvsdk_ngx_defs_dlssd.h, "Default model RR2"), as RTXPT's sample runs it
    // (SampleUI.h, DLSRRPreset).
    const NVSDK_NGX_RayReconstruction_Hint_Render_Preset preset = g_model == 1
        ? NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D
        : g_model == 2 ? NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E
        : g_model == 3 ? NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F
                       : NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;
    for (const char* hint : kPresetHints) {
        NVSDK_NGX_Parameter_SetUI(g_rr.params, hint, preset);
    }
    // PG §3.14: ReleaseFeature frees the feature's memory instead of caching
    // it for a re-creation.
    NVSDK_NGX_Parameter_SetI(g_rr.params, NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);
    return NGX_VULKAN_CREATE_DLSSD_EXT1(g_rr.device, cmd, 1, 1, handle, g_rr.params, &create);
}

// RR §5.4: records the live feature's evaluation into `cmd`. Called with
// g_ngx_mutex held.
NVSDK_NGX_Result evaluate_feature_locked(
    VkCommandBuffer cmd,
    const RrEvaluateInputs& inputs,
    bool reset) noexcept {
    NVSDK_NGX_Resource_VK color = ngx_image(inputs.color, false);
    NVSDK_NGX_Resource_VK diffuse_albedo = ngx_image(inputs.diffuse_albedo, false);
    NVSDK_NGX_Resource_VK specular_albedo = ngx_image(inputs.specular_albedo, false);
    NVSDK_NGX_Resource_VK normal_roughness = ngx_image(inputs.normal_roughness, false);
    NVSDK_NGX_Resource_VK motion_vectors = ngx_image(inputs.motion_vectors, false);
    NVSDK_NGX_Resource_VK depth = ngx_image(inputs.depth, false);
    NVSDK_NGX_Resource_VK specular_hit_distance = ngx_image(inputs.specular_hit_distance, false);
    NVSDK_NGX_Resource_VK specular_motion_vectors = ngx_image(inputs.specular_motion_vectors, false);
    NVSDK_NGX_Resource_VK transparency = ngx_image(inputs.transparency_layer, false);
    NVSDK_NGX_Resource_VK transparency_motion = ngx_image(inputs.transparency_motion, false);
    NVSDK_NGX_Resource_VK responsivity = ngx_image(inputs.responsivity, false);
    // PG §5.4.1: ReadWrite marks the storage image NGX writes.
    NVSDK_NGX_Resource_VK output = ngx_image(inputs.output, true);
    // NGX takes the matrices through non-const pointers.
    std::array<float, 16> world_to_view = inputs.world_to_view;
    std::array<float, 16> view_to_clip = inputs.view_to_clip;

    // Every subrect base stays (0,0): the inputs are read from (0,0) to R and
    // the whole output is written.
    NVSDK_NGX_VK_DLSSD_Eval_Params eval{};
    eval.pInColor = &color;
    eval.pInDiffuseAlbedo = &diffuse_albedo;
    eval.pInSpecularAlbedo = &specular_albedo;
    eval.pInNormals = &normal_roughness;
    eval.pInMotionVectors = &motion_vectors;
    eval.pInDepth = &depth;
    eval.pInOutput = &output;
    eval.InJitterOffsetX = inputs.jitter_x;
    eval.InJitterOffsetY = inputs.jitter_y;
    eval.InRenderSubrectDimensions =
        NVSDK_NGX_Dimensions{inputs.render_extent.width, inputs.render_extent.height};
    eval.InReset = reset ? 1 : 0;
    // PG §3.6.3: the motion vectors are in render pixels already.
    eval.InMVScaleX = 1.0f;
    eval.InMVScaleY = 1.0f;
    // RR §3.7: Ray Reconstruction takes no exposure.
    eval.InPreExposure = 1.0f;
    eval.InExposureScale = 1.0f;
    eval.InFrameTimeDeltaInMsec = inputs.frame_time_delta_ms;
    // RR §3.4.8, §3.4.9: the reflections' own motion where it is given;
    // without it NGX derives that motion from the hit distance and the two
    // matrices.
    if (inputs.specular_motion_vectors.image != VK_NULL_HANDLE) {
        eval.pInMotionVectorsReflections = &specular_motion_vectors;
    } else {
        eval.pInSpecularHitDistance = &specular_hit_distance;
    }
    // RR §3.4.10: the particle sheets, premultiplied RGB with their alpha,
    // upscaled and laid over the output without denoising, and where they
    // show their own motion, which RR follows them by.
    if (inputs.transparency_layer.image != VK_NULL_HANDLE) {
        eval.pInTransparencyLayer = &transparency;
        if (inputs.transparency_motion.image != VK_NULL_HANDLE) {
            eval.pInTransparencyLayerMvecs = &transparency_motion;
        }
    }
    // RR §3.4.14: preset F's responsivity hint, while the integrator gives one.
    if (inputs.responsivity.image != VK_NULL_HANDLE) {
        eval.pInResponsivityMask = &responsivity;
    }
    eval.pInWorldToViewMatrix = world_to_view.data();
    eval.pInViewToClipMatrix = view_to_clip.data();
    return NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, g_rr.feature, g_rr.params, &eval);
}

#endif

}  // namespace

bool rr_request_quality(std::int32_t quality) noexcept {
    if (quality < static_cast<std::int32_t>(RrQuality::off)
        || quality > static_cast<std::int32_t>(RrQuality::dlaa)) {
        g_invalid_quality_requests.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_requested_quality.store(static_cast<RrQuality>(quality), std::memory_order_relaxed);
    return true;
}

bool rr_request_model(const std::uint32_t model) noexcept {
    if (model > 3) {
        return false;
    }
    g_requested_model.store(model, std::memory_order_relaxed);
    return true;
}

std::uint64_t dll_version(const std::wstring& dll) noexcept {
    try {
        DWORD ignored = 0;
        const DWORD size = GetFileVersionInfoSizeW(dll.c_str(), &ignored);
        if (size == 0) {
            return 0;
        }
        std::vector<std::byte> block(size);
        VS_FIXEDFILEINFO* info = nullptr;
        UINT info_size = 0;
        if (!GetFileVersionInfoW(dll.c_str(), 0, size, block.data())
            || !VerQueryValueW(block.data(), L"\\", reinterpret_cast<void**>(&info), &info_size)
            || info == nullptr || info_size < sizeof(VS_FIXEDFILEINFO) || info->dwSignature != VS_FFI_SIGNATURE) {
            return 0;
        }
        return std::uint64_t{info->dwFileVersionMS} << 32 | info->dwFileVersionLS;
    } catch (...) {
        return 0;
    }
}

#if defined(RADSER2_DLSS_SDK)

bool rr_takes_responsivity() noexcept {
    return g_model == 3 && !openrr::serving();
}

std::optional<std::vector<std::string>> rr_instance_extensions() {
    const std::scoped_lock lock(g_ngx_mutex);
    if (!resolve_paths_locked()) {
        return std::nullopt;
    }
    const NVSDK_NGX_FeatureDiscoveryInfo info = discovery_info_locked();
    std::uint32_t count = 0;
    VkExtensionProperties* properties = nullptr;
    const NVSDK_NGX_Result result =
        NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&info, &count, &properties);
    return extension_names("GetFeatureInstanceExtensionRequirements", result, properties, count,
        g_discovery.instance_extensions);
}

bool rr_feature_dll_missing() noexcept {
    try {
        std::error_code error;
        return !std::filesystem::is_regular_file(feature_dll_directory() / kFeatureDll, error);
    } catch (...) {
        return false;
    }
}

std::wstring rr_feature_dll_path() noexcept {
    try {
        return (feature_dll_directory() / kFeatureDll).wstring();
    } catch (...) {
        return {};
    }
}

bool rr_feature_dll_outdated() noexcept {
    try {
        const std::filesystem::path module_dir = module_directory();
        if (module_dir.empty()) {
            return false;
        }
        std::error_code error;
        const std::filesystem::path beside = module_dir / kFeatureDll;
        if (!std::filesystem::is_regular_file(beside, error)
            || !std::filesystem::equivalent(feature_dll_directory() / kFeatureDll, beside, error)) {
            return false;
        }
        return dll_version(beside.wstring()) < kRrRelease;
    } catch (...) {
        return false;
    }
}

std::optional<std::vector<std::string>> rr_device_extensions(
    VkInstance instance,
    VkPhysicalDevice physical_device) {
    const std::scoped_lock lock(g_ngx_mutex);
    if (instance == VK_NULL_HANDLE || physical_device == VK_NULL_HANDLE
        || !resolve_paths_locked()) {
        return std::nullopt;
    }
    const NVSDK_NGX_FeatureDiscoveryInfo info = discovery_info_locked();
    std::uint32_t count = 0;
    VkExtensionProperties* properties = nullptr;
    const NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
        instance, physical_device, &info, &count, &properties);
    return extension_names("GetFeatureDeviceExtensionRequirements", result, properties, count,
        g_discovery.device_extensions);
}

void rr_init(
    VkInstance instance,
    const std::uint32_t instance_api_version,
    VkPhysicalDevice physical_device,
    VkDevice device,
    bool extensions_enabled) noexcept {
    if (g_rr.initialized) {
        return;
    }
    openrr::init(instance, instance_api_version, physical_device, device);
    if (openrr::serving()) {
        return;
    }
    RrState omission = RrState::not_initialized;
    NVSDK_NGX_Result result = NVSDK_NGX_Result_Fail;
    {
        const std::scoped_lock lock(g_ngx_mutex);
        if (g_discovery.resolved && !g_discovery.usable) {
            omission = g_discovery.omission;
        } else if (!extensions_enabled || !g_discovery.usable) {
            omission = RrState::extensions_unavailable;
        } else {
            // PG §5.2: Vulkan initialization with a project id, the loader's
            // proc-address functions and the discovery's FeatureInfo.
            result = NVSDK_NGX_VULKAN_Init_with_ProjectID(
                kProjectId,
                NVSDK_NGX_ENGINE_TYPE_CUSTOM,
                kEngineVersion,
                g_discovery.data_path.c_str(),
                instance,
                physical_device,
                device,
                &vkGetInstanceProcAddr,
                &vkGetDeviceProcAddr,
                &g_discovery.common,
                NVSDK_NGX_Version_API);
        }
    }
    if (omission != RrState::not_initialized) {
        g_state.store(omission, std::memory_order_relaxed);
        log_init(omission);
        return;
    }
    if (NVSDK_NGX_FAILED(result)) {
        note_ngx_failure("Init_with_ProjectID", result);
        const RrState state = result == NVSDK_NGX_Result_FAIL_OutOfDate ? RrState::driver_too_old
            : result == NVSDK_NGX_Result_FAIL_FeatureNotSupported      ? RrState::unsupported_gpu
                                                                       : RrState::init_failed;
        g_state.store(state, std::memory_order_relaxed);
        log_init(state);
        return;
    }
    g_rr.initialized = true;
    g_rr.device = device;

    // PG §5.2.6: OutOfDate here means a driver older than the one Ray
    // Reconstruction needs (RR §2), so there is no GetParameters fallback.
    RrState state = RrState::init_failed;
    {
        const std::scoped_lock lock(g_ngx_mutex);
        result = NVSDK_NGX_VULKAN_GetCapabilityParameters(&g_rr.params);
        if (NVSDK_NGX_SUCCEED(result) && g_rr.params != nullptr) {
            state = read_capability_locked(g_rr.params);
        }
    }
    if (NVSDK_NGX_FAILED(result)) {
        note_ngx_failure("GetCapabilityParameters", result);
        g_rr.params = nullptr;
        if (result == NVSDK_NGX_Result_FAIL_OutOfDate) {
            state = RrState::driver_too_old;
        }
    }
    log_init(state);
    g_state.store(state, std::memory_order_relaxed);
    if (state != RrState::ready) {
        shutdown_ngx();
    }
}

bool rr_initialized() noexcept { return g_rr.initialized; }

void rr_shutdown() noexcept {
    openrr::shutdown();
    if (!g_rr.initialized) {
        return;
    }
    // PG §5.5: the queues are idle, so no command buffer uses a feature.
    if (g_rr.feature != nullptr) {
        release_feature(g_rr.feature);
    }
    for (std::size_t i = 0; i < g_rr.retired_count; ++i) {
        release_feature(g_rr.retired[i]);
    }
    shutdown_ngx();
    g_state.store(RrState::not_initialized, std::memory_order_relaxed);
}

void rr_abandon() noexcept {
    openrr::abandon();
    if (!g_rr.initialized) {
        return;
    }
    g_rr = {};
    g_state.store(RrState::not_initialized, std::memory_order_relaxed);
}

void rr_begin_frame(std::uint64_t last_submitted, RrRetireEnqueue enqueue) noexcept {
    const bool quality_changed = apply_requested_quality();
    if (openrr::serving()) {
        openrr::begin_frame(last_submitted, enqueue, quality_changed, static_cast<std::int32_t>(g_quality));
        return;
    }
    if (!g_rr.initialized) {
        return;
    }
    // Only the frame that began at the baseline can have been submitted
    // since; an unchanged value means it was dropped and its commands never
    // ran.
    if (g_rr.frame_recorded && last_submitted == g_rr.frame_baseline) {
        if (g_rr.frame_created) {
            g_rr.retire_pending = true;
        }
        g_rr.force_reset = true;
    }
    // A new setting needs a new feature, and Off needs none. NGX is asked for
    // the render size again, even when the setting returns to one whose
    // creation NGX refused.
    if (quality_changed) {
        g_rr.retire_pending = true;
        g_rr.optimal_known = false;
    }
    if (g_rr.retire_pending) {
        (void)retire_feature();
    }
    g_rr.frame_recorded = false;
    g_rr.frame_created = false;
    g_rr.frame_reset = false;
    g_rr.frame_baseline = last_submitted;
    g_rr.optimal_busy = false;
    hand_over_retired(last_submitted, enqueue);
}

bool rr_active(VkExtent2D output_extent) noexcept {
    if (openrr::serving()) {
        return openrr::active(output_extent, static_cast<std::int32_t>(g_quality));
    }
    if (!g_rr.initialized || g_quality == RrQuality::off) {
        return false;
    }
    const VkExtent2D render = optimal_render_extent(output_extent);
    if (render.width == 0 || render.height == 0) {
        return false;
    }
    // While the retired list is full (its hand-over failed, counted as
    // retireDeferrals), a feature that cannot serve this frame stays live:
    // the frame renders at O and evaluates nothing until a beginFrame hands
    // the list over and the feature can retire.
    return !needs_replacement(RrFeatureKey{render, output_extent, g_quality})
        || g_rr.retired_count < g_rr.retired.size();
}

VkExtent2D rr_render_extent(VkExtent2D output_extent) noexcept {
    if (openrr::serving()) {
        return openrr::render_extent(output_extent, static_cast<std::int32_t>(g_quality));
    }
    return rr_active(output_extent) ? optimal_render_extent(output_extent) : output_extent;
}

bool rr_evaluate(VkCommandBuffer cmd, const RrEvaluateInputs& inputs) noexcept {
    if (openrr::serving()) {
        return openrr::evaluate(cmd, inputs, static_cast<std::int32_t>(g_quality));
    }
    const auto fail = [] {
        ++g_report.evaluate_failures;
        g_rr.force_reset = true;
        return false;
    };
    if (cmd == VK_NULL_HANDLE || !rr_active(inputs.output_extent)
        || !same_extent(inputs.render_extent, optimal_render_extent(inputs.output_extent))
        || !usable_inputs(inputs)) {
        return fail();
    }
    // rr_active(O) left room in the retired list for a feature that cannot
    // serve this frame.
    const RrFeatureKey key{inputs.render_extent, inputs.output_extent, g_quality};
    if (needs_replacement(key) && !retire_feature()) {
        return fail();
    }
    // PG §5.2.4 serializes NGX, but the frame never waits for the
    // frame-retire thread's ReleaseFeature: while it holds the mutex, this
    // evaluate is skipped and counted.
    std::unique_lock ngx_lock(g_ngx_mutex, std::try_to_lock);
    if (!ngx_lock.owns_lock()) {
        ++g_report.ngx_busy_skips;
        return fail();
    }
    if (g_rr.feature == nullptr) {
        NVSDK_NGX_Handle* handle = nullptr;
        const NVSDK_NGX_Result created = create_feature_locked(cmd, key, &handle);
        g_rr.frame_recorded = true;
        if (NVSDK_NGX_FAILED(created) || handle == nullptr) {
            ngx_lock.unlock();
            note_ngx_failure(
                "CreateFeature1", NVSDK_NGX_FAILED(created) ? created : NVSDK_NGX_Result_Fail);
            // GOAL.md G4 step 6: without Ray Reconstruction R equals O. The
            // cached render size for this output size and setting becomes
            // none, so later frames render at O until either changes and NGX
            // is asked, and creation tried, again.
            (void)remember_optimal(key.output, VkExtent2D{0, 0});
            return fail();
        }
        g_rr.feature = handle;
        g_rr.feature_key = key;
        g_rr.frame_created = true;
        ++g_report.features_created;
    }
    g_rr.frame_recorded = true;
    g_rr.frame_reset = inputs.reset || g_rr.force_reset;
    const NVSDK_NGX_Result evaluated = evaluate_feature_locked(cmd, inputs, g_rr.frame_reset);
    ngx_lock.unlock();
    if (NVSDK_NGX_FAILED(evaluated)) {
        if (evaluated != g_rr.evaluate_failure) {
            note_ngx_failure("EvaluateFeature", evaluated);
            g_rr.evaluate_failure = evaluated;
        }
        return fail();
    }
    g_rr.evaluate_failure = NVSDK_NGX_Result_Success;
    g_rr.force_reset = false;
    ++g_report.evaluations;
    return true;
}

bool rr_wants_feature(VkExtent2D output_extent) noexcept {
    if (openrr::serving() || !g_rr.initialized) {
        return false;
    }
    const RrQuality requested = g_requested_quality.load(std::memory_order_relaxed);
    if (requested == RrQuality::off) {
        return false;
    }
    if (requested != g_quality || g_requested_model.load(std::memory_order_relaxed) != g_model) {
        return true;
    }
    if (!rr_active(output_extent)) {
        return false;
    }
    return g_rr.feature == nullptr || needs_replacement(
        RrFeatureKey{optimal_render_extent(output_extent), output_extent, g_quality});
}

bool rr_prepare(VkCommandBuffer cmd, VkExtent2D output_extent) noexcept {
    if (cmd == VK_NULL_HANDLE || !rr_wants_feature(output_extent)) {
        return false;
    }
    // A setting asked for since the last frame applies here as at a frame's
    // begin (rr_begin_frame), which then finds nothing changed.
    if (apply_requested_quality()) {
        g_rr.retire_pending = true;
        g_rr.optimal_known = false;
    }
    if (!rr_active(output_extent)) {
        return false;
    }
    const RrFeatureKey key{optimal_render_extent(output_extent), output_extent, g_quality};
    if ((g_rr.retire_pending || needs_replacement(key)) && !retire_feature()) {
        return false;
    }
    if (g_rr.feature != nullptr) {
        return false;
    }
    std::unique_lock ngx_lock(g_ngx_mutex, std::try_to_lock);
    if (!ngx_lock.owns_lock()) {
        ++g_report.ngx_busy_skips;
        return false;
    }
    NVSDK_NGX_Handle* handle = nullptr;
    const NVSDK_NGX_Result created = create_feature_locked(cmd, key, &handle);
    if (NVSDK_NGX_FAILED(created) || handle == nullptr) {
        ngx_lock.unlock();
        note_ngx_failure("CreateFeature1", NVSDK_NGX_FAILED(created) ? created : NVSDK_NGX_Result_Fail);
        (void)remember_optimal(key.output, VkExtent2D{0, 0});
        return false;
    }
    // Not a frame's: the caller waits for the creation, so rr_begin_frame
    // never takes it for a dropped frame's.
    g_rr.feature = handle;
    g_rr.feature_key = key;
    ++g_report.features_created;
    return true;
}

RrFrameFacts rr_frame_facts() noexcept {
    if (openrr::serving()) {
        return openrr::frame_facts();
    }
    return RrFrameFacts{g_rr.frame_created, g_rr.frame_reset};
}

diag::DlssRrCounters rr_counters() noexcept {
    diag::DlssRrCounters counters{};
    if (openrr::serving()) {
        openrr::fill_counters(counters);
        counters.quality = quality_name(g_quality);
        counters.invalid_quality_requests = g_invalid_quality_requests.load(std::memory_order_relaxed);
        return counters;
    }
    counters.state = state_name(g_state.load(std::memory_order_relaxed));
    counters.quality = quality_name(g_quality);
    counters.min_driver_major = g_report.min_driver_major;
    counters.min_driver_minor = g_report.min_driver_minor;
    counters.last_ngx_error = g_last_ngx_error.load(std::memory_order_relaxed);
    if (g_rr.feature != nullptr && !g_rr.retire_pending) {
        counters.render_width = g_rr.feature_key.render.width;
        counters.render_height = g_rr.feature_key.render.height;
        counters.output_width = g_rr.feature_key.output.width;
        counters.output_height = g_rr.feature_key.output.height;
    }
    counters.features_created = g_report.features_created;
    counters.features_released = g_features_released.load(std::memory_order_relaxed);
    counters.evaluations = g_report.evaluations;
    counters.evaluate_failures = g_report.evaluate_failures;
    counters.invalid_quality_requests = g_invalid_quality_requests.load(std::memory_order_relaxed);
    counters.retire_deferrals = g_report.retire_deferrals;
    counters.ngx_busy_skips = g_report.ngx_busy_skips;
    return counters;
}

#else

// sdk-absent-at-build: cmake/dlss.cmake found no SDK, so Ray Reconstruction
// is omitted and the shared device keeps its baseline extensions.
std::optional<std::vector<std::string>> rr_instance_extensions() {
    return std::nullopt;
}

std::optional<std::vector<std::string>> rr_device_extensions(VkInstance, VkPhysicalDevice) {
    return std::nullopt;
}

bool rr_feature_dll_missing() noexcept {
    return false;
}

std::wstring rr_feature_dll_path() noexcept {
    return {};
}

bool rr_takes_responsivity() noexcept {
    return false;
}

bool rr_feature_dll_outdated() noexcept {
    return false;
}

void rr_init(VkInstance, std::uint32_t, VkPhysicalDevice, VkDevice, bool) noexcept {
    renderer::diag::engine_log_line("DLSS_RR_INIT state=sdk-absent-at-build");
}

bool rr_initialized() noexcept { return false; }
void rr_shutdown() noexcept {}

bool rr_wants_feature(VkExtent2D) noexcept {
    return false;
}

bool rr_prepare(VkCommandBuffer, VkExtent2D) noexcept {
    return false;
}

void rr_abandon() noexcept {}

void rr_begin_frame(std::uint64_t, RrRetireEnqueue) noexcept {
    (void)apply_requested_quality();
}

bool rr_active(VkExtent2D) noexcept {
    return false;
}

VkExtent2D rr_render_extent(VkExtent2D output_extent) noexcept {
    return output_extent;
}

bool rr_evaluate(VkCommandBuffer, const RrEvaluateInputs&) noexcept {
    ++g_report.evaluate_failures;
    return false;
}

RrFrameFacts rr_frame_facts() noexcept {
    return {};
}

diag::DlssRrCounters rr_counters() noexcept {
    diag::DlssRrCounters counters{};
    counters.state = state_name(RrState::sdk_absent_at_build);
    counters.quality = quality_name(g_quality);
    counters.evaluate_failures = g_report.evaluate_failures;
    counters.invalid_quality_requests = g_invalid_quality_requests.load(std::memory_order_relaxed);
    return counters;
}

#endif

}  // namespace renderer::ngx
