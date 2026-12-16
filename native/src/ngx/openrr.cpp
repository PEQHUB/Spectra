#include "ngx/openrr.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <mutex>
#include <string_view>
#include <system_error>
#include <vector>

#include "diag/engine_log.h"
#include "openrr/opennr_rr_api.h"

namespace renderer::ngx::openrr {
namespace {

constexpr std::uint32_t kNvidiaVendorId = 0x10DE;
constexpr const wchar_t* kRuntimeDll = L"OpenNrRrRuntime.dll";
// API OnrRrCreateInfo.data_dir: the folder holding the kernels (shaders\),
// beside the runtime DLL as the release lays it out.
constexpr const wchar_t* kDataDir = L"opennr-rr";
// NVIDIA's 310.9.1 release of nvngx_dlssd.dll (github.com/NVIDIA/DLSS,
// lib/Windows_x86_64/rel), the one build whose weight layout OpenRR 0.1.2
// holds; known by its version and size, as renderer.client.setup.RuntimeFiles
// knows its download by its hash. OpenRR's own check, run offline (11-06),
// takes that file and refuses the development build of the same version,
// 93,504,624 bytes, which Streamline's SDK ships. The 310.9.16 release NGX
// runs elsewhere (kRrRelease) has the same size.
constexpr const wchar_t* kWeightsDll = L"nvngx_dlssd.dll";
constexpr std::uintmax_t kWeightsDllBytes = 48'343'664;
constexpr std::uint64_t kWeightsDllRelease = dll_release(310, 9, 1);

std::atomic<bool> g_probed{false};
std::atomic<std::uint32_t> g_probed_vendor{0};

void log_line(const std::string& line) noexcept {
    try {
        renderer::diag::engine_log_line(line);
    } catch (...) {
    }
}

std::string extent_text(VkExtent2D extent) {
    return std::to_string(extent.width) + "x" + std::to_string(extent.height);
}

bool same_extent(VkExtent2D a, VkExtent2D b) noexcept {
    return a.width == b.width && a.height == b.height;
}

// The directory this renderer DLL was loaded from, <game>/renderer, where
// the mod installs OpenRR; empty when unknown.
std::filesystem::path module_directory() {
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&g_probed), &module)) {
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

std::string narrow(const std::wstring& text) {
    std::string out;
    for (const wchar_t c : text) {
        out.push_back(c < 0x80 ? static_cast<char>(c) : '?');
    }
    return out;
}

// The loaded runtime. Written once, under `mutex`, before any context
// exists; the frame-retire thread reads `api` for Destroy afterwards.
struct Runtime {
    std::mutex mutex;
    bool tried = false;
    bool loaded = false;
    OnrRrApi5 api{};
    // API PrepareVkDevice's create info and setup, until FinishVkDevice.
    VkDeviceCreateInfo out{};
    void* setup = nullptr;
    bool pending = false;
    // The device FinishVkDevice gave OpenRR its queue on.
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    std::uint32_t queue_index = 0;
};
Runtime g_runtime;

OnrRrApi& api() noexcept {
    return g_runtime.api.v4.v3.v2.v1;
}

// API GetLastError: this thread's last failure, for the log.
std::string last_error() {
    std::array<char, 512> buffer{};
    if (g_runtime.loaded && api().GetLastError != nullptr) {
        (void)api().GetLastError(buffer.data(), static_cast<std::uint32_t>(buffer.size()));
    }
    buffer.back() = '\0';
    return buffer.data();
}

// Loads OpenNrRrRuntime.dll from beside this DLL, once. Its C++ runtime DLLs
// resolve as Java's do: the JDK's bin, the application directory, ships
// them. Called with g_runtime.mutex held.
bool load_locked() {
    if (g_runtime.tried) {
        return g_runtime.loaded;
    }
    g_runtime.tried = true;
    const std::filesystem::path path = module_directory() / kRuntimeDll;
    HMODULE module = LoadLibraryExW(path.c_str(), nullptr, 0);
    if (module == nullptr) {
        log_line("OPENRR_LOAD state=absent error=" + std::to_string(GetLastError()) + " path=" + narrow(path.wstring()));
        return false;
    }
    const auto get_api = reinterpret_cast<PFN_OnrRrGetApi>(
        reinterpret_cast<void*>(GetProcAddress(module, "OnrRrGetApi")));
    OnrRrApi5 table{};
    if (get_api == nullptr || get_api(ONR_RR_ABI_VERSION_5, &table.v4.v3.v2.v1) != ONR_RR_OK
        || table.PrepareVkDevice == nullptr || table.FinishVkDevice == nullptr || table.RecordVk == nullptr
        || table.v4.v3.v2.v1.Create == nullptr || table.v4.v3.v2.v1.Destroy == nullptr
        || table.v4.v3.v2.v1.GetInfo == nullptr) {
        log_line("OPENRR_LOAD state=no-abi-5 path=" + narrow(path.wstring()));
        FreeLibrary(module);
        return false;
    }
    g_runtime.api = table;
    g_runtime.loaded = true;
    log_line("OPENRR_LOAD state=loaded path=" + narrow(path.wstring()));
    return true;
}

bool read_forced() noexcept {
    std::array<wchar_t, 16> value{};
    const DWORD length = GetEnvironmentVariableW(L"RADSER2_RR", value.data(), static_cast<DWORD>(value.size()));
    return length > 0 && length < value.size() && _wcsicmp(value.data(), L"openrr") == 0;
}

// The nominal scale of each "DLSS Ray Reconstruction" setting on each axis,
// as the menu names them (SpectraSettings.RAY_RECONSTRUCTION): NGX's own
// optimal-settings answer is not there to ask. Off has none.
constexpr std::array<double, 6> kScale{0.0, 1.0 / 3.0, 0.5, 0.58, 2.0 / 3.0, 1.0};

VkExtent2D scaled(VkExtent2D output, std::int32_t quality) noexcept {
    const double scale = kScale[static_cast<std::size_t>(std::clamp(quality, 0, 5))];
    const auto axis = [scale](std::uint32_t size) {
        return std::max<std::uint32_t>(1, static_cast<std::uint32_t>(std::lround(size * scale)));
    };
    return VkExtent2D{axis(output.width), axis(output.height)};
}

// Render-thread state, guarded by the renderer mutex.
struct Frames {
    VkInstance instance = VK_NULL_HANDLE;
    std::uint32_t instance_api_version = 0;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    std::uint32_t queue_index = 0;
    // The live context, made for one output extent; API Create builds its
    // network on a thread of its own, and until then (or after a failure)
    // its frames are the colour scaled bilinearly.
    void* context = nullptr;
    VkExtent2D context_output{};
    std::chrono::steady_clock::time_point context_created{};
    std::uint32_t context_state = ONR_RR_STATE_BUILDING;
    // The context's ready or failed state was logged: GetInfo is not asked
    // again.
    bool context_settled = false;
    // The live context serves no frame from now on, but the retired list had
    // no room for it yet.
    bool retire_pending = false;
    // An output extent OpenRR could not serve: Ray Reconstruction stays off
    // for it, so the frame renders at O, until the output changes.
    VkExtent2D refused_output{};
    VkExtent2D last_render{};
    // Contexts no frame recorded from now on uses, until the frame-retire
    // queue holds them (API: Destroy once no command buffer that recorded
    // them is pending).
    std::array<void*, 4> retired{};
    std::size_t retired_count = 0;
    std::uint64_t frame_baseline = 0;
    bool frame_recorded = false;
    bool frame_created = false;
    bool frame_reset = false;
    bool force_reset = false;
    std::int32_t record_failure = ONR_RR_OK;
    std::uint64_t contexts_created = 0;
    std::uint64_t evaluations = 0;
    std::uint64_t evaluate_failures = 0;
    std::uint64_t retire_deferrals = 0;
};
Frames g_frames;
std::atomic<bool> g_serving{false};
std::atomic<std::uint64_t> g_contexts_released{0};

// The frame-retire queue's release for a context. Any thread.
void destroy_context(void* context) noexcept {
    (void)api().Destroy(context);
    g_contexts_released.fetch_add(1, std::memory_order_relaxed);
}

// No frame recorded from now on uses the live context. False when the
// retired list is full: the context stays live but unused, and the move is
// retried.
bool retire_context() noexcept {
    if (g_frames.context != nullptr) {
        if (g_frames.retired_count == g_frames.retired.size()) {
            g_frames.retire_pending = true;
            ++g_frames.retire_deferrals;
            return false;
        }
        g_frames.retired[g_frames.retired_count++] = g_frames.context;
        g_frames.context = nullptr;
        g_frames.context_output = {};
    }
    g_frames.retire_pending = false;
    return true;
}

void hand_over_retired(std::uint64_t last_submitted, RrRetireEnqueue enqueue) noexcept {
    if (g_frames.retired_count == 0 || enqueue == nullptr) {
        return;
    }
    frame::FrameRetireBatch batch{};
    batch.retire_signal_value = last_submitted;
    try {
        batch.external_releases.reserve(g_frames.retired_count);
    } catch (...) {
        ++g_frames.retire_deferrals;
        return;
    }
    for (std::size_t i = 0; i < g_frames.retired_count; ++i) {
        batch.external_releases.push_back(frame::FrameRetireExternalRelease{&destroy_context, g_frames.retired[i]});
    }
    if (!enqueue(std::move(batch))) {
        ++g_frames.retire_deferrals;
        return;
    }
    g_frames.retired = {};
    g_frames.retired_count = 0;
}

// API Create for output extent `output`, rendering at most at `output` (the
// DLAA setting), with the weights from the nvngx_dlssd.dll NGX would load
// and the kernels and their cache beside OpenRR.
bool create_context(VkExtent2D output) noexcept {
    try {
        const std::filesystem::path data = module_directory() / kDataDir;
        const std::filesystem::path cache = data / L"cache";
        std::error_code error;
        std::filesystem::create_directories(cache, error);
        const std::wstring weights = rr_feature_dll_path();
        const std::wstring data_dir = data.wstring();
        const std::wstring cache_dir = cache.wstring();
        OnrRrVkDevice device{};
        device.size = sizeof(OnrRrVkDevice);
        device.api_version = g_frames.instance_api_version;
        device.instance = g_frames.instance;
        device.physical_device = g_frames.physical_device;
        device.device = g_frames.device;
        device.queue_family = g_frames.queue_family;
        device.queue_index = g_frames.queue_index;
        OnrRrCreateInfo info{};
        info.size = sizeof(OnrRrCreateInfo);
        info.mode = ONR_RR_MODE_FAST;
        info.max_render_width = output.width;
        info.max_render_height = output.height;
        info.output_width = output.width;
        info.output_height = output.height;
        info.dlssd_path = weights.c_str();
        info.cache_dir = cache_dir.c_str();
        info.data_dir = data_dir.c_str();
        info.vk_device = &device;
        void* context = nullptr;
        const std::int32_t result = api().Create(&info, &context);
        if (result != ONR_RR_OK || context == nullptr) {
            log_line("OPENRR_CONTEXT state=refused output=" + extent_text(output) + " result="
                + std::to_string(result) + " reason=" + last_error());
            return false;
        }
        g_frames.context = context;
        g_frames.context_output = output;
        g_frames.context_created = std::chrono::steady_clock::now();
        g_frames.context_state = ONR_RR_STATE_BUILDING;
        g_frames.context_settled = false;
        ++g_frames.contexts_created;
        log_line("OPENRR_CONTEXT state=building output=" + extent_text(output) + " weights=" + narrow(weights));
        return true;
    } catch (...) {
        return false;
    }
}

// API GetInfo, until the live context's network is ready or has failed; a
// failed one retires and leaves its output extent to the raw frame.
void poll_context() noexcept {
    if (g_frames.context == nullptr || g_frames.context_settled) {
        return;
    }
    OnrRrInfo info{};
    info.size = sizeof(OnrRrInfo);
    if (api().GetInfo(g_frames.context, &info) != ONR_RR_OK) {
        return;
    }
    info.message[sizeof info.message - 1] = '\0';
    g_frames.context_state = info.state;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - g_frames.context_created).count();
    if (info.state == ONR_RR_STATE_READY) {
        g_frames.context_settled = true;
        log_line("OPENRR_STATE state=ready ms=" + std::to_string(ms) + " output=" + extent_text(g_frames.context_output));
    } else if (info.state == ONR_RR_STATE_FAILED) {
        g_frames.context_settled = true;
        log_line("OPENRR_STATE state=failed ms=" + std::to_string(ms) + " message=" + info.message);
        g_frames.refused_output = g_frames.context_output;
        (void)retire_context();
    }
}

bool usable(const RrImage& image, VkExtent2D size) noexcept {
    return image.image != VK_NULL_HANDLE && image.view != VK_NULL_HANDLE && image.format != VK_FORMAT_UNDEFINED
        && image.range.levelCount == 1 && image.range.layerCount == 1 && image.extent.width >= size.width
        && image.extent.height >= size.height;
}

// API OnrRrVkImage: the NGX resource's image and view, which OpenRR reads
// through when its usage holds SAMPLED and copies from otherwise.
OnrRrVkImage vk_image(const RrImage& image) noexcept {
    OnrRrVkImage wrapped{};
    wrapped.image = reinterpret_cast<std::uint64_t>(image.image);
    wrapped.view = reinterpret_cast<std::uint64_t>(image.view);
    wrapped.format = static_cast<std::uint32_t>(image.format);
    wrapped.width = image.extent.width;
    wrapped.height = image.extent.height;
    wrapped.mip = image.range.baseMipLevel;
    wrapped.layer = image.range.baseArrayLayer;
    wrapped.usage = image.usage;
    return wrapped;
}

// A texture of the frame in `layout`, or an absent one.
OnrRrTexture texture(const RrImage& image, OnrRrVkImage& storage, VkImageLayout layout) noexcept {
    if (image.image == VK_NULL_HANDLE) {
        return OnrRrTexture{};
    }
    storage = vk_image(image);
    return OnrRrTexture{&storage, static_cast<std::uint32_t>(layout), 0, 0};
}

}  // namespace

bool forced() noexcept {
    static const bool value = read_forced();
    return value;
}

bool serves_vendor(const std::uint32_t vendor_id) noexcept {
#if defined(RADSER2_DLSS_SDK) && !defined(SPECTRA_PLAYER_BUILD)
    return vendor_id != kNvidiaVendorId || forced();
#else
    (void)vendor_id;
    return false;
#endif
}

std::string device_unsupported(VkPhysicalDevice physical_device) {
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, extensions.data());
    extensions.resize(count);
    const auto has = [&extensions](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(),
            [name](const VkExtensionProperties& extension) { return std::strcmp(extension.extensionName, name) == 0; });
    };
    // API PrepareVkDevice (runtime/src/vk_host.cpp) asks for these first;
    // its other features are common to Vulkan 1.3 GPUs.
    if (!has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) || !has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)
        || !has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) {
        return "openrr-requires-rx-9000";
    }
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR layout{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceShaderFloat8FeaturesEXT float8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT, &layout};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &float8};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &matrix};
    vkGetPhysicalDeviceFeatures2(physical_device, &features);
    if (!matrix.cooperativeMatrix || !float8.shaderFloat8 || !float8.shaderFloat8CooperativeMatrix
        || !layout.workgroupMemoryExplicitLayout || !layout.workgroupMemoryExplicitLayout16BitAccess) {
        return "openrr-requires-rx-9000";
    }
    return {};
}

void note_probed_vendor(const std::uint32_t vendor_id) noexcept {
    g_probed_vendor.store(vendor_id, std::memory_order_relaxed);
    g_probed.store(true, std::memory_order_release);
}

bool files_missing() noexcept {
    try {
        if (!probed_runs_openrr()) {
            return false;
        }
        const std::filesystem::path dir = module_directory();
        if (dir.empty()) {
            return false;
        }
        // The mod moves the kernels into place before the DLL.
        std::error_code error;
        return !std::filesystem::is_regular_file(dir / kRuntimeDll, error)
            || !std::filesystem::is_directory(dir / kDataDir / L"shaders", error);
    } catch (...) {
        return false;
    }
}

bool nvidia_probed() noexcept {
    return !g_probed.load(std::memory_order_acquire)
        || g_probed_vendor.load(std::memory_order_relaxed) == kNvidiaVendorId;
}

bool probed_runs_openrr() noexcept {
    return g_probed.load(std::memory_order_acquire)
        && serves_vendor(g_probed_vendor.load(std::memory_order_relaxed));
}

bool foreign_weights_dll() noexcept {
    try {
        const std::filesystem::path dir = module_directory();
        if (!probed_runs_openrr() || dir.empty()) {
            return false;
        }
        // Only the copy the mod can replace: a directory RADSER2_NGX_DLL_DIR
        // names is the user's.
        const std::filesystem::path beside = dir / kWeightsDll;
        const std::filesystem::path read = rr_feature_dll_path();
        std::error_code error;
        if (read.empty() || !std::filesystem::equivalent(read, beside, error)) {
            return false;
        }
        const std::uintmax_t bytes = std::filesystem::file_size(beside, error);
        return !error && (bytes != kWeightsDllBytes || dll_version(beside.wstring()) != kWeightsDllRelease);
    } catch (...) {
        return false;
    }
}

const VkDeviceCreateInfo* prepare_device(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& info) noexcept {
    try {
        const std::scoped_lock lock(g_runtime.mutex);
        if (!load_locked()) {
            return nullptr;
        }
        g_runtime.out = {};
        g_runtime.setup = nullptr;
        const std::int32_t result = g_runtime.api.PrepareVkDevice(physical_device, &info, &g_runtime.out, &g_runtime.setup);
        if (result != ONR_RR_OK) {
            log_line("OPENRR_DEVICE state=unsupported result=" + std::to_string(result) + " reason=" + last_error());
            return nullptr;
        }
        g_runtime.pending = true;
        return &g_runtime.out;
    } catch (...) {
        return nullptr;
    }
}

bool finish_device(VkDevice device) noexcept {
    try {
        const std::scoped_lock lock(g_runtime.mutex);
        if (!g_runtime.pending) {
            return false;
        }
        g_runtime.pending = false;
        std::uint32_t family = 0;
        std::uint32_t index = 0;
        const std::int32_t result = g_runtime.api.FinishVkDevice(g_runtime.setup, device, &family, &index);
        g_runtime.setup = nullptr;
        if (result != ONR_RR_OK || device == VK_NULL_HANDLE) {
            log_line("OPENRR_DEVICE state=failed result=" + std::to_string(result) + " reason=" + last_error());
            return false;
        }
        g_runtime.device = device;
        g_runtime.queue_family = family;
        g_runtime.queue_index = index;
        log_line("OPENRR_DEVICE state=prepared queue=" + std::to_string(family) + ":" + std::to_string(index));
        return true;
    } catch (...) {
        return false;
    }
}

void init(
    VkInstance instance,
    const std::uint32_t instance_api_version,
    VkPhysicalDevice physical_device,
    VkDevice device) noexcept {
    if (g_serving.load(std::memory_order_relaxed)) {
        return;
    }
    std::uint32_t family = 0;
    std::uint32_t index = 0;
    {
        const std::scoped_lock lock(g_runtime.mutex);
        if (!g_runtime.loaded || device == VK_NULL_HANDLE || g_runtime.device != device) {
            return;
        }
        family = g_runtime.queue_family;
        index = g_runtime.queue_index;
    }
    g_frames = {};
    g_frames.instance = instance;
    g_frames.instance_api_version = instance_api_version;
    g_frames.physical_device = physical_device;
    g_frames.device = device;
    g_frames.queue_family = family;
    g_frames.queue_index = index;
    g_serving.store(true, std::memory_order_relaxed);
    log_line("DLSS_RR_INIT state=openrr version=" ONR_RR_RUNTIME_VERSION " forced=" + std::to_string(forced() ? 1 : 0));
}

bool serving() noexcept {
    return g_serving.load(std::memory_order_relaxed);
}

void shutdown() noexcept {
    if (!serving()) {
        return;
    }
    // The queues are idle: no command buffer that recorded a context is
    // pending.
    if (g_frames.context != nullptr) {
        destroy_context(g_frames.context);
    }
    for (std::size_t i = 0; i < g_frames.retired_count; ++i) {
        destroy_context(g_frames.retired[i]);
    }
    g_frames = {};
    g_serving.store(false, std::memory_order_relaxed);
}

void abandon() noexcept {
    g_frames = {};
    g_serving.store(false, std::memory_order_relaxed);
}

void begin_frame(
    const std::uint64_t last_submitted,
    RrRetireEnqueue enqueue,
    const bool setting_changed,
    const std::int32_t quality) noexcept {
    if (!serving()) {
        return;
    }
    // A frame that recorded OpenRR but was dropped unsubmitted left its
    // history ahead of the GPU's; a new setting renders at a new size. Off
    // needs no context, and a new setting asks OpenRR again for an output it
    // refused.
    if ((g_frames.frame_recorded && last_submitted == g_frames.frame_baseline) || setting_changed) {
        g_frames.force_reset = true;
    }
    if (setting_changed) {
        g_frames.refused_output = {};
        if (quality <= 0) {
            g_frames.retire_pending = true;
        }
    }
    poll_context();
    if (g_frames.retire_pending) {
        (void)retire_context();
    }
    g_frames.frame_recorded = false;
    g_frames.frame_created = false;
    g_frames.frame_reset = false;
    g_frames.frame_baseline = last_submitted;
    hand_over_retired(last_submitted, enqueue);
}

bool active(const VkExtent2D output_extent, const std::int32_t quality) noexcept {
    if (!serving() || quality <= 0 || quality > 5 || output_extent.width < 64 || output_extent.height < 32
        || same_extent(g_frames.refused_output, output_extent)) {
        return false;
    }
    // A context made for another output retires first; while the retired
    // list is full the frame renders at O.
    return g_frames.context == nullptr
        || (same_extent(g_frames.context_output, output_extent) && !g_frames.retire_pending)
        || g_frames.retired_count < g_frames.retired.size();
}

VkExtent2D render_extent(const VkExtent2D output_extent, const std::int32_t quality) noexcept {
    return active(output_extent, quality) ? scaled(output_extent, quality) : output_extent;
}

bool evaluate(VkCommandBuffer cmd, const RrEvaluateInputs& inputs, const std::int32_t quality) noexcept {
    const auto fail = [] {
        ++g_frames.evaluate_failures;
        g_frames.force_reset = true;
        return false;
    };
    const VkExtent2D render = inputs.render_extent;
    const VkExtent2D output = inputs.output_extent;
    if (cmd == VK_NULL_HANDLE || !active(output, quality) || !same_extent(render, scaled(output, quality))
        || !usable(inputs.color, render) || !usable(inputs.diffuse_albedo, render)
        || !usable(inputs.specular_albedo, render) || !usable(inputs.normal_roughness, render)
        || !usable(inputs.motion_vectors, render) || !usable(inputs.depth, render) || !usable(inputs.output, output)) {
        return fail();
    }
    if (g_frames.context != nullptr
        && (g_frames.retire_pending || !same_extent(g_frames.context_output, output)) && !retire_context()) {
        return fail();
    }
    if (g_frames.context == nullptr) {
        if (!create_context(output)) {
            g_frames.refused_output = output;
            return fail();
        }
        g_frames.frame_created = true;
    }
    const bool reset = inputs.reset || g_frames.force_reset;
    // API OnrRrFrame: the textures as NGX takes them, each read during the
    // call only and left in its layout (dlss_rr.h: the inputs read-only, the
    // output GENERAL).
    std::array<OnrRrVkImage, 10> images{};
    OnrRrFrame frame{};
    frame.size = sizeof(OnrRrFrame);
    frame.flags = ONR_RR_FRAME_ROUGHNESS_PACKED | (reset ? ONR_RR_FRAME_RESET : 0u);
    frame.render_width = render.width;
    frame.render_height = render.height;
    frame.jitter_x = inputs.jitter_x;
    frame.jitter_y = inputs.jitter_y;
    frame.mv_scale_x = 1.0f;
    frame.mv_scale_y = 1.0f;
    std::copy(inputs.world_to_view.begin(), inputs.world_to_view.end(), frame.world_to_view);
    std::copy(inputs.view_to_clip.begin(), inputs.view_to_clip.end(), frame.view_to_clip);
    constexpr VkImageLayout read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    frame.color = texture(inputs.color, images[0], read);
    frame.diffuse_albedo = texture(inputs.diffuse_albedo, images[1], read);
    frame.specular_albedo = texture(inputs.specular_albedo, images[2], read);
    frame.normals = texture(inputs.normal_roughness, images[3], read);
    frame.depth = texture(inputs.depth, images[4], read);
    frame.motion = texture(inputs.motion_vectors, images[5], read);
    frame.specular_hit_distance = texture(inputs.specular_hit_distance, images[6], read);
    frame.specular_motion = texture(inputs.specular_motion_vectors, images[7], read);
    frame.transparency_layer = texture(inputs.transparency_layer, images[8], read);
    frame.output = texture(inputs.output, images[9], VK_IMAGE_LAYOUT_GENERAL);
    const std::int32_t result = g_runtime.api.RecordVk(g_frames.context, &frame, cmd);
    g_frames.frame_recorded = true;
    if (result != ONR_RR_OK) {
        if (result != g_frames.record_failure) {
            log_line("OPENRR_RECORD_FAILED result=" + std::to_string(result) + " reason=" + last_error());
            g_frames.record_failure = result;
        }
        return fail();
    }
    g_frames.record_failure = ONR_RR_OK;
    g_frames.force_reset = false;
    g_frames.frame_reset = reset;
    g_frames.last_render = render;
    ++g_frames.evaluations;
    return true;
}

RrFrameFacts frame_facts() noexcept {
    return RrFrameFacts{g_frames.frame_created, g_frames.frame_reset};
}

void fill_counters(diag::DlssRrCounters& counters) noexcept {
    counters.state = g_frames.context == nullptr                   ? "openrr-idle"
        : g_frames.context_state == ONR_RR_STATE_READY              ? "openrr-ready"
        : g_frames.context_state == ONR_RR_STATE_FAILED             ? "openrr-failed"
                                                                    : "openrr-building";
    if (g_frames.context != nullptr && !g_frames.retire_pending) {
        counters.render_width = g_frames.last_render.width;
        counters.render_height = g_frames.last_render.height;
        counters.output_width = g_frames.context_output.width;
        counters.output_height = g_frames.context_output.height;
    }
    counters.features_created = g_frames.contexts_created;
    counters.features_released = g_contexts_released.load(std::memory_order_relaxed);
    counters.evaluations = g_frames.evaluations;
    counters.evaluate_failures = g_frames.evaluate_failures;
    counters.retire_deferrals = g_frames.retire_deferrals;
}

}  // namespace renderer::ngx::openrr
