#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "prague_sky_gpu.h"
#include "../diag/thread_cpu.h"
#include "bright_stars.h"
#include "moon_albedo.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace renderer::sky {
namespace {

PragueSkyState state_of(const PragueLoadStatus status) {
    switch (status) {
        case PragueLoadStatus::loaded:
            return PragueSkyState::loaded;
        case PragueLoadStatus::missing:
            return PragueSkyState::missing;
        case PragueLoadStatus::unreadable:
            return PragueSkyState::unreadable;
        case PragueLoadStatus::unsupported:
            return PragueSkyState::unsupported;
        case PragueLoadStatus::stopped:
            return PragueSkyState::stopped;
    }
    return PragueSkyState::unreadable;
}

void lower_current_thread_priority() noexcept {
#if defined(_WIN32)
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

// A buffer the shaders read through its address and the host writes once,
// mapped: device-local memory the host can write, else system memory, which
// the GPU reads over the bus (device::GpuAllocator). Empty when neither
// takes it.
device::BufferResource create_dataset_buffer(
    device::GpuAllocator& allocator,
    const VkDeviceSize bytes,
    bool& system_memory) {
    device::GpuBufferDesc desc{};
    desc.size = bytes;
    desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    desc.properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    try {
        device::BufferResource buffer = allocator.create_buffer(desc);
        system_memory = (buffer.memory_properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0;
        return buffer;
    } catch (...) {
    }
    return {};
}

}  // namespace

const char* prague_sky_state_name(const PragueSkyState state) noexcept {
    switch (state) {
        case PragueSkyState::idle:
            return "idle";
        case PragueSkyState::loading:
            return "loading";
        case PragueSkyState::loaded:
            return "loaded";
        case PragueSkyState::missing:
            return "missing";
        case PragueSkyState::unreadable:
            return "unreadable";
        case PragueSkyState::unsupported:
            return "unsupported";
        case PragueSkyState::out_of_memory:
            return "out-of-memory";
        case PragueSkyState::stopped:
            return "stopped";
        case PragueSkyState::no_worker:
            return "no-worker";
    }
    return "unknown";
}

PragueSkyLoader::~PragueSkyLoader() {
    stop();
    delete published_.exchange(nullptr, std::memory_order_acquire);
}

void PragueSkyLoader::start(
    std::filesystem::path path,
    device::GpuAllocator* allocator,
    const VkDevice device,
    const std::array<double, 3> sun_xyz) noexcept {
    stop();
    if (allocator == nullptr || device == VK_NULL_HANDLE) {
        state_.store(PragueSkyState::no_worker, std::memory_order_release);
        return;
    }
    stop_requested_.store(false, std::memory_order_release);
    state_.store(PragueSkyState::loading, std::memory_order_release);
    try {
        thread_ = std::thread(&PragueSkyLoader::run, this, std::move(path), allocator, device, sun_xyz);
        diag::name_thread(thread_, L"r2-sky-loader");
    } catch (...) {
        state_.store(PragueSkyState::no_worker, std::memory_order_release);
    }
}

void PragueSkyLoader::stop() noexcept {
    stop_requested_.store(true, std::memory_order_release);
    if (thread_.joinable()) {
        try {
            thread_.join();
        } catch (...) {
        }
    }
}

std::unique_ptr<PragueSkyGpu> PragueSkyLoader::take() noexcept {
    // Acquire pairs with run()'s release store: the dataset's fields and
    // buffer contents are complete before the frame sees the pointer.
    return std::unique_ptr<PragueSkyGpu>(published_.exchange(nullptr, std::memory_order_acquire));
}

PragueSkyState PragueSkyLoader::state() const noexcept {
    return state_.load(std::memory_order_acquire);
}

void PragueSkyLoader::run(
    const std::filesystem::path path,
    device::GpuAllocator* const allocator,
    const VkDevice device,
    const std::array<double, 3> sun_xyz) noexcept {
    lower_current_thread_priority();
    std::unique_ptr<PragueSkyGpu> sky;
    try {
        sky = std::make_unique<PragueSkyGpu>();
        const PragueLoadStatus status = load_prague_sky(path, sky->layout, &stop_requested_);
        if (status != PragueLoadStatus::loaded) {
            state_.store(state_of(status), std::memory_order_release);
            return;
        }
        const VkDeviceSize bytes = sky->layout.values.size() * sizeof(float);
        sky->buffer = create_dataset_buffer(*allocator, bytes, sky->system_memory);
        if (sky->buffer.buffer == VK_NULL_HANDLE) {
            state_.store(PragueSkyState::out_of_memory, std::memory_order_release);
            return;
        }
        // Video memory the frames write and the shaders read.
        device::GpuBufferDesc tables{};
        tables.size = (prague_sky_constants_offset(sky->layout) + kPragueSkyConstantFloats) * sizeof(float);
        tables.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        tables.properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        try {
            sky->tables = allocator->create_buffer(tables);
        } catch (...) {
            sky->tables = {};
        }
        if (sky->tables.buffer == VK_NULL_HANDLE) {
            destroy_prague_sky_gpu(*allocator, *sky);
            state_.store(PragueSkyState::out_of_memory, std::memory_order_release);
            return;
        }
        // Coherent memory: the writes are visible to the GPU from the first
        // submission after they are published.
        std::memcpy(sky->buffer.mapped, sky->layout.values.data(), static_cast<std::size_t>(bytes));
        VkBufferDeviceAddressInfo address_info{};
        address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        address_info.buffer = sky->buffer.buffer;
        sky->address = vkGetBufferDeviceAddress(device, &address_info);
        address_info.buffer = sky->tables.buffer;
        sky->tables_address = vkGetBufferDeviceAddress(device, &address_info);
        // The bright stars: their words, then their vectors 16-byte aligned.
        // Without memory for them the sky goes without (star_count 0).
        const BrightStarTable stars = bright_star_table(sun_xyz);
        const VkDeviceSize word_bytes = (stars.words.size() * sizeof(std::uint32_t) + 15u) / 16u * 16u;
        // Then the moon's albedo map, its bytes four to a word.
        const std::vector<std::uint8_t> moon = moon_albedo_map();
        const VkDeviceSize vector_bytes = (stars.vectors.size() * sizeof(float) + 15u) / 16u * 16u;
        const VkDeviceSize moon_bytes = (moon.size() + 3u) / 4u * 4u;
        bool stars_in_system_memory = false;
        sky->stars = create_dataset_buffer(*allocator, word_bytes + vector_bytes + moon_bytes, stars_in_system_memory);
        if (sky->stars.buffer != VK_NULL_HANDLE) {
            std::byte* const mapped = static_cast<std::byte*>(sky->stars.mapped);
            std::memcpy(mapped, stars.words.data(), stars.words.size() * sizeof(std::uint32_t));
            std::memcpy(mapped + word_bytes, stars.vectors.data(), stars.vectors.size() * sizeof(float));
            std::memset(mapped + word_bytes + vector_bytes, 0, static_cast<std::size_t>(moon_bytes));
            std::memcpy(mapped + word_bytes + vector_bytes, moon.data(), moon.size());
            address_info.buffer = sky->stars.buffer;
            sky->stars_address = vkGetBufferDeviceAddress(device, &address_info);
            sky->star_vectors_address = sky->stars_address + word_bytes;
            sky->star_count = static_cast<std::uint32_t>(bright_star_catalogue().size());
            sky->moon_map_address = moon.size() == static_cast<std::size_t>(kMoonAlbedoWidth) * kMoonAlbedoHeight
                ? sky->stars_address + word_bytes + vector_bytes
                : 0;
        }
        sky->layout.values.clear();
        sky->layout.values.shrink_to_fit();
        published_.store(sky.release(), std::memory_order_release);
        state_.store(PragueSkyState::loaded, std::memory_order_release);
    } catch (...) {
        // Not published, so no frame has read it.
        if (sky != nullptr) {
            destroy_prague_sky_gpu(*allocator, *sky);
        }
        state_.store(PragueSkyState::unreadable, std::memory_order_release);
    }
}

std::filesystem::path prague_sky_dataset_path() {
#if defined(_WIN32)
    wchar_t* value = nullptr;
    std::size_t length = 0;
    if (_wdupenv_s(&value, &length, L"RADSER2_PRAGUE_DATASET") == 0 && value != nullptr) {
        std::filesystem::path path;
        try {
            path = value;
        } catch (...) {
        }
        std::free(value);
        if (!path.empty()) {
            return path;
        }
    }
    // A shared build: the dataset sits next to this DLL, in <game>/renderer.
    HMODULE module = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&prague_sky_dataset_path), &module)) {
        std::wstring file(32768, L'\0');
        const DWORD length =
            GetModuleFileNameW(module, file.data(), static_cast<DWORD>(file.size()));
        if (length != 0 && length < file.size()) {
            file.resize(length);
            std::error_code error;
            const std::filesystem::path beside =
                std::filesystem::path(file).parent_path() / L"PragueSkyModelGround.dat";
            if (std::filesystem::is_regular_file(beside, error)) {
                return beside;
            }
        }
    }
#endif
#if defined(RADSER2_PRAGUE_DEFAULT_DATASET)
    return std::filesystem::path(RADSER2_PRAGUE_DEFAULT_DATASET);
#else
    return {};
#endif
}

void destroy_prague_sky_gpu(device::GpuAllocator& allocator, PragueSkyGpu& sky) noexcept {
    allocator.destroy_buffer(sky.buffer.buffer, sky.buffer.memory);
    sky.buffer = {};
    sky.address = 0;
    allocator.destroy_buffer(sky.tables.buffer, sky.tables.memory);
    sky.tables = {};
    sky.tables_address = 0;
    allocator.destroy_buffer(sky.stars.buffer, sky.stars.memory);
    sky.stars = {};
    sky.stars_address = 0;
    sky.star_vectors_address = 0;
    sky.star_count = 0;
    sky.moon_map_address = 0;
}

}  // namespace renderer::sky
