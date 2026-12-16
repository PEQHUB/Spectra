#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <thread>

#include <vulkan/vulkan.h>

#include "../device/gpu_allocator.h"
#include "../device/gpu_resources.h"
#include "prague_sky.h"

namespace renderer::sky {

// What became of the Prague dataset.
enum class PragueSkyState : std::uint8_t {
    // Not asked for.
    idle,
    // Being read and put in GPU memory.
    loading,
    // In GPU memory.
    loaded,
    // As PragueLoadStatus.
    missing,
    unreadable,
    unsupported,
    // No memory the GPU reads took it.
    out_of_memory,
    // The loader stopped before it finished.
    stopped,
    // The loader's thread did not start.
    no_worker,
};

const char* prague_sky_state_name(PragueSkyState state) noexcept;

// The tables a frame's sky reads: the sun's four configuration blocks, then
// the moon's.
constexpr std::uint32_t kPragueSkyTables = 8;

// One table's floats: each sun break's, each zenith break's, each channel's.
inline std::uint64_t prague_sky_table_floats(const PragueSky& layout) noexcept {
    return static_cast<std::uint64_t>(layout.sun_breaks) * layout.zenith_breaks
        * static_cast<std::uint64_t>(kPragueChannels);
}

// After the tables, the frame's sky constants (shaders/world_rt_sky.glsl,
// written by world_rt.rgen's SKY_CONSTANTS pass): this many floats from
// prague_sky_constants_offset (8 vec4 slots: zenith, sun, moon, dome,
// sunward horizon, anti-solar horizon, mid-altitude sun, high-altitude sun).
constexpr std::uint32_t kPragueSkyConstantFloats = 32;

inline std::uint64_t prague_sky_constants_offset(const PragueSky& layout) noexcept {
    return kPragueSkyTables * prague_sky_table_floats(layout);
}

// The dataset in GPU memory: the buffer the shaders read through its device
// address, and its layout (PragueSky without its values, which live in the
// buffer); and the buffer of the tables each frame makes from it for its sky
// (frame/world_rt_sky_tables.h), kPragueSkyTables of prague_sky_table_floats.
// With it the bright stars' table (bright_stars.h), whose light comes down
// through its transmittance: its words, and its vectors from
// star_vectors_address; none, and no stars, when no memory took it.
struct PragueSkyGpu {
    device::BufferResource buffer{};
    VkDeviceAddress address = 0;
    device::BufferResource tables{};
    VkDeviceAddress tables_address = 0;
    device::BufferResource stars{};
    VkDeviceAddress stars_address = 0;
    VkDeviceAddress star_vectors_address = 0;
    std::uint32_t star_count = 0;
    // After the stars, the moon's albedo map (moon_albedo.h), 0 with no
    // buffer.
    VkDeviceAddress moon_map_address = 0;
    // DEVICE_LOCAL memory was refused, so the buffer is in system memory.
    bool system_memory = false;
    PragueSky layout{};
};

// Reads the dataset on its own thread at below-normal priority and puts it in
// GPU memory once, written completely before the frame thread can take it.
// The loader never touches it after that. It hands the dataset over with one
// atomic pointer and no lock, so the frame never waits for the loader.
class PragueSkyLoader {
public:
    PragueSkyLoader() = default;
    PragueSkyLoader(const PragueSkyLoader&) = delete;
    PragueSkyLoader& operator=(const PragueSkyLoader&) = delete;
    ~PragueSkyLoader();

    // Starts reading the dataset at path into a buffer from allocator; device
    // gives the buffer's address. sun_xyz: the sun's light above the
    // atmosphere (CIE 1931 XYZ, Y in lux), which the stars' light is
    // measured against.
    void start(
        std::filesystem::path path,
        device::GpuAllocator* allocator,
        VkDevice device,
        std::array<double, 3> sun_xyz) noexcept;
    // Asks the thread to stop and joins it. Every teardown and abandon path
    // calls it before the allocator goes.
    void stop() noexcept;
    // The frame thread: the dataset once it is in GPU memory, then nothing.
    // One atomic exchange; it never blocks.
    std::unique_ptr<PragueSkyGpu> take() noexcept;
    PragueSkyState state() const noexcept;

private:
    void run(
        std::filesystem::path path,
        device::GpuAllocator* allocator,
        VkDevice device,
        std::array<double, 3> sun_xyz) noexcept;

    std::thread thread_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<PragueSkyState> state_{PragueSkyState::idle};
    // Owned: set once by run(), taken by take() or freed by the destructor.
    std::atomic<PragueSkyGpu*> published_{nullptr};
    static_assert(std::atomic<PragueSkyGpu*>::is_always_lock_free);
};

// The dataset's path: the environment's RADSER2_PRAGUE_DATASET if set, else
// the build's default (native/CMakeLists.txt), else none. The dataset has no
// licence to ship under, so the user supplies it (GOAL.md).
std::filesystem::path prague_sky_dataset_path();

// Frees the dataset's GPU memory; only once no frame can read it.
void destroy_prague_sky_gpu(device::GpuAllocator& allocator, PragueSkyGpu& sky) noexcept;

}  // namespace renderer::sky
