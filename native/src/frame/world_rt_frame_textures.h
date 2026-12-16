#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"

namespace renderer::asset {
class ResourcePackStack;
}

namespace renderer::frame {

// The textures one kind of the camera frame's quads is drawn with (its
// entities, its particles): registered by their packets once per resource
// generation at the index each names, decoded from the resource packs on a
// worker, and uploaded by frames into one device-local pool that the hit
// shaders read as sprite records and packed ARGB texels. A texture is a
// file's top left frame (its animation's first). With material maps, each
// texture brings its LabPBR normal and specular maps ("<path>_n.png" and
// "<path>_s.png") where a pack has them, as two PBR records at 2*index
// and 2*index+1. Buffers are made once, when the submit ring is configured,
// so frames allocate nothing, and no allocation
// failure reaches a frame: what cannot be placed is counted as failed.
struct WorldRtFrameTextureConfig {
    std::uint32_t capacity = 0;
    // Texels of the pool, sprites and material maps together.
    std::uint64_t pool_texels = 0;
    const wchar_t* decoder_name = L"";
    bool material_maps = false;
};

struct WorldRtFrameTextureEntry {
    std::uint32_t index = 0;
    const char* id = nullptr;
    std::uint32_t id_length = 0;
    // The file holds the texture's frames in a grid this many frames wide
    // and high; the texture is its top left one.
    std::uint16_t frame_columns = 1;
    std::uint16_t frame_rows = 1;
};

// What a hit row reads the pool through.
struct WorldRtFrameTexturePool {
    VkDeviceAddress sprite_records = 0;
    VkDeviceAddress sprite_pixels = 0;
    VkDeviceAddress pbr_records = 0;
    std::int32_t sprite_record_count = 0;
    std::int32_t sprite_pixel_count = 0;
    std::int32_t pbr_record_count = 0;
};

struct WorldRtFrameTextureCounters {
    // Textures of the resource generation on the GPU, those that could not
    // be read, decoded or placed in the pool, and registrations that named a
    // taken index with another id (dropped).
    std::uint32_t resident = 0;
    std::uint32_t failed = 0;
    std::uint32_t conflicts = 0;
};

class WorldRtFrameTextures {
public:
    explicit WorldRtFrameTextures(const WorldRtFrameTextureConfig& config);
    ~WorldRtFrameTextures();
    WorldRtFrameTextures(const WorldRtFrameTextures&) = delete;
    WorldRtFrameTextures& operator=(const WorldRtFrameTextures&) = delete;

    // The render thread, admitting a packet: registers every entry, or none
    // when the registry is not at `generation`. Waits on no lock the decoder
    // holds for longer than a queue update.
    bool register_textures(std::uint64_t generation, std::span<const WorldRtFrameTextureEntry> entries) noexcept;

    // beginFrame, when the resource generation switches: the packs textures
    // decode from. Another generation forgets every texture.
    void set_resources(std::shared_ptr<const asset::ResourcePackStack> stack, std::uint64_t generation) noexcept;
    std::uint64_t generation() const noexcept;

    // After the frame submit ring was created: one upload staging per submit
    // slot, and the pool.
    void configure(device::GpuRuntimeContext runtime, std::size_t slot_count);

    // beginFrame, before acquire: the decoded textures this frame uploads.
    void plan_uploads() noexcept;
    // Whether a texture is on the GPU for this frame (resident or uploaded by
    // it), its normal/specular map indices there (-1 for none), and whether
    // the specular map marks texels that glow (LabPBR emission 0..254).
    bool traced(std::uint32_t texture) const noexcept;
    std::int32_t normal_map_index(std::uint32_t texture) const noexcept;
    std::int32_t specular_map_index(std::uint32_t texture) const noexcept;
    bool specular_emits(std::uint32_t texture) const noexcept;

    // After acquire proved `slot` idle: the planned uploads into `cmd`, after
    // the earlier frames' traces that read the pool. Throws only
    // device::VulkanDeviceLostError.
    void record(std::uint32_t slot, VkCommandBuffer cmd);
    // The frame recorded for `slot` was submitted: its uploads count. Or it
    // will not be: they decode again.
    void commit(std::uint32_t slot) noexcept;
    void abort(std::uint32_t slot) noexcept;

    // After the device is idle: every GPU resource. The decoder stops;
    // textures already registered decode again once configured.
    void destroy(device::GpuRuntimeContext runtime);

    WorldRtFrameTexturePool pool() const noexcept;
    WorldRtFrameTextureCounters counters() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace renderer::frame
