#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include <vulkan/vulkan.h>

#include "../device/gpu_runtime.h"

namespace renderer::scene {
struct TerrainPrecipitationTile;
}

namespace renderer::frame {

// The precipitation map (shaders/world_rt_weather.glsl): where rain and snow
// fall, one record per block column of every chunk the terrain holds in the
// camera's dimension (mesh/biome_climate.h), anchored to the world, so the
// trace knows the rain over all it draws. It is kWorldRtPrecipitationMapSize
// columns square, in chunk tiles of 16 x 16 at (chunk x mod 128, chunk z mod
// 128), wide enough for the chunks the client holds at render distance 61;
// after the records, each tile's 16 cells of 4 x 4 columns and the chunk as
// a whole hold their cover (mesh::PrecipitationCover), which a ray far from
// the camera reads, the chunk's with the tag of the chunk the tile holds. A
// tile is made as its column arrives or changes (scene/terrain_store.h) and
// emptied as it leaves; its copy reaches the map before the frame's trace.
// When the map must be made again (another dimension or world, or tiles
// lost on the way), it is emptied and the terrain sends its every tile again.
inline constexpr std::uint32_t kWorldRtPrecipitationMapSize = 2048;

// The terrain's ingest thread: the precipitation tiles the store made, in the
// order it made them, after the replay of `epoch` (take_world_rt_precipitation_
// replay) it served last. The map takes only the tiles of its own epoch: those
// from before the replay that made it are older than the replay, which
// brought every tile as it stands. A tile that cannot be kept is counted, and
// the map is made again.
void submit_world_rt_precipitation(
    std::span<const scene::TerrainPrecipitationTile> tiles, std::uint32_t epoch) noexcept;

// The terrain's ingest thread, after a failure that may have kept tiles from
// it: the map is made again from the terrain's every tile.
void note_world_rt_precipitation_lost() noexcept;

// The dimension whose every tile the map needs again (0 for none), and the
// epoch the map was made again for, which the replay's tiles and the terrain's
// after them carry; taking it clears it. The frame thread hands it to the
// terrain's ingest thread.
struct WorldRtPrecipitationReplay {
    std::uint64_t dimension = 0;
    std::uint32_t epoch = 0;
};

WorldRtPrecipitationReplay take_world_rt_precipitation_replay() noexcept;

// After the frame submit ring was created: the map and its CPU copy, and an
// upload buffer per submit slot. Throws as create_buffer does.
void configure_world_rt_precipitation(device::GpuRuntimeContext runtime, std::size_t slot_count);

struct WorldRtPrecipitationFrame {
    // The map holds the camera's dimension.
    bool mapped = false;
    // The chunks it holds, lowest and highest x and z (WorldRtWeatherGpuData
    // map_bounds); low past high for none.
    std::int32_t bounds[4]{1, 1, 0, 0};
    // Bit 0 where rain may fall within the drops' reach of the camera, bit 1
    // snow.
    std::int32_t near = 0;
    // Block columns the map's chunks hold without the facts their
    // precipitation needs.
    std::uint64_t unknown_columns = 0;
    // Since start: tiles lost on their way, and the times the map was made
    // again.
    std::uint64_t tiles_lost = 0;
    std::uint64_t replays = 0;
};

// beginFrame: takes up to an upload's worth of the tiles that arrived, and
// follows the camera to its dimension and world.
WorldRtPrecipitationFrame prepare_world_rt_precipitation(std::uint64_t world_generation, std::uint64_t dimension,
    double camera_x, double camera_y, double camera_z, double reach) noexcept;

// After acquire proved `slot` idle, before the frame's trace in `cmd`:
// records the copies of the map's changed tiles, and returns the map's
// device address, 0 when it holds no column of the camera's dimension.
VkDeviceAddress record_world_rt_precipitation(std::uint32_t slot, VkCommandBuffer cmd) noexcept;

// Once the slot's frame is submitted: its copies count. A frame recorded
// and never submitted has them copied again by the next.
void commit_world_rt_precipitation(std::uint32_t slot) noexcept;

// After the device is idle.
void destroy_world_rt_precipitation(device::GpuRuntimeContext runtime);

}  // namespace renderer::frame
