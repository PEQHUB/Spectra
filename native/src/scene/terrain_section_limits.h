#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace renderer::scene {

// Every section Minecraft's client can hold at render distance 32: its chunk
// storage reaches the view distance plus 3 (ClientChunkCache.
// calculateStorageRange), 71 x 71 columns of 24 overworld sections, 120,984.
// At 32,768 slots, render distance 32 filled them and residency held about
// 5,700 sections inside the view distance back for good.
inline constexpr std::size_t kTransitionalResidentSectionSlotCapacity = 131'072;

// Terrain instance custom indices are a shader/TLAS ABI namespace. Exceeding
// this namespace is an explicit unsupported-setting blocker, never permission
// to trace a count-clipped subset. Index zero remains legal for terrain; the
// values just above terrain's are the frame's own: its entities'
// (frame/world_rt_entities.h), its particles', solid and in sheets
// (frame/world_rt_particles.h), the camera's first-person hands' (the
// entities' view model), and the water's surface about the camera
// (rtxpt/water_surface.h).
inline constexpr std::size_t kTerrainSectionCustomIndexCapacity = 131'072;
inline constexpr int kTerrainSectionSelectionAbiCapacity =
    static_cast<int>(kTerrainSectionCustomIndexCapacity);
inline constexpr std::uint32_t kEntityFrameCustomIndex =
    static_cast<std::uint32_t>(kTerrainSectionCustomIndexCapacity);
inline constexpr std::uint32_t kParticleFrameCustomIndex = kEntityFrameCustomIndex + 1u;
inline constexpr std::uint32_t kParticleSheetCustomIndex = kEntityFrameCustomIndex + 2u;
inline constexpr std::uint32_t kViewModelCustomIndex = kEntityFrameCustomIndex + 3u;
inline constexpr std::uint32_t kWaterSurfaceCustomIndex = kEntityFrameCustomIndex + 4u;

static_assert(
    kTransitionalResidentSectionSlotCapacity
    <= kTerrainSectionCustomIndexCapacity);
static_assert(
    kTerrainSectionCustomIndexCapacity
    <= static_cast<std::size_t>(std::numeric_limits<int>::max()));

}  // namespace renderer::scene
