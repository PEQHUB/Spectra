#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace renderer::seam {

inline constexpr std::uint32_t kTerrainWorkRingRankUnknown = 2147483647u;
inline constexpr std::uint32_t kTerrainWorkFlagRequiredLocalRing = 1u << 0;
// Wholly under its column's lowest surface: from afar nothing shows it until the
// surface above is in, and a column holds several times more of these than of the rest.
inline constexpr std::uint32_t kTerrainWorkFlagUnderground = 1u << 1;
// Chunks around the camera where what is underground counts like the rest: the
// camera may be down there.
inline constexpr int kTerrainWorkNearRing = 4;

struct TerrainWorkRank {
    std::uint64_t priority_origin_epoch = 0;
    std::uint32_t ring_rank = kTerrainWorkRingRankUnknown;
    std::uint32_t flags = 0;
    float distance_squared = std::numeric_limits<float>::max();

    bool required_local_ring() const {
        return (flags & kTerrainWorkFlagRequiredLocalRing) != 0;
    }

    bool underground() const {
        return (flags & kTerrainWorkFlagUnderground) != 0;
    }
};

inline TerrainWorkRank terrain_work_rank_for_region(
    TerrainWorkRank rank,
    const bool region_matches_dimension,
    const int section_x,
    const int section_y,
    const int section_z,
    const int camera_section_x,
    const int camera_section_y,
    const int camera_section_z,
    const int radius_chunks,
    const std::uint64_t priority_origin_epoch) noexcept {
    rank.priority_origin_epoch = priority_origin_epoch;
    rank.flags &= ~kTerrainWorkFlagRequiredLocalRing;
    if (!region_matches_dimension || radius_chunks < 0) {
        rank.ring_rank = kTerrainWorkRingRankUnknown;
        rank.distance_squared = std::numeric_limits<float>::max();
        return rank;
    }

    const std::int64_t delta_x = static_cast<std::int64_t>(section_x)
        - static_cast<std::int64_t>(camera_section_x);
    const std::int64_t delta_y = static_cast<std::int64_t>(section_y)
        - static_cast<std::int64_t>(camera_section_y);
    const std::int64_t delta_z = static_cast<std::int64_t>(section_z)
        - static_cast<std::int64_t>(camera_section_z);
    const std::uint64_t ring_rank = static_cast<std::uint64_t>(
        std::max(std::llabs(delta_x), std::llabs(delta_z)));
    rank.ring_rank = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        ring_rank,
        kTerrainWorkRingRankUnknown));
    const long double distance_squared =
        static_cast<long double>(delta_x) * static_cast<long double>(delta_x)
        + static_cast<long double>(delta_y) * static_cast<long double>(delta_y)
        + static_cast<long double>(delta_z) * static_cast<long double>(delta_z);
    rank.distance_squared = static_cast<float>(std::min<long double>(
        distance_squared,
        std::numeric_limits<float>::max()));
    if (ring_rank <= static_cast<std::uint64_t>(radius_chunks)) {
        rank.flags |= kTerrainWorkFlagRequiredLocalRing;
    }
    if (ring_rank <= static_cast<std::uint64_t>(kTerrainWorkNearRing)) {
        rank.flags &= ~kTerrainWorkFlagUnderground;
    }
    return rank;
}

inline int compare_terrain_work_rank(
    const TerrainWorkRank& left,
    const TerrainWorkRank& right) {
    // Ahead of the epoch: in a flight every claim has a newer camera, and the rock
    // claimed last would pass the surfaces claimed before it.
    if (left.underground() != right.underground()) {
        return left.underground() ? 1 : -1;
    }
    if (left.priority_origin_epoch != right.priority_origin_epoch) {
        return left.priority_origin_epoch > right.priority_origin_epoch ? -1 : 1;
    }
    if (left.required_local_ring() != right.required_local_ring()) {
        return left.required_local_ring() ? -1 : 1;
    }
    if (left.ring_rank != right.ring_rank) {
        return left.ring_rank < right.ring_rank ? -1 : 1;
    }
    if (left.distance_squared != right.distance_squared) {
        return left.distance_squared < right.distance_squared ? -1 : 1;
    }
    return 0;
}

}  // namespace renderer::seam
