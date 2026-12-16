#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace renderer::scene {
inline int camera_section_coordinate(float block_coordinate) noexcept {
    const double section_coordinate = std::floor(static_cast<double>(block_coordinate) / 16.0);
    return static_cast<int>(std::clamp(section_coordinate,
        static_cast<double>(std::numeric_limits<int>::min()),
        static_cast<double>(std::numeric_limits<int>::max())));
}
}  // namespace renderer::scene
