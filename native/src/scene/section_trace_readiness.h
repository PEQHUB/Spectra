#pragma once

#include <algorithm>
#include <cstddef>

#include "section_store.h"

namespace renderer::scene {

// One canonical predicate for a section that may contribute to a trace frame.
// Publication, indices, immutable generation metadata, and selection must not
// independently weaken this contract.
inline bool section_proxy_trace_resources_ready(
    const NativeSectionProxySlot& slot) noexcept {
    const std::size_t quad_count =
        static_cast<std::size_t>(std::max(0, slot.quad_count));
    return slot.active
        && slot.non_empty
        && quad_count > 0
        && slot.blas.built
        && slot.blas.handle != VK_NULL_HANDLE
        && slot.blas.address != 0
        && slot.blas.triangle_count >= slot.quad_count * 2
        && slot.hit_data.built
        && slot.hit_data.material_count >= slot.quad_count
        && slot.hit_data.uv_count >= slot.quad_count;
}

}  // namespace renderer::scene
