#pragma once

#include <cstddef>
#include <cstdint>

namespace renderer::frame {

struct ChunkReadyPublishBudgets {
    std::size_t palette_ready_publish_budget = 0;
    std::size_t scene_residency_ready_publish_budget = 0;
    std::uint64_t palette_ready_publish_wall_budget_micros = 0;
    std::uint64_t scene_residency_ready_publish_wall_budget_micros = 0;
    std::uint64_t palette_ready_publish_primitive_budget = 0;
    std::uint64_t palette_ready_publish_payload_byte_budget = 0;
    std::uint64_t scene_residency_ready_publish_primitive_budget = 0;
    std::uint64_t scene_residency_ready_publish_vertex_upload_byte_budget = 0;
};

}  // namespace renderer::frame
