#pragma once

#include <cstddef>
#include <cstdint>

#include "r2/r2_packet.h"

namespace renderer::seam {

struct PacketValidationResult {
    bool ok = false;
    R2RejectReason reason = R2_REJECT_NONE;
    const char* reason_name = "NONE";
    const char* detail = "";
    uint16_t packet_type = R2_PKT_INVALID;
    uint64_t sequence_id = 0;
};

PacketValidationResult validate_packet(
    const void* data,
    std::size_t bytes,
    uint64_t current_world_generation = 0,
    uint64_t current_resource_generation = 0);

const char* reject_reason_name(R2RejectReason reason);

} // namespace renderer::seam
