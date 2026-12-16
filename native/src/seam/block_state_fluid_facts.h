#pragma once
#include "r2/r2_packet.h"
#include <cstdint>
namespace renderer::seam {
inline bool valid_block_state_fluid_facts(std::uint32_t flags, std::uint32_t facts) {
    if (!(flags & R2_BLOCKSTATE_FLAG_FLUID)) return facts == 0;
    if ((flags & R2_BLOCKSTATE_FLAG_AIR) || (facts & ~R2_FLUID_KNOWN_MASK)) return false;
    const auto kind = facts & R2_FLUID_KIND_MASK;
    const auto amount = (facts & R2_FLUID_AMOUNT_MASK) >> R2_FLUID_AMOUNT_SHIFT;
    return (kind == R2_FLUID_KIND_WATER || kind == R2_FLUID_KIND_LAVA)
        && amount >= 1 && amount <= 8 && (!(facts & R2_FLUID_SOURCE) || amount == 8);
}
} // namespace renderer::seam
