#pragma once

#include <cstdint>
#include <optional>
#include "r2/r2_packet.h"

namespace renderer::frame {

// Product packet owner. Caller serializes mutation with the native root state lock.
// Diagnostic projections never mutate this owner.
class MinecraftFramePoseFacts {
public:
    void admit(const R2MinecraftFrameFacts& facts) { facts_ = facts; }
    const R2MinecraftFrameFacts* facts() const noexcept { return facts_ ? &*facts_ : nullptr; }
    std::uint64_t dimension_hash() const noexcept { return facts_ ? facts_->dimensionIdHash : 0; }
    void clear() { facts_.reset(); }
private:
    std::optional<R2MinecraftFrameFacts> facts_;
};
}  // namespace renderer::frame
