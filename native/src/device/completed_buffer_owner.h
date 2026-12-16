#pragma once
#include "gpu_allocator.h"

namespace renderer::device {
// The caller must have established completion (or an unsubmitted resource).
// Without an allocator (a device-less context) the handles are only dropped.
inline void destroy_completed_buffer(GpuAllocator* allocator, BufferResource& buffer) noexcept {
    if (allocator != nullptr) allocator->destroy_buffer(buffer.buffer, buffer.memory);
    buffer = {};
}
}  // namespace renderer::device
