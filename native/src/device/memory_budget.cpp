#include "memory_budget.h"

#include <limits>

namespace renderer::device {
namespace {

std::uint64_t saturating_add(std::uint64_t left, std::uint64_t right) noexcept {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return left + right;
}

}  // namespace

DeviceLocalMemoryBudget summarize_device_local_memory_budget(
    const std::span<const GpuHeapBudget> heaps,
    const bool budget_extension_available) noexcept {
    DeviceLocalMemoryBudget result{};
    for (const GpuHeapBudget& heap : heaps) {
        if (!heap.device_local) {
            continue;
        }
        ++result.device_local_heap_count;
        result.device_local_heap_size_bytes = saturating_add(
            result.device_local_heap_size_bytes,
            static_cast<std::uint64_t>(heap.size_bytes));
        if (budget_extension_available) {
            result.device_local_budget_bytes = saturating_add(
                result.device_local_budget_bytes,
                static_cast<std::uint64_t>(heap.budget_bytes));
            result.device_local_usage_bytes = saturating_add(
                result.device_local_usage_bytes,
                static_cast<std::uint64_t>(heap.usage_bytes));
        }
    }

    if (result.device_local_heap_count == 0
        || result.device_local_heap_size_bytes == 0) {
        return result;
    }

    // A driver that exposes the extension but returns no usable budget must
    // not make the residency budget believe that zero bytes are available.
    // Keep a truthful heap-size fallback and report the extension as unusable
    // for this snapshot.
    if (!budget_extension_available || result.device_local_budget_bytes == 0) {
        result.extension_available = false;
        result.device_local_budget_bytes = result.device_local_heap_size_bytes;
        result.device_local_usage_bytes = 0;
    } else {
        result.extension_available = true;
    }
    result.valid = result.device_local_budget_bytes != 0;
    return result;
}

}  // namespace renderer::device
