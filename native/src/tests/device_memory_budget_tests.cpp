#include "device/memory_budget.h"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using renderer::device::GpuHeapBudget;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

GpuHeapBudget heap(bool device_local, VkDeviceSize size, VkDeviceSize budget, VkDeviceSize usage) {
    GpuHeapBudget result{};
    result.device_local = device_local;
    result.size_bytes = size;
    result.budget_bytes = budget;
    result.usage_bytes = usage;
    return result;
}

void extension_budget_sums_device_local_heaps() {
    const std::array<GpuHeapBudget, 3> heaps{
        heap(true, 100, 90, 40),
        heap(true, 200, 180, 100),
        heap(false, 400, 300, 50)};
    const auto result = renderer::device::summarize_device_local_memory_budget(heaps, true);
    require(result.valid, "budget snapshot should be valid");
    require(result.extension_available, "extension budget should be marked available");
    require(result.device_local_heap_count == 2, "only device-local heaps should count");
    require(result.device_local_heap_size_bytes == 300, "heap sizes should sum");
    require(result.device_local_budget_bytes == 270, "budgets should sum");
    require(result.device_local_usage_bytes == 140, "usage should sum");
}

void unavailable_extension_uses_heap_size_fallback() {
    const std::array<GpuHeapBudget, 3> heaps{
        heap(true, 100, 80, 40),
        heap(true, 200, 160, 100),
        heap(false, 400, 320, 0)};
    const auto result = renderer::device::summarize_device_local_memory_budget(heaps, false);
    require(result.valid, "heap fallback should be valid");
    require(!result.extension_available, "fallback must not claim extension support");
    require(result.device_local_budget_bytes == 300, "fallback budget should equal local heap size");
    require(result.device_local_usage_bytes == 0, "fallback usage must be unknown, not fabricated");
}

void unusable_extension_budget_falls_back() {
    const std::array<GpuHeapBudget, 2> heaps{
        heap(true, 100, 0, 0),
        heap(true, 200, 0, 0)};
    const auto result = renderer::device::summarize_device_local_memory_budget(heaps, true);
    require(result.valid, "zero extension budget should fall back");
    require(!result.extension_available, "zero extension budget is unusable");
    require(result.device_local_budget_bytes == 300, "zero extension budget should not block all residency");
}

void arithmetic_saturates() {
    const std::array<GpuHeapBudget, 2> heaps{
        heap(true, std::numeric_limits<VkDeviceSize>::max(), 0, 0),
        heap(true, 1, 0, 0)};
    const auto result = renderer::device::summarize_device_local_memory_budget(heaps, false);
    require(
        result.device_local_heap_size_bytes == std::numeric_limits<std::uint64_t>::max(),
        "heap-size aggregation must saturate");
}

}  // namespace

int main() {
    try {
        extension_budget_sums_device_local_heaps();
        unavailable_extension_uses_heap_size_fallback();
        unusable_extension_budget_falls_back();
        arithmetic_saturates();
        return 0;
    } catch (const std::exception& error) {
        (void)error;
        return 1;
    }
}
