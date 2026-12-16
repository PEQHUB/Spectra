#include "scene_async/scene_residency_gpu_pool.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

void require(const bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_lease_is_move_only() {
    static_assert(
        !std::is_copy_constructible_v<renderer::scene_async::SceneResidencyGpuPoolLease>);
    static_assert(
        !std::is_copy_assignable_v<renderer::scene_async::SceneResidencyGpuPoolLease>);
    static_assert(
        std::is_nothrow_move_constructible_v<
            renderer::scene_async::SceneResidencyGpuPoolLease>);
}

void test_multi_section_arena_has_one_staging_span_and_unique_scratch_ranges() {
    const std::vector<renderer::scene_async::SceneResidencyGpuArenaRequest> requests{
        {36, 257},
        {52, 511},
        {20, 128},
    };
    const auto plan = renderer::scene_async::plan_scene_residency_gpu_arena(
        requests,
        256);
    require(plan.slices.size() == 3, "all sections need one arena slice");
    require(plan.slices[0].staging_offset == 0, "first staging range starts at zero");
    require(plan.slices[1].staging_offset == 36, "staging ranges pack at copy alignment");
    require(plan.slices[2].staging_offset == 88, "third staging range follows the second");
    require(plan.staging_bytes == 108, "one staging arena should cover all vertices");
    require(plan.slices[0].scratch_offset == 0, "first scratch range starts at zero");
    require(plan.slices[1].scratch_offset == 512, "second scratch range is uniquely aligned");
    require(plan.slices[2].scratch_offset == 1024, "third scratch range is uniquely aligned");
    require(plan.scratch_payload_bytes == 1152, "scratch payload should cover all builds");
    require(
        plan.scratch_allocation_bytes == 1407,
        "scratch allocation should include only base-address alignment slack");
}

void test_pool_growth_reuses_capacity_and_doubles_without_overflow() {
    using renderer::scene_async::scene_residency_gpu_pool_growth_capacity;
    require(
        scene_residency_gpu_pool_growth_capacity(0, 300) == 512,
        "first arena allocation should round to a reusable power-of-two capacity");
    require(
        scene_residency_gpu_pool_growth_capacity(512, 400) == 512,
        "an existing arena should be reused when it already fits");
    require(
        scene_residency_gpu_pool_growth_capacity(512, 513) == 1024,
        "arena growth should amortize later batches");
    const VkDeviceSize near_max = std::numeric_limits<VkDeviceSize>::max() - 4;
    require(
        scene_residency_gpu_pool_growth_capacity(near_max, near_max + 1) == near_max + 1,
        "growth near the integer limit should return the exact request without wrapping");
}

void test_invalid_or_overflowing_layout_fails_closed() {
    bool zero_failed = false;
    try {
        (void)renderer::scene_async::plan_scene_residency_gpu_arena({{0, 1}}, 256);
    } catch (const std::invalid_argument&) {
        zero_failed = true;
    }
    require(zero_failed, "zero-sized arena regions must fail");

    bool overflow_failed = false;
    try {
        (void)renderer::scene_async::plan_scene_residency_gpu_arena(
            {{std::numeric_limits<VkDeviceSize>::max(), 1}, {4, 1}},
            256);
    } catch (const std::overflow_error&) {
        overflow_failed = true;
    }
    require(overflow_failed, "arena layout arithmetic must fail before wrapping");
}

}  // namespace

int main() {
    try {
        test_lease_is_move_only();
        test_multi_section_arena_has_one_staging_span_and_unique_scratch_ranges();
        test_pool_growth_reuses_capacity_and_doubles_without_overflow();
        test_invalid_or_overflowing_layout_fails_closed();
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}
