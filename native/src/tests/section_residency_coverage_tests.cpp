#include "scene/section_residency_coverage.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using renderer::device::DeviceLocalMemoryBudget;
using renderer::scene::NativeSectionProxySlot;
using renderer::scene::SectionResidencyColumnTotals;
using renderer::scene::SectionProxyStoreIndex;
using renderer::scene::SectionResidencyCoveragePolicy;
using renderer::scene::SectionResidencyCoverageStatus;
using renderer::scene::SectionResidencyEvictionPlan;
using renderer::scene::SectionResidencyPinnedRegion;
using renderer::scene::SectionResidencyUsage;

constexpr std::uint64_t k_budget_bytes = 1'000;
constexpr std::uint64_t k_mib = 1024ull * 1024ull;

void require(const bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// A section in column (ring, 0); the camera is in column (0, 0) and pins
// rings up to 2.
NativeSectionProxySlot slot(
    const std::uint64_t id,
    const std::uint64_t bytes,
    const int ring) {
    NativeSectionProxySlot result{};
    result.active = true;
    result.section_x = ring;
    result.section_y = static_cast<int>(id);
    result.section_key = std::to_string(ring) + "," + std::to_string(id) + ",0";
    result.dimension = "overworld";
    result.blas.vertex_allocation_size = bytes;
    return result;
}

// The columns of the slots, as the store index keeps them.
SectionProxyStoreIndex column_index(const std::vector<NativeSectionProxySlot>& slots) {
    SectionProxyStoreIndex index{};
    index.dimensions.push_back({"overworld", {}});
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const std::uint64_t bytes = renderer::scene::native_section_proxy_device_bytes(slots[i]);
        renderer::scene::SectionProxyColumn& column =
            index.dimensions.front().columns[static_cast<std::uint64_t>(slots[i].section_x)];
        column.section_x = slots[i].section_x;
        column.bytes += bytes;
        column.slot_indices.push_back(i);
        index.active_bytes += bytes;
        ++index.active_count;
    }
    return index;
}

// The pool holds `accounted_bytes` of a 1,000-byte budget; the slot table
// has `slot_capacity` slots, none when zero.
SectionResidencyEvictionPlan evictions(
    const std::vector<NativeSectionProxySlot>& slots,
    const std::uint64_t accounted_bytes,
    const bool pressure_was_active,
    const std::uint64_t slot_capacity = 0) {
    const SectionResidencyPinnedRegion pinned{true, "overworld", 0, 0, 2};
    const SectionProxyStoreIndex index = column_index(slots);
    SectionResidencyCoverageStatus pressure = renderer::scene::section_residency_pressure(
        SectionResidencyUsage{
            k_budget_bytes,
            accounted_bytes,
            index.active_bytes,
            index.active_count,
            slot_capacity},
        SectionResidencyCoveragePolicy{},
        pressure_was_active);
    return renderer::scene::plan_section_residency_evictions(
        index,
        pinned,
        std::move(pressure));
}

void test_evicts_whole_columns_farthest_first_and_never_the_pinned_ring() {
    const std::vector<NativeSectionProxySlot> slots{
        slot(1, 300, 0), slot(2, 200, 3), slot(3, 200, 5), slot(4, 125, 9), slot(5, 125, 9)};
    const auto bytes = evictions(slots, 950, false);
    require(bytes.status.planned_reclaim_bytes == 150, "bytes reclaim to the low watermark");
    require(bytes.victim_indices == std::vector<std::size_t>{3, 4},
        "the outermost column goes whole");
    require(bytes.nearest_victim_ring == 9, "the nearest evicted ring is reported");

    const auto sections = evictions(slots, 0, false, 3);
    require(sections.status.planned_reclaim_section_count == 3,
        "sections reclaim to the low watermark of the slot table");
    require(sections.victim_indices == std::vector<std::size_t>{3, 4, 2},
        "columns go outermost ring first");
    require(sections.nearest_victim_ring == 5, "the nearest evicted ring is reported");
    const SectionResidencyCoverageStatus no_byte_budget = renderer::scene::section_residency_pressure(
        SectionResidencyUsage{0, 0, 0, 5, 3},
        SectionResidencyCoveragePolicy{},
        false);
    require(no_byte_budget.pressure_active && no_byte_budget.planned_reclaim_section_count == 3,
        "the slot table presses without a known byte budget");

    const auto everything = evictions(slots, 0, false, 1);
    require(everything.victim_indices.size() == 4 && everything.status.capacity_limited,
        "the pinned ring stays when nothing else is left");
}

void test_policy_hysteresis_does_not_thrash_between_watermarks() {
    std::vector<NativeSectionProxySlot> slots{slot(1, 850, 4)};
    const auto idle = evictions(slots, 850, false);
    require(!idle.status.pressure_active, "pressure should not start below high watermark");
    const auto draining = evictions(slots, 850, true);
    require(draining.status.pressure_active, "active pressure should drain until low watermark");
    require(draining.status.planned_reclaim_bytes == 50, "hysteresis should retain an exact drain target");
    const auto retiring = evictions(std::vector<NativeSectionProxySlot>{slot(1, 100, 4)}, 950, true);
    require(retiring.status.pressure_active && retiring.victim_indices.empty(),
        "bytes already retired are not reclaimed again");
}

void test_horizon_grows_only_while_the_next_ring_fits_the_low_watermark() {
    // 40 resident columns of 10 bytes and 2 sections each: ring 2's 16
    // columns are estimated at 160 bytes and 32 sections.
    const SectionResidencyColumnTotals columns{40, 80, 400};
    const SectionResidencyCoveragePolicy policy{};
    const auto fits = [&](const SectionResidencyUsage& usage) {
        return renderer::scene::section_residency_ring_fits(usage, policy, columns, 2);
    };
    require(fits(SectionResidencyUsage{1000, 900, 640, 0, 0}),
        "a ring that lands on the byte low watermark fits");
    require(!fits(SectionResidencyUsage{1000, 900, 641, 0, 0}),
        "a ring past the byte low watermark does not");
    require(fits(SectionResidencyUsage{0, 0, 0, 48, 100}),
        "a ring that lands on the slot low watermark fits without a byte budget");
    require(!fits(SectionResidencyUsage{1000, 0, 0, 49, 100}),
        "a ring past the slot low watermark does not");
    require(!fits(SectionResidencyUsage{}), "no known limit, no growth");
}

void test_required_local_pressure_is_capacity_limited() {
    std::vector<NativeSectionProxySlot> slots{slot(1, 850, 0)};
    const auto plan = evictions(slots, 950, false);
    require(plan.victim_indices.empty(), "required-local section must never be selected as victim");
    require(plan.status.capacity_limited, "unreclaimable pinned pressure must be capacity-limited");
}

void test_section_byte_limit_shares_only_the_headroom_beyond_the_reserve() {
    DeviceLocalMemoryBudget live{};
    live.valid = true;
    live.extension_available = true;
    live.device_local_budget_bytes = 8192 * k_mib;
    live.device_local_usage_bytes = 3072 * k_mib;
    require(
        renderer::scene::section_residency_byte_limit(live, 1024 * k_mib)
            == (1024 + (8192 - 3072 - 512) / 2) * k_mib,
        "the pool may grow by half the headroom beyond the reserve");
    live.device_local_usage_bytes = 7936 * k_mib;
    require(
        renderer::scene::section_residency_byte_limit(live, 1024 * k_mib) == 1024 * k_mib,
        "inside the reserve the pool may not grow");

    DeviceLocalMemoryBudget fallback{};
    fallback.valid = true;
    fallback.device_local_budget_bytes = 4608 * k_mib;
    const std::uint64_t first =
        renderer::scene::section_residency_byte_limit(fallback, 0);
    require(first == 1024 * k_mib, "a heap-size fallback shares a quarter beyond the reserve");
    require(
        renderer::scene::section_residency_byte_limit(fallback, first) == first,
        "a heap-size fallback never ratchets upward");

    require(
        renderer::scene::section_residency_byte_limit(DeviceLocalMemoryBudget{}, 1) == 0,
        "an unknown budget sets no limit");
}

}  // namespace

int main() {
    try {
        test_evicts_whole_columns_farthest_first_and_never_the_pinned_ring();
        test_policy_hysteresis_does_not_thrash_between_watermarks();
        test_required_local_pressure_is_capacity_limited();
        test_horizon_grows_only_while_the_next_ring_fits_the_low_watermark();
        test_section_byte_limit_shares_only_the_headroom_beyond_the_reserve();
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}
