#include "section_proxy_lifecycle.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "section_proxy_index.h"

namespace renderer::scene {

SectionProxyRetireResult retire_native_section_proxy_slot_at(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::size_t index,
    std::uint64_t& generation,
    SectionProxyStoreIndex* store_index) {
    SectionProxyRetireResult result{};
    if (index >= active_slots.size() || !active_slots[index].active) {
        return result;
    }

    NativeSectionProxySlot& active = active_slots[index];
    if (resident_section_blas_has_physical_handles(active.blas)
        && !resident_section_blas_generation_matches_physical_slot(
            active.blas)) {
        throw std::runtime_error(
            "section-proxy-retire-blas-publication-mismatch");
    }
    result.dimension = active.dimension;
    result.section_key = active.section_key;
    result.retired_index = index;
    // Room first, so nothing below throws; by doubling, as a long teleport retires
    // tens of thousands in one pass.
    if (retired_slots.size() == retired_slots.capacity()) {
        retired_slots.reserve(std::max<std::size_t>(64, retired_slots.capacity() * 2));
    }

    if (store_index != nullptr) {
        forget_active_section_proxy_slot(*store_index, active, index);
    }
    NativeSectionProxySlot retired = std::move(active);
    result.retired = true;
    retired.active = false;
    retired_slots.push_back(std::move(retired));
    active_slots[index] = {};
    ++generation;
    return result;
}

SectionProxyRetireResult retire_native_section_proxy_by_key(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::string_view section_key,
    std::uint64_t& generation,
    SectionProxyStoreIndex* store_index) {
    if (store_index != nullptr) {
        const std::size_t index =
            find_section_proxy_index_by_key(active_slots, *store_index, section_key);
        return retire_native_section_proxy_slot_at(
            active_slots,
            retired_slots,
            index,
            generation,
            store_index);
    }
    for (std::size_t i = 0; i < active_slots.size(); ++i) {
        if (active_slots[i].active && active_slots[i].section_key == section_key) {
            return retire_native_section_proxy_slot_at(
                active_slots,
                retired_slots,
                i,
                generation,
                nullptr);
        }
    }
    return {};
}

SectionProxyRetireResult retire_native_section_proxy_by_identity(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::string_view dimension,
    std::string_view section_key,
    std::uint64_t& generation,
    SectionProxyStoreIndex* store_index) {
    if (store_index != nullptr) {
        const std::size_t index =
            find_section_proxy_index_by_identity(
                active_slots,
                *store_index,
                dimension,
                section_key);
        return retire_native_section_proxy_slot_at(
            active_slots,
            retired_slots,
            index,
            generation,
            store_index);
    }
    for (std::size_t i = 0; i < active_slots.size(); ++i) {
        if (active_slots[i].active
            && section_identity_matches(active_slots[i].dimension, active_slots[i].section_key, dimension, section_key)) {
            return retire_native_section_proxy_slot_at(
                active_slots,
                retired_slots,
                i,
                generation,
                nullptr);
        }
    }
    return {};
}

}  // namespace renderer::scene
