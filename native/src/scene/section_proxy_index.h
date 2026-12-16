#ifndef NATIVE_RENDERER_SCENE_SECTION_PROXY_INDEX_H
#define NATIVE_RENDERER_SCENE_SECTION_PROXY_INDEX_H

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "section_store.h"

namespace renderer::scene {

// The device bytes a resident section holds: its BLAS storage, vertices and
// opacity micromap.
inline std::uint64_t native_section_proxy_device_bytes(
    const NativeSectionProxySlot& slot) noexcept {
    const std::uint64_t vertex = slot.blas.vertex_allocation_size;
    const std::uint64_t storage = slot.blas.storage_allocation_size;
    const std::uint64_t micromap = slot.blas.micromap_allocation_size;
    return storage > std::numeric_limits<std::uint64_t>::max() - vertex
            || micromap > std::numeric_limits<std::uint64_t>::max() - vertex - storage
        ? std::numeric_limits<std::uint64_t>::max()
        : vertex + storage + micromap;
}

// The active slots of one section column and the device bytes they hold.
struct SectionProxyColumn {
    int section_x = 0;
    int section_z = 0;
    std::uint64_t bytes = 0;
    std::vector<std::size_t> slot_indices;
};

struct SectionProxyDimensionColumns {
    std::string dimension;
    std::unordered_map<std::uint64_t, SectionProxyColumn> columns;
};

struct SectionProxyStoreIndex {
    std::unordered_map<std::string, std::size_t> exact_identity;
    std::unordered_map<std::string, std::deque<std::size_t>> section_key_indices;
    std::deque<std::size_t> inactive_indices;
    std::size_t active_count = 0;
    std::size_t ready_count = 0;
    // Kept with every insert, replacement and retirement, so residency
    // pressure and eviction never scan the slots.
    std::uint64_t active_bytes = 0;
    std::vector<SectionProxyDimensionColumns> dimensions;
};

std::string section_proxy_identity_key(
    std::string_view dimension,
    std::string_view section_key);

SectionProxyStoreIndex build_section_proxy_store_index(
    const std::vector<NativeSectionProxySlot>& slots);

std::size_t find_section_proxy_index_by_identity(
    const std::vector<NativeSectionProxySlot>& slots,
    const SectionProxyStoreIndex& index,
    std::string_view dimension,
    std::string_view section_key);

std::size_t find_section_proxy_index_by_key(
    const std::vector<NativeSectionProxySlot>& slots,
    const SectionProxyStoreIndex& index,
    std::string_view section_key);

void remember_active_section_proxy_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    std::size_t slot_index);

void forget_active_section_proxy_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    std::size_t slot_index);

void reindex_active_section_proxy_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& old_slot,
    const NativeSectionProxySlot& new_slot,
    std::size_t slot_index);

std::size_t take_inactive_section_proxy_index(
    SectionProxyStoreIndex& index,
    const std::vector<NativeSectionProxySlot>& slots);

constexpr std::size_t kInvalidSectionProxyIndex =
    std::numeric_limits<std::size_t>::max();

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_PROXY_INDEX_H
