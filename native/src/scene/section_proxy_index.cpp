#include "section_proxy_index.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <type_traits>
#include <utility>

#include "section_trace_readiness.h"

namespace renderer::scene {
namespace {

bool slot_matches_identity(
    const std::vector<NativeSectionProxySlot>& slots,
    std::size_t index,
    std::string_view dimension,
    std::string_view section_key) {
    return index < slots.size()
        && slots[index].active
        && section_identity_matches(
            slots[index].dimension,
            slots[index].section_key,
            dimension,
            section_key);
}

std::uint64_t column_key(const int section_x, const int section_z) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(section_x)) << 32u)
        | static_cast<std::uint64_t>(static_cast<std::uint32_t>(section_z));
}

std::uint64_t replace_bytes(
    const std::uint64_t total,
    const std::uint64_t removed,
    const std::uint64_t added) noexcept {
    return (total > removed ? total - removed : 0u) + added;
}

SectionProxyColumn* find_column(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot) noexcept {
    for (SectionProxyDimensionColumns& dimension : index.dimensions) {
        if (dimension.dimension == slot.dimension) {
            const auto column = dimension.columns.find(
                column_key(slot.section_x, slot.section_z));
            return column == dimension.columns.end() ? nullptr : &column->second;
        }
    }
    return nullptr;
}

// Adds the slot to its column. A failure leaves the columns as they were,
// apart from an empty entry for a dimension not seen before.
void add_column_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    const std::size_t slot_index) {
    auto dimension = std::find_if(
        index.dimensions.begin(),
        index.dimensions.end(),
        [&](const SectionProxyDimensionColumns& entry) {
            return entry.dimension == slot.dimension;
        });
    if (dimension == index.dimensions.end()) {
        index.dimensions.push_back(SectionProxyDimensionColumns{slot.dimension, {}});
        dimension = std::prev(index.dimensions.end());
    }
    const auto [column, inserted] = dimension->columns.try_emplace(
        column_key(slot.section_x, slot.section_z));
    try {
        column->second.slot_indices.push_back(slot_index);
    } catch (...) {
        if (inserted) {
            dimension->columns.erase(column);
        }
        throw;
    }
    const std::uint64_t bytes = native_section_proxy_device_bytes(slot);
    column->second.section_x = slot.section_x;
    column->second.section_z = slot.section_z;
    column->second.bytes = replace_bytes(column->second.bytes, 0u, bytes);
    index.active_bytes = replace_bytes(index.active_bytes, 0u, bytes);
}

void remove_column_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    const std::size_t slot_index) noexcept {
    const std::uint64_t bytes = native_section_proxy_device_bytes(slot);
    index.active_bytes = replace_bytes(index.active_bytes, bytes, 0u);
    for (SectionProxyDimensionColumns& dimension : index.dimensions) {
        if (dimension.dimension != slot.dimension) {
            continue;
        }
        const auto column = dimension.columns.find(
            column_key(slot.section_x, slot.section_z));
        if (column == dimension.columns.end()) {
            return;
        }
        std::vector<std::size_t>& indices = column->second.slot_indices;
        indices.erase(
            std::remove(indices.begin(), indices.end(), slot_index),
            indices.end());
        column->second.bytes = replace_bytes(column->second.bytes, bytes, 0u);
        if (indices.empty()) {
            dimension.columns.erase(column);
        }
        return;
    }
}

void add_active_slot_mapping(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    std::size_t slot_index) {
    std::string identity;
    const bool has_exact_identity = !slot.dimension.empty();
    if (has_exact_identity) {
        identity = section_proxy_identity_key(slot.dimension, slot.section_key);
    }

    const auto existing_section = index.section_key_indices.find(slot.section_key);
    const bool section_mapping_exists =
        existing_section != index.section_key_indices.end();
    std::deque<std::size_t> updated_indices = section_mapping_exists
        ? existing_section->second
        : std::deque<std::size_t>{};
    updated_indices.erase(
        std::remove(updated_indices.begin(), updated_indices.end(), slot_index),
        updated_indices.end());
    updated_indices.push_back(slot_index);

    auto exact = index.exact_identity.end();
    bool exact_inserted = false;
    bool exact_replaced = false;
    std::size_t previous_exact_slot = 0u;
    try {
        if (has_exact_identity) {
            const auto inserted = index.exact_identity.emplace(
                std::move(identity),
                slot_index);
            exact = inserted.first;
            exact_inserted = inserted.second;
            if (!exact_inserted) {
                previous_exact_slot = exact->second;
                exact->second = slot_index;
                exact_replaced = true;
            }
        }

        // Commit the section-key side last. Replacing an existing deque is a
        // no-throw swap; a failed insertion has no effect on this map. The
        // catch below restores the exact map, giving callers a strong index
        // transaction without copying the complete store on every insert.
        if (section_mapping_exists) {
            existing_section->second.swap(updated_indices);
        } else {
            index.section_key_indices.emplace(
                slot.section_key,
                std::move(updated_indices));
        }
    } catch (...) {
        if (exact_inserted) {
            index.exact_identity.erase(exact);
        } else if (exact_replaced) {
            exact->second = previous_exact_slot;
        }
        throw;
    }
}

void index_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    std::size_t slot_index) {
    if (!slot.active) {
        index.inactive_indices.push_back(slot_index);
        return;
    }

    ++index.active_count;
    if (section_proxy_trace_resources_ready(slot)) {
        ++index.ready_count;
    }
    if (!slot.dimension.empty()) {
        index.exact_identity.emplace(
            section_proxy_identity_key(slot.dimension, slot.section_key),
            slot_index);
    }
    index.section_key_indices[slot.section_key].push_back(slot_index);
    add_column_slot(index, slot, slot_index);
}

void remove_active_slot_mapping(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    std::size_t slot_index) {
    // Resolve every potentially-throwing key and lookup before mutating either
    // map. Erasure and deque compaction below move only size_t values.
    auto exact = index.exact_identity.end();
    if (!slot.dimension.empty()) {
        const std::string identity = section_proxy_identity_key(slot.dimension, slot.section_key);
        exact = index.exact_identity.find(identity);
    }
    const auto by_section = index.section_key_indices.find(slot.section_key);
    if (exact != index.exact_identity.end() && exact->second == slot_index) {
        index.exact_identity.erase(exact);
    }
    if (by_section != index.section_key_indices.end()) {
        std::deque<std::size_t>& indices = by_section->second;
        indices.erase(
            std::remove(indices.begin(), indices.end(), slot_index),
            indices.end());
        if (indices.empty()) {
            index.section_key_indices.erase(by_section);
        }
    }
}

}  // namespace

std::string section_proxy_identity_key(
    std::string_view dimension,
    std::string_view section_key) {
    std::string key;
    key.reserve(dimension.size() + 1u + section_key.size());
    key.append(dimension);
    key.push_back('|');
    key.append(section_key);
    return key;
}

SectionProxyStoreIndex build_section_proxy_store_index(
    const std::vector<NativeSectionProxySlot>& slots) {
    SectionProxyStoreIndex index{};
    index.exact_identity.reserve(slots.size());
    index.section_key_indices.reserve(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        index_slot(index, slots[i], i);
    }
    return index;
}

std::size_t find_section_proxy_index_by_identity(
    const std::vector<NativeSectionProxySlot>& slots,
    const SectionProxyStoreIndex& index,
    std::string_view dimension,
    std::string_view section_key) {
    if (!dimension.empty()) {
        const auto exact = index.exact_identity.find(
            section_proxy_identity_key(dimension, section_key));
        if (exact != index.exact_identity.end()) {
            if (slot_matches_identity(slots, exact->second, dimension, section_key)) {
                return exact->second;
            }
        }
    }

    const auto by_section = index.section_key_indices.find(std::string(section_key));
    if (by_section == index.section_key_indices.end()) {
        return kInvalidSectionProxyIndex;
    }
    for (const std::size_t candidate : by_section->second) {
        if (slot_matches_identity(slots, candidate, dimension, section_key)) {
            return candidate;
        }
    }
    return kInvalidSectionProxyIndex;
}

std::size_t find_section_proxy_index_by_key(
    const std::vector<NativeSectionProxySlot>& slots,
    const SectionProxyStoreIndex& index,
    std::string_view section_key) {
    const auto by_section = index.section_key_indices.find(std::string(section_key));
    if (by_section == index.section_key_indices.end()) {
        return kInvalidSectionProxyIndex;
    }
    for (const std::size_t candidate : by_section->second) {
        if (candidate < slots.size()
            && slots[candidate].active
            && slots[candidate].section_key == section_key) {
            return candidate;
        }
    }
    return kInvalidSectionProxyIndex;
}

void remember_active_section_proxy_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    std::size_t slot_index) {
    if (!slot.active) {
        return;
    }
    add_column_slot(index, slot, slot_index);
    try {
        add_active_slot_mapping(index, slot, slot_index);
    } catch (...) {
        remove_column_slot(index, slot, slot_index);
        throw;
    }
    ++index.active_count;
    if (section_proxy_trace_resources_ready(slot)) {
        ++index.ready_count;
    }
}

void forget_active_section_proxy_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& slot,
    std::size_t slot_index) {
    if (!slot.active) {
        return;
    }
    // Reserve the only potentially growing mutation first. If identity-key
    // construction then fails, restore the queue before propagating so the
    // still-active slot retains an exact index.
    index.inactive_indices.push_back(slot_index);
    try {
        remove_active_slot_mapping(index, slot, slot_index);
    } catch (...) {
        index.inactive_indices.pop_back();
        throw;
    }
    remove_column_slot(index, slot, slot_index);
    if (index.active_count > 0u) {
        --index.active_count;
    }
    if (section_proxy_trace_resources_ready(slot) && index.ready_count > 0u) {
        --index.ready_count;
    }
}

void reindex_active_section_proxy_slot(
    SectionProxyStoreIndex& index,
    const NativeSectionProxySlot& old_slot,
    const NativeSectionProxySlot& new_slot,
    std::size_t slot_index) {
    const bool old_ready = section_proxy_trace_resources_ready(old_slot);
    const bool new_ready = section_proxy_trace_resources_ready(new_slot);
    if (old_slot.active
        && new_slot.active
        && old_slot.dimension == new_slot.dimension
        && old_slot.section_key == new_slot.section_key
        && old_slot.section_x == new_slot.section_x
        && old_slot.section_z == new_slot.section_z) {
        // Replacement keeps the same dimension-qualified identity, column and
        // slot index. Its lookup maps are already exact; only readiness and
        // bytes can change. This common product path is allocation-free and
        // therefore cannot leave a partially rewritten index before owner
        // publication.
        if (old_ready && !new_ready && index.ready_count > 0u) {
            --index.ready_count;
        } else if (!old_ready && new_ready) {
            ++index.ready_count;
        }
        const std::uint64_t old_bytes = native_section_proxy_device_bytes(old_slot);
        const std::uint64_t new_bytes = native_section_proxy_device_bytes(new_slot);
        if (SectionProxyColumn* column = find_column(index, old_slot)) {
            column->bytes = replace_bytes(column->bytes, old_bytes, new_bytes);
        }
        index.active_bytes = replace_bytes(index.active_bytes, old_bytes, new_bytes);
        return;
    }
    // Identity-changing replacement is not the frame-time product path. Stage
    // it against a private index so allocation failure cannot expose a
    // remove-then-add split state. The same-identity fast path above remains
    // allocation-free.
    SectionProxyStoreIndex staged = index;
    if (old_slot.active) {
        remove_active_slot_mapping(staged, old_slot, slot_index);
        remove_column_slot(staged, old_slot, slot_index);
    }
    if (old_slot.active && !new_slot.active && index.active_count > 0u) {
        --staged.active_count;
    } else if (!old_slot.active && new_slot.active) {
        ++staged.active_count;
    }
    if (old_ready && !new_ready && index.ready_count > 0u) {
        --staged.ready_count;
    } else if (!old_ready && new_ready) {
        ++staged.ready_count;
    }
    if (new_slot.active) {
        add_active_slot_mapping(staged, new_slot, slot_index);
        add_column_slot(staged, new_slot, slot_index);
    }
    static_assert(std::is_nothrow_move_assignable_v<SectionProxyStoreIndex>);
    index = std::move(staged);
}

std::size_t take_inactive_section_proxy_index(
    SectionProxyStoreIndex& index,
    const std::vector<NativeSectionProxySlot>& slots) {
    while (!index.inactive_indices.empty()) {
        const std::size_t candidate = index.inactive_indices.front();
        index.inactive_indices.pop_front();
        if (candidate < slots.size() && !slots[candidate].active) {
            return candidate;
        }
    }
    return kInvalidSectionProxyIndex;
}

}  // namespace renderer::scene
