#ifndef NATIVE_RENDERER_SCENE_SECTION_PROXY_LIFECYCLE_H
#define NATIVE_RENDERER_SCENE_SECTION_PROXY_LIFECYCLE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "section_store.h"

namespace renderer::scene {

struct SectionProxyStoreIndex;

struct SectionProxyRetireResult {
    bool retired = false;
    std::size_t retired_index = 0;
    std::string dimension;
    std::string section_key;
};

SectionProxyRetireResult retire_native_section_proxy_slot_at(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::size_t index,
    std::uint64_t& generation,
    SectionProxyStoreIndex* store_index = nullptr);

SectionProxyRetireResult retire_native_section_proxy_by_key(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::string_view section_key,
    std::uint64_t& generation,
    SectionProxyStoreIndex* store_index = nullptr);

SectionProxyRetireResult retire_native_section_proxy_by_identity(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<NativeSectionProxySlot>& retired_slots,
    std::string_view dimension,
    std::string_view section_key,
    std::uint64_t& generation,
    SectionProxyStoreIndex* store_index = nullptr);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_PROXY_LIFECYCLE_H
