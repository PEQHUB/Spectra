#ifndef NATIVE_RENDERER_SCENE_SECTION_PROXY_STAGING_H
#define NATIVE_RENDERER_SCENE_SECTION_PROXY_STAGING_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "section_admission_status.h"
#include "section_store.h"
#include "world_rt_section_payload.h"

namespace renderer::scene {

struct SectionProxyStoreIndex;

struct SectionProxyStagingRequest {
    SectionAdmissionStatus status;
    WorldRtSectionPayload geometry;
    std::string palette_identity_key;
    std::uint64_t palette_sequence_id = 0;
    std::uint64_t palette_resource_generation = 0;
    std::uint64_t section_generation = 0;
    renderer::seam::TerrainWorkRank terrain_work_rank{};
    std::uint64_t world_generation = 0;
    std::uint64_t journal_revision = 0;
};

struct SectionProxyStagingResult {
    bool active_metadata_changed = false;
    std::size_t accepted = 0;
    std::size_t reused = 0;
    std::size_t queued = 0;
    std::size_t skipped = 0;
    // Active slots whose metadata a reuse rewrote.
    std::vector<std::size_t> reused_indices;
    std::vector<std::string> cancel_identity_keys;
    std::vector<NativeSectionProxySlot> pending_slots;
};

SectionProxyStagingResult stage_native_section_proxy_slots(
    std::vector<NativeSectionProxySlot>& active_slots,
    std::vector<SectionProxyStagingRequest> requests,
    std::uint64_t& next_handle,
    std::uint64_t& generation,
    std::uint64_t& access_generation,
    SectionProxyStoreIndex* store_index = nullptr);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_PROXY_STAGING_H
