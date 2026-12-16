#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "frame/chunk_publish_budget.h"
#include "scene/section_authority.h"
#include "scene/section_proxy_lifecycle.h"
#include "scene/section_proxy_publication.h"
#include "scene/section_store.h"

namespace renderer::scene {
class SectionProxyStore;
}

namespace renderer::scene_async {

class SceneResidencyGpuLane;
class SectionPaletteAdmissionLane;

using ChunkPublicationBudgetFn =
    renderer::frame::ChunkReadyPublishBudgets (*)(void* user);
using ChunkPublicationStringFn = void (*)(void* user, const std::string& text);
using ChunkPublicationRequireDeviceFn = void (*)(void* user, const char* where);
using ChunkPublicationLogHitchFn =
    void (*)(
        void* user,
        std::string_view stage,
        std::uint64_t elapsed_micros,
        std::string_view detail);
using ChunkPublicationAuthorityFn =
    renderer::scene::SectionAuthorityDecision (*)(
        void* user,
        std::string_view section_key,
        renderer::scene::SectionSourcePath source_path);

struct ChunkPublicationPump {
    SectionPaletteAdmissionLane* palette_lane = nullptr;
    SceneResidencyGpuLane* residency_lane = nullptr;
    renderer::scene::SectionProxyStore* proxy_store = nullptr;
    std::size_t section_capacity = 0;
    std::size_t palette_stage_batch_size = 16;
    void* callback_user = nullptr;
    ChunkPublicationBudgetFn budgets = nullptr;
    ChunkPublicationStringFn mark_device_blocked = nullptr;
    ChunkPublicationRequireDeviceFn require_device_ready = nullptr;
    ChunkPublicationStringFn log_line = nullptr;
    ChunkPublicationLogHitchFn log_hitch = nullptr;
    ChunkPublicationAuthorityFn section_authority = nullptr;
    renderer::scene::SectionProxySlotDestroyer destroy_proxy_slot = nullptr;
};

void publish_ready_section_palette_admissions(ChunkPublicationPump& pump);
void publish_ready_native_section_proxy_resources(ChunkPublicationPump& pump);
// Publication evicts under residency pressure, but with every build refused
// by the budget nothing publishes: this evicts on its own.
void relieve_native_section_proxy_residency_pressure(ChunkPublicationPump& pump);

}  // namespace renderer::scene_async
