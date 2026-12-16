#include "scene_async/chunk_publication_pump.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <utility>
#include <vector>

#include "scene/section_proxy_staging.h"
#include "scene/section_proxy_store.h"
#include "scene_async/scene_residency_gpu_lane.h"
#include "scene_async/section_palette_admission_lane.h"

#include <exception>
#include "scene_async/chunk_publication_pump_internal.h"

namespace renderer::scene_async {
using namespace chunk_publication_detail;
namespace {
struct PaletteStageBatchStats {
    std::size_t staged = 0;
    std::size_t enqueued = 0;
};

std::uint64_t positive_primitive_count(const int quad_count) {
    return static_cast<std::uint64_t>(std::max(0, quad_count)) * 2u;
}

// Textures are in the generation's texture store, not the section.
std::uint64_t palette_admission_payload_bytes(
    const SectionPaletteReadyAdmission& item) {
    return static_cast<std::uint64_t>(
        item.admission.geometry.vertices.size() * sizeof(float)
        + item.admission.geometry.materials.size() * sizeof(std::int32_t)
        + item.admission.geometry.uvs.size() * sizeof(float)
        + item.admission.geometry.texture_slots.size() * sizeof(std::uint32_t));
}

PaletteStageBatchStats flush_palette_staging_batch(
    ChunkPublicationPump& pump,
    std::vector<renderer::scene::SectionProxyStagingRequest>& staging_requests) {
    if (staging_requests.empty()) {
        return {};
    }
    pump.require_device_ready(pump.callback_user, "stageReadySectionPaletteAdmissions");
    renderer::scene::SectionProxyStagingResult staged =
        pump.palette_lane->stage_current(*pump.proxy_store, std::move(staging_requests));
    staging_requests.clear();
    pump.residency_lane->remove_identities(staged.cancel_identity_keys);
    std::vector<SceneResidencyCandidate> candidates;
    candidates.reserve(staged.pending_slots.size());
    for (renderer::scene::NativeSectionProxySlot& pending : staged.pending_slots) {
        candidates.push_back(SceneResidencyCandidate{std::move(pending)});
    }
    const std::size_t staged_count = staged.pending_slots.size();
    const std::size_t enqueued_count = candidates.size();
    pump.residency_lane->enqueue_many(std::move(candidates));
    return PaletteStageBatchStats{staged_count, enqueued_count};
}

class ScopedReadyReservationRelease {
public:
    ScopedReadyReservationRelease(SectionPaletteAdmissionLane& lane,
        SectionPaletteReadyAdmission& admission) noexcept : lane_(lane), admission_(admission) {}
    ~ScopedReadyReservationRelease() noexcept(false) {
        // Surface normal cleanup failures; preserve an already-failing frame.
        if (std::uncaught_exceptions() == 0) lane_.release_ready_reservation(admission_);
        else { try { lane_.release_ready_reservation(admission_); } catch (...) {} }
    }
private:
    SectionPaletteAdmissionLane& lane_;
    SectionPaletteReadyAdmission& admission_;
};

class ScopedReadyReservationBatchRelease {
public:
    ScopedReadyReservationBatchRelease(SectionPaletteAdmissionLane& lane,
        std::deque<SectionPaletteReadyAdmission>& admissions) noexcept
        : lane_(lane), admissions_(admissions) {}
    ~ScopedReadyReservationBatchRelease() noexcept(false) {
        for (auto& admission : admissions_) {
            if (std::uncaught_exceptions() == 0) lane_.release_ready_reservation(admission);
            else { try { lane_.release_ready_reservation(admission); } catch (...) {} }
        }
    }
private:
    SectionPaletteAdmissionLane& lane_;
    std::deque<SectionPaletteReadyAdmission>& admissions_;
};
}  // namespace

void publish_ready_section_palette_admissions(ChunkPublicationPump& pump) {
    require_pump(pump);
    ScopedPublishPerf publish_perf{
        pump,
        "section-palette-publish"};
    std::deque<SectionPaletteReadyAdmission> ready;
    ScopedReadyReservationBatchRelease release_ready{*pump.palette_lane, ready};
    std::size_t ready_backlog = 0;
    std::size_t publish_budget = 0;
    std::uint64_t publish_wall_budget_micros = 0;
    std::size_t publish_count = 0;
    const SectionPaletteReadyQueueSnapshot ready_snapshot =
        pump.palette_lane->ready_snapshot();
    const renderer::frame::ChunkReadyPublishBudgets budgets =
        pump.budgets(pump.callback_user);
    ready_backlog = static_cast<std::size_t>(ready_snapshot.ready_count);
    publish_budget = budgets.palette_ready_publish_budget;
    publish_wall_budget_micros = budgets.palette_ready_publish_wall_budget_micros;
    publish_count = std::min(publish_budget, ready_backlog);
    std::vector<renderer::scene::SectionProxyStagingRequest> staging_requests;
    const std::size_t stage_batch_size =
        wall_limited_publish_window_size(
            std::max<std::size_t>(1, pump.palette_stage_batch_size),
            publish_wall_budget_micros);
    const std::size_t drain_window_size = std::min(publish_count, stage_batch_size);
    staging_requests.reserve(stage_batch_size);
    std::deque<SectionPaletteReadyAdmission> wall_deferred_ready;
    ScopedReadyReservationBatchRelease release_wall_deferred_ready{*pump.palette_lane, wall_deferred_ready};
    std::deque<SectionPaletteReadyAdmission> cost_deferred_ready;
    ScopedReadyReservationBatchRelease release_cost_deferred_ready{*pump.palette_lane, cost_deferred_ready};
    std::size_t staged_slot_count = 0;
    std::size_t enqueued_candidate_count = 0;
    std::size_t stage_batch_count = 0;
    std::size_t drained_count = 0;
    std::size_t cost_deferred_count = 0;
    std::size_t forced_cost_publish_count = 0;
    std::uint64_t published_primitive_count = 0;
    std::uint64_t published_payload_bytes = 0;
    std::size_t product_candidate_count = 0;
    std::size_t attempted_ready_count = 0;
    bool defer_remaining_ready = false;
    const auto publish_started = std::chrono::steady_clock::now();
    std::size_t processed_count = 0;
    std::size_t remaining_publish_count = publish_count;
    auto flush_pending_staging_requests = [&]() {
        if (staging_requests.empty()) {
            return;
        }
        const PaletteStageBatchStats stats =
            flush_palette_staging_batch(pump, staging_requests);
        staged_slot_count += stats.staged;
        enqueued_candidate_count += stats.enqueued;
        ++stage_batch_count;
    };
    while (!defer_remaining_ready && remaining_publish_count > 0) {
        ready = pump.palette_lane->drain_ready(
            std::min(remaining_publish_count, drain_window_size));
        if (ready.empty()) {
            break;
        }
        remaining_publish_count -= std::min(remaining_publish_count, ready.size());
        drained_count += ready.size();
        for (SectionPaletteReadyAdmission& item : ready) {
            ScopedReadyReservationRelease release_item{*pump.palette_lane, item};
            if (defer_remaining_ready
                || (attempted_ready_count > 0
                    && elapsed_micros(publish_started) >= publish_wall_budget_micros)) {
                flush_pending_staging_requests();
                wall_deferred_ready.push_back(std::move(item));
                defer_remaining_ready = true;
                continue;
            }
            ++attempted_ready_count;
            ++processed_count;
            const int admission_quad_count = item.admission.geometry.quad_count;
            const std::size_t admission_texture_count =
                item.admission.geometry.texture_slots.size();
            const std::uint64_t admission_vertex_bytes =
                static_cast<std::uint64_t>(item.admission.geometry.vertices.size() * sizeof(float));
            const std::uint64_t admission_hit_data_bytes =
                static_cast<std::uint64_t>(
                    item.admission.geometry.materials.size() * sizeof(std::int32_t)
                    + item.admission.geometry.uvs.size() * sizeof(float));
            pump.require_device_ready(pump.callback_user, "publishReadySectionPaletteAdmission");
            if (!pump.palette_lane->sequence_current(item.identity_key, item.sequence_id)) {
                const std::uint64_t skip_count =
                    pump.palette_lane->note_publish_stale_skip();
                if (should_log_count(skip_count)) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PUBLISH_SKIP count="
                        + std::to_string(skip_count)
                        + " section=" + item.section_key
                        + " reason=stale-ready"
                        + " sequence=" + std::to_string(item.sequence_id));
                }
                continue;
            }
            if (!pump.palette_lane->resource_generation_current(item.resource_generation)) {
                const std::uint64_t skip_count =
                    pump.palette_lane->note_publish_stale_skip();
                if (should_log_count(skip_count)) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PUBLISH_SKIP count="
                        + std::to_string(skip_count)
                        + " section=" + item.section_key
                        + " reason=stale-resource-generation"
                        + " resourceGeneration=" + std::to_string(item.resource_generation));
                }
                continue;
            }
            if (!pump.palette_lane->compiled_ready_current(item)) {
                const auto skip_count = pump.palette_lane->note_publish_stale_skip();
                if (should_log_count(skip_count)) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PUBLISH_SKIP count="
                        + std::to_string(skip_count) + " section=" + item.section_key
                        + " reason=stale-journal-revision"
                        + " revision=" + std::to_string(item.journal_revision));
                }
                continue;
            }
            const renderer::scene::SectionAuthorityDecision authority =
                pump.section_authority(
                    pump.callback_user,
                    item.section_key,
                    renderer::scene::SectionSourcePath::NativePalette);
            if (authority.authority == renderer::scene::SectionAuthority::Reject) {
                const std::uint64_t skip_count =
                    pump.palette_lane->note_publish_authority_skip();
                if (should_log_count(skip_count)) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PUBLISH_SKIP count="
                        + std::to_string(skip_count)
                        + " section=" + item.section_key
                        + " reason=authority-reject");
                }
            } else if (!item.admission.available) {
                const std::uint64_t skip_count =
                    pump.palette_lane->note_publish_empty_skip();
                if (should_log_count(skip_count)) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PUBLISH_SKIP count="
                        + std::to_string(skip_count)
                        + " section=" + item.section_key
                        + " reason=empty-admission"
                        + " authority=" + renderer::scene::section_authority_name(authority.authority)
                        + " product=" + (authority.product_proxy_admit ? std::string("true") : std::string("false")));
                }
                if (authority.product_proxy_admit) {
                    pump.palette_lane->retire_no_surface_current(
                        *pump.proxy_store, item);
                }
            } else if (!authority.product_proxy_admit) {
                const std::uint64_t skip_count =
                    pump.palette_lane->note_publish_diagnostic_skip();
                if (should_log_count(skip_count)) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PUBLISH_SKIP count="
                        + std::to_string(skip_count)
                        + " section=" + item.section_key
                        + " reason=diagnostic-only"
                        + " quads=" + std::to_string(item.admission.geometry.quad_count)
                        + " authority=" + renderer::scene::section_authority_name(authority.authority));
                }
            } else {
                const std::uint64_t admission_primitive_count =
                    positive_primitive_count(admission_quad_count);
                const std::uint64_t admission_payload_bytes =
                    palette_admission_payload_bytes(item);
                const bool no_product_progress_yet =
                    product_candidate_count == 0
                    && staged_slot_count == 0
                    && staging_requests.empty();
                const bool exceeds_publish_cost_budget =
                    budget_would_exceed(
                        published_primitive_count,
                        admission_primitive_count,
                        budgets.palette_ready_publish_primitive_budget)
                    || budget_would_exceed(
                        published_payload_bytes,
                        admission_payload_bytes,
                        budgets.palette_ready_publish_payload_byte_budget);
                const bool force_single_oversized_publish =
                    exceeds_publish_cost_budget
                    && no_product_progress_yet;
                if (exceeds_publish_cost_budget && !force_single_oversized_publish) {
                    --processed_count;
                    ++cost_deferred_count;
                    flush_pending_staging_requests();
                    cost_deferred_ready.push_back(std::move(item));
                    continue;
                }
                if (force_single_oversized_publish) {
                    ++forced_cost_publish_count;
                }
                if (!no_product_progress_yet
                    && attempted_ready_count > 0
                    && elapsed_micros(publish_started) >= publish_wall_budget_micros) {
                    --processed_count;
                    flush_pending_staging_requests();
                    wall_deferred_ready.push_back(std::move(item));
                    defer_remaining_ready = true;
                    continue;
                }
                const std::uint64_t current_published_count =
                    pump.palette_lane->published_count();
                if (current_published_count <= 4
                    || (current_published_count & (current_published_count - 1)) == 0) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PRODUCT_ENQUEUE section=" + item.section_key
                        + " quads=" + std::to_string(admission_quad_count));
                }
                staging_requests.push_back(
                    renderer::scene::SectionProxyStagingRequest{
                        std::move(item.admission.status),
                        std::move(item.admission.geometry),
                        item.identity_key,
                        item.sequence_id,
                        item.resource_generation,
                        item.section_generation,
                        item.terrain_work_rank,
                        item.world_generation,
                        item.journal_revision});
                published_primitive_count += admission_primitive_count;
                published_payload_bytes += admission_payload_bytes;
                ++product_candidate_count;
                if (force_single_oversized_publish) {
                    flush_pending_staging_requests();
                    defer_remaining_ready = true;
                }
                if (staging_requests.size() >= stage_batch_size
                    || elapsed_micros(publish_started) >= publish_wall_budget_micros) {
                    flush_pending_staging_requests();
                }
            }
            const std::uint64_t published_count =
                pump.palette_lane->note_published();
            if (published_count <= 4
                || (published_count & (published_count - 1)) == 0) {
                log_line(pump, "NATIVE_RENDERER_SECTION_PALETTE_PUBLISHED count="
                    + std::to_string(published_count)
                    + " section=" + item.section_key);
            }
            log_hitch(
                pump,
                "section-palette-async-admission",
                item.elapsed_micros,
                "section=" + item.section_key
                    + ":quads=" + std::to_string(admission_quad_count)
                    + ":meshUs=" + std::to_string(item.mesh_micros)
                    + ":geometryUs=" + std::to_string(item.geometry_micros)
                    + ":textures=" + std::to_string(admission_texture_count)
                    + ":vertexBytes=" + std::to_string(admission_vertex_bytes)
                    + ":hitBytes=" + std::to_string(admission_hit_data_bytes));
        }
        ready.clear();
    }
    const std::size_t deferred_count =
        wall_deferred_ready.size() + cost_deferred_ready.size();
    if (!wall_deferred_ready.empty()) {
        pump.palette_lane->requeue_ready_front(std::move(wall_deferred_ready));
    }
    if (!cost_deferred_ready.empty()) {
        pump.palette_lane->requeue_ready_back(std::move(cost_deferred_ready));
    }
    flush_pending_staging_requests();
    publish_perf.set_detail(
        "ready=" + std::to_string(processed_count)
        + ":staged=" + std::to_string(staged_slot_count)
        + ":enqueued=" + std::to_string(enqueued_candidate_count)
        + ":stageBatches=" + std::to_string(stage_batch_count)
        + ":drained=" + std::to_string(drained_count)
        + ":deferred=" + std::to_string(deferred_count)
        + ":costDeferred=" + std::to_string(cost_deferred_count)
        + ":forcedCost=" + std::to_string(forced_cost_publish_count)
        + ":backlog=" + std::to_string(ready_backlog)
        + ":budget=" + std::to_string(publish_budget)
        + ":primitiveBudget="
            + std::to_string(budgets.palette_ready_publish_primitive_budget)
        + ":payloadByteBudget="
            + std::to_string(budgets.palette_ready_publish_payload_byte_budget)
        + ":wallBudgetMicros=" + std::to_string(publish_wall_budget_micros));
}

}  // namespace renderer::scene_async
