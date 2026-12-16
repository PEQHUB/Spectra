#include "scene_async/chunk_publication_pump.h"
#include "scene_async/chunk_publication_pump_internal.h"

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

namespace renderer::scene_async {
using namespace chunk_publication_detail;

namespace {

constexpr std::size_t kProxyReadyDrainWindowSize = 8;

struct ProxyPublicationBatchStats {
    std::size_t published = 0;
    std::size_t retire_events = 0;
    std::size_t discard_events = 0;
};

ProxyPublicationBatchStats note_proxy_publication(
    ChunkPublicationPump& pump,
    const renderer::scene::SectionProxyPublicationResult& publication) {
    for (const renderer::scene::SectionProxyPublicationRetireEvent& event :
         publication.retire_events) {
        if (event.retired.retired && event.reason == "evict-residency-budget") {
            // Evicted sections are debt again; the claim horizon keeps them
            // waiting until the camera comes back or the budget allows.
            pump.palette_lane->rearm_identity(
                section_palette_identity_key(
                    event.retired.dimension,
                    event.retired.section_key),
                true);
        }
    }
    if (publication.evicted > 0) {
        log_line(pump, "NATIVE_RENDERER_SECTION_RESIDENCY_EVICTED sections="
            + std::to_string(publication.evicted)
            + " bytes=" + std::to_string(publication.evicted_bytes)
            + " nearestRing=" + std::to_string(publication.evicted_nearest_ring)
            + " horizon=" + std::to_string(pump.proxy_store->residency_horizon_ring())
            + " active=" + std::to_string(pump.proxy_store->index().active_count));
    }
    for (const renderer::scene::SectionProxyPublicationDiscardEvent& event :
         publication.discard_events) {
        if (event.reason == "discard-pending-ready-capacity") {
            // Only a section without a slot is discarded: it never got in.
            pump.palette_lane->rearm_identity(
                event.identity_key.empty()
                    ? section_palette_identity_key(event.dimension, event.section_key)
                    : event.identity_key,
                true);
        }
    }
    return ProxyPublicationBatchStats{
        publication.published,
        publication.retire_events.size(),
        publication.discard_events.size()};
}

ProxyPublicationBatchStats flush_proxy_publication_batch(
    ChunkPublicationPump& pump,
    std::vector<renderer::scene::NativeSectionProxySlot>& ready_slots,
    const std::size_t reserve_count) {
    if (ready_slots.empty()) {
        return {};
    }
    pump.require_device_ready(pump.callback_user, "publishReadyNativeSectionProxyResources");
    const renderer::scene::SectionProxyPublicationResult publication =
        pump.palette_lane->publish_current(
            *pump.proxy_store,
            ready_slots,
            pump.section_capacity,
            pump.destroy_proxy_slot);
    ready_slots.clear();
    if (reserve_count > 0 && ready_slots.capacity() < reserve_count) {
        ready_slots.reserve(reserve_count);
    }
    return note_proxy_publication(pump, publication);
}

}  // namespace

void relieve_native_section_proxy_residency_pressure(ChunkPublicationPump& pump) {
    require_pump(pump);
    note_proxy_publication(
        pump,
        pump.palette_lane->relieve_residency_pressure(*pump.proxy_store));
}

void publish_ready_native_section_proxy_resources(ChunkPublicationPump& pump) {
    require_pump(pump);
    pump.residency_lane->begin_ready_publication_pass();
    ScopedPublishPerf publish_perf{
        pump,
        "section-proxy-publish"};
    const SceneResidencyCounts residency_counts = pump.residency_lane->counts();
    const renderer::frame::ChunkReadyPublishBudgets budgets =
        pump.budgets(pump.callback_user);
    std::vector<SceneResidencyReady> wall_deferred_ready;
    std::vector<SceneResidencyReady> cost_deferred_ready;
    std::vector<SceneResidencyReady> capacity_deferred_ready;
    std::size_t published_ready_count = 0;
    std::size_t dropped_ready_count = 0;
    std::size_t claimed_ready_count = 0;
    std::size_t retire_event_count = 0;
    std::size_t discard_event_count = 0;
    std::size_t drained_count = 0;
    std::uint64_t published_primitive_count = 0;
    std::uint64_t published_vertex_upload_bytes = 0;
    std::size_t cost_deferred_ready_count = 0;
    std::size_t forced_cost_publish_count = 0;
    std::size_t capacity_deferred_ready_count = 0;
    std::size_t accepted_ready_count = 0;
    std::size_t attempted_ready_count = 0;
    bool defer_remaining_ready = false;
    const auto publish_started = std::chrono::steady_clock::now();
    const std::size_t total_publish_count = std::min(
        budgets.scene_residency_ready_publish_budget,
        static_cast<std::size_t>(residency_counts.ready_count));
    std::size_t remaining_publish_count = total_publish_count;
    const std::size_t drain_window_size =
        std::min(
            total_publish_count,
            wall_limited_publish_window_size(
                kProxyReadyDrainWindowSize,
                budgets.scene_residency_ready_publish_wall_budget_micros));
    const std::size_t proxy_publish_batch_size =
        std::max<std::size_t>(1, drain_window_size);
    std::vector<renderer::scene::NativeSectionProxySlot> ready_slots;
    ready_slots.reserve(proxy_publish_batch_size);
    auto flush_pending_proxy_publications = [&]() {
        const ProxyPublicationBatchStats stats =
            flush_proxy_publication_batch(
                pump,
                ready_slots,
                proxy_publish_batch_size);
        published_ready_count += stats.published;
        retire_event_count += stats.retire_events;
        discard_event_count += stats.discard_events;
    };
    // Slots the worker dropped (full ready queue, or refused by the GPU
    // budget): mesh their sections again, unless a newer revision is
    // already on its way.
    auto rearm_dropped = [&](const SceneResidencyDrain& drain) {
        std::size_t over_budget = 0;
        for (const SceneResidencyDroppedReady& dropped : drain.dropped) {
            over_budget += dropped.over_budget ? 1u : 0u;
            if (!dropped.palette_identity_key.empty()) {
                // A refused replacement leaves the older proxy live, so
                // the section has not left the scene.
                pump.palette_lane->rearm_identity(
                    dropped.palette_identity_key,
                    false,
                    dropped.over_budget,
                    dropped.palette_sequence_id);
            }
        }
        if (!drain.dropped.empty()) {
            log_line(pump, "NATIVE_RENDERER_SECTION_PROXY_READY_DROPPED sections="
                + std::to_string(drain.dropped.size())
                + " overBudget=" + std::to_string(over_budget));
        }
    };
    auto handle_drain_error = [&](SceneResidencyDrain& drain) {
        publish_perf.set_detail(
            "error:published=" + std::to_string(published_ready_count)
            + ":drained=" + std::to_string(drained_count)
            + ":ready=" + std::to_string(drain.ready.size())
            + ":budget=" + std::to_string(budgets.scene_residency_ready_publish_budget));
        for (SceneResidencyReady& built : drain.ready) {
            pump.residency_lane->claim_ready(built.identity_key, built.sequence);
            pump.destroy_proxy_slot(built.slot);
        }
        pump.mark_device_blocked(pump.callback_user, drain.error);
    };
    if (total_publish_count == 0) {
        SceneResidencyDrain drain = pump.residency_lane->drain_ready_window(0);
        rearm_dropped(drain);
        if (!drain.error.empty()) {
            handle_drain_error(drain);
            return;
        }
    }
    while (!defer_remaining_ready && remaining_publish_count > 0) {
        SceneResidencyDrain drain = pump.residency_lane->drain_ready_window(
            std::min(remaining_publish_count, drain_window_size));
        rearm_dropped(drain);
        remaining_publish_count -= std::min(remaining_publish_count, drain.ready.size());
        drained_count += drain.ready.size();
        if (!drain.error.empty()) {
            handle_drain_error(drain);
            return;
        }
        if (drain.ready.empty()) {
            break;
        }
        for (SceneResidencyReady& built : drain.ready) {
            if (defer_remaining_ready
                || (attempted_ready_count > 0
                    && elapsed_micros(publish_started)
                        >= budgets.scene_residency_ready_publish_wall_budget_micros)) {
                flush_pending_proxy_publications();
                wall_deferred_ready.push_back(std::move(built));
                defer_remaining_ready = true;
                continue;
            }
            ++attempted_ready_count;
            const SceneResidencyWorkCost ready_cost =
                estimate_scene_residency_work_cost(built.slot);
            const bool no_product_progress_yet =
                accepted_ready_count == 0
                && published_ready_count == 0
                && ready_slots.empty();
            const bool exceeds_publish_cost_budget =
                budget_would_exceed(
                    published_primitive_count,
                    ready_cost.primitive_count,
                    budgets.scene_residency_ready_publish_primitive_budget)
                || budget_would_exceed(
                    published_vertex_upload_bytes,
                    ready_cost.vertex_upload_bytes,
                    budgets.scene_residency_ready_publish_vertex_upload_byte_budget);
            const bool force_single_oversized_publish =
                exceeds_publish_cost_budget
                && no_product_progress_yet;
            if (exceeds_publish_cost_budget && !force_single_oversized_publish) {
                cost_deferred_ready.push_back(std::move(built));
                ++cost_deferred_ready_count;
                continue;
            }
            if (force_single_oversized_publish) {
                ++forced_cost_publish_count;
            }
            if (!no_product_progress_yet
                && elapsed_micros(publish_started)
                >= budgets.scene_residency_ready_publish_wall_budget_micros) {
                flush_pending_proxy_publications();
                wall_deferred_ready.push_back(std::move(built));
                defer_remaining_ready = true;
                continue;
            }
            if (built.slot.palette_sequence_id != 0
                && !pump.palette_lane->sequence_current(
                    built.slot.palette_identity_key,
                    built.slot.palette_sequence_id)) {
                log_line(pump, "NATIVE_RENDERER_SECTION_PROXY_PUBLISH_SKIP section=" + built.slot.section_key
                    + " reason=stale-palette-sequence"
                    + " sequence=" + std::to_string(built.slot.palette_sequence_id));
                pump.residency_lane->claim_ready(built.identity_key, built.sequence);
                pump.destroy_proxy_slot(built.slot);
                ++dropped_ready_count;
                continue;
            }
            if (!pump.palette_lane->resource_generation_current(
                    built.slot.palette_resource_generation)) {
                const std::uint64_t skip_count =
                    pump.palette_lane->note_publish_stale_skip();
                if (should_log_count(skip_count)) {
                    log_line(pump, "NATIVE_RENDERER_SECTION_PROXY_PUBLISH_SKIP section=" + built.slot.section_key
                        + " reason=stale-palette-resource-generation"
                        + " resourceGeneration=" + std::to_string(built.slot.palette_resource_generation));
                }
                pump.residency_lane->claim_ready(built.identity_key, built.sequence);
                pump.destroy_proxy_slot(built.slot);
                ++dropped_ready_count;
                continue;
            }
            if (!pump.palette_lane->compiled_ready_current(built.slot)) {
                pump.residency_lane->claim_ready(built.identity_key, built.sequence);
                pump.destroy_proxy_slot(built.slot);
                ++dropped_ready_count;
                continue;
            }
            if (!ready_slots.empty()
                && pump.proxy_store->index().active_count + ready_slots.size()
                    >= pump.section_capacity) {
                flush_pending_proxy_publications();
            }
            if (!pump.proxy_store->can_publish_ready(built.slot, pump.section_capacity)) {
                capacity_deferred_ready.push_back(std::move(built));
                ++capacity_deferred_ready_count;
                continue;
            }
            if (!pump.residency_lane->claim_ready(built.identity_key, built.sequence)) {
                pump.destroy_proxy_slot(built.slot);
                ++dropped_ready_count;
                continue;
            }
            ++claimed_ready_count;
            log_hitch(
                pump,
                "section-proxy-resource-build",
                built.build_micros,
                built.slot.section_key + ":async-ready:quads=" + std::to_string(built.slot.quad_count));
            ready_slots.push_back(std::move(built.slot));
            published_primitive_count += ready_cost.primitive_count;
            published_vertex_upload_bytes += ready_cost.vertex_upload_bytes;
            ++accepted_ready_count;
            if (force_single_oversized_publish) {
                flush_pending_proxy_publications();
                defer_remaining_ready = true;
            }
            if (ready_slots.size() >= proxy_publish_batch_size) {
                flush_pending_proxy_publications();
            }
        }
        flush_pending_proxy_publications();
    }
    flush_pending_proxy_publications();
    const std::size_t deferred_ready_count =
        wall_deferred_ready.size()
        + cost_deferred_ready.size()
        + capacity_deferred_ready.size();
    if (!wall_deferred_ready.empty()) {
        pump.residency_lane->requeue_ready_front(std::move(wall_deferred_ready));
    }
    if (!cost_deferred_ready.empty()) {
        pump.residency_lane->requeue_ready_back(std::move(cost_deferred_ready));
    }
    if (!capacity_deferred_ready.empty()) {
        pump.residency_lane->requeue_ready_back(std::move(capacity_deferred_ready));
    }
    if (published_ready_count == 0) {
        publish_perf.set_detail(
            "ready=0:drained=" + std::to_string(drained_count)
            + ":claimed=" + std::to_string(claimed_ready_count)
            + ":dropped=" + std::to_string(dropped_ready_count)
            + ":discardedReady=" + std::to_string(discard_event_count)
            + ":deferred=" + std::to_string(deferred_ready_count)
            + ":costDeferred=" + std::to_string(cost_deferred_ready_count)
            + ":capacityDeferred=" + std::to_string(capacity_deferred_ready_count)
            + ":forcedCost=" + std::to_string(forced_cost_publish_count)
            + ":budget=" + std::to_string(budgets.scene_residency_ready_publish_budget)
            + ":primitiveBudget="
                + std::to_string(budgets.scene_residency_ready_publish_primitive_budget)
            + ":vertexByteBudget="
                + std::to_string(budgets.scene_residency_ready_publish_vertex_upload_byte_budget)
            + ":wallBudgetMicros="
                + std::to_string(budgets.scene_residency_ready_publish_wall_budget_micros));
        return;
    }
    publish_perf.set_detail(
        "ready=" + std::to_string(published_ready_count)
        + ":claimed=" + std::to_string(claimed_ready_count)
        + ":dropped=" + std::to_string(dropped_ready_count)
        + ":discardedReady=" + std::to_string(discard_event_count)
        + ":retired=" + std::to_string(retire_event_count)
        + ":drained=" + std::to_string(drained_count)
        + ":deferred=" + std::to_string(deferred_ready_count)
        + ":costDeferred=" + std::to_string(cost_deferred_ready_count)
        + ":capacityDeferred=" + std::to_string(capacity_deferred_ready_count)
        + ":forcedCost=" + std::to_string(forced_cost_publish_count)
        + ":budget=" + std::to_string(budgets.scene_residency_ready_publish_budget)
        + ":primitiveBudget="
            + std::to_string(budgets.scene_residency_ready_publish_primitive_budget)
        + ":vertexByteBudget="
            + std::to_string(budgets.scene_residency_ready_publish_vertex_upload_byte_budget)
        + ":wallBudgetMicros="
            + std::to_string(budgets.scene_residency_ready_publish_wall_budget_micros));
}

}  // namespace renderer::scene_async
