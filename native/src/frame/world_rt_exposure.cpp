#include "world_rt_exposure.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "../diag/engine_log.h"
#include "../scene/section_hit_blob.h"

namespace renderer::frame {
namespace {

constexpr VkDeviceSize kHistogramBytes = kWorldRtExposureHistogramWords * sizeof(std::uint32_t);
constexpr VkDeviceSize kStateBytes = sizeof(WorldRtExposureState);
// A sample adds at most 256 (its weight in fixed point) to one bin, so this
// many samples fit any bin, and the histogram's total, in 32 bits.
constexpr std::uint64_t kMaxMeterSamples = (std::uint64_t{1} << 24) - 1;

void memory_barrier(
    const VkCommandBuffer cmd,
    const VkPipelineStageFlags source_stage,
    const VkAccessFlags source_access,
    const VkPipelineStageFlags destination_stage,
    const VkAccessFlags destination_access) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = source_access;
    barrier.dstAccessMask = destination_access;
    vkCmdPipelineBarrier(
        cmd,
        source_stage,
        destination_stage,
        0,
        1,
        &barrier,
        0,
        nullptr,
        0,
        nullptr);
}

const char* population_name(const float population) {
    return population > 1.5f ? "emissive" : (population > 0.5f ? "environment" : "surface");
}

void log_exposure(const WorldRtExposureState& state) {
    char line[768];
    int length = std::snprintf(
        line,
        sizeof(line),
        "world-rt-exposure ev100=%.2f targetEv=%.2f appliedEv=%.2f compensationEv=%.2f"
        " clipLow=%.4f clipHigh=%.4f environment=%.3f environmentScale=%.3f"
        " emissive=%.3f emissiveScale=%.3f weight=%.0f"
        " centre=%.5g,%.5g,%.5g centreClass=%s resetSequence=%u",
        state.ev100,
        state.log2_target,
        state.log2_applied,
        state.compensation,
        state.clip_low_fraction,
        state.clip_high_fraction,
        state.environment_fraction,
        state.environment_scale,
        state.emissive_fraction,
        state.emissive_scale,
        state.metered_weight,
        state.centre_radiance[0],
        state.centre_radiance[1],
        state.centre_radiance[2],
        population_name(state.centre_radiance[3]),
        state.reset_sequence);
    if (state.eye_active == 1 && length > 0 && static_cast<std::size_t>(length) < sizeof(line)) {
        std::snprintf(
            line + length,
            sizeof(line) - static_cast<std::size_t>(length),
            " eyeFieldLuminance=%.4g eyeAdaptingLuminance=%.4g eyeNightLight=%.4g eyeNight=%.3f eyePupilMm=%.2f"
            " eyeTrolands=%.4g eyePigment=%.4f"
            " eyeAfterEffectLog10=%.3f eyeScotopicRatio=%.3f eyeRodOpsin=%.4f eyeRodLossLog10=%.3f"
            " eyeDeficitLog10=%.3f",
            std::exp2(state.eye_field[0]),
            std::exp2(state.eye_log2_neural),
            std::exp2(state.eye_field[2]),
            state.eye_field[3],
            state.eye_pupil_mm,
            state.eye_trolands,
            state.eye_pigment,
            state.eye_after_effect, state.eye_scotopic_ratio, state.eye_rod_opsin, state.eye_rod_loss,
            state.eye_deficit);
    }
    diag::engine_log_line(line);
}

}  // namespace

void create_world_rt_exposure(
    device::GpuRuntimeContext& runtime,
    WorldRtExposure& exposure,
    const std::size_t slot_count) {
    destroy_world_rt_exposure(runtime, exposure);
    exposure.state = device::create_buffer(
        runtime,
        kStateBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    exposure.state_address = device::buffer_address(runtime, exposure.state);
    exposure.slots.resize(slot_count);
    for (WorldRtExposureSlot& slot : exposure.slots) {
        slot.histogram = device::create_buffer(
            runtime,
            kWorldRtExposureAdoptedOffset + VkDeviceSize{kWorldRtExposureMaxMeterGroups} * 16,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        slot.histogram_address = device::buffer_address(runtime, slot.histogram);
        slot.readback = device::create_buffer(
            runtime,
            kStateBytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (slot.readback.mapped == nullptr) {
            throw std::runtime_error("world-rt-exposure-readback-not-mapped");
        }
    }
}

void destroy_world_rt_exposure(
    device::GpuRuntimeContext& runtime,
    WorldRtExposure& exposure) {
    for (WorldRtExposureSlot& slot : exposure.slots) {
        device::destroy_buffer(runtime, slot.histogram);
        device::destroy_buffer(runtime, slot.readback);
    }
    device::destroy_buffer(runtime, exposure.state);
    exposure = {};
}

std::uint32_t world_rt_exposure_stride(const VkExtent2D target) noexcept {
    std::uint32_t stride = kWorldRtExposureStride;
    while (std::uint64_t{(target.width + stride - 1) / stride} * ((target.height + stride - 1) / stride)
        > kMaxMeterSamples) {
        ++stride;
    }
    return stride;
}

float world_rt_level_15_white_ev100(const WorldRtExposureSettings& settings) noexcept {
    const float lift = std::log2(settings.key * scene::emitter_luminance(15)) + 3.0f
        - settings.law_slope * settings.law_reference_ev100;
    return settings.law_slope < 1.0f ? lift / (1.0f - settings.law_slope) : settings.min_ev100;
}

WorldRtExposureFrame begin_world_rt_exposure(
    WorldRtExposure& exposure,
    const std::uint32_t slot_index,
    const VkCommandBuffer cmd,
    const std::chrono::steady_clock::time_point now,
    const std::uint64_t history_epoch,
    const std::uint64_t eye_epoch) {
    if (slot_index >= exposure.slots.size()) {
        return {};
    }
    WorldRtExposureSlot& slot = exposure.slots[slot_index];
    if (history_epoch != exposure.history_epoch) {
        exposure.history_epoch = history_epoch;
        ++exposure.reset_sequence;
        exposure.latest = {};
        exposure.has_latest = false;
    }
    if (eye_epoch != exposure.eye_epoch) {
        exposure.eye_epoch = eye_epoch;
        ++exposure.eye_reset_sequence;
    }
    if (slot.submitted) {
        WorldRtExposureState retired{};
        std::memcpy(&retired, slot.readback.mapped, sizeof(retired));
        if (retired.reset_sequence == exposure.reset_sequence) {
            exposure.latest = retired;
            exposure.has_latest = true;
        }
    }
    if (exposure.has_latest && now - exposure.logged_at >= std::chrono::seconds(1)) {
        log_exposure(exposure.latest);
        exposure.logged_at = now;
    }
    slot.recorded_at = now;
    slot.clears_state = !exposure.state_cleared;
    slot.recorded = false;
    slot.submitted = false;

    vkCmdFillBuffer(cmd, slot.histogram.buffer, 0, kHistogramBytes, 0);
    if (slot.clears_state) {
        // Nothing submitted has touched the state yet. Zero is uninitialised:
        // the resolve snaps to its target.
        vkCmdFillBuffer(cmd, exposure.state.buffer, 0, kStateBytes, 0);
    }
    // The clears, and the earlier frames' state accesses on this queue,
    // before this frame's meter, resolve and present pass.
    memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    WorldRtExposureFrame frame{};
    frame.histogram = slot.histogram_address;
    frame.adopted = slot.histogram_address + kWorldRtExposureAdoptedOffset;
    frame.state = exposure.state_address;
    // Smoothing composes exactly over any split of the time between frames;
    // only a stall is cut short. Before the first submitted frame the state
    // is uninitialised and the time unused.
    frame.frame_seconds = exposure.frame_submitted
        ? std::clamp(
            std::chrono::duration<float>(now - exposure.submitted_frame_recorded_at).count(),
            0.0f,
            kWorldRtExposureMaxFrameSeconds)
        : 0.0f;
    frame.reset_sequence = exposure.reset_sequence;
    frame.eye_reset_sequence = exposure.eye_reset_sequence;
    return frame;
}

void end_world_rt_exposure(
    WorldRtExposure& exposure,
    const std::uint32_t slot_index,
    const VkCommandBuffer cmd) {
    if (slot_index >= exposure.slots.size()) {
        return;
    }
    WorldRtExposureSlot& slot = exposure.slots[slot_index];
    memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy copy{};
    copy.size = kStateBytes;
    vkCmdCopyBuffer(cmd, exposure.state.buffer, slot.readback.buffer, 1, &copy);
    memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_HOST_READ_BIT);
    slot.recorded = true;
}

void note_world_rt_exposure_submitted(
    WorldRtExposure& exposure,
    const std::uint32_t slot_index) noexcept {
    if (slot_index >= exposure.slots.size()) {
        return;
    }
    WorldRtExposureSlot& slot = exposure.slots[slot_index];
    if (!slot.recorded) {
        return;
    }
    slot.recorded = false;
    slot.submitted = true;
    exposure.frame_submitted = true;
    exposure.submitted_frame_recorded_at = slot.recorded_at;
    if (slot.clears_state) {
        exposure.state_cleared = true;
    }
}

}  // namespace renderer::frame
