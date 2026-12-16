#include "frame_gpu_timestamps.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace renderer::frame {
namespace {

bool slot_valid(const FrameGpuTimestamps& timestamps, std::uint32_t slot) noexcept {
    return timestamps.pool != VK_NULL_HANDLE && slot < timestamps.slots.size();
}

// vkCmdWriteTimestamp ticks: timestampValidBits wide, timestampPeriod
// nanoseconds each (Vulkan 1.3 spec, "Timestamp Queries").
std::uint64_t elapsed_micros(
    const FrameGpuTimestamps& timestamps,
    std::uint64_t begin,
    std::uint64_t end) noexcept {
    const std::uint64_t ticks = (end - begin) & timestamps.valid_mask;
    return static_cast<std::uint64_t>(
        std::llround(static_cast<double>(ticks) * timestamps.period_ns / 1000.0));
}

std::uint64_t gpu_nanos(const FrameGpuTimestamps& timestamps, std::uint64_t ticks) noexcept {
    return static_cast<std::uint64_t>(
        std::llround(static_cast<double>(ticks & timestamps.valid_mask) * timestamps.period_ns));
}

void append_pass(FrameGpuTimestamps& timestamps, const FrameGpuPassMicros& pass) noexcept {
    timestamps.completed[timestamps.completed_next] = pass;
    timestamps.completed_next = (timestamps.completed_next + 1) % k_frame_gpu_pass_capacity;
    timestamps.completed_count = std::min(timestamps.completed_count + 1, k_frame_gpu_pass_capacity);
}

// Back to no pool, no slots and no passes, in place: the passes' ring is
// over a megabyte, more than the render thread's stack holds, so the struct
// is never made whole as a temporary.
void reset(FrameGpuTimestamps& timestamps) noexcept {
    timestamps.pool = VK_NULL_HANDLE;
    timestamps.slots.clear();
    timestamps.composite_slots = {};
    timestamps.period_ns = 0.0;
    timestamps.valid_mask = 0;
    timestamps.completed_count = 0;
    timestamps.completed_next = 0;
}

std::uint32_t composite_query(const FrameGpuTimestamps& timestamps, std::uint32_t slot) noexcept {
    return static_cast<std::uint32_t>(timestamps.slots.size()) * k_frame_gpu_timestamps_per_slot + slot * 2;
}

void read_composite_slot(FrameGpuTimestamps& timestamps, VkDevice device, std::uint32_t slot) noexcept {
    std::uint64_t values[2]{};
    const VkResult result = vkGetQueryPoolResults(device, timestamps.pool, composite_query(timestamps, slot),
        2, sizeof(values), values, sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
    timestamps.composite_slots[slot].submitted = false;
    if (result == VK_SUCCESS) {
        FrameGpuPassMicros pass{};
        pass.whole = UINT64_MAX;
        pass.composite = elapsed_micros(timestamps, values[0], values[1]);
        pass.begin_ns = gpu_nanos(timestamps, values[0]);
        pass.end_ns = gpu_nanos(timestamps, values[1]);
        append_pass(timestamps, pass);
    }
}

// Reads one slot without waiting. A slot that is about to be recorded again
// gives up results that are still unavailable instead of keeping them.
void read_slot(
    FrameGpuTimestamps& timestamps,
    VkDevice device,
    std::uint32_t slot,
    bool final_read) noexcept {
    FrameGpuTimestampSlot& state = timestamps.slots[slot];
    std::array<std::uint64_t, k_frame_gpu_timestamps_per_slot> values{};
    const VkResult result = vkGetQueryPoolResults(
        device,
        timestamps.pool,
        slot * k_frame_gpu_timestamps_per_slot,
        k_frame_gpu_timestamps_per_slot,
        sizeof(values),
        values.data(),
        sizeof(std::uint64_t),
        VK_QUERY_RESULT_64_BIT);
    if (result == VK_NOT_READY && !final_read) {
        return;
    }
    state.submitted = false;
    if (result != VK_SUCCESS) {
        return;
    }
    FrameGpuPassMicros pass{};
    pass.whole = elapsed_micros(timestamps, values[0], values[1]);
    pass.tlas = state.tlas_built ? elapsed_micros(timestamps, values[2], values[3]) : 0;
    pass.trace = elapsed_micros(timestamps, values[4], values[5]);
    pass.reconstruction = elapsed_micros(timestamps, values[6], values[7]);
    pass.clouds = elapsed_micros(timestamps, values[4], values[8]);
    pass.air = elapsed_micros(timestamps, values[8], values[9]);
    pass.cache = elapsed_micros(timestamps, values[9], values[10]);
    pass.particles = elapsed_micros(timestamps, values[10], values[11]);
    pass.overlay = elapsed_micros(timestamps, values[12], values[5]);
    pass.cloud_map = elapsed_micros(timestamps, values[4], values[13]);
    pass.cloud_shadow = elapsed_micros(timestamps, values[13], values[14]);
    pass.entities = elapsed_micros(timestamps, values[0], values[2]);
    pass.before_trace = elapsed_micros(timestamps, values[3], values[4]);
    pass.output = elapsed_micros(timestamps, values[7], values[1]);
    pass.reflection = elapsed_micros(timestamps, values[15], values[12]);
    pass.overlay_clouds = elapsed_micros(timestamps, values[12], values[16]);
    pass.rtxpt_build = elapsed_micros(timestamps, values[11], values[17]);
    pass.rtxpt_cache = elapsed_micros(timestamps, values[17], values[18]);
    pass.rtxpt_fill = elapsed_micros(timestamps, values[18], values[19]);
    pass.rtxpt_guides = elapsed_micros(timestamps, values[19], values[12]);
    pass.quad_uploads = elapsed_micros(timestamps, values[20], values[21]);
    pass.quad_builds = elapsed_micros(timestamps, values[21], values[22]);
    pass.water_surface = elapsed_micros(timestamps, values[22], values[2]);
    pass.water_map = elapsed_micros(timestamps, values[28], values[29]);
    pass.water_light = elapsed_micros(timestamps, values[29], values[30]);
    pass.rain_project = elapsed_micros(timestamps, values[31], values[32]);
    pass.output_meter = elapsed_micros(timestamps, values[7], values[23]);
    pass.output_glare = elapsed_micros(timestamps, values[23], values[24]);
    pass.output_bright = elapsed_micros(timestamps, values[24], values[25]);
    pass.output_detail = elapsed_micros(timestamps, values[25], values[26]);
    pass.output_veil = elapsed_micros(timestamps, values[26], values[27]);
    pass.output_present = elapsed_micros(timestamps, values[27], values[1]);
    pass.begin_ns = gpu_nanos(timestamps, values[0]);
    pass.end_ns = gpu_nanos(timestamps, values[1]);
    pass.serial = state.serial;
    append_pass(timestamps, pass);
}

}  // namespace

void create_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkDevice device,
    std::size_t slot_count,
    float period_ns,
    std::uint32_t valid_bits) noexcept {
    reset(timestamps);
    if (device == VK_NULL_HANDLE || slot_count == 0 || period_ns <= 0.0f || valid_bits == 0) {
        return;
    }
    VkQueryPoolCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    create_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    create_info.queryCount =
        static_cast<std::uint32_t>(slot_count) * k_frame_gpu_timestamps_per_slot
        + k_composite_gpu_timestamp_slots * 2;
    if (vkCreateQueryPool(device, &create_info, nullptr, &timestamps.pool) != VK_SUCCESS) {
        timestamps.pool = VK_NULL_HANDLE;
        return;
    }
    timestamps.slots.resize(slot_count);
    timestamps.period_ns = static_cast<double>(period_ns);
    timestamps.valid_mask = valid_bits >= 64
        ? ~std::uint64_t{0}
        : ((std::uint64_t{1} << valid_bits) - 1);
}

void destroy_frame_gpu_timestamps(FrameGpuTimestamps& timestamps, VkDevice device) noexcept {
    if (device != VK_NULL_HANDLE && timestamps.pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device, timestamps.pool, nullptr);
    }
    reset(timestamps);
}

std::uint32_t frame_gpu_timestamp_query(std::uint32_t slot, FrameGpuTimestamp which) noexcept {
    return slot * k_frame_gpu_timestamps_per_slot + static_cast<std::uint32_t>(which);
}

void begin_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkDevice device,
    VkCommandBuffer cmd,
    std::uint32_t slot,
    std::uint64_t serial) noexcept {
    if (!slot_valid(timestamps, slot)) {
        return;
    }
    FrameGpuTimestampSlot& state = timestamps.slots[slot];
    if (state.submitted) {
        read_slot(timestamps, device, slot, true);
    }
    state = {};
    state.serial = serial;
    vkCmdResetQueryPool(
        cmd,
        timestamps.pool,
        slot * k_frame_gpu_timestamps_per_slot,
        k_frame_gpu_timestamps_per_slot);
    write_frame_gpu_timestamp(timestamps, cmd, slot, FrameGpuTimestamp::WholeBegin);
}

// Every stamp uses BOTTOM_OF_PIPE: it is written once all earlier commands
// have completed, so consecutive stamps bracket the work recorded between them.
void write_frame_gpu_timestamp(
    const FrameGpuTimestamps& timestamps,
    VkCommandBuffer cmd,
    std::uint32_t slot,
    FrameGpuTimestamp which) noexcept {
    if (!slot_valid(timestamps, slot)) {
        return;
    }
    vkCmdWriteTimestamp(
        cmd,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        timestamps.pool,
        frame_gpu_timestamp_query(slot, which));
}

void end_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkCommandBuffer cmd,
    std::uint32_t slot,
    bool tlas_built) noexcept {
    if (!slot_valid(timestamps, slot)) {
        return;
    }
    write_frame_gpu_timestamp(timestamps, cmd, slot, FrameGpuTimestamp::WholeEnd);
    FrameGpuTimestampSlot& state = timestamps.slots[slot];
    state.recorded = true;
    state.tlas_built = tlas_built;
}

void note_frame_gpu_timestamps_submitted(
    FrameGpuTimestamps& timestamps,
    std::uint32_t slot,
    std::uint64_t retire_value) noexcept {
    if (!slot_valid(timestamps, slot)) {
        return;
    }
    FrameGpuTimestampSlot& state = timestamps.slots[slot];
    if (!state.recorded) {
        return;
    }
    state.recorded = false;
    state.submitted = true;
    state.retire_value = retire_value;
}

void collect_frame_gpu_timestamps(
    FrameGpuTimestamps& timestamps,
    VkDevice device,
    std::uint64_t completed_retire_value,
    std::uint64_t completed_composite_value) noexcept {
    if (timestamps.pool == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        return;
    }
    // Oldest frame first: the slots form a ring, so slot order is not frame
    // order, and the bench reads consecutive frames. A frame whose results are
    // not ready yet holds the later ones back to the next call.
    for (;;) {
        std::uint32_t oldest = UINT32_MAX;
        for (std::uint32_t slot = 0; slot < timestamps.slots.size(); ++slot) {
            const FrameGpuTimestampSlot& state = timestamps.slots[slot];
            if (state.submitted && state.retire_value <= completed_retire_value
                && (oldest == UINT32_MAX || state.retire_value < timestamps.slots[oldest].retire_value)) {
                oldest = slot;
            }
        }
        if (oldest == UINT32_MAX) {
            break;
        }
        read_slot(timestamps, device, oldest, false);
        if (timestamps.slots[oldest].submitted) {
            break;
        }
    }
    for (std::uint32_t slot = 0; slot < timestamps.composite_slots.size(); ++slot) {
        const auto& state = timestamps.composite_slots[slot];
        if (state.submitted && state.retire_value <= completed_composite_value) {
            read_composite_slot(timestamps, device, slot);
        }
    }
}

std::uint32_t begin_composite_gpu_timestamps(
    FrameGpuTimestamps& timestamps, VkDevice device, VkCommandBuffer cmd,
    std::uint64_t completed_value, std::uint64_t signal_value) noexcept {
    if (timestamps.pool == VK_NULL_HANDLE) return UINT32_MAX;
    const auto slot = static_cast<std::uint32_t>(signal_value % k_composite_gpu_timestamp_slots);
    auto& state = timestamps.composite_slots[slot];
    if (state.submitted) {
        if (state.retire_value > completed_value) return UINT32_MAX;
        read_composite_slot(timestamps, device, slot);
    }
    const auto query = composite_query(timestamps, slot);
    vkCmdResetQueryPool(cmd, timestamps.pool, query, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps.pool, query);
    state.submitted = true;
    state.retire_value = signal_value;
    return query;
}

void end_composite_gpu_timestamps(
    const FrameGpuTimestamps& timestamps, VkCommandBuffer cmd, std::uint32_t query) noexcept {
    if (query != UINT32_MAX) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps.pool, query + 1);
    }
}

}  // namespace renderer::frame
