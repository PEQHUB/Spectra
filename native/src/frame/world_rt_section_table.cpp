#include "world_rt_section_table.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "../scene/terrain_section_limits.h"

namespace renderer::frame {
namespace {

// Section slots and the frame's own rows both fit well inside this; it only
// grows if a larger custom index appears.
constexpr std::uint32_t kInitialRowCapacity = 1u << 18;
static_assert(scene::kParticleSheetCustomIndex < kInitialRowCapacity);

}  // namespace

WorldRtSectionTableWrite write_world_rt_section_table(
    renderer::device::GpuRuntimeContext& runtime,
    WorldRtSectionTable& table,
    const WorldRtSceneSelection& selection,
    const WorldRtFrameInstances& frame,
    std::uint64_t& next_generation) {
    std::uint32_t rows = std::max(1u, selection.row_count());
    for (std::uint32_t index = 0; index < frame.count; ++index) {
        rows = std::max(rows, frame.instances[index].instanceCustomIndex + 1u);
    }
    bool write_all = !selection.changes_since(
        table.revision,
        table.changed_rows,
        table.changed_positions);
    if (table.buffer.buffer == VK_NULL_HANDLE || table.row_capacity < rows) {
        // The submit slot is idle here, so no frame still reads the old table.
        renderer::device::destroy_buffer(runtime, table.buffer);
        table.row_capacity = std::max(kInitialRowCapacity, rows);
        table.buffer = renderer::device::create_buffer(
            runtime,
            static_cast<VkDeviceSize>(table.row_capacity) * sizeof(scene::GpuSectionHitEntry),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (table.buffer.mapped == nullptr) {
            throw std::runtime_error("world-rt-section-table-not-mapped");
        }
        table.generation = ++next_generation;
        write_all = true;
    }

    // A row the selection no longer holds is zeroed, not left with the
    // addresses of a section whose memory may be gone: the light tree's top
    // is built on another thread from an older selection and can still name
    // it, and a zero row holds no emitters (frame/world_rt_lights_pass.h).
    auto* const entries = static_cast<scene::GpuSectionHitEntry*>(table.buffer.mapped);
    WorldRtSectionTableWrite result{};
    if (write_all) {
        std::memset(entries, 0, static_cast<std::size_t>(table.row_capacity) * sizeof(scene::GpuSectionHitEntry));
        for (const std::uint32_t custom_index : selection.instance_custom_indices()) {
            entries[custom_index] = selection.row(custom_index);
            ++result.rows_written;
        }
    } else {
        for (const std::uint32_t custom_index : table.changed_rows) {
            // A row the selection held while another slot's table grew, past
            // this table's capacity, was never written to it.
            if (custom_index >= table.row_capacity) {
                continue;
            }
            entries[custom_index] = selection.contains(custom_index)
                ? selection.row(custom_index)
                : scene::GpuSectionHitEntry{};
            ++result.rows_written;
        }
    }
    for (std::uint32_t index = 0; index < frame.count; ++index) {
        entries[frame.instances[index].instanceCustomIndex] = frame.rows[index];
        ++result.rows_written;
    }
    table.revision = selection.revision();

    // Bind the whole table so the descriptor only changes with the buffer.
    result.buffer = table.buffer.buffer;
    result.address = renderer::device::buffer_address(runtime, table.buffer);
    result.range = static_cast<VkDeviceSize>(table.row_capacity) * sizeof(scene::GpuSectionHitEntry);
    result.generation = table.generation;
    return result;
}

void destroy_world_rt_section_table(
    renderer::device::GpuRuntimeContext& runtime,
    WorldRtSectionTable& table) {
    renderer::device::destroy_buffer(runtime, table.buffer);
    table = {};
}

}  // namespace renderer::frame
