#include "section_store.h"

#include <limits>
#include <stdexcept>

#include "section_trace_readiness.h"
#include "texture/texture_store.h"

namespace renderer::scene {

bool section_identity_matches(
    std::string_view stored_dimension,
    std::string_view stored_section_key,
    std::string_view incoming_dimension,
    std::string_view incoming_section_key) {
    if (stored_section_key != incoming_section_key) {
        return false;
    }
    if (incoming_dimension.empty()) {
        return true;
    }
    if (stored_dimension.empty()) {
        return false;
    }
    return stored_dimension == incoming_dimension;
}

NativeSectionProxySlot* find_native_section_proxy_slot(
    std::vector<NativeSectionProxySlot>& slots,
    std::string_view section_key) {
    return find_native_section_proxy_slot(slots, {}, section_key);
}

NativeSectionProxySlot* find_native_section_proxy_slot(
    std::vector<NativeSectionProxySlot>& slots,
    std::string_view dimension,
    std::string_view section_key) {
    for (NativeSectionProxySlot& slot : slots) {
        if (slot.active
            && section_identity_matches(slot.dimension, slot.section_key, dimension, section_key)) {
            return &slot;
        }
    }
    return nullptr;
}

std::size_t find_native_section_proxy_index(
    const std::vector<NativeSectionProxySlot>& slots,
    std::string_view section_key) {
    return find_native_section_proxy_index(slots, {}, section_key);
}

std::size_t find_native_section_proxy_index(
    const std::vector<NativeSectionProxySlot>& slots,
    std::string_view dimension,
    std::string_view section_key) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].active
            && section_identity_matches(slots[i].dimension, slots[i].section_key, dimension, section_key)) {
            return i;
        }
    }
    return std::numeric_limits<std::size_t>::max();
}

int native_section_proxy_active_count(const std::vector<NativeSectionProxySlot>& slots) {
    int count = 0;
    for (const NativeSectionProxySlot& slot : slots) {
        if (slot.active) {
            ++count;
        }
    }
    return count;
}

void destroy_section_blas_slot(
    const SectionGpuDestroyContext& context,
    ResidentSectionBlasSlot& slot) {
    if (context.device == VK_NULL_HANDLE) {
        slot = {};
        return;
    }
    if (slot.handle != VK_NULL_HANDLE
        && context.destroy_acceleration_structure == nullptr) {
        throw std::runtime_error(
            "section-blas-destroy-callback-missing");
    }
    if (resident_section_blas_has_physical_handles(slot)
        && !resident_section_blas_generation_matches_physical_slot(slot)) {
        throw std::runtime_error(
            "section-blas-destroy-publication-mismatch");
    }
    destroy_resident_section_blas_physical_owner(context, slot);
}

namespace {

void move_buffer_to_frame_retire_batch(
    VkBuffer& buffer,
    renderer::device::GpuAllocation& memory,
    VkDeviceSize& size,
    renderer::frame::FrameRetireBatch& batch) {
    if (buffer != VK_NULL_HANDLE || memory != VK_NULL_HANDLE) {
        batch.buffers.push_back(renderer::device::BufferResource{buffer, memory, size});
    }
    buffer = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
    size = 0;
}

}  // namespace

void move_resident_section_blas_to_frame_retire_batch(
    ResidentSectionBlasSlot& slot,
    renderer::frame::FrameRetireBatch& batch) {
    if (slot.handle != VK_NULL_HANDLE
        || slot.storage_buffer != VK_NULL_HANDLE
        || slot.storage_memory != VK_NULL_HANDLE
        || slot.micromap != VK_NULL_HANDLE
        || slot.micromap_buffer != VK_NULL_HANDLE) {
        batch.acceleration_structures.push_back(
            renderer::frame::FrameRetireAccelerationResource{
                slot.handle,
                renderer::device::BufferResource{
                    slot.storage_buffer,
                    slot.storage_memory,
                    slot.storage_size},
                slot.micromap,
                renderer::device::BufferResource{
                    slot.micromap_buffer,
                    slot.micromap_memory,
                    slot.micromap_size}});
    }
    if (slot.vertex_buffer != VK_NULL_HANDLE
        || slot.vertex_memory != VK_NULL_HANDLE) {
        batch.buffers.push_back(renderer::device::BufferResource{
            slot.vertex_buffer,
            slot.vertex_memory,
            slot.vertex_size});
    }
    slot = {};
}

void move_texture_store_to_frame_retire_batch(
    std::shared_ptr<renderer::texture::TextureStore>& textures,
    renderer::frame::FrameRetireBatch& batch) noexcept {
    if (!textures) {
        return;
    }
    renderer::texture::TextureStore* const store = textures.get();
    store->hold();
    textures.reset();
    try {
        batch.external_releases.push_back(renderer::frame::FrameRetireExternalRelease{
            [](void* held) noexcept { static_cast<renderer::texture::TextureStore*>(held)->release_hold(); },
            store});
    } catch (...) {
        // Out of memory for the entry: the hold is never released, so the
        // store stays rather than be freed under a frame in flight.
    }
}

renderer::frame::FrameRetireBatch take_native_section_proxy_frame_retire_batch(
    NativeSectionProxySlot& slot) {
    renderer::frame::FrameRetireBatch batch{};
    move_resident_section_blas_to_frame_retire_batch(
        slot.blas,
        batch);
    ResidentSectionHitDataSlot& hit = slot.hit_data;
    move_buffer_to_frame_retire_batch(
        hit.material_buffer, hit.material_memory, hit.material_size, batch);
    move_buffer_to_frame_retire_batch(
        hit.uv_buffer, hit.uv_memory, hit.uv_size, batch);
    // The section's rows name its texture store's records, so the store goes
    // with the frames that read them.
    move_texture_store_to_frame_retire_batch(slot.textures, batch);
    slot = {};
    return batch;
}

void destroy_section_hit_data_slot(
    const SectionGpuDestroyContext& context,
    ResidentSectionHitDataSlot& slot) {
    if (context.device != VK_NULL_HANDLE && context.allocator != nullptr) {
        context.allocator->destroy_buffer(slot.material_buffer, slot.material_memory);
        context.allocator->destroy_buffer(slot.uv_buffer, slot.uv_memory);
    }
    slot = {};
}

void destroy_native_section_proxy_slot(
    const SectionGpuDestroyContext& context,
    NativeSectionProxySlot& slot) {
    destroy_section_blas_slot(context, slot.blas);
    destroy_section_hit_data_slot(context, slot.hit_data);
    slot = {};
}

}  // namespace renderer::scene
