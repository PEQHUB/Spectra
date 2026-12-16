#ifndef NATIVE_RENDERER_SCENE_SECTION_STORE_H
#define NATIVE_RENDERER_SCENE_SECTION_STORE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include "../frame/frame_retire_queue.h"

#include "blas_generation.h"
#include "emitter_manifest.h"
#include "gpu_hit_data.h"
#include "section_hit_blob.h"
#include "section_opacity_micromap.h"
#include "seam/terrain_work_rank.h"
#include "world_rt_section_payload.h"

namespace renderer::texture {
class TextureStore;
}

namespace renderer::scene {

struct ResidentSectionBlasSlot {
    bool built = false;
    std::uint64_t generation = 0;
    std::uint64_t last_use_generation = 0;
    std::string dimension;
    std::string section_key;
    std::string payload_hash;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkBuffer storage_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation storage_memory = VK_NULL_HANDLE;
    VkDeviceSize storage_size = 0;
    VkDeviceAddress address = 0;
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation vertex_memory = VK_NULL_HANDLE;
    VkDeviceSize vertex_size = 0;
    // Hit records packed after the positions in vertex_buffer (section_hit_blob.h).
    VkDeviceAddress hit_blob_address = 0;
    SectionHitBlobLayout hit_blob{};
    // The opacity micromap the BLAS was built with and references; none
    // where its triangles' special indices say it all.
    VkMicromapEXT micromap = VK_NULL_HANDLE;
    VkBuffer micromap_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation micromap_memory = VK_NULL_HANDLE;
    VkDeviceSize micromap_size = 0;
    VkDeviceSize micromap_allocation_size = 0;
    // Its triangles' opacity indices, kept after the hit records in
    // vertex_buffer, with the micromap and its usage: what another BLAS of
    // the same triangles names their opacity by.
    SectionOpacityReference opacity{};
    std::uint64_t build_micros = 0;
    std::uint64_t build_gpu_micros = 0;
    std::uint64_t upload_gpu_micros = 0;
    std::uint64_t scratch_bytes = 0;
    int triangle_count = 0;
    // Bytes the two allocations occupy (VkMemoryRequirements).
    VkDeviceSize storage_allocation_size = 0;
    VkDeviceSize vertex_allocation_size = 0;
    BlasGenerationPublication generation_publication;
};

inline bool resident_section_blas_has_physical_handles(
    const ResidentSectionBlasSlot& slot) noexcept {
    return slot.handle != VK_NULL_HANDLE
        || slot.storage_buffer != VK_NULL_HANDLE
        || slot.storage_memory != VK_NULL_HANDLE
        || slot.vertex_buffer != VK_NULL_HANDLE
        || slot.vertex_memory != VK_NULL_HANDLE
        || slot.micromap != VK_NULL_HANDLE
        || slot.micromap_buffer != VK_NULL_HANDLE;
}

inline void publish_resident_section_blas_generation(
    ResidentSectionBlasSlot& slot,
    const std::uint64_t resource_generation) {
    slot.generation_publication = publish_blas_generation(
        BlasGenerationPublishInfo{
            slot.generation,
            resource_generation,
            slot.dimension,
            slot.section_key,
            slot.payload_hash,
            slot.handle,
            slot.storage_buffer,
            slot.storage_memory,
            slot.storage_size,
            slot.address,
            slot.vertex_buffer,
            slot.vertex_memory,
            slot.vertex_size});
}

inline bool resident_section_blas_generation_matches_physical_slot(
    const ResidentSectionBlasSlot& slot) noexcept {
    if (!slot.generation_publication.valid()
        || !blas_binding_physical_view_valid(
            *slot.generation_publication.binding)) {
        return false;
    }
    const BlasGpuBindingSnapshot& binding =
        *slot.generation_publication.binding;
    return binding.allocation_generation == slot.generation
        && binding.dimension == slot.dimension
        && binding.identity_key == slot.section_key
        && binding.payload_hash == slot.payload_hash
        && binding.handle == slot.handle
        && binding.storage_buffer == slot.storage_buffer
        && binding.storage_memory == slot.storage_memory
        && binding.storage_size == slot.storage_size
        && binding.address == slot.address
        && binding.vertex_buffer == slot.vertex_buffer
        && binding.vertex_memory == slot.vertex_memory
        && binding.vertex_size == slot.vertex_size;
}

struct ResidentSectionHitDataSlot {
    bool built = false;
    std::uint64_t generation = 0;
    std::uint64_t last_use_generation = 0;
    std::string dimension;
    std::string section_key;
    std::string payload_hash;
    VkBuffer material_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation material_memory = VK_NULL_HANDLE;
    VkDeviceSize material_size = 0;
    VkBuffer uv_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation uv_memory = VK_NULL_HANDLE;
    VkDeviceSize uv_size = 0;
    std::uint64_t build_millis = 0;
    std::uint64_t build_micros = 0;
    std::uint64_t upload_gpu_micros = 0;
    int material_count = 0;
    int uv_count = 0;
};

struct NativeSectionProxySlot {
    bool active = false;
    bool non_empty = false;
    std::uint64_t handle = 0;
    std::uint64_t generation = 0;
    std::uint64_t last_use_generation = 0;
    int section_x = 0;
    int section_y = 0;
    int section_z = 0;
    int quad_count = 0;
    bool bounds_valid = false;
    float min_x = 0.0f;
    float min_y = 0.0f;
    float min_z = 0.0f;
    float max_x = 0.0f;
    float max_y = 0.0f;
    float max_z = 0.0f;
    std::string dimension;
    std::string section_key;
    std::string source_hash;
    std::string palette_identity_key;
    std::uint64_t palette_sequence_id = 0;
    std::uint64_t palette_world_generation = 0;
    std::uint64_t palette_journal_revision = 0;
    std::uint64_t palette_resource_generation = 0;
    // The section's mesh revision in the terrain store, independent of
    // native GPU publication generations.
    std::uint64_t section_generation = 0;
    renderer::seam::TerrainWorkRank terrain_work_rank{};
    std::string proxy_hash;
    std::string blas_hash;
    std::vector<float> vertices;
    std::vector<float> uvs;
    std::vector<std::int32_t> materials;
    // The texture store the materials' slots index, held while the section
    // can be drawn and let go through the frame-retire queue; and the slots,
    // which upload before the section's batch builds.
    std::shared_ptr<renderer::texture::TextureStore> textures;
    std::vector<std::uint32_t> texture_slots;
    SectionEmitterManifest emitter_manifest;
    ResidentSectionBlasSlot blas;
    ResidentSectionHitDataSlot hit_data;
};

void release_native_section_proxy_cpu_build_payload(
    NativeSectionProxySlot& slot) noexcept;

// Destroys GPU owners no recorded frame references: never-published slots,
// or anything at teardown once the queue is idle. Owners a frame could have
// referenced go through the frame-retire queue instead.
struct SectionGpuDestroyContext {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDestroyAccelerationStructureKHR destroy_acceleration_structure = nullptr;
    renderer::device::GpuAllocator* allocator = nullptr;
    PFN_vkDestroyMicromapEXT destroy_micromap = nullptr;
};

// Physical teardown of a section BLAS owner.
inline void destroy_resident_section_blas_physical_owner(
    const SectionGpuDestroyContext& context,
    ResidentSectionBlasSlot& slot) {
    if (context.device == VK_NULL_HANDLE) {
        slot = {};
        return;
    }
    if (slot.handle != VK_NULL_HANDLE
        && context.destroy_acceleration_structure == nullptr) {
        throw std::runtime_error("blas-physical-destroy-callback-missing");
    }
    if (slot.handle != VK_NULL_HANDLE) {
        context.destroy_acceleration_structure(context.device, slot.handle, nullptr);
    }
    if (slot.micromap != VK_NULL_HANDLE && context.destroy_micromap != nullptr) {
        context.destroy_micromap(context.device, slot.micromap, nullptr);
    }
    if (context.allocator != nullptr) {
        context.allocator->destroy_buffer(slot.storage_buffer, slot.storage_memory);
        context.allocator->destroy_buffer(slot.vertex_buffer, slot.vertex_memory);
        context.allocator->destroy_buffer(slot.micromap_buffer, slot.micromap_memory);
    }
    slot = {};
}

// Moves every Vulkan handle of the BLAS into `batch` and empties the slot.
void move_resident_section_blas_to_frame_retire_batch(
    ResidentSectionBlasSlot& slot,
    renderer::frame::FrameRetireBatch& batch);

// Moves the holder's reference to a texture store into `batch`, so the store
// outlives every frame that may sample it. Never throws: without memory for
// the batch's entry, the store is kept for the process's life instead.
void move_texture_store_to_frame_retire_batch(
    std::shared_ptr<renderer::texture::TextureStore>& textures,
    renderer::frame::FrameRetireBatch& batch) noexcept;

// The frame-retire batch for everything a retired proxy slot owns on the GPU.
renderer::frame::FrameRetireBatch take_native_section_proxy_frame_retire_batch(
    NativeSectionProxySlot& slot);

bool section_identity_matches(
    std::string_view stored_dimension,
    std::string_view stored_section_key,
    std::string_view incoming_dimension,
    std::string_view incoming_section_key);

NativeSectionProxySlot* find_native_section_proxy_slot(
    std::vector<NativeSectionProxySlot>& slots,
    std::string_view section_key);

NativeSectionProxySlot* find_native_section_proxy_slot(
    std::vector<NativeSectionProxySlot>& slots,
    std::string_view dimension,
    std::string_view section_key);

std::size_t find_native_section_proxy_index(
    const std::vector<NativeSectionProxySlot>& slots,
    std::string_view section_key);

std::size_t find_native_section_proxy_index(
    const std::vector<NativeSectionProxySlot>& slots,
    std::string_view dimension,
    std::string_view section_key);

int native_section_proxy_active_count(const std::vector<NativeSectionProxySlot>& slots);

void destroy_section_blas_slot(
    const SectionGpuDestroyContext& context,
    ResidentSectionBlasSlot& slot);

void destroy_section_hit_data_slot(
    const SectionGpuDestroyContext& context,
    ResidentSectionHitDataSlot& slot);

void destroy_native_section_proxy_slot(
    const SectionGpuDestroyContext& context,
    NativeSectionProxySlot& slot);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_STORE_H
