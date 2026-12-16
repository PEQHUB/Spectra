#ifndef NATIVE_RENDERER_SCENE_SECTION_PROXY_RESOURCES_H
#define NATIVE_RENDERER_SCENE_SECTION_PROXY_RESOURCES_H

#include <cstdint>
#include <vector>

#include "gpu_hit_data.h"
#include "section_opacity_micromap.h"
#include "section_store.h"

namespace renderer::scene {

struct SectionProxyResourcePayload {
    std::vector<float> triangle_vertices;
    // The BLAS's opacity micromap and each triangle's index into it.
    SectionOpacityMicromap opacity;
    // Whether a quad lets light through (a translucent material: glass, ice,
    // a fluid's surface). world_rt_shadow_hits.glsl multiplies a shadow ray's
    // transmittance by each such triangle, so only then must the BLAS run
    // each any-hit once; a cut-out's test gives the same answer however
    // often it runs.
    bool translucent = false;
    std::vector<GpuMaterial> materials;
    std::vector<GpuQuadUv> uvs;
    SectionHitBlob hit_blob;
};

struct SectionProxyBlasResources {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkBuffer storage_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation storage_memory = VK_NULL_HANDLE;
    VkDeviceSize storage_size = 0;
    VkDeviceAddress address = 0;
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation vertex_memory = VK_NULL_HANDLE;
    VkDeviceSize vertex_size = 0;
    std::uint64_t build_gpu_micros = 0;
    std::uint64_t upload_gpu_micros = 0;
    std::uint64_t scratch_bytes = 0;
    int triangle_count = 0;
    VkDeviceSize storage_allocation_size = 0;
    VkDeviceSize vertex_allocation_size = 0;
    VkDeviceAddress hit_blob_address = 0;
    SectionHitBlobLayout hit_blob{};
    VkMicromapEXT micromap = VK_NULL_HANDLE;
    VkBuffer micromap_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation micromap_memory = VK_NULL_HANDLE;
    VkDeviceSize micromap_size = 0;
    VkDeviceSize micromap_allocation_size = 0;
    SectionOpacityReference opacity{};
};

struct SectionProxyHitDataResources {
    VkBuffer material_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation material_memory = VK_NULL_HANDLE;
    VkDeviceSize material_size = 0;
    VkBuffer uv_buffer = VK_NULL_HANDLE;
    renderer::device::GpuAllocation uv_memory = VK_NULL_HANDLE;
    VkDeviceSize uv_size = 0;
    std::uint64_t upload_gpu_micros = 0;
    int material_count = 0;
    int uv_count = 0;
};

struct SectionProxyBuiltResources {
    SectionProxyBlasResources blas;
    SectionProxyHitDataResources hit_data;
};

struct PreparedSectionProxyResourceCommit {
    ResidentSectionBlasSlot blas;
    ResidentSectionHitDataSlot hit_data;
    std::uint64_t next_generation = 0;
    std::uint64_t next_access_generation = 0;
};

// micromap_max_level: the finest micromap the BLAS may take; 0 for special
// indices alone (SectionOpacityMicromap).
SectionProxyResourcePayload build_section_proxy_resource_payload(
    const NativeSectionProxySlot& slot,
    std::uint32_t micromap_max_level = 0);

void commit_section_proxy_resources(
    NativeSectionProxySlot& slot,
    const SectionProxyBuiltResources& resources,
    std::uint64_t& generation,
    std::uint64_t& access_generation);

PreparedSectionProxyResourceCommit prepare_section_proxy_resource_commit(
    const NativeSectionProxySlot& slot,
    const SectionProxyBuiltResources& resources,
    std::uint64_t generation,
    std::uint64_t access_generation);

void commit_prepared_section_proxy_resources(
    NativeSectionProxySlot& slot,
    PreparedSectionProxyResourceCommit prepared,
    std::uint64_t& generation,
    std::uint64_t& access_generation) noexcept;

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_PROXY_RESOURCES_H
