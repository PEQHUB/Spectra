#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include <vulkan/vulkan.h>

#include "../device/gpu_resources.h"
#include "../device/gpu_runtime.h"

namespace renderer::frame {

struct WorldRtPipelineResource {
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

struct WorldRtShaderBindingTable {
    device::BufferResource buffer{};
    VkStridedDeviceAddressRegionKHR callable{};
    // The particle light pass's raygen record (shaders/world_rt.rgen,
    // PARTICLE_LIGHT) and the clouds' (CLOUD_NOISE, CLOUD_SHADOW).
    VkStridedDeviceAddressRegionKHR particle_light{};
    VkStridedDeviceAddressRegionKHR cloud_noise{};
    VkStridedDeviceAddressRegionKHR cloud_shadow{};
    // The sky's map's (CLOUD_ENV).
    VkStridedDeviceAddressRegionKHR cloud_environment{};
    // The overlay pass's, after RTXPT's paths (OVERLAY).
    VkStridedDeviceAddressRegionKHR overlay{};
    // The frame's sky constants', before every other pass (SKY_CONSTANTS).
    VkStridedDeviceAddressRegionKHR sky_constants{};
};

// The LabPBR maps the selected packs carry: the pipeline's shaders compile
// out what none of them can use (shaders/world_rt_surface.glsl,
// kMaterialFeatures, specialization constant 16).
inline constexpr std::uint32_t kWorldRtMaterialNormalMaps = 1u;    // _n: occlusion, relief
inline constexpr std::uint32_t kWorldRtMaterialSpecularMaps = 2u;  // a pack's own _s
inline constexpr std::uint32_t kWorldRtMaterialAll = kWorldRtMaterialNormalMaps | kWorldRtMaterialSpecularMaps;

struct WorldRtPipelineCache {
    WorldRtPipelineResource pipeline{};
    // The camera's clouds' march (shaders/world_rt_cloud_march.comp): a
    // compute pipeline over the trace's descriptor set and RTXPT's of the
    // first hits (frame/world_rt_frame_graph.h,
    // kWorldRtCloudMarchFirstHitsBinding). Its layout and the second set's
    // are its own; the first set's belongs to `pipeline`.
    WorldRtPipelineResource cloud_march{};
    WorldRtShaderBindingTable shader_binding_table{};
    // The material features its shaders were built with.
    std::uint32_t material_features = kWorldRtMaterialAll;
    std::uint64_t pipeline_generation = 0;
    std::uint64_t pipeline_build_millis = 0;
    std::uint64_t pipeline_reuse_count = 0;
    std::uint64_t sbt_generation = 0;
    std::uint64_t sbt_build_millis = 0;
    std::uint64_t sbt_reuse_count = 0;
    std::string pipeline_last_action;
    // The built pipeline's ray tracing stack bytes by shader (the raygen's
    // is the state its paths keep across their trace calls), for the log.
    std::string pipeline_stack_sizes;
    std::string sbt_last_action;
    // The directory its shaders came from (WorldRtPipelineBackendContext).
    std::filesystem::path shader_directory;
};

struct WorldRtPipelineBackendContext {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_pipeline_properties{};
    PFN_vkCreateRayTracingPipelinesKHR create_ray_tracing_pipelines = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR get_ray_tracing_shader_group_handles = nullptr;
    PFN_vkGetRayTracingShaderGroupStackSizeKHR get_ray_tracing_shader_group_stack_size = nullptr;
    device::GpuRuntimeContext* gpu_runtime = nullptr;
    // The LabPBR maps the packs carry (kWorldRtMaterialNormalMaps).
    std::uint32_t material_features = kWorldRtMaterialAll;
    // Section BLASes carry per-triangle opacity (VK_EXT_opacity_micromap).
    bool opacity_micromap = false;
    // The paths' later rays are regrouped by what they hit
    // (VK_EXT_ray_tracing_invocation_reorder).
    bool reorder_paths = false;
    // Descriptor set 1: the texture pages (texture/texture_heap.h).
    VkDescriptorSetLayout texture_set_layout = VK_NULL_HANDLE;
    // A shader swap's variant (Bench's serve step): each stage's SPIR-V
    // from <directory>/<stage>.spv where that file is there, the build's
    // elsewhere; the stages are named as in create_world_rt_ray_tracing_pipeline
    // (overlay, cloud_shadow, cloud_environment, ...). Empty:
    // the build's shaders.
    std::filesystem::path shader_directory;
};

struct WorldRtPipelineFrameResult {
    bool pipeline_reused = false;
    bool sbt_reused = false;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline cloud_march_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout cloud_march_pipeline_layout = VK_NULL_HANDLE;
    VkStridedDeviceAddressRegionKHR sbt_callable{};
    VkStridedDeviceAddressRegionKHR sbt_particle_light{};
    VkStridedDeviceAddressRegionKHR sbt_cloud_noise{};
    VkStridedDeviceAddressRegionKHR sbt_cloud_shadow{};
    VkStridedDeviceAddressRegionKHR sbt_cloud_environment{};
    VkStridedDeviceAddressRegionKHR sbt_overlay{};
    VkStridedDeviceAddressRegionKHR sbt_sky_constants{};
    std::uint64_t pipeline_generation = 0;
    std::uint64_t sbt_generation = 0;
};

// What install_world_rt_replacement replaced, for the caller to
// release once no submitted frame can use it.
struct WorldRtPipelineRetired {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline cloud_march = VK_NULL_HANDLE;
    device::BufferResource shader_binding_table{};
};

// A rebuild's pipeline for other material features or shaders
// (build_world_rt_replacement), made off the frame thread, which keeps
// tracing with the cache's until install_world_rt_replacement puts it in.
struct WorldRtPipelineReplacement {
    VkPipeline pipeline = VK_NULL_HANDLE;
    // The camera's clouds' march from the same shaders: left as it was, a
    // swapped variant had changed every cloud pass but the one in view.
    VkPipeline cloud_march = VK_NULL_HANDLE;
    std::uint32_t material_features = 0;
    std::filesystem::path shader_directory;
    std::uint64_t build_millis = 0;
};

bool world_rt_pipeline_cache_ready(const WorldRtPipelineCache& cache);

bool world_rt_sbt_cache_ready(const WorldRtPipelineCache& cache);

WorldRtPipelineFrameResult ensure_world_rt_pipeline_cache(
    WorldRtPipelineCache& cache,
    const WorldRtPipelineBackendContext& context);

WorldRtPipelineFrameResult acquire_world_rt_pipeline_cache(
    WorldRtPipelineCache& cache);

// Builds the pipeline and the clouds' march with the context's material
// features and shaders, on the cache's layouts: the driver's compile, up to
// tens of seconds for shaders it has not seen. Any thread, while frames use
// the cache; the context needs no GPU runtime. Throws on failure, leaving
// nothing made.
WorldRtPipelineReplacement build_world_rt_replacement(
    const WorldRtPipelineBackendContext& context,
    VkPipelineLayout layout,
    VkPipelineLayout march_layout);

// On the frame thread: the replacement's shader binding table, made with
// the context's GPU runtime, and the replacement swapped into the cache;
// what it replaces goes to `retired` and the replacement is left empty. On
// failure this throws, the cache keeps what it had and the replacement
// keeps its pipeline.
void install_world_rt_replacement(
    WorldRtPipelineCache& cache,
    const WorldRtPipelineBackendContext& context,
    WorldRtPipelineReplacement& replacement,
    WorldRtPipelineRetired& retired);

// A replacement no frame used, destroyed.
void destroy_world_rt_replacement(VkDevice device, WorldRtPipelineReplacement& replacement) noexcept;

// Builds the ray tracing pipeline the context asks for on `layout` and
// destroys it: the driver keeps what it compiled, so that a rebuild to the
// same shaders later takes a fraction of a second. Any thread; throws on
// failure.
void warm_world_rt_ray_tracing_pipeline(
    const WorldRtPipelineBackendContext& context,
    VkPipelineLayout layout);

void destroy_world_rt_pipeline_cache(
    WorldRtPipelineCache& cache,
    VkDevice device,
    device::GpuAllocator* allocator);

}  // namespace renderer::frame
