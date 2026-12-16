#include "world_rt_pipeline_cache.h"

#include "../device/completed_buffer_owner.h"
#include "../device/deferred_pipeline.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "world_rt_frame_constants.h"
#include "world_rt_frame_graph.h"
#include "world_rt_frame_resources.h"
#include "world_rt_descriptor_cache.h"
#include "world_rt_spv.hpp"

namespace renderer::frame {
namespace {

void check(VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed VkResult="
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

VkDeviceSize align_up(VkDeviceSize value, VkDeviceSize alignment) {
    if (alignment == 0) {
        return value;
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

void destroy_pipeline_resource(
    VkDevice device,
    WorldRtPipelineResource& resource) {
    if (device != VK_NULL_HANDLE && resource.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, resource.pipeline, nullptr);
    }
    if (device != VK_NULL_HANDLE && resource.pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, resource.pipeline_layout, nullptr);
    }
    if (device != VK_NULL_HANDLE && resource.descriptor_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, resource.descriptor_set_layout, nullptr);
    }
    resource.pipeline = VK_NULL_HANDLE;
    resource.pipeline_layout = VK_NULL_HANDLE;
    resource.descriptor_set_layout = VK_NULL_HANDLE;
}

void destroy_shader_binding_table(
    device::GpuAllocator* allocator,
    WorldRtShaderBindingTable& sbt) {
    device::destroy_completed_buffer(allocator, sbt.buffer);
    sbt = {};
}

VkShaderModule create_shader_module(
    const WorldRtPipelineBackendContext& context,
    const std::uint8_t* data,
    std::size_t size) {
    VkShaderModuleCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    create_info.codeSize = size;
    create_info.pCode = reinterpret_cast<const std::uint32_t*>(data);
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(context.device, &create_info, nullptr, &module), "vkCreateShaderModule");
    return module;
}

// A stage's module: the SPIR-V in <shader_directory>/<stage>.spv where the
// context names a directory that holds it, else the build's.
VkShaderModule create_stage_module(
    const WorldRtPipelineBackendContext& context,
    const char* stage,
    const std::uint8_t* data,
    std::size_t size) {
    if (!context.shader_directory.empty()) {
        const std::filesystem::path file = context.shader_directory / (std::string(stage) + ".spv");
        std::ifstream in(file, std::ios::binary | std::ios::ate);
        if (in) {
            const std::streamoff bytes = in.tellg();
            std::vector<std::uint32_t> code(static_cast<std::size_t>(std::max<std::streamoff>(bytes, 0) + 3) / 4);
            in.seekg(0);
            if (bytes <= 0 || bytes % 4 != 0 || !in.read(reinterpret_cast<char*>(code.data()), bytes)) {
                throw std::runtime_error("shader variant stage unreadable: " + file.string());
            }
            return create_shader_module(
                context, reinterpret_cast<const std::uint8_t*>(code.data()), static_cast<std::size_t>(bytes));
        }
    }
    return create_shader_module(context, data, size);
}

struct ShaderModuleSet {
    VkDevice device = VK_NULL_HANDLE;
    VkShaderModule particle_light = VK_NULL_HANDLE;
    VkShaderModule cloud_noise = VK_NULL_HANDLE;
    VkShaderModule cloud_shadow = VK_NULL_HANDLE;
    VkShaderModule cloud_environment = VK_NULL_HANDLE;
    VkShaderModule overlay = VK_NULL_HANDLE;
    VkShaderModule sky_constants = VK_NULL_HANDLE;
    VkShaderModule shadow_glass = VK_NULL_HANDLE;

    void abandon() noexcept {
        device = VK_NULL_HANDLE;
        particle_light = VK_NULL_HANDLE;
        cloud_noise = VK_NULL_HANDLE;
        cloud_shadow = VK_NULL_HANDLE;
        cloud_environment = VK_NULL_HANDLE;
        overlay = VK_NULL_HANDLE;
        sky_constants = VK_NULL_HANDLE;
        shadow_glass = VK_NULL_HANDLE;
    }

    ~ShaderModuleSet() {
        if (device == VK_NULL_HANDLE) {
            return;
        }
        if (shadow_glass != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, shadow_glass, nullptr);
        }
        if (particle_light != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, particle_light, nullptr);
        }
        if (cloud_noise != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, cloud_noise, nullptr);
        }
        if (cloud_shadow != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, cloud_shadow, nullptr);
        }
        if (cloud_environment != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, cloud_environment, nullptr);
        }
        if (overlay != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, overlay, nullptr);
        }
        if (sky_constants != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, sky_constants, nullptr);
        }
    }
};

std::array<VkDescriptorSetLayoutBinding, kWorldRtDescriptorWriteCount> world_rt_descriptor_layout_bindings() {
    // The hit shaders and the glass callable, which reads the hits' records.
    constexpr VkShaderStageFlags kHitStages = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR
        | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
    // The raygens, and the camera's clouds' march (shaders/world_rt_cloud_march.comp),
    // a compute pass that reads the same set.
    constexpr VkShaderStageFlags kRayAndMarch = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT;
    const auto binding = [](std::uint32_t number, VkDescriptorType type, VkShaderStageFlags stages) {
        VkDescriptorSetLayoutBinding result{};
        result.binding = number;
        result.descriptorType = type;
        result.descriptorCount = 1;
        result.stageFlags = stages;
        return result;
    };
    return {
        // The scene; the glass callable traces the shadow segments that
        // cross glass again with its own ray query.
        binding(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR),
        binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // Section table: hit-record rows by instance custom index, which
        // also locate each section's lights for next-event estimation.
        binding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_RAYGEN_BIT_KHR | kHitStages),
        binding(7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The light tree's top over the sections that hold lights.
        binding(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kRayAndMarch | kHitStages),
        // Ray Reconstruction's specular albedo and specular hit distance.
        binding(13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The particle sheets: Ray Reconstruction's transparency layer.
        binding(15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The clouds' noise and sun shadow, sampled, and written by their
        // passes (frame/world_rt_clouds.h).
        binding(16, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRayAndMarch),
        binding(17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRayAndMarch),
        binding(18, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The sky's map, sampled, and written by its pass.
        binding(20, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRayAndMarch),
        binding(21, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The clouds' far shadow map, sampled, and written by their shadow
        // pass.
        binding(22, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRayAndMarch),
        binding(23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The heights the sky's map's clouds hide it at, sampled, and written
        // by its pass.
        binding(24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRayAndMarch),
        binding(25, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The cloud map, sampled, and written each frame by its pass.
        binding(26, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRayAndMarch),
        binding(27, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The clouds' view at High cloud quality: the frame's samples and
        // their depths, the history and its depths, sampled, and their next
        // state, which the clouds' march and the overlay's launch write and read.
        binding(28, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kRayAndMarch),
        binding(29, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kRayAndMarch),
        binding(30, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(31, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(32, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(33, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        // The high-cloud and gravity-wave mipped 2D noise, sampled and mip-0 written.
        binding(34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRayAndMarch),
        binding(35, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(36, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        binding(37, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
    };
}

// The pipeline's descriptor set layout and pipeline layout, which every
// build of the material features shares.
WorldRtPipelineResource create_world_rt_pipeline_layout(
    const WorldRtPipelineBackendContext& context) {
    if (context.device == VK_NULL_HANDLE) {
        throw std::runtime_error("WORLD RT pipeline has no device");
    }
    if (context.texture_set_layout == VK_NULL_HANDLE) {
        throw std::runtime_error("WORLD RT pipeline has no texture pages");
    }

    WorldRtPipelineResource resources{};
    try {
        const std::array<VkDescriptorSetLayoutBinding, kWorldRtDescriptorWriteCount> bindings =
            world_rt_descriptor_layout_bindings();
        VkDescriptorSetLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
        layout_info.pBindings = bindings.data();
        check(
            vkCreateDescriptorSetLayout(
                context.device,
                &layout_info,
                nullptr,
                &resources.descriptor_set_layout),
            "vkCreateDescriptorSetLayout pt");

        // WorldRtPushConstants for every stage (shaders/world_rt.rgen).
        std::array<VkPushConstantRange, 1> push_ranges{};
        push_ranges[0].stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR
            | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
        push_ranges[0].offset = 0;
        push_ranges[0].size = sizeof(WorldRtPushConstants);

        // Set 0: the frame's resources; set 1: the texture pages.
        const std::array<VkDescriptorSetLayout, 2> set_layouts{
            resources.descriptor_set_layout, context.texture_set_layout};
        VkPipelineLayoutCreateInfo pipeline_layout_info{};
        pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_info.setLayoutCount = static_cast<std::uint32_t>(set_layouts.size());
        pipeline_layout_info.pSetLayouts = set_layouts.data();
        pipeline_layout_info.pushConstantRangeCount = static_cast<std::uint32_t>(push_ranges.size());
        pipeline_layout_info.pPushConstantRanges = push_ranges.data();
        check(
            vkCreatePipelineLayout(
                context.device,
                &pipeline_layout_info,
                nullptr,
                &resources.pipeline_layout),
            "vkCreatePipelineLayout pt");
        return resources;
    } catch (const device::VulkanDeviceLostError&) {
        resources = {};
        throw;
    } catch (...) {
        destroy_pipeline_resource(context.device, resources);
        throw;
    }
}

// The shaders' specialization constants: 16 the material features
// (kWorldRtMaterialNormalMaps); 17 whether the paths' later rays are
// regrouped (shaders/world_rt_integrator.glsl, traceScatteredSurface). Every
// stage takes the same, and ignores those it does not declare. It points
// into itself: fill it in place.
struct PipelineSpecialization {
    std::array<std::int32_t, 2> values{};
    std::array<VkSpecializationMapEntry, 2> entries{};
    VkSpecializationInfo info{};

    PipelineSpecialization(const std::uint32_t material_features, const bool reorder_paths) noexcept
        : values{static_cast<std::int32_t>(material_features), reorder_paths ? VK_TRUE : VK_FALSE} {
        constexpr std::array<std::uint32_t, 2> kIds{16u, 17u};
        for (std::uint32_t index = 0; index < entries.size(); ++index) {
            entries[index] = {kIds[index], index * static_cast<std::uint32_t>(sizeof(std::int32_t)),
                sizeof(std::int32_t)};
        }
        info.mapEntryCount = static_cast<std::uint32_t>(entries.size());
        info.pMapEntries = entries.data();
        info.dataSize = sizeof(values);
        info.pData = values.data();
    }
    PipelineSpecialization(const PipelineSpecialization&) = delete;
    PipelineSpecialization& operator=(const PipelineSpecialization&) = delete;
};

// The ray tracing pipeline on `layout`.
VkPipeline create_world_rt_ray_tracing_pipeline(
    const WorldRtPipelineBackendContext& context,
    VkPipelineLayout layout) {
    if (context.create_ray_tracing_pipelines == nullptr) {
        throw std::runtime_error("WORLD RT pipeline create function missing");
    }

    ShaderModuleSet shaders{};
    shaders.device = context.device;
    try {
        shaders.particle_light = create_stage_module(
            context, "particle_light",
            renderer_shaders::world_rt_particle_light_rgen,
            renderer_shaders::world_rt_particle_light_rgen_size);
        shaders.cloud_noise = create_stage_module(
            context, "cloud_noise",
            renderer_shaders::world_rt_cloud_noise_rgen,
            renderer_shaders::world_rt_cloud_noise_rgen_size);
        shaders.cloud_shadow = create_stage_module(
            context, "cloud_shadow",
            renderer_shaders::world_rt_cloud_shadow_rgen,
            renderer_shaders::world_rt_cloud_shadow_rgen_size);
        shaders.cloud_environment = create_stage_module(
            context, "cloud_environment",
            renderer_shaders::world_rt_cloud_env_rgen,
            renderer_shaders::world_rt_cloud_env_rgen_size);
        shaders.overlay = create_stage_module(
            context, "overlay",
            renderer_shaders::world_rt_overlay_rgen,
            renderer_shaders::world_rt_overlay_rgen_size);
        shaders.sky_constants = create_stage_module(
            context, "sky_constants",
            renderer_shaders::world_rt_sky_constants_rgen,
            renderer_shaders::world_rt_sky_constants_rgen_size);
        shaders.shadow_glass = create_stage_module(
            context, "shadow_glass",
            renderer_shaders::world_rt_shadow_glass_rcall,
            renderer_shaders::world_rt_shadow_glass_rcall_size);

        const auto stage = [](VkShaderStageFlagBits stage_bit, VkShaderModule module) {
            VkPipelineShaderStageCreateInfo result{};
            result.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            result.stage = stage_bit;
            result.module = module;
            result.pName = "main";
            return result;
        };
        // Group g's shader is stage g.
        std::array<VkPipelineShaderStageCreateInfo, 7> stages{
            stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, shaders.particle_light),
            stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, shaders.cloud_noise),
            stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, shaders.cloud_shadow),
            stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, shaders.cloud_environment),
            stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, shaders.overlay),
            stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, shaders.sky_constants),
            stage(VK_SHADER_STAGE_CALLABLE_BIT_KHR, shaders.shadow_glass),
        };
        // Every stage takes the same constants and ignores those it does
        // not declare: the material features in every shader that includes
        // world_rt_surface.glsl.
        const PipelineSpecialization specialization(context.material_features, context.reorder_paths);
        for (VkPipelineShaderStageCreateInfo& specialized : stages) {
            specialized.pSpecializationInfo = &specialization.info;
        }

        // Groups (create_shader_binding_table's records): the particle light
        // pass's raygen, the clouds' noise and shadow raygens, the sky's map's
        // raygen, the overlay pass's raygen, the sky constants' raygen; last,
        // the glass a shadow ray crosses (callable record 0,
        // world_rt_shadow_glass.glsl). No raygen traces a ray: shadow rays
        // and the overlay's are ray queries (world_rt_common.glsl), so the
        // pipeline has no miss or hit shaders.
        std::array<VkRayTracingShaderGroupCreateInfoKHR, 7> groups{};
        for (std::size_t index = 0; index < groups.size(); ++index) {
            groups[index].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
            groups[index].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
            groups[index].generalShader = static_cast<std::uint32_t>(index);
            groups[index].closestHitShader = VK_SHADER_UNUSED_KHR;
            groups[index].anyHitShader = VK_SHADER_UNUSED_KHR;
            groups[index].intersectionShader = VK_SHADER_UNUSED_KHR;
        }

        // Every device has depth 1.
        constexpr std::uint32_t kRayRecursionDepth = 1;

        VkRayTracingPipelineCreateInfoKHR pipeline_info{};
        pipeline_info.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        pipeline_info.flags = context.opacity_micromap
            ? VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT
            : 0;
        pipeline_info.stageCount = static_cast<std::uint32_t>(stages.size());
        pipeline_info.pStages = stages.data();
        pipeline_info.groupCount = static_cast<std::uint32_t>(groups.size());
        pipeline_info.pGroups = groups.data();
        pipeline_info.maxPipelineRayRecursionDepth = kRayRecursionDepth;
        pipeline_info.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        check(device::create_ray_tracing_pipeline_joined(context.device, context.create_ray_tracing_pipelines,
                  pipeline_info, pipeline),
            "vkCreateRayTracingPipelinesKHR");
        return pipeline;
    } catch (const device::VulkanDeviceLostError&) {
        shaders.abandon();
        throw;
    }
}

// The pipeline's ray tracing stack bytes by shader (groups as
// create_world_rt_ray_tracing_pipeline makes them), for the build's log line.
std::string pipeline_stack_sizes(const WorldRtPipelineBackendContext& context, VkPipeline pipeline) {
    if (context.get_ray_tracing_shader_group_stack_size == nullptr || pipeline == VK_NULL_HANDLE) {
        return {};
    }
    const auto size = [&](std::uint32_t group, VkShaderGroupShaderKHR shader) {
        return std::to_string(context.get_ray_tracing_shader_group_stack_size(context.device, pipeline, group, shader));
    };
    return " stack overlay=" + size(4, VK_SHADER_GROUP_SHADER_GENERAL_KHR)
        + " shadowGlass=" + size(6, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
}

// The camera's clouds' march's pipeline (shaders/world_rt_cloud_march.comp)
// on `layout`. Throws on failure, leaving nothing made.
VkPipeline create_cloud_march_pipeline(const WorldRtPipelineBackendContext& context, VkPipelineLayout layout) {
    const VkShaderModule module = create_stage_module(
        context, "cloud_march",
        renderer_shaders::world_rt_cloud_march_comp,
        renderer_shaders::world_rt_cloud_march_comp_size);
    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = module;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result =
        vkCreateComputePipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
    vkDestroyShaderModule(context.device, module, nullptr);
    check(result, "vkCreateComputePipelines cloud march");
    return pipeline;
}

// The camera's clouds' march: a compute pass over the trace's descriptor set
// `set_layout` and RTXPT's set of its build's first hits
// (kWorldRtCloudMarchFirstHitsBinding), with the trace's push constants. The
// first set's layout is the trace's, which owns it; the second's is the
// march's own.
WorldRtPipelineResource create_cloud_march(
    const WorldRtPipelineBackendContext& context,
    VkDescriptorSetLayout set_layout) {
    WorldRtPipelineResource resources{};
    try {
        VkDescriptorSetLayoutCreateInfo first_hits_info{};
        first_hits_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        first_hits_info.bindingCount = 1;
        first_hits_info.pBindings = &kWorldRtCloudMarchFirstHitsBinding;
        check(
            vkCreateDescriptorSetLayout(context.device, &first_hits_info, nullptr, &resources.descriptor_set_layout),
            "vkCreateDescriptorSetLayout cloud march first hits");
        const std::array<VkDescriptorSetLayout, 2> set_layouts{set_layout, resources.descriptor_set_layout};
        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = sizeof(WorldRtPushConstants);
        VkPipelineLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout_info.setLayoutCount = static_cast<std::uint32_t>(set_layouts.size());
        layout_info.pSetLayouts = set_layouts.data();
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push_range;
        check(
            vkCreatePipelineLayout(context.device, &layout_info, nullptr, &resources.pipeline_layout),
            "vkCreatePipelineLayout cloud march");
        resources.pipeline = create_cloud_march_pipeline(context, resources.pipeline_layout);
        return resources;
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (...) {
        destroy_pipeline_resource(context.device, resources);
        throw;
    }
}

WorldRtShaderBindingTable create_shader_binding_table(
    const WorldRtPipelineBackendContext& context,
    VkPipeline pipeline) {
    if (context.gpu_runtime == nullptr) {
        throw std::runtime_error("WORLD RT SBT has no GPU runtime context");
    }
    if (context.get_ray_tracing_shader_group_handles == nullptr) {
        throw std::runtime_error("WORLD RT SBT group-handle function missing");
    }
    // create_world_rt_ray_tracing_pipeline's groups.
    constexpr std::uint32_t group_count = 7;
    const std::uint32_t handle_size =
        context.rt_pipeline_properties.shaderGroupHandleSize;
    const std::uint32_t stride = static_cast<std::uint32_t>(
        align_up(
            handle_size,
            context.rt_pipeline_properties.shaderGroupBaseAlignment));
    const VkDeviceSize sbt_size = static_cast<VkDeviceSize>(stride) * group_count;
    std::vector<std::uint8_t> handles(
        static_cast<std::size_t>(group_count) * handle_size);
    check(
        context.get_ray_tracing_shader_group_handles(
            context.device,
            pipeline,
            0,
            group_count,
            handles.size(),
            handles.data()),
        "vkGetRayTracingShaderGroupHandlesKHR");

    std::vector<std::uint8_t> records(static_cast<std::size_t>(sbt_size), 0);
    for (std::uint32_t group = 0; group < group_count; ++group) {
        std::memcpy(
            records.data() + static_cast<std::size_t>(group) * stride,
            handles.data() + static_cast<std::size_t>(group) * handle_size,
            handle_size);
    }

    WorldRtShaderBindingTable sbt{};
    try {
        // Every group record, the first included, starts on a base alignment.
        sbt.buffer = device::create_buffer(
            *context.gpu_runtime,
            sbt_size,
            VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            device::GpuMemoryPool::general,
            context.rt_pipeline_properties.shaderGroupBaseAlignment);
        device::upload_host_visible(
            *context.gpu_runtime,
            sbt.buffer,
            records.data(),
            sbt_size);
        const VkDeviceAddress address =
            device::buffer_address(*context.gpu_runtime, sbt.buffer);
        // Group `group`'s record alone.
        const auto record = [&](const std::uint32_t group) {
            return VkStridedDeviceAddressRegionKHR{address + VkDeviceSize{stride} * group, stride, stride};
        };
        sbt.particle_light = record(0);
        sbt.cloud_noise = record(1);
        sbt.cloud_shadow = record(2);
        sbt.cloud_environment = record(3);
        sbt.overlay = record(4);
        sbt.sky_constants = record(5);
        sbt.callable = record(6);
        return sbt;
    } catch (const device::VulkanDeviceLostError&) {
        sbt = {};
        throw;
    } catch (...) {
        destroy_shader_binding_table(context.gpu_runtime->allocator, sbt);
        throw;
    }
}

WorldRtPipelineFrameResult frame_result_from_cache(
    const WorldRtPipelineCache& cache,
    bool pipeline_reused,
    bool sbt_reused) {
    WorldRtPipelineFrameResult result{};
    result.pipeline_reused = pipeline_reused;
    result.sbt_reused = sbt_reused;
    result.descriptor_set_layout = cache.pipeline.descriptor_set_layout;
    result.pipeline_layout = cache.pipeline.pipeline_layout;
    result.pipeline = cache.pipeline.pipeline;
    result.cloud_march_pipeline = cache.cloud_march.pipeline;
    result.cloud_march_pipeline_layout = cache.cloud_march.pipeline_layout;
    result.sbt_callable = cache.shader_binding_table.callable;
    result.sbt_particle_light = cache.shader_binding_table.particle_light;
    result.sbt_cloud_noise = cache.shader_binding_table.cloud_noise;
    result.sbt_cloud_shadow = cache.shader_binding_table.cloud_shadow;
    result.sbt_cloud_environment = cache.shader_binding_table.cloud_environment;
    result.sbt_overlay = cache.shader_binding_table.overlay;
    result.sbt_sky_constants = cache.shader_binding_table.sky_constants;
    result.pipeline_generation = cache.pipeline_generation;
    result.sbt_generation = cache.sbt_generation;
    return result;
}

}  // namespace

bool world_rt_pipeline_cache_ready(const WorldRtPipelineCache& cache) {
    return cache.pipeline.descriptor_set_layout != VK_NULL_HANDLE
        && cache.pipeline.pipeline_layout != VK_NULL_HANDLE
        && cache.pipeline.pipeline != VK_NULL_HANDLE;
}

bool world_rt_sbt_cache_ready(const WorldRtPipelineCache& cache) {
    return cache.shader_binding_table.buffer.buffer != VK_NULL_HANDLE
        && cache.shader_binding_table.buffer.memory != VK_NULL_HANDLE
        && cache.shader_binding_table.buffer.size > 0
        && cache.shader_binding_table.overlay.deviceAddress != 0
        && cache.shader_binding_table.callable.deviceAddress != 0;
}

WorldRtPipelineFrameResult ensure_world_rt_pipeline_cache(
    WorldRtPipelineCache& cache,
    const WorldRtPipelineBackendContext& context) {
    bool pipeline_reused = false;
    bool sbt_reused = false;
    if (!world_rt_pipeline_cache_ready(cache)) {
        const auto started = std::chrono::steady_clock::now();
        WorldRtPipelineResource pipeline = create_world_rt_pipeline_layout(context);
        WorldRtPipelineResource march{};
        try {
            pipeline.pipeline = create_world_rt_ray_tracing_pipeline(context, pipeline.pipeline_layout);
            march = create_cloud_march(context, pipeline.descriptor_set_layout);
        } catch (const device::VulkanDeviceLostError&) {
            throw;
        } catch (...) {
            destroy_pipeline_resource(context.device, march);
            destroy_pipeline_resource(context.device, pipeline);
            throw;
        }
        cache.pipeline = pipeline;
        cache.cloud_march = march;
        cache.material_features = context.material_features;
        cache.shader_directory = context.shader_directory;
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count();
        cache.pipeline_build_millis =
            static_cast<std::uint64_t>(std::max<std::int64_t>(0, elapsed));
        ++cache.pipeline_generation;
        cache.pipeline_last_action = "build";
        cache.pipeline_stack_sizes = pipeline_stack_sizes(context, cache.pipeline.pipeline);
    } else {
        pipeline_reused = true;
        ++cache.pipeline_reuse_count;
        cache.pipeline_last_action = "reuse";
    }

    if (!world_rt_sbt_cache_ready(cache)) {
        const auto started = std::chrono::steady_clock::now();
        cache.shader_binding_table = create_shader_binding_table(context, cache.pipeline.pipeline);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count();
        cache.sbt_build_millis =
            static_cast<std::uint64_t>(std::max<std::int64_t>(0, elapsed));
        ++cache.sbt_generation;
        cache.sbt_last_action = "build";
    } else {
        sbt_reused = true;
        ++cache.sbt_reuse_count;
        cache.sbt_last_action = "reuse";
    }

    return frame_result_from_cache(cache, pipeline_reused, sbt_reused);
}

WorldRtPipelineFrameResult acquire_world_rt_pipeline_cache(
    WorldRtPipelineCache& cache) {
    if (!world_rt_pipeline_cache_ready(cache)) {
        throw std::runtime_error("WORLD RT pipeline cache was not prewarmed before frame record");
    }
    if (!world_rt_sbt_cache_ready(cache)) {
        throw std::runtime_error("WORLD RT shader binding table cache was not prewarmed before frame record");
    }
    ++cache.pipeline_reuse_count;
    ++cache.sbt_reuse_count;
    cache.pipeline_last_action = "reuse";
    cache.sbt_last_action = "reuse";
    return frame_result_from_cache(cache, true, true);
}

WorldRtPipelineReplacement build_world_rt_replacement(
    const WorldRtPipelineBackendContext& context,
    VkPipelineLayout layout,
    VkPipelineLayout march_layout) {
    const auto started = std::chrono::steady_clock::now();
    WorldRtPipelineReplacement replacement{};
    replacement.material_features = context.material_features;
    replacement.shader_directory = context.shader_directory;
    replacement.pipeline = create_world_rt_ray_tracing_pipeline(context, layout);
    try {
        replacement.cloud_march = create_cloud_march_pipeline(context, march_layout);
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (...) {
        vkDestroyPipeline(context.device, replacement.pipeline, nullptr);
        throw;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count();
    replacement.build_millis = static_cast<std::uint64_t>(std::max<std::int64_t>(0, elapsed));
    return replacement;
}

void install_world_rt_replacement(
    WorldRtPipelineCache& cache,
    const WorldRtPipelineBackendContext& context,
    WorldRtPipelineReplacement& replacement,
    WorldRtPipelineRetired& retired) {
    const WorldRtShaderBindingTable sbt = create_shader_binding_table(context, replacement.pipeline);
    retired.pipeline = cache.pipeline.pipeline;
    retired.cloud_march = cache.cloud_march.pipeline;
    retired.shader_binding_table = cache.shader_binding_table.buffer;
    cache.pipeline.pipeline = replacement.pipeline;
    cache.cloud_march.pipeline = replacement.cloud_march;
    cache.shader_binding_table = sbt;
    cache.material_features = replacement.material_features;
    cache.shader_directory = replacement.shader_directory;
    cache.pipeline_build_millis = replacement.build_millis;
    ++cache.pipeline_generation;
    ++cache.sbt_generation;
    cache.pipeline_last_action = "rebuild";
    cache.pipeline_stack_sizes = pipeline_stack_sizes(context, cache.pipeline.pipeline);
    cache.sbt_last_action = "rebuild";
    replacement = WorldRtPipelineReplacement{};
}

void destroy_world_rt_replacement(VkDevice device, WorldRtPipelineReplacement& replacement) noexcept {
    if (replacement.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, replacement.pipeline, nullptr);
    }
    if (replacement.cloud_march != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, replacement.cloud_march, nullptr);
    }
    replacement = WorldRtPipelineReplacement{};
}

void warm_world_rt_ray_tracing_pipeline(
    const WorldRtPipelineBackendContext& context,
    VkPipelineLayout layout) {
    const VkPipeline pipeline = create_world_rt_ray_tracing_pipeline(context, layout);
    vkDestroyPipeline(context.device, pipeline, nullptr);
}

void destroy_world_rt_pipeline_cache(
    WorldRtPipelineCache& cache,
    VkDevice device,
    device::GpuAllocator* allocator) {
    destroy_shader_binding_table(allocator, cache.shader_binding_table);
    destroy_pipeline_resource(device, cache.cloud_march);
    destroy_pipeline_resource(device, cache.pipeline);
}

}  // namespace renderer::frame
