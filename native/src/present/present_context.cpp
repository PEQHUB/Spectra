#include "present_context.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <sstream>
#include <stdexcept>

#include "../device/command_context.h"
#include "../device/gpu_runtime.h"
#include "world_rt_spv.hpp"

namespace renderer::present {
namespace {

void check(VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        std::ostringstream out;
        out << where << " failed VkResult=" << static_cast<int>(result);
        if (result == VK_ERROR_DEVICE_LOST) {
            throw renderer::device::VulkanDeviceLostError(out.str());
        }
        throw std::runtime_error(out.str());
    }
}

std::string format_name(VkFormat format) {
    switch (format) {
        case VK_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
        case VK_FORMAT_B8G8R8A8_SRGB: return "B8G8R8A8_SRGB";
        case VK_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
        case VK_FORMAT_R16G16B16A16_SFLOAT: return "R16G16B16A16_SFLOAT";
        case VK_FORMAT_R32_SFLOAT: return "R32_SFLOAT";
        case VK_FORMAT_R16G16_SFLOAT: return "R16G16_SFLOAT";
        default: return "format-" + std::to_string(static_cast<int>(format));
    }
}

constexpr std::uint32_t k_host_composite_image_count = 4;

VkExtent2D client_extent(const PresentContext& context) {
    return VkExtent2D{
        static_cast<std::uint32_t>(std::max<std::int32_t>(1, context.window_width)),
        static_cast<std::uint32_t>(std::max<std::int32_t>(1, context.window_height))};
}

}  // namespace

void on_window_resize(
    PresentContext& context,
    std::int32_t requested_width,
    std::int32_t requested_height,
    bool renderer_ready) {
    const std::int32_t previous_width = context.window_width;
    const std::int32_t previous_height = context.window_height;
    context.window_width = requested_width;
    context.window_height = requested_height;
    if (renderer_ready
        && (previous_width != context.window_width || previous_height != context.window_height)) {
        request_swapchain_recreate(context, "native-resize");
    }
}

VkResult create_output_pipeline(VkDevice device, VkPipelineLayout layout, const VkFormat* formats,
    std::uint32_t format_count, const std::uint8_t* fragment, std::size_t fragment_size, const char* entry,
    VkPipeline& output, const VkSpecializationInfo* specialization) noexcept {
    if (format_count == 0 || format_count > 4) return VK_ERROR_INITIALIZATION_FAILED;
    const std::uint8_t* code[] = {renderer_shaders::output_modes_vs, fragment};
    const std::size_t sizes[] = {renderer_shaders::output_modes_vs_size, fragment_size};
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, VK_NULL_HANDLE, "FullscreenVS"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, VK_NULL_HANDLE, entry}};
    VkResult result = VK_SUCCESS;
    stages[1].pSpecializationInfo = specialization;
    for (unsigned i = 0; i < 2 && result == VK_SUCCESS; ++i) {
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = sizes[i];
        module.pCode = reinterpret_cast<const std::uint32_t*>(code[i]);
        result = vkCreateShaderModule(device, &module, nullptr, &stages[i].module);
    }
    if (result == VK_SUCCESS) {
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = format_count;
        rendering.pColorAttachmentFormats = formats;
        VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState attachments[4]{};
        for (VkPipelineColorBlendAttachmentState& attachment : attachments) {
            attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
                | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = format_count;
        blend.pAttachments = attachments;
        const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = states;
        VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pipeline.pNext = &rendering;
        pipeline.stageCount = 2;
        pipeline.pStages = stages;
        pipeline.pVertexInputState = &vertex;
        pipeline.pInputAssemblyState = &assembly;
        pipeline.pViewportState = &viewport;
        pipeline.pRasterizationState = &raster;
        pipeline.pMultisampleState = &samples;
        pipeline.pColorBlendState = &blend;
        pipeline.pDynamicState = &dynamic;
        pipeline.layout = layout;
        result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &output);
    }
    for (const auto& stage : stages) {
        if (stage.module != VK_NULL_HANDLE) vkDestroyShaderModule(device, stage.module, nullptr);
    }
    return result;
}

// shaders/weather_depth.hlsl behind output_modes.hlsl's fullscreen triangle.
// Nothing fails for its lack: the frame then shows no vanilla weather.
void create_weather_depth_pipeline(PresentContext& context, VkDevice device) noexcept {
    const VkDescriptorSetLayoutBinding binding{
        0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set.bindingCount = 1;
    set.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(device, &set, nullptr, &context.weather_depth_set_layout) != VK_SUCCESS) return;
    const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WeatherDepthPush)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &context.weather_depth_set_layout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device, &layout, nullptr, &context.weather_depth_layout) != VK_SUCCESS) return;
    const std::uint8_t* code[] = {renderer_shaders::output_modes_vs, renderer_shaders::weather_depth_ps};
    const std::size_t sizes[] = {renderer_shaders::output_modes_vs_size, renderer_shaders::weather_depth_ps_size};
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, VK_NULL_HANDLE, "FullscreenVS", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, VK_NULL_HANDLE, "WeatherDepthPS", nullptr}};
    VkResult result = VK_SUCCESS;
    for (unsigned i = 0; i < 2 && result == VK_SUCCESS; ++i) {
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = sizes[i];
        module.pCode = reinterpret_cast<const std::uint32_t*>(code[i]);
        result = vkCreateShaderModule(device, &module, nullptr, &stages[i].module);
    }
    if (result == VK_SUCCESS) {
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = states;
        VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pipeline.pNext = &rendering;
        pipeline.stageCount = 2;
        pipeline.pStages = stages;
        pipeline.pVertexInputState = &vertex;
        pipeline.pInputAssemblyState = &assembly;
        pipeline.pViewportState = &viewport;
        pipeline.pRasterizationState = &raster;
        pipeline.pMultisampleState = &samples;
        pipeline.pDepthStencilState = &depth;
        pipeline.pColorBlendState = &blend;
        pipeline.pDynamicState = &dynamic;
        pipeline.layout = context.weather_depth_layout;
        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &context.weather_depth_pipeline) != VK_SUCCESS) {
            context.weather_depth_pipeline = VK_NULL_HANDLE;
        }
    }
    for (const auto& stage : stages) {
        if (stage.module != VK_NULL_HANDLE) vkDestroyShaderModule(device, stage.module, nullptr);
    }
}

VkResult create_composite_pipeline(PresentContext& context, VkDevice device) noexcept {
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    // Equal-size draws sample texel centres; resized draws match the old linear blit.
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkResult result = vkCreateSampler(device, &sampler, nullptr, &context.composite_sampler);
    if (result != VK_SUCCESS) return result;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &context.composite_sampler}};
    VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set.bindingCount = 2;
    set.pBindings = bindings;
    result = vkCreateDescriptorSetLayout(device, &set, nullptr, &context.composite_set_layout);
    if (result != VK_SUCCESS) return result;
    const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(OutputControls)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &context.composite_set_layout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    result = vkCreatePipelineLayout(device, &layout, nullptr, &context.composite_pipeline_layout);
    if (result != VK_SUCCESS) return result;
    create_weather_depth_pipeline(context, device);

    const VkFormat formats[] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    result = create_output_pipeline(device, context.composite_pipeline_layout, formats, 1,
        renderer_shaders::output_modes_ps, renderer_shaders::output_modes_ps_size, "CompositePS",
        context.composite_sdr_pipeline);
    context.composite_pipeline = context.composite_sdr_pipeline;
    if (result != VK_SUCCESS) return result;
    // DLSS Frame Generation's HUD-less copy; without it no frame is generated.
    if (create_output_pipeline(device, context.composite_pipeline_layout, formats, 2,
            renderer_shaders::output_modes_hudless_ps, renderer_shaders::output_modes_hudless_ps_size,
            "CompositeHudlessPS", context.composite_sdr_hudless_pipeline) != VK_SUCCESS) {
        vkDestroyPipeline(device, context.composite_sdr_hudless_pipeline, nullptr);
        context.composite_sdr_hudless_pipeline = VK_NULL_HANDLE;
    }
    context.composite_hudless_pipeline = context.composite_sdr_hudless_pipeline;
    return VK_SUCCESS;
}

namespace {

// A PsychoV version's pipelines past PsychoV31's: PsychoV32's or PsychoV35's.
CompositeVersionPipelines& version_pipelines(PresentContext& context, int version) noexcept {
    return version == 32 ? context.composite_v32 : context.composite_v35;
}

// A PsychoV version's composite pair (main and HUD-less) for an output, made once
// with output_modes.hlsl's composite_psychov at the version; the HUD-less one stays
// null where it cannot be made. False where the main one cannot, now or before.
bool make_composite_version(PresentContext& context, VkDevice device, bool hdr, int version) noexcept {
    CompositeVersionPipelines& pipelines = version_pipelines(context, version);
    VkPipeline& pipeline = hdr ? pipelines.hdr : pipelines.sdr;
    VkPipeline& hudless = hdr ? pipelines.hdr_hudless : pipelines.sdr_hudless;
    bool& failed = hdr ? pipelines.hdr_failed : pipelines.sdr_failed;
    if (pipeline != VK_NULL_HANDLE) return true;
    if (failed) return false;
    const std::uint32_t selected = static_cast<std::uint32_t>(version);
    const VkSpecializationMapEntry entry{1, 0, sizeof(selected)};
    const VkSpecializationInfo specialization{1, &entry, sizeof(selected), &selected};
    const VkFormat format = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat formats[] = {format, format};
    if (create_output_pipeline(device, context.composite_pipeline_layout, formats, 1,
            hdr ? renderer_shaders::output_modes_hdr_ps : renderer_shaders::output_modes_ps,
            hdr ? renderer_shaders::output_modes_hdr_ps_size : renderer_shaders::output_modes_ps_size,
            hdr ? "CompositeHdrPS" : "CompositePS", pipeline, &specialization) != VK_SUCCESS) {
        vkDestroyPipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
        failed = true;
        return false;
    }
    if (create_output_pipeline(device, context.composite_pipeline_layout, formats, 2,
            hdr ? renderer_shaders::output_modes_hdr_hudless_ps : renderer_shaders::output_modes_hudless_ps,
            hdr ? renderer_shaders::output_modes_hdr_hudless_ps_size : renderer_shaders::output_modes_hudless_ps_size,
            hdr ? "CompositeHdrHudlessPS" : "CompositeHudlessPS", hudless, &specialization) != VK_SUCCESS) {
        vkDestroyPipeline(device, hudless, nullptr);
        hudless = VK_NULL_HANDLE;
    }
    return true;
}

// Points the composite's aliases at the output's pipelines of the PsychoV
// version, PsychoV31's where the version's cannot be made (false then). The
// output's PsychoV31 pipeline exists.
bool select_composite(PresentContext& context, VkDevice device, bool hdr, int version) noexcept {
    const bool own = version == 32 || version == 35;
    const bool made = !own || make_composite_version(context, device, hdr, version);
    if (own && made) {
        const CompositeVersionPipelines& pipelines = version_pipelines(context, version);
        context.composite_pipeline = hdr ? pipelines.hdr : pipelines.sdr;
        context.composite_hudless_pipeline = hdr ? pipelines.hdr_hudless : pipelines.sdr_hudless;
    } else {
        context.composite_pipeline = hdr ? context.composite_hdr_pipeline : context.composite_sdr_pipeline;
        context.composite_hudless_pipeline = hdr ? context.composite_hdr_hudless_pipeline : context.composite_sdr_hudless_pipeline;
    }
    context.composite_format = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    return made;
}

void destroy_version_pipelines(CompositeVersionPipelines& pipelines, VkDevice device) noexcept {
    vkDestroyPipeline(device, pipelines.hdr, nullptr);
    vkDestroyPipeline(device, pipelines.sdr, nullptr);
    vkDestroyPipeline(device, pipelines.hdr_hudless, nullptr);
    vkDestroyPipeline(device, pipelines.sdr_hudless, nullptr);
    pipelines = {};
}

}  // namespace

bool set_composite_hdr(PresentContext& context, VkPhysicalDevice physical_device,
    VkDevice device, bool hdr, float peak) noexcept {
    if (hdr && (!std::isfinite(peak) || peak < 1.0f)) return false;
    // Only the drained output-mode transaction calls this. Keep the cheap
    // native variant for reuse; shutdown owns it, never the per-frame draw.
    if (hdr && context.composite_hdr_pipeline == VK_NULL_HANDLE) {
        VkFormatProperties fp16{};
        vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16G16B16A16_SFLOAT, &fp16);
        constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
            | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        const VkFormat formats[] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT};
        const VkResult result = (fp16.optimalTilingFeatures & required) != required ? VK_ERROR_FORMAT_NOT_SUPPORTED
            : create_output_pipeline(device, context.composite_pipeline_layout, formats, 1,
                renderer_shaders::output_modes_hdr_ps, renderer_shaders::output_modes_hdr_ps_size,
                "CompositeHdrPS", context.composite_hdr_pipeline);
        if (result != VK_SUCCESS) {
            vkDestroyPipeline(device, context.composite_hdr_pipeline, nullptr);
            context.composite_hdr_pipeline = VK_NULL_HANDLE;
            return false;
        }
        if (create_output_pipeline(device, context.composite_pipeline_layout, formats, 2,
                renderer_shaders::output_modes_hdr_hudless_ps, renderer_shaders::output_modes_hdr_hudless_ps_size,
                "CompositeHdrHudlessPS", context.composite_hdr_hudless_pipeline) != VK_SUCCESS) {
            vkDestroyPipeline(device, context.composite_hdr_hudless_pipeline, nullptr);
            context.composite_hdr_hudless_pipeline = VK_NULL_HANDLE;
        }
    }
    const VkPipeline selected = hdr ? context.composite_hdr_pipeline : context.composite_sdr_pipeline;
    if (selected == VK_NULL_HANDLE) return false;
    // The caller sends the complete settings snapshot in this same transaction.
    // Do not reset the user's Psycho controls when selecting a pipeline. The
    // version is the last snapshot's; one that cannot be made for this output
    // leaves PsychoV31, as set_composite_psychov does.
    select_composite(context, device, hdr, static_cast<int>(context.composite_controls.psychov32[0]));
    return true;
}

bool set_composite_psychov(PresentContext& context, VkDevice device, int version) noexcept {
    if (context.composite_pipeline == VK_NULL_HANDLE) return false;
    return select_composite(context, device, composite_hdr(context), version);
}

void destroy_composite_pipeline(PresentContext& context, VkDevice device) noexcept {
    if (device == VK_NULL_HANDLE) return;
    vkDestroyPipeline(device, context.composite_hdr_pipeline, nullptr);
    vkDestroyPipeline(device, context.composite_sdr_pipeline, nullptr);
    vkDestroyPipeline(device, context.composite_hdr_hudless_pipeline, nullptr);
    vkDestroyPipeline(device, context.composite_sdr_hudless_pipeline, nullptr);
    destroy_version_pipelines(context.composite_v32, device);
    destroy_version_pipelines(context.composite_v35, device);
    vkDestroyPipelineLayout(device, context.composite_pipeline_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, context.composite_set_layout, nullptr);
    vkDestroySampler(device, context.composite_sampler, nullptr);
    vkDestroyPipeline(device, context.weather_depth_pipeline, nullptr);
    vkDestroyPipelineLayout(device, context.weather_depth_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, context.weather_depth_set_layout, nullptr);
    context.weather_depth_pipeline = VK_NULL_HANDLE;
    context.weather_depth_layout = VK_NULL_HANDLE;
    context.weather_depth_set_layout = VK_NULL_HANDLE;
    context.composite_pipeline = VK_NULL_HANDLE;
    context.composite_sdr_pipeline = VK_NULL_HANDLE;
    context.composite_hdr_pipeline = VK_NULL_HANDLE;
    context.composite_hudless_pipeline = VK_NULL_HANDLE;
    context.composite_sdr_hudless_pipeline = VK_NULL_HANDLE;
    context.composite_hdr_hudless_pipeline = VK_NULL_HANDLE;
    context.composite_format = VK_FORMAT_R8G8B8A8_UNORM;
    context.composite_controls = {};
    context.composite_pipeline_layout = VK_NULL_HANDLE;
    context.composite_set_layout = VK_NULL_HANDLE;
    context.composite_sampler = VK_NULL_HANDLE;
}

// The host ring holds linear FP16 radiance until Minecraft composites it.
void create_swapchain(
    PresentContext& context,
    VkDevice device,
    renderer::device::GpuAllocator& allocator) {
    const VkExtent2D extent = client_extent(context);
    context.composite_descriptor_pool = VK_NULL_HANDLE;
    context.swapchain_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    context.swapchain_format_name = format_name(context.swapchain_format);
    context.swapchain_extent = extent;
    context.swapchain_images.clear();
    context.swapchain_images.resize(k_host_composite_image_count);
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * k_host_composite_image_count},
        {VK_DESCRIPTOR_TYPE_SAMPLER, k_host_composite_image_count}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 2 * k_host_composite_image_count;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(device, &pool, nullptr, &context.composite_descriptor_pool),
        "vkCreateDescriptorPool host composite");
    for (SwapchainImageState& image : context.swapchain_images) {
        VkImageCreateInfo image_info{};
        image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image_info.imageType = VK_IMAGE_TYPE_2D;
        image_info.format = context.swapchain_format;
        image_info.extent = VkExtent3D{extent.width, extent.height, 1};
        image_info.mipLevels = 1;
        image_info.arrayLayers = 1;
        image_info.samples = VK_SAMPLE_COUNT_1_BIT;
        image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        // Written by the present pass (frame/world_rt_present_pass.h).
        image_info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        const renderer::device::ImageResource created = allocator.create_image(image_info);
        image.image = created.image;
        image.host_memory = created.memory;
        image.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        image.composite_done_value = 0;

        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = image.image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = context.swapchain_format;
        view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view_info.subresourceRange.levelCount = 1;
        view_info.subresourceRange.layerCount = 1;
        check(vkCreateImageView(device, &view_info, nullptr, &image.view), "vkCreateImageView host composite");
        VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocation.descriptorPool = context.composite_descriptor_pool;
        allocation.descriptorSetCount = 1;
        allocation.pSetLayouts = &context.composite_set_layout;
        check(vkAllocateDescriptorSets(device, &allocation, &image.composite_set),
            "vkAllocateDescriptorSets host composite");
        const VkDescriptorImageInfo sampled{VK_NULL_HANDLE, image.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = image.composite_set;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo = &sampled;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        if (context.weather_depth_set_layout != VK_NULL_HANDLE) {
            allocation.pSetLayouts = &context.weather_depth_set_layout;
            check(vkAllocateDescriptorSets(device, &allocation, &image.weather_depth_set),
                "vkAllocateDescriptorSets weather depth");
        }
    }
    context.host.next_image = 0;
    context.host.latest_valid = false;
    context.host.latest_image = 0;
    context.host.latest_retire_value = 0;
    if (context.swapchain_generation == std::numeric_limits<std::uint64_t>::max()) {
        throw std::runtime_error("swapchain generation exhausted");
    }
    ++context.swapchain_generation;
}

void write_weather_depth_set(VkDevice device, SwapchainImageState& image) {
    if (image.weather_depth_set == VK_NULL_HANDLE || image.frame_generation_depth.view == VK_NULL_HANDLE) {
        return;
    }
    const VkDescriptorImageInfo sampled{VK_NULL_HANDLE, image.frame_generation_depth.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = image.weather_depth_set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &sampled;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

void destroy_swapchain(
    PresentContext& context,
    VkDevice device,
    renderer::device::GpuAllocator* allocator) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    if (context.composite_descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, context.composite_descriptor_pool, nullptr);
        context.composite_descriptor_pool = VK_NULL_HANDLE;
    }
    for (SwapchainImageState& image : context.swapchain_images) {
        if (image.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, image.view, nullptr);
            image.view = VK_NULL_HANDLE;
        }
        if (allocator != nullptr) {
            allocator->destroy_image(image.image, image.host_memory);
        }
        for (renderer::device::ImageResource* frame_image :
                {&image.frame_generation_depth, &image.frame_generation_motion}) {
            if (frame_image->view != VK_NULL_HANDLE) vkDestroyImageView(device, frame_image->view, nullptr);
            if (allocator != nullptr) allocator->destroy_image(frame_image->image, frame_image->memory);
            *frame_image = {};
        }
        image.frame_generation_extent = VkExtent2D{0, 0};
        image.frame_generation_valid = false;
        image.host_memory = nullptr;
        image.composite_done_value = 0;
        image.image = VK_NULL_HANDLE;
        image.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        image.command_buffer = VK_NULL_HANDLE;
        image.last_submitted_frame_retire_signal_value = 0;
    }
    context.swapchain_images.clear();
    context.command_buffer_retire_blocked = false;
    context.command_buffer_retire_blocked_image_index = 0;
    context.command_buffer_retire_required_value = 0;
    context.command_buffer_retire_completed_value = 0;
    context.swapchain_format = VK_FORMAT_UNDEFINED;
    context.swapchain_format_name.clear();
    context.swapchain_extent = VkExtent2D{0, 0};
}

void allocate_swapchain_command_buffers(
    PresentContext& context,
    VkDevice device,
    renderer::device::CommandContext& commands) {
    free_swapchain_command_buffers(context, device, commands);
    const std::uint32_t command_buffer_count = static_cast<std::uint32_t>(context.swapchain_images.size());
    if (command_buffer_count == 0) {
        return;
    }

    std::vector<VkCommandBuffer> command_buffers(command_buffer_count, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = renderer::device::command_pool(commands);
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = command_buffer_count;
    check(vkAllocateCommandBuffers(device, &alloc_info, command_buffers.data()), "vkAllocateCommandBuffers");
    for (std::uint32_t i = 0; i < command_buffer_count; ++i) {
        context.swapchain_images[i].command_buffer = command_buffers[i];
        context.swapchain_images[i].last_submitted_frame_retire_signal_value = 0;
    }
}

void free_swapchain_command_buffers(
    PresentContext& context,
    VkDevice device,
    renderer::device::CommandContext& commands) {
    std::vector<VkCommandBuffer> command_buffers;
    command_buffers.reserve(context.swapchain_images.size());
    for (SwapchainImageState& image : context.swapchain_images) {
        if (image.command_buffer != VK_NULL_HANDLE) {
            command_buffers.push_back(image.command_buffer);
            image.command_buffer = VK_NULL_HANDLE;
        }
        image.last_submitted_frame_retire_signal_value = 0;
    }
    renderer::device::free_command_buffers(device, commands, command_buffers);
}

VkResult acquire_next_image(
    PresentContext& context,
    VkDevice device,
    std::uint32_t* image_index) {
    // Never hand out the latest image (the host may composite it again)
    // or one that a pending host submit still reads.
    const auto count = static_cast<std::uint32_t>(context.swapchain_images.size());
    if (count == 0) {
        return VK_ERROR_OUT_OF_DATE_KHR;
    }
    std::uint64_t composited = 0;
    if (context.host.composite_done != VK_NULL_HANDLE) {
        const VkResult counter =
            vkGetSemaphoreCounterValue(device, context.host.composite_done, &composited);
        if (counter != VK_SUCCESS) {
            return counter;
        }
    }
    for (std::uint32_t attempt = 0; attempt < count; ++attempt) {
        const std::uint32_t index = (context.host.next_image + attempt) % count;
        if (context.host.latest_valid && index == context.host.latest_image) {
            continue;
        }
        if (context.swapchain_images[index].composite_done_value > composited) {
            continue;
        }
        context.host.next_image = (index + 1) % count;
        *image_index = index;
        return VK_SUCCESS;
    }
    return VK_NOT_READY;
}

void present_image(PresentContext& context, std::uint32_t image_index) {
    const SwapchainImageState& image = context.swapchain_images.at(image_index);
    // Present publishes the image for the next host composite.
    context.host.latest_valid = true;
    context.host.latest_image = image_index;
    context.host.latest_retire_value = image.last_submitted_frame_retire_signal_value;
}

bool host_composite_images_released(const PresentContext& context, VkDevice device, VkResult* status) {
    if (status != nullptr) {
        *status = VK_SUCCESS;
    }
    if (context.host.composite_done == VK_NULL_HANDLE) {
        return true;
    }
    std::uint64_t composited = 0;
    const VkResult result = vkGetSemaphoreCounterValue(device, context.host.composite_done, &composited);
    if (status != nullptr) {
        *status = result;
    }
    if (result != VK_SUCCESS) {
        return false;
    }
    for (const SwapchainImageState& image : context.swapchain_images) {
        if (image.composite_done_value > composited) {
            return false;
        }
    }
    return true;
}

void request_swapchain_recreate(PresentContext& context, std::string reason) {
    context.recreate_requested = true;
    context.recreate_reason = std::move(reason);
    ++context.recreate_request_count;
}

bool swapchain_recreate_requested(const PresentContext& context) {
    return context.recreate_requested;
}

void clear_swapchain_recreate_request(PresentContext& context) {
    context.recreate_requested = false;
    context.recreate_reason.clear();
}

void reset_present_timing(PresentContext& context) {
    context.timing_available = false;
    context.previous_present_frame_index = 0;
    context.last_present_seconds = 0.0;
    context.previous_present_seconds = 0.0;
    context.present_delta_seconds = 0.0;
}

void record_present_timing(PresentContext& context, std::uint64_t frame_index, double present_seconds) {
    context.previous_present_frame_index = frame_index;
    context.previous_present_seconds = context.last_present_seconds;
    context.present_delta_seconds =
        context.last_present_seconds > 0.0 ? present_seconds - context.last_present_seconds : 0.0;
    context.last_present_seconds = present_seconds;
    context.timing_available = context.previous_present_seconds > 0.0 && context.present_delta_seconds > 0.0;
}

}  // namespace renderer::present
