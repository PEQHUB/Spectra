#include "world_rt_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "world_rt_spv.hpp"

namespace renderer::frame {
namespace {

constexpr std::uint32_t kGroupSize = 8;
constexpr std::uint32_t kReferenceBindings = 4;
constexpr std::uint32_t kBurstBindings = 3;

// std430 mirror of ReferencePush and BurstPush in shaders/world_rt_reference.comp
// and shaders/world_rt_burst.comp.
struct MeanPush {
    std::uint32_t size[2]{};
    std::uint32_t frames = 0;
    // The reference's jitter cycle; the burst's 1 to lay the transparency
    // layer over what is shown.
    std::uint32_t cycle = 1;
};

static_assert(sizeof(MeanPush) == 16, "reference push constants changed");

// The statistics' blocks, in render pixels: 32x32 output pixels at 2x, over
// which Ray Reconstruction's texture detail, rebuilt at the output size, and
// the reference's own noise both average out; and the rows they cover, above
// the developer DLSS DLL's overlay at the bottom of the frame.
constexpr std::uint32_t kStatisticsBlock = 16;
constexpr double kStatisticsRows = 0.8;
// Blocks this far below the mean block are black and left out.
constexpr double kStatisticsBlack = 1.0e-3;

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

void destroy_image_pass(const VkDevice device, WorldRtImagePass& pass) {
    if (device == VK_NULL_HANDLE) {
        pass = {};
        return;
    }
    if (pass.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, pass.pipeline, nullptr);
    }
    if (pass.layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, pass.layout, nullptr);
    }
    // Destroying the pool frees its sets.
    if (pass.pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, pass.pool, nullptr);
    }
    if (pass.set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, pass.set_layout, nullptr);
    }
    if (pass.module != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device, pass.module, nullptr);
    }
    pass = {};
}

// What it made is destroyed when a step fails.
WorldRtImagePass create_image_pass(
    device::GpuRuntimeContext& runtime,
    const std::uint8_t* code,
    const std::size_t code_size,
    const std::uint32_t binding_count,
    const std::size_t slot_count,
    const char* name) {
    WorldRtImagePass pass{};
    const std::string where = name;
    try {
        VkShaderModuleCreateInfo module{};
        module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        module.codeSize = code_size;
        module.pCode = reinterpret_cast<const std::uint32_t*>(code);
        check(vkCreateShaderModule(runtime.device, &module, nullptr, &pass.module),
            ("vkCreateShaderModule " + where).c_str());
        std::array<VkDescriptorSetLayoutBinding, kReferenceBindings> bindings{};
        for (std::uint32_t binding = 0; binding < binding_count; ++binding) {
            bindings[binding].binding = binding;
            bindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            bindings[binding].descriptorCount = 1;
            bindings[binding].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo set_layout{};
        set_layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        set_layout.bindingCount = binding_count;
        set_layout.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(runtime.device, &set_layout, nullptr, &pass.set_layout),
            ("vkCreateDescriptorSetLayout " + where).c_str());
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(MeanPush);
        VkPipelineLayoutCreateInfo layout{};
        layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &pass.set_layout;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(runtime.device, &layout, nullptr, &pass.layout),
            ("vkCreatePipelineLayout " + where).c_str());
        VkComputePipelineCreateInfo pipeline{};
        pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = pass.module;
        pipeline.stage.pName = "main";
        pipeline.layout = pass.layout;
        check(vkCreateComputePipelines(runtime.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pass.pipeline),
            ("vkCreateComputePipelines " + where).c_str());
        const VkDescriptorPoolSize pool_size{
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, static_cast<std::uint32_t>(binding_count * slot_count)};
        VkDescriptorPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool.maxSets = static_cast<std::uint32_t>(slot_count);
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &pool_size;
        check(vkCreateDescriptorPool(runtime.device, &pool, nullptr, &pass.pool),
            ("vkCreateDescriptorPool " + where).c_str());
        pass.sets.assign(slot_count, VK_NULL_HANDLE);
        for (VkDescriptorSet& set : pass.sets) {
            VkDescriptorSetAllocateInfo allocate{};
            allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocate.descriptorPool = pass.pool;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &pass.set_layout;
            check(vkAllocateDescriptorSets(runtime.device, &allocate, &set),
                ("vkAllocateDescriptorSets " + where).c_str());
        }
    } catch (...) {
        destroy_image_pass(runtime.device, pass);
        throw;
    }
    return pass;
}

// Writes the slot's set, makes the frame's writes to the images visible to
// the compute stage (and the images not yet used GENERAL), and dispatches
// one thread per pixel of `size`.
void dispatch_image_pass(
    const VkDevice device,
    const WorldRtImagePass& pass,
    const std::uint32_t slot_index,
    const VkCommandBuffer cmd,
    const std::span<const device::ImageResource* const> images,
    const std::span<VkImage> first_use,
    const VkExtent2D size,
    const std::uint32_t frames,
    const std::uint32_t cycle) {
    const VkDescriptorSet set = pass.sets.at(slot_index);
    std::array<VkDescriptorImageInfo, kReferenceBindings> infos{};
    std::array<VkWriteDescriptorSet, kReferenceBindings> writes{};
    for (std::uint32_t binding = 0; binding < images.size(); ++binding) {
        infos[binding] = VkDescriptorImageInfo{VK_NULL_HANDLE, images[binding]->view, VK_IMAGE_LAYOUT_GENERAL};
        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[binding].dstSet = set;
        writes[binding].dstBinding = binding;
        writes[binding].descriptorCount = 1;
        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[binding].pImageInfo = &infos[binding];
    }
    vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(images.size()), writes.data(), 0, nullptr);

    VkMemoryBarrier memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    std::array<VkImageMemoryBarrier, kReferenceBindings> layouts{};
    std::uint32_t layout_count = 0;
    for (const VkImage image : first_use) {
        VkImageMemoryBarrier& layout = layouts[layout_count++];
        layout.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        layout.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        layout.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        layout.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        layout.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layout.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layout.image = image;
        layout.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &memory, 0, nullptr, layout_count, layouts.data());

    MeanPush push{};
    push.size[0] = size.width;
    push.size[1] = size.height;
    push.frames = frames;
    push.cycle = cycle;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (size.width + kGroupSize - 1) / kGroupSize, (size.height + kGroupSize - 1) / kGroupSize, 1);
}

// The images for an extent, all or none: where one cannot be made, those
// made go again and the result is false. Only a lost device throws.
template <std::size_t N>
bool make_mean_images(
    device::GpuRuntimeContext& runtime,
    std::array<device::ImageResource, N>& made,
    const std::array<VkFormat, N>& formats,
    const std::uint32_t width,
    const std::uint32_t height) {
    try {
        for (std::size_t index = 0; index < N; ++index) {
            made[index] = device::create_storage_image(
                runtime, width, height, formats[index], VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        }
        return true;
    } catch (const device::VulkanDeviceLostError&) {
        for (device::ImageResource& image : made) {
            device::destroy_image(runtime, image);
        }
        throw;
    } catch (...) {
        for (device::ImageResource& image : made) {
            device::destroy_image(runtime, image);
        }
        return false;
    }
}

// Room in the retired list for the images the new ones replace, so that
// handing them over cannot fail; where there is none, the new images go
// again.
template <std::size_t N>
bool reserve_retired(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    std::array<device::ImageResource, N>& made) {
    try {
        pass.retired.reserve(pass.retired.size() + N);
        return true;
    } catch (...) {
        for (device::ImageResource& image : made) {
            device::destroy_image(runtime, image);
        }
        return false;
    }
}

// The frames each half held when the reference had `frames` in turns of
// `cycle`: whole turns alternate, the first to the even half, and the
// unfinished one belongs to the half whose turn it is.
std::array<double, 2> half_frames(const std::uint32_t frames, const std::uint32_t cycle) {
    const std::uint64_t turn = std::max(cycle, 1u);
    const std::uint64_t turns = frames / turn;
    const std::uint64_t rest = frames % turn;
    return {
        static_cast<double>(turn * ((turns + 1) / 2) + (turns % 2 == 0 ? rest : 0)),
        static_cast<double>(turn * (turns / 2) + (turns % 2 == 1 ? rest : 0))};
}

}  // namespace

void create_world_rt_reference(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    const std::size_t slot_count) {
    destroy_world_rt_reference(runtime, pass);
    pass.reference_pass = create_image_pass(
        runtime,
        renderer_shaders::world_rt_reference_comp,
        renderer_shaders::world_rt_reference_comp_size,
        kReferenceBindings,
        slot_count,
        "world_rt_reference");
    try {
        pass.burst_pass = create_image_pass(
            runtime,
            renderer_shaders::world_rt_burst_comp,
            renderer_shaders::world_rt_burst_comp_size,
            kBurstBindings,
            slot_count,
            "world_rt_burst");
    } catch (...) {
        destroy_image_pass(runtime.device, pass.reference_pass);
        throw;
    }
}

void destroy_world_rt_reference(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass) {
    destroy_image_pass(runtime.device, pass.reference_pass);
    destroy_image_pass(runtime.device, pass.burst_pass);
    device::destroy_image(runtime, pass.mean);
    for (device::ImageResource& half : pass.halves) {
        device::destroy_image(runtime, half);
    }
    device::destroy_image(runtime, pass.burst);
    device::destroy_buffer(runtime, pass.readback);
    for (device::ImageResource& image : pass.retired) {
        device::destroy_image(runtime, image);
    }
    pass = WorldRtReference{};
}

void begin_world_rt_reference_frame(WorldRtReference& pass) noexcept {
    pass.pending = pass.committed;
}

void commit_world_rt_reference(WorldRtReference& pass) noexcept {
    pass.committed = pass.pending;
}

void run_world_rt_reference(WorldRtReference& pass, const bool running) noexcept {
    if (running && !pass.pending.reference_running) {
        pass.pending.frames = 0;
    }
    pass.pending.reference_running = running;
}

const device::ImageResource* record_world_rt_reference(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    const std::uint32_t slot_index,
    const VkCommandBuffer cmd,
    const device::ImageResource& radiance,
    const float camera_origin[3],
    const float camera_forward[3],
    const std::uint32_t cycle) {
    if (pass.mean.image == VK_NULL_HANDLE || pass.mean.width != radiance.width
        || pass.mean.height != radiance.height) {
        std::array<device::ImageResource, 3> made{};
        if (!make_mean_images(
                runtime,
                made,
                {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT},
                radiance.width,
                radiance.height)
            || !reserve_retired(runtime, pass, made)) {
            ++pass.allocation_failures;
            return nullptr;
        }
        for (device::ImageResource* image : {&pass.mean, &pass.halves[0], &pass.halves[1]}) {
            if (image->image != VK_NULL_HANDLE) {
                pass.retired.push_back(std::exchange(*image, device::ImageResource{}));
            }
        }
        pass.mean = made[0];
        pass.halves[0] = made[1];
        pass.halves[1] = made[2];
        ++pass.mean_generation;
    }
    WorldRtReferenceState& state = pass.pending;
    const std::uint32_t turn = std::max(cycle, 1u);
    float camera[6]{};
    std::memcpy(camera, camera_origin, 3 * sizeof(float));
    std::memcpy(camera + 3, camera_forward, 3 * sizeof(float));
    const bool ready = state.mean_ready == pass.mean_generation;
    if (!ready || state.cycle != turn || std::memcmp(camera, state.camera, sizeof(camera)) != 0) {
        std::memcpy(state.camera, camera, sizeof(camera));
        state.cycle = turn;
        state.frames = 0;
    }
    const std::array<const device::ImageResource*, kReferenceBindings> images{
        &radiance, &pass.mean, &pass.halves[0], &pass.halves[1]};
    std::array<VkImage, 3> first_use{pass.mean.image, pass.halves[0].image, pass.halves[1].image};
    dispatch_image_pass(
        runtime.device,
        pass.reference_pass,
        slot_index,
        cmd,
        images,
        std::span<VkImage>(first_use.data(), ready ? 0u : first_use.size()),
        VkExtent2D{radiance.width, radiance.height},
        state.frames,
        turn);
    state.mean_ready = pass.mean_generation;
    ++state.frames;
    return &pass.mean;
}

void run_world_rt_burst(WorldRtReference& pass, const bool running) noexcept {
    if (running && !pass.pending.burst_running) {
        pass.pending.burst_frames = 0;
    }
    pass.pending.burst_running = running;
}

bool record_world_rt_burst(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    const std::uint32_t slot_index,
    const VkCommandBuffer cmd,
    const device::ImageResource& shown,
    const device::ImageResource& transparency,
    const bool overlay) {
    if (pass.burst.image == VK_NULL_HANDLE || pass.burst.width != shown.width
        || pass.burst.height != shown.height) {
        std::array<device::ImageResource, 1> made{};
        if (!make_mean_images(runtime, made, {VK_FORMAT_R32_SFLOAT}, shown.width, shown.height)
            || !reserve_retired(runtime, pass, made)) {
            ++pass.allocation_failures;
            return false;
        }
        if (pass.burst.image != VK_NULL_HANDLE) {
            pass.retired.push_back(std::exchange(pass.burst, device::ImageResource{}));
        }
        pass.burst = made[0];
        ++pass.burst_generation;
    }
    WorldRtReferenceState& state = pass.pending;
    const bool ready = state.burst_ready == pass.burst_generation;
    if (!ready) {
        state.burst_frames = 0;
    }
    const std::array<const device::ImageResource*, kBurstBindings> images{&shown, &pass.burst, &transparency};
    std::array<VkImage, 1> first_use{pass.burst.image};
    dispatch_image_pass(
        runtime.device,
        pass.burst_pass,
        slot_index,
        cmd,
        images,
        std::span<VkImage>(first_use.data(), ready ? 0u : first_use.size()),
        VkExtent2D{shown.width, shown.height},
        state.burst_frames,
        overlay ? 1u : 0u);
    state.burst_ready = pass.burst_generation;
    ++state.burst_frames;
    return true;
}

WorldRtReferenceReadback record_world_rt_reference_readback(
    device::GpuRuntimeContext& runtime,
    WorldRtReference& pass,
    const VkCommandBuffer cmd,
    const std::uint64_t request,
    const std::uint64_t retire_value,
    const std::uint64_t completed_retire_value) {
    // The last readback's copy may still write its buffer.
    const WorldRtReferenceState& submitted = pass.committed;
    if (submitted.readback_request != 0 && completed_retire_value < submitted.readback_retire_value) {
        return WorldRtReferenceReadback::busy;
    }
    WorldRtReferenceState& state = pass.pending;
    if (state.mean_ready == 0 || state.mean_ready != pass.mean_generation || state.frames == 0) {
        return WorldRtReferenceReadback::unavailable;
    }
    const std::uint32_t width = pass.halves[0].width;
    const std::uint32_t height = pass.halves[0].height;
    const bool burst = state.burst_ready != 0 && state.burst_ready == pass.burst_generation
        && state.burst_frames > 0;
    const VkDeviceSize half_bytes = static_cast<VkDeviceSize>(width) * height * sizeof(float);
    const VkDeviceSize burst_bytes =
        burst ? static_cast<VkDeviceSize>(pass.burst.width) * pass.burst.height * sizeof(float) : 0;
    const VkDeviceSize bytes = 2 * half_bytes + burst_bytes;
    if (pass.readback.buffer == VK_NULL_HANDLE || pass.readback.size < bytes) {
        // No copy writes the old buffer any more. Cached host memory, which
        // the statistics read fast, where the device has it.
        device::BufferResource made{};
        for (const VkMemoryPropertyFlags properties : {
                 VkMemoryPropertyFlags{VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                     | VK_MEMORY_PROPERTY_HOST_CACHED_BIT},
                 VkMemoryPropertyFlags{VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT}}) {
            try {
                made = device::create_buffer(runtime, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, properties);
                break;
            } catch (const device::VulkanDeviceLostError&) {
                throw;
            } catch (const std::exception&) {
                made = {};
            }
        }
        if (made.mapped == nullptr) {
            device::destroy_buffer(runtime, made);
            ++pass.allocation_failures;
            return WorldRtReferenceReadback::unavailable;
        }
        device::destroy_buffer(runtime, pass.readback);
        pass.readback = made;
    }
    VkMemoryBarrier written{};
    written.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    written.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    written.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &written, 0, nullptr, 0, nullptr);
    const auto copy = [&](const device::ImageResource& image, const VkDeviceSize offset) {
        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = VkExtent3D{image.width, image.height, 1};
        vkCmdCopyImageToBuffer(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, pass.readback.buffer, 1, &region);
    };
    copy(pass.halves[0], 0);
    copy(pass.halves[1], half_bytes);
    if (burst) {
        copy(pass.burst, 2 * half_bytes);
    }
    VkMemoryBarrier copied{};
    copied.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    copied.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    copied.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &copied, 0, nullptr, 0, nullptr);
    state.readback_request = request;
    state.readback_retire_value = retire_value;
    state.readback_frames = state.frames;
    state.readback_cycle = state.cycle;
    state.readback_burst_frames = burst ? state.burst_frames : 0;
    state.readback_width = width;
    state.readback_height = height;
    state.readback_burst_width = burst ? pass.burst.width : 0;
    state.readback_burst_height = burst ? pass.burst.height : 0;
    return WorldRtReferenceReadback::recorded;
}

std::optional<WorldRtReferenceStatistics> world_rt_reference_statistics(
    const WorldRtReference& pass,
    const std::uint64_t request,
    const std::uint64_t completed_retire_value) {
    const WorldRtReferenceState& state = pass.committed;
    if (request == 0 || state.readback_request != request
        || completed_retire_value < state.readback_retire_value || pass.readback.mapped == nullptr) {
        return std::nullopt;
    }
    WorldRtReferenceStatistics statistics{};
    statistics.reference_frames = state.readback_frames;
    statistics.burst_frames = state.readback_burst_frames;
    const std::array<double, 2> counts = half_frames(state.readback_frames, state.readback_cycle);
    const std::uint32_t burst_width = state.readback_burst_width;
    const std::uint32_t burst_height = state.readback_burst_height;
    if (!(counts[0] > 0.0) || !(counts[1] > 0.0) || burst_width == 0 || burst_height == 0
        || state.readback_burst_frames == 0) {
        return statistics;
    }
    const double total = counts[0] + counts[1];
    const double spread = std::sqrt(counts[0] * counts[1]);
    const std::uint32_t width = state.readback_width;
    const std::uint32_t height = state.readback_height;
    const auto* const even = static_cast<const float*>(pass.readback.mapped);
    const float* const odd = even + static_cast<std::size_t>(width) * height;
    const float* const burst = odd + static_cast<std::size_t>(width) * height;

    const std::uint32_t columns = width / kStatisticsBlock;
    const std::uint32_t rows = static_cast<std::uint32_t>(height * kStatisticsRows) / kStatisticsBlock;
    struct Block {
        double even = 0.0;
        double odd = 0.0;
        double burst = 0.0;
        bool finite = false;
    };
    std::vector<Block> blocks(static_cast<std::size_t>(columns) * rows);
    std::size_t finite_blocks = 0;
    double reference_total = 0.0;
    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t column = 0; column < columns; ++column) {
            Block& block = blocks[static_cast<std::size_t>(row) * columns + column];
            for (std::uint32_t y = row * kStatisticsBlock; y < (row + 1) * kStatisticsBlock; ++y) {
                for (std::uint32_t x = column * kStatisticsBlock; x < (column + 1) * kStatisticsBlock; ++x) {
                    block.even += even[static_cast<std::size_t>(y) * width + x];
                    block.odd += odd[static_cast<std::size_t>(y) * width + x];
                }
            }
            block.even /= kStatisticsBlock * kStatisticsBlock;
            block.odd /= kStatisticsBlock * kStatisticsBlock;
            // The shown pixels the block covers.
            const std::uint32_t x0 = column * kStatisticsBlock * burst_width / width;
            const std::uint32_t x1 = (column + 1) * kStatisticsBlock * burst_width / width;
            const std::uint32_t y0 = row * kStatisticsBlock * burst_height / height;
            const std::uint32_t y1 = (row + 1) * kStatisticsBlock * burst_height / height;
            double sum = 0.0;
            for (std::uint32_t y = y0; y < y1; ++y) {
                for (std::uint32_t x = x0; x < x1; ++x) {
                    sum += burst[static_cast<std::size_t>(y) * burst_width + x];
                }
            }
            block.burst = sum / std::max<double>(1.0, static_cast<double>(x1 - x0) * (y1 - y0));
            block.finite = std::isfinite(block.even) && std::isfinite(block.odd) && std::isfinite(block.burst);
            if (block.finite) {
                ++finite_blocks;
                reference_total += (counts[0] * block.even + counts[1] * block.odd) / total;
            }
        }
    }
    if (finite_blocks == 0) {
        return statistics;
    }
    const double black = kStatisticsBlack * reference_total / static_cast<double>(finite_blocks);
    double reference_sum = 0.0;
    double even_sum = 0.0;
    double odd_sum = 0.0;
    double burst_sum = 0.0;
    double relative_sum = 0.0;
    std::vector<double> noise;
    noise.reserve(blocks.size());
    for (const Block& block : blocks) {
        const double reference = (counts[0] * block.even + counts[1] * block.odd) / total;
        if (!block.finite || !(reference > black)) {
            continue;
        }
        ++statistics.blocks;
        // The relative standard error of the block's reference: the halves'
        // difference has the variance of both, the whole mean that of all
        // the frames.
        noise.push_back(std::abs(block.even - block.odd) * spread / (total * reference));
        reference_sum += reference;
        even_sum += block.even;
        odd_sum += block.odd;
        burst_sum += block.burst;
        relative_sum += std::abs(block.burst - reference) / reference;
    }
    if (statistics.blocks == 0) {
        return statistics;
    }
    std::sort(noise.begin(), noise.end());
    double noise_sum = 0.0;
    for (const double value : noise) {
        noise_sum += value;
    }
    statistics.coverage = static_cast<double>(statistics.blocks) / static_cast<double>(blocks.size());
    statistics.reference_noise = noise_sum / static_cast<double>(noise.size());
    statistics.reference_noise_p95 = noise[std::min(noise.size() - 1, noise.size() * 95 / 100)];
    statistics.energy = (burst_sum - reference_sum) / reference_sum;
    // energy + 1 is the burst over the reference, whose relative error it
    // takes on.
    statistics.energy_reference_error =
        std::abs(even_sum - odd_sum) * spread / (total * reference_sum) * std::abs(1.0 + statistics.energy);
    statistics.mean_abs_relative = relative_sum / statistics.blocks;
    return statistics;
}

}  // namespace renderer::frame
