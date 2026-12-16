#include "gpu_runtime.h"
#include "completed_buffer_owner.h"

#include <stdexcept>

namespace renderer::device {
namespace {

void check(VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        const std::string message = std::string(where) + " failed with VkResult "
            + std::to_string(static_cast<int>(result));
        if (result == VK_ERROR_DEVICE_LOST) {
            throw VulkanDeviceLostError(message);
        }
        throw std::runtime_error(message);
    }
}

bool terminal_blocked(const GpuRuntimeContext& context) {
    return context.terminal_blocked != nullptr
        && context.terminal_blocked(context.callback_user);
}

void require_device_ready(const GpuRuntimeContext& context, const char* where) {
    if (terminal_blocked(context)) {
        throw VulkanDeviceLostError(
            std::string(where) + " blocked by terminal Vulkan device state");
    }
}

}  // namespace

void ensure_command_pool(GpuRuntimeContext& context) {
    require_device_ready(context, "ensure_command_pool");
    if (context.command_pool == nullptr) {
        throw std::runtime_error("GPU runtime context has no command pool slot");
    }
    if (*context.command_pool != VK_NULL_HANDLE) {
        return;
    }
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = context.queue_family;
    check(vkCreateCommandPool(context.device, &pool_info, nullptr, context.command_pool), "vkCreateCommandPool");
}

BufferResource create_buffer(
    GpuRuntimeContext& context,
    const VkDeviceSize size,
    const VkBufferUsageFlags usage,
    const VkMemoryPropertyFlags properties,
    const GpuMemoryPool pool,
    const VkDeviceSize alignment) {
    require_device_ready(context, "create_buffer");
    if (context.allocator == nullptr) {
        throw std::runtime_error("GPU runtime context has no allocator");
    }
    return context.allocator->create_buffer(
        GpuBufferDesc{size, usage, properties, pool, alignment});
}

void destroy_buffer(GpuRuntimeContext& context, BufferResource& buffer) {
    if (terminal_blocked(context)) {
        return;
    }
    destroy_completed_buffer(context.allocator, buffer);
}

ImageResource create_storage_image(
    GpuRuntimeContext& context,
    std::uint32_t width,
    std::uint32_t height,
    VkFormat format,
    VkImageUsageFlags usage) {
    require_device_ready(context, "create_storage_image");
    if (context.allocator == nullptr) {
        throw std::runtime_error("GPU runtime context has no allocator");
    }
    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = format;
    image_info.extent = VkExtent3D{width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = usage;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ImageResource image = context.allocator->create_image(image_info);
    try {
        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = image.image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = format;
        view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view_info.subresourceRange.levelCount = 1;
        view_info.subresourceRange.layerCount = 1;
        check(vkCreateImageView(context.device, &view_info, nullptr, &image.view), "vkCreateImageView");
    } catch (const VulkanDeviceLostError&) {
        image = {};
        throw;
    } catch (...) {
        destroy_image(context, image);
        throw;
    }
    return image;
}

ImageResource create_storage_volume(
    GpuRuntimeContext& context,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t depth,
    VkFormat format,
    VkImageUsageFlags usage) {
    require_device_ready(context, "create_storage_volume");
    if (context.allocator == nullptr) {
        throw std::runtime_error("GPU runtime context has no allocator");
    }
    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_3D;
    image_info.format = format;
    image_info.extent = VkExtent3D{width, height, depth};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = usage;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ImageResource image = context.allocator->create_image(image_info);
    try {
        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = image.image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_3D;
        view_info.format = format;
        view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view_info.subresourceRange.levelCount = 1;
        view_info.subresourceRange.layerCount = 1;
        check(vkCreateImageView(context.device, &view_info, nullptr, &image.view), "vkCreateImageView volume");
    } catch (const VulkanDeviceLostError&) {
        image = {};
        throw;
    } catch (...) {
        destroy_image(context, image);
        throw;
    }
    return image;
}

void destroy_image(GpuRuntimeContext& context, ImageResource& image) {
    if (terminal_blocked(context)) {
        return;
    }
    if (image.view != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, image.view, nullptr);
    }
    if (context.allocator != nullptr) {
        context.allocator->destroy_image(image.image, image.memory);
    }
    image = {};
}

VkDeviceAddress buffer_address(
    const GpuRuntimeContext& context,
    const BufferResource& buffer) {
    require_device_ready(context, "buffer_address");
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer.buffer;
    return vkGetBufferDeviceAddress(context.device, &info);
}

}  // namespace renderer::device
