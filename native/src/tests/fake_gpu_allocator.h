#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#include "../device/gpu_allocator.h"
#include "test_support.h"

namespace renderer::tests {

// Hands out fake buffer and image handles and records what comes back.
// Host-visible buffers are mapped to host memory the allocator owns.
class FakeGpuAllocator final : public renderer::device::GpuAllocator {
public:
    struct Buffer {
        VkBuffer handle = VK_NULL_HANDLE;
        renderer::device::GpuBufferDesc desc{};
        bool live = false;
    };

    renderer::device::BufferResource create_buffer(
        const renderer::device::GpuBufferDesc& desc) override {
        renderer::device::BufferResource buffer{};
        buffer.buffer = fake_handle<VkBuffer>(next_handle_++);
        buffer.memory = fake_handle<renderer::device::GpuAllocation>(next_handle_++);
        buffer.size = desc.size;
        buffer.allocation_size = desc.size;
        buffer.memory_properties = desc.properties;
        if ((desc.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
            host_memory_.emplace_back(static_cast<std::size_t>(desc.size));
            buffer.mapped = host_memory_.back().data();
        }
        buffers.push_back(Buffer{buffer.buffer, desc, true});
        return buffer;
    }

    void destroy_buffer(
        const VkBuffer buffer,
        renderer::device::GpuAllocation) noexcept override {
        for (Buffer& record : buffers) {
            if (record.handle == buffer && record.live) {
                record.live = false;
                ++destroyed_buffer_count;
                return;
            }
        }
    }

    renderer::device::ImageResource create_image(const VkImageCreateInfo& info) override {
        renderer::device::ImageResource image{};
        image.image = fake_handle<VkImage>(next_handle_++);
        image.memory = fake_handle<renderer::device::GpuAllocation>(next_handle_++);
        image.width = info.extent.width;
        image.height = info.extent.height;
        image.format = info.format;
        return image;
    }

    void destroy_image(VkImage, renderer::device::GpuAllocation) noexcept override {}

    VkDeviceSize pool_bytes(const renderer::device::GpuMemoryPool pool) const override {
        VkDeviceSize bytes = 0;
        for (const Buffer& record : buffers) {
            if (record.live && record.desc.pool == pool) {
                bytes += record.desc.size;
            }
        }
        return bytes;
    }

    VkDeviceSize pool_byte_limit(renderer::device::GpuMemoryPool) const noexcept override {
        return 0;
    }

    void set_pool_byte_limit(renderer::device::GpuMemoryPool, VkDeviceSize) noexcept override {}

    std::vector<renderer::device::GpuHeapBudget> heap_budgets() override {
        return {};
    }

    VkDeviceSize buffer_size(const VkBuffer buffer) const {
        for (const Buffer& record : buffers) {
            if (record.handle == buffer) {
                return record.desc.size;
            }
        }
        return 0;
    }

    std::size_t live_buffer_count() const {
        std::size_t count = 0;
        for (const Buffer& record : buffers) {
            count += record.live ? 1u : 0u;
        }
        return count;
    }

    void reset() {
        buffers.clear();
        destroyed_buffer_count = 0;
        host_memory_.clear();
        next_handle_ = 0xB000;
    }

    std::vector<Buffer> buffers;
    std::size_t destroyed_buffer_count = 0;

private:
    std::uintptr_t next_handle_ = 0xB000;
    std::deque<std::vector<std::byte>> host_memory_;
};

}  // namespace renderer::tests
