#include "../scene_async/scene_residency_proxy_batch.h"

#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fake_gpu_allocator.h"
#include "test_support.h"
#include "section_scene_test_support.h"

namespace fake_vulkan {

renderer::tests::FakeGpuAllocator allocator;
std::uintptr_t next_command_buffer = 0xD000;
std::uint64_t timeline_value = 0;
VkDeviceAddress blas_address = 0xA001;
bool fail_create_blas = false;
int create_blas_calls = 0;
int destroy_blas_calls = 0;
std::vector<VkDeviceSize> copied_sizes;
std::vector<VkGeometryFlagsKHR> geometry_flags;

template <typename Handle>
std::uintptr_t handle_value(Handle handle) {
    if constexpr (std::is_pointer_v<Handle>) {
        return reinterpret_cast<std::uintptr_t>(handle);
    } else {
        return static_cast<std::uintptr_t>(handle);
    }
}

VkDeviceSize buffer_size(VkBuffer buffer) {
    return allocator.buffer_size(buffer);
}

void reset() {
    allocator.reset();
    next_command_buffer = 0xD000;
    timeline_value = 0;
    blas_address = 0xA001;
    fail_create_blas = false;
    create_blas_calls = 0;
    destroy_blas_calls = 0;
    copied_sizes.clear();
    geometry_flags.clear();
}

}  // namespace fake_vulkan

extern "C" {

VKAPI_ATTR VkDeviceAddress VKAPI_CALL vkGetBufferDeviceAddress(
    VkDevice,
    const VkBufferDeviceAddressInfo* info) {
    constexpr VkDeviceSize kPaddedScratchSize = 2048 + 256 - 1;
    const VkDeviceSize size = fake_vulkan::buffer_size(info->buffer);
    if (size == kPaddedScratchSize || size >= 8192) {
        return 0x100003ull;
    }
    return 0x200000ull
        + fake_vulkan::handle_value(info->buffer) * 0x100ull;
}

VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice,
    const VkCommandBufferAllocateInfo* allocate_info,
    VkCommandBuffer* command_buffers) {
    for (std::uint32_t index = 0; index < allocate_info->commandBufferCount; ++index) {
        command_buffers[index] = renderer::tests::fake_handle<VkCommandBuffer>(
            fake_vulkan::next_command_buffer++);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(
    VkCommandBuffer,
    VkCommandBufferResetFlags) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValue(
    VkDevice,
    VkSemaphore,
    std::uint64_t* value) {
    *value = fake_vulkan::timeline_value;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphores(
    VkDevice, const VkSemaphoreWaitInfo* info, std::uint64_t) {
    for (std::uint32_t i = 0; i < info->semaphoreCount; ++i) {
        if (info->pValues[i] > fake_vulkan::timeline_value) {
            return VK_TIMEOUT;
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkBeginCommandBuffer(
    VkCommandBuffer,
    const VkCommandBufferBeginInfo*) {
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(
    VkDevice,
    VkCommandPool,
    std::uint32_t,
    const VkCommandBuffer*) {}

VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(
    VkCommandBuffer, VkBuffer, VkBuffer, std::uint32_t count, const VkBufferCopy* copies) {
    for (std::uint32_t i = 0; i < count; ++i) {
        fake_vulkan::copied_sizes.push_back(copies[i].size);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
    std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const VkBufferMemoryBarrier*,
    std::uint32_t, const VkImageMemoryBarrier*) {}

VKAPI_ATTR VkResult VKAPI_CALL vkEndCommandBuffer(VkCommandBuffer) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(
    VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence) {
    // Completion remains under test control, independently of submission.
    return VK_SUCCESS;
}

}  // extern "C"

namespace {

using renderer::tests::require;
using renderer::tests::require_equal;
using renderer::tests::require_equal_u64;
using renderer::tests::fake_handle;
using renderer::tests::proxy_slot;

VkResult VKAPI_PTR fake_create_acceleration_structure(
    VkDevice,
    const VkAccelerationStructureCreateInfoKHR*,
    const VkAllocationCallbacks*,
    VkAccelerationStructureKHR* acceleration_structure) {

    ++fake_vulkan::create_blas_calls;
    if (fake_vulkan::fail_create_blas) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *acceleration_structure = fake_handle<VkAccelerationStructureKHR>(0x9001);
    return VK_SUCCESS;
}

void VKAPI_PTR fake_get_acceleration_structure_build_sizes(
    VkDevice,
    VkAccelerationStructureBuildTypeKHR,
    const VkAccelerationStructureBuildGeometryInfoKHR*,
    const std::uint32_t*,
    VkAccelerationStructureBuildSizesInfoKHR* size_info) {

    size_info->accelerationStructureSize = 4096;
    size_info->buildScratchSize = 2048;
}

void VKAPI_PTR fake_cmd_build_acceleration_structures(
    VkCommandBuffer,
    std::uint32_t count,
    const VkAccelerationStructureBuildGeometryInfoKHR* const infos,
    const VkAccelerationStructureBuildRangeInfoKHR* const*) {
    for (std::uint32_t i = 0; i < count; ++i) {
        fake_vulkan::geometry_flags.push_back(infos[i].pGeometries[0].flags);
    }
}

VkDeviceAddress VKAPI_PTR fake_get_acceleration_structure_device_address(
    VkDevice,
    const VkAccelerationStructureDeviceAddressInfoKHR*) {

    return fake_vulkan::blas_address;
}

void VKAPI_PTR fake_destroy_acceleration_structure(
    VkDevice,
    VkAccelerationStructureKHR,
    const VkAllocationCallbacks*) {
    ++fake_vulkan::destroy_blas_calls;
}

renderer::scene_async::SceneResidencyGpuLaneConfig complete_config() {
    renderer::scene_async::SceneResidencyGpuLaneConfig config{};
    config.physical_device = fake_handle<VkPhysicalDevice>(0x1000);
    config.device = fake_handle<VkDevice>(0x1001);
    config.queue = fake_handle<VkQueue>(0x1002);
    config.queue_family = 0;
    config.acceleration_structure_scratch_alignment = 256;
    config.create_acceleration_structure = fake_create_acceleration_structure;
    config.get_acceleration_structure_build_sizes =
        fake_get_acceleration_structure_build_sizes;
    config.cmd_build_acceleration_structures = fake_cmd_build_acceleration_structures;
    config.get_acceleration_structure_device_address =
        fake_get_acceleration_structure_device_address;
    config.destroy_context.device = config.device;
    config.destroy_context.destroy_acceleration_structure =
        fake_destroy_acceleration_structure;
    config.destroy_context.allocator = &fake_vulkan::allocator;
    return config;
}

renderer::device::GpuRuntimeContext batch_runtime(VkCommandPool& command_pool) {
    renderer::device::GpuRuntimeContext runtime{};
    const auto config = complete_config();
    runtime.physical_device = config.physical_device;
    runtime.device = config.device;
    runtime.queue = config.queue;
    runtime.queue_family = config.queue_family;
    runtime.command_pool = &command_pool;
    runtime.allocator = &fake_vulkan::allocator;
    return runtime;
}

void complete_proxy_batch(renderer::scene::NativeSectionProxySlot& slot) {
    using namespace renderer::scene_async;
    VkCommandPool command_pool = fake_handle<VkCommandPool>(0xD102);
    auto runtime = batch_runtime(command_pool);
    const auto config = complete_config();
    SceneResidencyGpuPool pool;
    pool.configure(1);
    SceneResidencyProxySubmittedBatch batch;
    std::vector<renderer::scene::NativeSectionProxySlot*> slots{&slot};
    std::vector<std::uint64_t> build_micros;
    try {
        fake_vulkan::timeline_value = 0;
        batch = submit_scene_residency_proxy_batch(
            config, runtime, pool, {fake_handle<VkSemaphore>(0xD103)}, 1, slots);
        require(!scene_residency_proxy_batch_ready(runtime, batch), "submitted section awaits its timeline");
        fake_vulkan::timeline_value = 1;
        require(scene_residency_proxy_batch_ready(runtime, batch), "signalled section can commit");
        commit_scene_residency_proxy_batch_to_slots(config, runtime, batch, slots, build_micros);
    } catch (...) {
        fake_vulkan::timeline_value = 1;
        destroy_scene_residency_proxy_batch(config, runtime, batch);
        pool.destroy(runtime);
        throw;
    }
    destroy_scene_residency_proxy_batch(config, runtime, batch);
    pool.destroy(runtime);
    require(build_micros.size() == 1, "one section produces one completion result");
}

void test_failed_submit_slot_returns_once_the_timeline_passes() {
    fake_vulkan::reset();
    renderer::device::GpuRuntimeContext runtime{};
    runtime.physical_device = fake_handle<VkPhysicalDevice>(0xD200);
    runtime.device = fake_handle<VkDevice>(0xD201);
    runtime.allocator = &fake_vulkan::allocator;
    VkCommandPool command_pool = fake_handle<VkCommandPool>(0xD202);
    runtime.command_pool = &command_pool;
    const renderer::device::TimelineSemaphore timeline{
        fake_handle<VkSemaphore>(0xD203)};
    renderer::scene_async::SceneResidencyGpuPool gpu_pool;
    gpu_pool.configure(3);
    std::array<renderer::scene_async::SceneResidencyGpuPoolLease, 3> leases;

    // A submit fails after reserving signal value 1, which nothing signals.
    // Valid leases terminate when destroyed, so every lease is abandoned
    // before the checks run.
    leases[0] = gpu_pool.acquire(runtime, 64, 64);
    leases[0].mark_submitted(timeline, 1);
    leases[0].abandon();
    leases[0] = gpu_pool.acquire(runtime, 64, 64);
    leases[1] = gpu_pool.acquire(runtime, 64, 64);
    bool refused = false;
    try {
        leases[2] = gpu_pool.acquire(runtime, 64, 64);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    leases[2].abandon();

    // The next submit signals 2; three batches then fit in flight again.
    leases[0].mark_submitted(timeline, 2);
    fake_vulkan::timeline_value = 2;
    leases[0].release_completed(runtime);
    bool three_in_flight = true;
    try {
        leases[0] = gpu_pool.acquire(runtime, 64, 64);
        leases[2] = gpu_pool.acquire(runtime, 64, 64);
    } catch (const std::runtime_error&) {
        three_in_flight = false;
    }
    // Leases abandoned before submission free their slots at once.
    for (renderer::scene_async::SceneResidencyGpuPoolLease& lease : leases) {
        lease.abandon();
    }
    require(refused, "a failed submit's slot stays owned until the timeline passes it");
    require(three_in_flight, "three batches fit in flight after a failed submit");
    gpu_pool.destroy(runtime);
    require_equal_u64(
        fake_vulkan::allocator.live_buffer_count(),
        0,
        "pool teardown after failed submits returns every buffer");
}

void test_static_section_blas_preparation_aligns_misaligned_scratch_buffer_address() {
    fake_vulkan::reset();
    renderer::device::GpuRuntimeContext runtime{};
    runtime.physical_device = fake_handle<VkPhysicalDevice>(0xD000);
    runtime.device = fake_handle<VkDevice>(0xD001);
    runtime.allocator = &fake_vulkan::allocator;
    renderer::scene::NativeSectionProxySlot slot = renderer::tests::proxy_slot(
        "1,2,-3",
        "source-alignment",
        "payload-alignment");

    const renderer::scene_async::SceneResidencyProxyScratchPreparation prepared =
        renderer::scene_async::prepare_scene_residency_proxy_scratch_for_test(
            complete_config(),
            runtime,
            slot);

    constexpr VkDeviceSize kScratchAlignment = 256;
    constexpr VkDeviceSize kRequiredScratchSize = 2048;
    require_equal_u64(
        prepared.allocation_size,
        kRequiredScratchSize + kScratchAlignment - 1,
        "static section BLAS preparation pads scratch allocation");
    require_equal_u64(
        prepared.scratch_address,
        0x100100ull,
        "static section BLAS preparation aligns the recorded scratch address");
    require_equal_u64(
        prepared.scratch_address % kScratchAlignment,
        0,
        "static section BLAS preparation records a device-aligned scratch address");
}

constexpr int kMaterialFlagsOffset = 1;
constexpr int kMaterialAlphaCutoffOffset = 7;

void test_native_section_proxy_resource_builder_orchestrates_upload_build_and_commit() {
    fake_vulkan::reset();
    renderer::scene::NativeSectionProxySlot slot =
        proxy_slot("1,2,-3", "source-a", "payload-a");
    slot.generation = 100;
    slot.last_use_generation = 200;

    complete_proxy_batch(slot);

    require_equal(static_cast<int>(fake_vulkan::copied_sizes.size()), 1, "one upload carries section positions and hit records");
    require_equal(fake_vulkan::create_blas_calls, 1, "proxy builder blas build count");
    require((fake_vulkan::geometry_flags[0] & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0, "proxy builder opaque blas flag");
    require_equal(static_cast<int>(fake_vulkan::allocator.live_buffer_count()), 2, "committed vertex and BLAS storage survive transient retirement");
    require_equal(fake_vulkan::destroy_blas_calls, 0, "proxy builder success blas destroy count");
    require_equal(static_cast<int>(fake_vulkan::copied_sizes.size()), 1, "proxy builder upload size count");
    require_equal(
        static_cast<int>(fake_vulkan::copied_sizes[0]),
        144,
        "72 position bytes aligned to 80 plus 64 hit-record bytes");
    require(
        (fake_vulkan::allocator.buffers[0].desc.usage & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR) != 0,
        "proxy builder vertex usage includes AS input");
    require(slot.blas.built, "proxy builder should commit blas");
    require(slot.hit_data.built, "proxy builder should commit hit data");
    require_equal_u64(slot.hit_data.generation, 102, "proxy builder generation");
    require_equal_u64(slot.hit_data.last_use_generation, 202, "proxy builder access generation");
    require_equal_u64(slot.blas.upload_gpu_micros, 0, "disabled timestamp scopes report no GPU timing");
    require_equal_u64(slot.hit_data.upload_gpu_micros, 0, "hit records share the vertex upload");
    require(slot.hit_data.material_buffer == VK_NULL_HANDLE, "proxy builder does not upload material buffer");
    require(slot.hit_data.uv_buffer == VK_NULL_HANDLE, "proxy builder does not upload uv buffer");
    require_equal(slot.hit_data.material_count, 1, "proxy builder material count");
    require(
        slot.vertices.empty()
            && slot.uvs.empty()
            && slot.materials.empty(),
        "proxy builder releases the temporary CPU meshing payload after GPU commit");
}

void test_native_section_proxy_resource_builder_enables_any_hit_for_cutout() {
    fake_vulkan::reset();
    renderer::scene::NativeSectionProxySlot slot =
        proxy_slot("1,2,-3", "source-a", "payload-a");
    slot.materials[kMaterialFlagsOffset] = 4;
    slot.materials[kMaterialAlphaCutoffOffset] = 128;
    slot.generation = 100;
    slot.last_use_generation = 200;

    complete_proxy_batch(slot);

    require_equal(fake_vulkan::create_blas_calls, 1, "proxy builder cutout blas build count");
    require((fake_vulkan::geometry_flags[0] & VK_GEOMETRY_OPAQUE_BIT_KHR) == 0, "proxy builder cutout enables any-hit");
}

void test_native_section_proxy_resource_builder_rejects_invalid_geometry_before_gpu_work() {
    fake_vulkan::reset();
    renderer::scene::NativeSectionProxySlot slot =
        proxy_slot("1,2,-3", "source-invalid", "payload-invalid");
    slot.vertices[0] = std::numeric_limits<float>::quiet_NaN();
    slot.generation = 100;
    slot.last_use_generation = 200;

    bool rejected = false;
    try {
        complete_proxy_batch(slot);
    } catch (const std::runtime_error&) {
        rejected = true;
    }

    require(rejected, "non-finite geometry is rejected before submission");
    require_equal(static_cast<int>(fake_vulkan::copied_sizes.size()), 0, "proxy invalid geometry performs no upload");
    require_equal(fake_vulkan::create_blas_calls, 0, "proxy invalid geometry performs no blas build");
    require(fake_vulkan::allocator.buffers.empty(), "invalid geometry allocates no GPU buffer");
    require_equal(fake_vulkan::destroy_blas_calls, 0, "proxy invalid geometry owns no blas");
    require_equal_u64(slot.generation, 100, "proxy invalid geometry generation unchanged");
    require_equal_u64(slot.last_use_generation, 200, "proxy invalid geometry access generation unchanged");
    require(!slot.blas.built && !slot.hit_data.built, "proxy invalid geometry commits no resources");
}

}  // namespace

int main() {
    try {
        test_native_section_proxy_resource_builder_orchestrates_upload_build_and_commit();
        test_native_section_proxy_resource_builder_enables_any_hit_for_cutout();
        test_native_section_proxy_resource_builder_rejects_invalid_geometry_before_gpu_work();
        test_failed_submit_slot_returns_once_the_timeline_passes();
        test_static_section_blas_preparation_aligns_misaligned_scratch_buffer_address();
    } catch (const std::exception& error) {
        std::cerr << "scene_residency_proxy_batch_tests failed: "
                  << error.what() << '\n';
        return 1;
    }
    std::cout << "scene_residency_proxy_batch_tests passed\n";
    return 0;
}
