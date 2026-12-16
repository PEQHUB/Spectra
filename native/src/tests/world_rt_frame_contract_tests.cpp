#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../frame/world_rt_descriptor_backend.h"
#include "../frame/world_rt_descriptor_cache.h"
#include "../frame/world_rt_frame_constants.h"
#include "../frame/world_rt_frame_graph.h"
#include "../frame/world_rt_frame_resources.h"
#include "../frame/world_rt_pipeline_cache.h"
#include "../material/black_body_emitters.h"
#include "../scene/section_hit_blob.h"
#include "../material/cie_colour.h"
#include "../sky/celestial.h"
#include "test_support.h"

#include <r2/r2_packet.h>

namespace {

// A Minecraft camera's axes at this yaw and pitch: at none, along +z.
renderer::scene::CameraAxes looking(const float yaw_degrees, const float pitch_degrees) {
    const float yaw = yaw_degrees * 0.017453292519943295769f;
    const float pitch = pitch_degrees * 0.017453292519943295769f;
    const float sy = std::sin(yaw), cy = std::cos(yaw), sp = std::sin(pitch), cp = std::cos(pitch);
    renderer::scene::CameraAxes axes;
    axes.right[0] = -cy; axes.right[1] = 0.0f; axes.right[2] = -sy;
    axes.up[0] = -sy * sp; axes.up[1] = cp; axes.up[2] = cy * sp;
    axes.forward[0] = -sy * cp; axes.forward[1] = -sp; axes.forward[2] = cy * cp;
    return axes;
}

using renderer::tests::fake_handle;
using renderer::tests::require;
using renderer::tests::require_equal;
using renderer::tests::require_equal_u64;

static_assert(!std::is_copy_constructible_v<renderer::frame::WorldRtFrameResources>);
static_assert(!std::is_copy_assignable_v<renderer::frame::WorldRtFrameResources>);
static_assert(std::is_nothrow_move_constructible_v<renderer::frame::WorldRtFrameResources>);
static_assert(!std::is_copy_constructible_v<renderer::frame::WorldRtFrameResourceLease>);
static_assert(!std::is_copy_assignable_v<renderer::frame::WorldRtFrameResourceLease>);
static_assert(std::is_nothrow_move_constructible_v<renderer::frame::WorldRtFrameResourceLease>);

struct DescriptorUpdateProbe {
    int call_count = 0;
    std::uint32_t write_count = 0;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkImageView radiance = VK_NULL_HANDLE;
    VkBuffer section_table = VK_NULL_HANDLE;
    VkDeviceSize section_table_range = 0;
    VkBuffer light_tree = VK_NULL_HANDLE;
    VkBuffer camera_history = VK_NULL_HANDLE;
    VkDeviceSize camera_history_range = 0;
};

DescriptorUpdateProbe g_descriptor_update_probe{};

VKAPI_ATTR void VKAPI_CALL fake_update_descriptor_sets(
    VkDevice,
    std::uint32_t descriptor_write_count,
    const VkWriteDescriptorSet* writes,
    std::uint32_t,
    const VkCopyDescriptorSet*) {
    ++g_descriptor_update_probe.call_count;
    g_descriptor_update_probe.write_count = descriptor_write_count;
    for (std::uint32_t index = 0; index < descriptor_write_count; ++index) {
        const VkWriteDescriptorSet& write = writes[index];
        switch (write.dstBinding) {
            case 0: {
                const auto* acceleration = static_cast<
                    const VkWriteDescriptorSetAccelerationStructureKHR*>(
                        write.pNext);
                if (acceleration != nullptr
                    && acceleration->accelerationStructureCount == 1) {
                    g_descriptor_update_probe.tlas =
                        acceleration->pAccelerationStructures[0];
                }
                break;
            }
            case 1:
                g_descriptor_update_probe.radiance =
                    write.pImageInfo[0].imageView;
                break;
            case 6:
                g_descriptor_update_probe.section_table =
                    write.pBufferInfo[0].buffer;
                g_descriptor_update_probe.section_table_range =
                    write.pBufferInfo[0].range;
                break;
            case 10:
                g_descriptor_update_probe.light_tree =
                    write.pBufferInfo[0].buffer;
                break;
            case 12:
                g_descriptor_update_probe.camera_history =
                    write.pBufferInfo[0].buffer;
                g_descriptor_update_probe.camera_history_range =
                    write.pBufferInfo[0].range;
                break;
            default:
                break;
        }
    }
}
using renderer::tests::require_near;

renderer::frame::WorldRtFrameResources make_fake_frame_resources(
    std::uint32_t width,
    std::uint32_t height,
    VkDeviceSize camera_history_size) {
    renderer::frame::WorldRtFrameResources resources{};
    resources.radiance =
        renderer::device::ImageResource{
            fake_handle<VkImage>(101),
            fake_handle<renderer::device::GpuAllocation>(102),
            fake_handle<VkImageView>(103),
            width,
            height,
            VK_FORMAT_R32G32B32A32_SFLOAT};
    resources.linear_depth =
        renderer::device::ImageResource{
            fake_handle<VkImage>(107),
            fake_handle<renderer::device::GpuAllocation>(108),
            fake_handle<VkImageView>(109),
            width,
            height,
            VK_FORMAT_R32_SFLOAT};
    resources.diffuse_albedo =
        renderer::device::ImageResource{
            fake_handle<VkImage>(110),
            fake_handle<renderer::device::GpuAllocation>(111),
            fake_handle<VkImageView>(112),
            width,
            height,
            VK_FORMAT_R8G8B8A8_UNORM};
    resources.normal_roughness =
        renderer::device::ImageResource{
            fake_handle<VkImage>(113),
            fake_handle<renderer::device::GpuAllocation>(114),
            fake_handle<VkImageView>(115),
            width,
            height,
            VK_FORMAT_R8G8B8A8_UNORM};
    resources.motion_vector =
        renderer::device::ImageResource{
            fake_handle<VkImage>(116),
            fake_handle<renderer::device::GpuAllocation>(117),
            fake_handle<VkImageView>(118),
            width,
            height,
            VK_FORMAT_R32G32B32A32_SFLOAT};
    resources.specular_albedo =
        renderer::device::ImageResource{
            fake_handle<VkImage>(119),
            fake_handle<renderer::device::GpuAllocation>(120),
            fake_handle<VkImageView>(121),
            width,
            height,
            VK_FORMAT_R8G8B8A8_UNORM};
    resources.specular_hit_distance =
        renderer::device::ImageResource{
            fake_handle<VkImage>(122),
            fake_handle<renderer::device::GpuAllocation>(123),
            fake_handle<VkImageView>(124),
            width,
            height,
            VK_FORMAT_R16_SFLOAT};
    resources.specular_motion_vector =
        renderer::device::ImageResource{
            fake_handle<VkImage>(130),
            fake_handle<renderer::device::GpuAllocation>(131),
            fake_handle<VkImageView>(132),
            width,
            height,
            VK_FORMAT_R32G32_SFLOAT};
    resources.transparency =
        renderer::device::ImageResource{
            fake_handle<VkImage>(127),
            fake_handle<renderer::device::GpuAllocation>(128),
            fake_handle<VkImageView>(129),
            width,
            height,
            VK_FORMAT_R32G32B32A32_SFLOAT};
    resources.transparency_motion =
        renderer::device::ImageResource{
            fake_handle<VkImage>(133),
            fake_handle<renderer::device::GpuAllocation>(134),
            fake_handle<VkImageView>(135),
            width,
            height,
            VK_FORMAT_R32G32_SFLOAT};
    resources.responsivity =
        renderer::device::ImageResource{
            fake_handle<VkImage>(138),
            fake_handle<renderer::device::GpuAllocation>(139),
            fake_handle<VkImageView>(140),
            width,
            height,
            VK_FORMAT_R16_SFLOAT};
    resources.sheet_tiles =
        renderer::device::BufferResource{
            fake_handle<VkBuffer>(136),
            fake_handle<renderer::device::GpuAllocation>(137),
            renderer::frame::world_rt_sheet_tile_bytes(width, height)};
    resources.camera_history =
        renderer::device::BufferResource{
            fake_handle<VkBuffer>(125),
            fake_handle<renderer::device::GpuAllocation>(126),
            camera_history_size};
    return resources;
}

renderer::frame::WorldRtFrameResourceToken adopt_test_frame_resources(
    renderer::frame::WorldRtFrameResourceLease& lease) {
    const renderer::frame::WorldRtFrameResourceToken adopted =
        renderer::frame::adopt_world_rt_frame_resources(lease);
    const renderer::frame::WorldRtFrameResourceToken released =
        renderer::frame::release_adopted_world_rt_frame_resource_token(lease);
    require(
        adopted.owner_identity == released.owner_identity
            && adopted.slot_index == released.slot_index
            && adopted.slot_generation == released.slot_generation,
        "test adoption must release the same pool-bound frame-resource token");
    return released;
}

VKAPI_ATTR void VKAPI_CALL fake_cmd_trace_rays(
    VkCommandBuffer,
    const VkStridedDeviceAddressRegionKHR*,
    const VkStridedDeviceAddressRegionKHR*,
    const VkStridedDeviceAddressRegionKHR*,
    const VkStridedDeviceAddressRegionKHR*,
    uint32_t,
    uint32_t,
    uint32_t) {}

renderer::frame::WorldRtDescriptorRootIdentity fake_descriptor_root_identity(
    const std::uint64_t base,
    const std::uint32_t instance_count = 8) {
    renderer::frame::WorldRtDescriptorRootIdentity identity{};
    identity.world_generation = base + 1;
    identity.dimension_id_hash = base + 2;
    identity.resource_generation = base + 3;
    identity.static_scene_generation = base + 4;
    identity.section_table_generation = base + 6;
    identity.lighting_allocation_generation = base + 13;
    identity.tlas_allocation_generation = base + 17;
    identity.tlas_content_generation = base + 18;
    identity.blas_instance_count = instance_count;
    return identity;
}

renderer::frame::WorldRtDescriptorRootSnapshot fake_descriptor_root(
    renderer::frame::WorldRtDescriptorRootIdentity identity,
    const VkBuffer section_table,
    const VkBuffer emitter_light_buffer,
    const VkAccelerationStructureKHR tlas_handle,
    const std::uint64_t selection_revision) {
    auto lighting = std::make_shared<
        renderer::frame::WorldRtLightingGpuBindingSnapshot>();
    lighting->allocation_generation =
        identity.lighting_allocation_generation;
    lighting->world_generation = identity.world_generation;
    lighting->dimension_id_hash = identity.dimension_id_hash;
    lighting->resource_generation = identity.resource_generation;
    lighting->selection_revision = selection_revision;
    lighting->light_tree = emitter_light_buffer;

    auto tlas =
        std::make_shared<renderer::frame::WorldRtTlasGpuBindingSnapshot>();
    tlas->allocation_generation =
        identity.tlas_allocation_generation;
    tlas->content_generation = identity.tlas_content_generation;
    tlas->world_generation = identity.world_generation;
    tlas->dimension_id_hash = identity.dimension_id_hash;
    tlas->resource_generation = identity.resource_generation;
    tlas->selection_revision = selection_revision;
    tlas->instance_count = identity.blas_instance_count;
    tlas->handle = tlas_handle;
    tlas->address = 0xF003;

    renderer::frame::WorldRtDescriptorRootSnapshot root{};
    root.identity = identity;
    root.section_table = section_table;
    root.section_table_range = 64 * 80;
    root.lighting = std::move(lighting);
    root.tlas = std::move(tlas);
    return root;
}

void test_world_rt_descriptor_cache_tracks_binding_identity() {
    renderer::frame::WorldRtDescriptorCache cache{};
    cache.pool = fake_handle<VkDescriptorPool>(901);
    cache.set = fake_handle<VkDescriptorSet>(902);
    cache.layout = fake_handle<VkDescriptorSetLayout>(903);
    renderer::frame::WorldRtDescriptorCacheKey key{};
    const renderer::frame::WorldRtDescriptorRootIdentity root_identity =
        fake_descriptor_root_identity(100);
    key.physical_root =
        renderer::frame::world_rt_descriptor_physical_identity(root_identity);
    key.resource_slot_index = 2;
    key.resource_slot_generation = 4;
    key.set = cache.set;
    key.layout = cache.layout;
    key.camera_history_range = 256;

    require(
        !renderer::frame::world_rt_descriptor_cache_matches(cache, key),
        "descriptor key should not match before remember");
    renderer::frame::remember_world_rt_descriptor_cache_key(cache, key);
    require(
        renderer::frame::world_rt_descriptor_cache_matches(cache, key),
        "descriptor key should match after remember");

    renderer::frame::WorldRtDescriptorCacheKey changed_root = key;
    ++changed_root.physical_root.tlas_allocation_generation;
    require(
        !renderer::frame::world_rt_descriptor_cache_matches(
            cache,
            changed_root),
        "descriptor key notices a changed physical root despite equal handles");
    renderer::frame::WorldRtDescriptorCacheKey changed_slot = key;
    ++changed_slot.resource_slot_generation;
    require(
        !renderer::frame::world_rt_descriptor_cache_matches(
            cache,
            changed_slot),
        "descriptor key notices resource-slot recreation");
    renderer::frame::WorldRtDescriptorCacheKey changed_range = key;
    changed_range.camera_history_range += 64;
    require(
        !renderer::frame::world_rt_descriptor_cache_matches(
            cache,
            changed_range),
        "descriptor key notices a changed camera-history range");

    renderer::frame::clear_world_rt_descriptor_cache_key(cache);
    require(!cache.key_valid, "descriptor key clear resets key validity");
    require(cache.pool == fake_handle<VkDescriptorPool>(901), "descriptor binding clear preserves pool");
    require(cache.set == fake_handle<VkDescriptorSet>(902), "descriptor binding clear preserves set");
    require(cache.layout == fake_handle<VkDescriptorSetLayout>(903), "descriptor binding clear preserves layout");
    renderer::frame::destroy_world_rt_descriptor_cache(cache, VK_NULL_HANDLE);
    require(!cache.key_valid, "descriptor cache destroy clears key validity");
}

void test_world_rt_descriptor_prewarmed_acquire_contract() {
    const VkDescriptorSetLayout layout = fake_handle<VkDescriptorSetLayout>(3101);
    renderer::frame::WorldRtDescriptorCache cache{};

    bool missing_prewarm_threw = false;
    try {
        (void)renderer::frame::acquire_prewarmed_world_rt_descriptor_set(cache, layout);
    } catch (const std::runtime_error&) {
        missing_prewarm_threw = true;
    }
    require(missing_prewarm_threw, "prewarmed descriptor acquire rejects empty cache");

    cache.pool = fake_handle<VkDescriptorPool>(3102);
    cache.set = fake_handle<VkDescriptorSet>(3103);
    cache.layout = layout;
    const renderer::frame::WorldRtDescriptorSetAcquireResult acquired =
        renderer::frame::acquire_prewarmed_world_rt_descriptor_set(cache, layout);
    require(acquired.set == cache.set, "prewarmed descriptor acquire returns cached set");
    require(acquired.cache_hit, "prewarmed descriptor acquire reports cache hit");
    require(!acquired.created, "prewarmed descriptor acquire does not create");

    bool wrong_layout_threw = false;
    try {
        (void)renderer::frame::acquire_prewarmed_world_rt_descriptor_set(
            cache,
            fake_handle<VkDescriptorSetLayout>(3104));
    } catch (const std::runtime_error&) {
        wrong_layout_threw = true;
    }
    require(wrong_layout_threw, "prewarmed descriptor acquire rejects layout mismatch");
}

void test_world_rt_frame_resource_reuse_waits_for_retire_timeline() {
    constexpr std::uint32_t width = 1280;
    constexpr std::uint32_t height = 720;
    constexpr VkDeviceSize camera_history_size = 256;
    constexpr renderer::frame::WorldRtFrameResourceShape shape{width, height, camera_history_size};
    using ReuseState = renderer::frame::WorldRtPresentTraceResourceReuseState;

    renderer::frame::WorldRtPresentTraceResources cache{};
    renderer::frame::WorldRtFrameResources resources =
        make_fake_frame_resources(width, height, camera_history_size);
    renderer::frame::adopt_world_rt_frame_resources(cache, resources);
    require(cache.active, "adopted frame resources are active");
    require_equal_u64(
        cache.last_submitted_frame_retire_signal_value,
        0,
        "freshly adopted frame resources are not yet submitted");
    require(
        renderer::frame::reusable_world_rt_present_trace_resources(cache, shape, 0),
        "unsubmitted reusable frame resources can be reused");
    require(
        renderer::frame::world_rt_present_trace_resource_reuse_state(cache, shape, 0)
            == ReuseState::kReusable,
        "fresh unsubmitted frame resources classify as reusable");

    bool missing_signal_rejected = false;
    try {
        renderer::frame::mark_world_rt_present_trace_resources_submitted(cache, 0);
    } catch (const std::invalid_argument& e) {
        missing_signal_rejected =
            std::string(e.what()) == "world-rt-frame-resource-retire-signal-missing";
    }
    require(missing_signal_rejected, "submitted frame resources reject a zero retire signal");

    renderer::frame::mark_world_rt_present_trace_resources_submitted(cache, 7);
    require_equal_u64(
        cache.last_submitted_frame_retire_signal_value,
        7,
        "submitted frame resources remember retire signal");
    require(
        renderer::frame::world_rt_present_trace_resource_reuse_state(cache, shape, 6)
            == ReuseState::kInFlight,
        "in-flight submitted frame resources classify separately from unavailable");
    require(
        !renderer::frame::reusable_world_rt_present_trace_resources(cache, shape, 6),
        "in-flight submitted frame resources cannot be reused");
    require(
        renderer::frame::reusable_world_rt_present_trace_resources(cache, shape, 7),
        "retired submitted frame resources can be reused");
    require(
        renderer::frame::world_rt_present_trace_resource_reuse_state(
            cache,
            renderer::frame::WorldRtFrameResourceShape{width + 1, height, camera_history_size},
            7)
            == ReuseState::kUnavailable,
        "retired wrong-shape frame resources can be replaced");
    require(
        renderer::frame::world_rt_present_trace_resource_reuse_state(
            cache,
            renderer::frame::WorldRtFrameResourceShape{width, height, camera_history_size, 1920, 1080},
            7)
            == ReuseState::kUnavailable,
        "frame resources without an output image are replaced for a Ray Reconstruction frame");

    renderer::frame::WorldRtFrameResources reused =
        renderer::frame::take_world_rt_present_trace_resources(cache);
    require(!cache.active, "taking reusable frame resources clears active cache state");
    require_equal_u64(
        cache.last_submitted_frame_retire_signal_value,
        0,
        "taking reusable frame resources clears retire provenance");
    renderer::frame::clear_world_rt_present_trace_resources(cache);
    (void)reused;
}

void test_world_rt_frame_resource_pool_keeps_in_flight_slots() {
    constexpr std::uint32_t width = 1280;
    constexpr std::uint32_t height = 720;
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape shape{
        width,
        height,
        camera_history_size};

    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult first =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 2);
    require(first.lease.valid(), "first pool acquire returns a lease");
    require(first.create_required, "first pool acquire requires resource creation");
    require(!first.pool_exhausted_in_flight, "first pool acquire is not exhausted");
    first.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken first_token =
        adopt_test_frame_resources(first.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, first_token, 10);

    renderer::frame::WorldRtFrameResourcePoolAcquireResult second =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 2);
    require(second.lease.valid(), "second pool acquire returns a lease");
    require(second.create_required, "second pool acquire creates a second slot while first is in flight");
    require(!second.reused, "second pool acquire does not reuse in-flight first slot");
    second.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken second_token =
        adopt_test_frame_resources(second.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, second_token, 11);

    renderer::frame::WorldRtFrameResourcePoolAcquireResult exhausted =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 9, 2);
    require(exhausted.pool_exhausted_in_flight, "pool reports exhaustion when all capped slots are in flight");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult retired =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 10, 2);
    require(retired.reused, "pool reuses the first retired matching slot");
    require(
        retired.lease.token().slot_index == first_token.slot_index,
        "pool reuses the retired first slot");
    const renderer::frame::WorldRtFrameResourceToken retired_token =
        adopt_test_frame_resources(retired.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, retired_token, 12);
}

void test_world_rt_frame_resource_pool_reserves_prewarm_slots() {
    constexpr std::uint32_t width = 1280;
    constexpr std::uint32_t height = 720;
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape shape{
        width,
        height,
        camera_history_size};

    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult first =
        renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(pool, shape, 0, 2);
    require(first.create_required, "first prewarm reserve creates a slot");
    require(first.lease.valid(), "first prewarm reserve returns a lease");
    first.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken first_token =
        adopt_test_frame_resources(first.lease);
    require_equal_u64(
        renderer::frame::reusable_world_rt_frame_resource_pool_slot_count(pool, shape, 0),
        1,
        "first prewarm reserve creates one reusable slot");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult second =
        renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(pool, shape, 0, 2);
    require(second.create_required, "second prewarm reserve fills the missing slot");
    require(second.lease.valid(), "second prewarm reserve returns a lease");
    require(
        second.lease.token().slot_index != first_token.slot_index,
        "second prewarm reserve does not reacquire the already reusable first slot");
    second.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    adopt_test_frame_resources(second.lease);
    require_equal_u64(
        renderer::frame::reusable_world_rt_frame_resource_pool_slot_count(pool, shape, 0),
        2,
        "prewarm reserve fills the target reusable count");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult already_warm =
        renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(pool, shape, 0, 2);
    require(!already_warm.lease.valid(), "prewarm reserve is a no-op when target count is warm");
    require(!already_warm.create_required, "warm prewarm reserve does not ask for creation");

    renderer::frame::WorldRtFrameResourcePool in_flight_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult in_flight_first =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(in_flight_pool, shape, 0, 2);
    in_flight_first.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken in_flight_first_token =
        adopt_test_frame_resources(in_flight_first.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(
        in_flight_pool,
        in_flight_first_token,
        10);
    renderer::frame::WorldRtFrameResourcePoolAcquireResult in_flight_second =
        renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(
            in_flight_pool,
            shape,
            0,
            2);
    require(
        in_flight_second.create_required,
        "prewarm fills an available slot while another slot is in flight");
    require(
        !in_flight_second.pool_exhausted_in_flight,
        "prewarm does not report exhaustion while capacity remains");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        in_flight_second.lease);
}

void test_world_rt_frame_resource_pool_prewarm_replaces_retired_wrong_shape() {
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape original_shape{
        1280,
        720,
        camera_history_size};
    const renderer::frame::WorldRtFrameResourceShape resized_shape{
        640,
        360,
        camera_history_size};

    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult original =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, original_shape, 0, 1);
    original.lease.resources() =
        make_fake_frame_resources(
            original_shape.width,
            original_shape.height,
            original_shape.camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken original_token =
        adopt_test_frame_resources(original.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, original_token, 5);

    renderer::frame::WorldRtFrameResourcePoolAcquireResult in_flight =
        renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(pool, resized_shape, 4, 1);
    require(in_flight.pool_exhausted_in_flight, "prewarm does not replace in-flight wrong-shape resources");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult retired =
        renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(pool, resized_shape, 5, 1);
    require(retired.create_required, "prewarm replaces retired wrong-shape resources");
    require(retired.recreated_retired, "prewarm classifies retired wrong-shape replacement");
    require(retired.retired_replaced_resources.active, "prewarm returns retired resources for destruction");
    renderer::frame::clear_world_rt_present_trace_resources(retired.retired_replaced_resources);
    retired.lease.resources() =
        make_fake_frame_resources(
            resized_shape.width,
            resized_shape.height,
            resized_shape.camera_history_size);
    adopt_test_frame_resources(retired.lease);
    require_equal_u64(
        renderer::frame::reusable_world_rt_frame_resource_pool_slot_count(pool, resized_shape, 5),
        1,
        "prewarm replacement leaves one reusable resized slot");

    renderer::frame::WorldRtFrameResourcePool mixed_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult mixed_first =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(mixed_pool, original_shape, 0, 2);
    mixed_first.lease.resources() =
        make_fake_frame_resources(
            original_shape.width,
            original_shape.height,
            original_shape.camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken mixed_first_token =
        adopt_test_frame_resources(mixed_first.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(
        mixed_pool,
        mixed_first_token,
        10);
    renderer::frame::WorldRtFrameResourcePoolAcquireResult mixed_second =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(mixed_pool, original_shape, 0, 2);
    mixed_second.lease.resources() =
        make_fake_frame_resources(
            original_shape.width,
            original_shape.height,
            original_shape.camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken mixed_second_token =
        adopt_test_frame_resources(mixed_second.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(
        mixed_pool,
        mixed_second_token,
        5);
    renderer::frame::WorldRtFrameResourcePoolAcquireResult mixed_retired =
        renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(
            mixed_pool,
            resized_shape,
            5,
            2);
    require(
        mixed_retired.create_required,
        "prewarm replaces a retired wrong-shape slot even when an earlier slot is in flight");
    require(
        !mixed_retired.pool_exhausted_in_flight,
        "prewarm does not report exhaustion before scanning replaceable retired slots");
    require(
        mixed_retired.retired_replaced_resources.active,
        "mixed prewarm returns the retired slot resources for destruction");
    renderer::frame::clear_world_rt_present_trace_resources(mixed_retired.retired_replaced_resources);
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        mixed_retired.lease);
}

void test_world_rt_frame_resource_pool_replaces_only_retired_wrong_shape() {
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape original_shape{
        1280,
        720,
        camera_history_size};
    const renderer::frame::WorldRtFrameResourceShape resized_shape{
        640,
        360,
        camera_history_size};

    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult original =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, original_shape, 0, 1);
    original.lease.resources() =
        make_fake_frame_resources(
            original_shape.width,
            original_shape.height,
            original_shape.camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken original_token =
        adopt_test_frame_resources(original.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, original_token, 5);

    renderer::frame::WorldRtFrameResourcePoolAcquireResult in_flight_resize =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, resized_shape, 4, 1);
    require(
        in_flight_resize.pool_exhausted_in_flight,
        "in-flight wrong-shape slot is retained rather than destroyed");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult retired_resize =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, resized_shape, 5, 1);
    require(retired_resize.create_required, "retired wrong-shape slot requires replacement creation");
    require(retired_resize.recreated_retired, "retired wrong-shape slot is explicitly classified as recreated");
    require(retired_resize.retired_replaced_resources.active, "retired replacement returns old resources for destruction");
    require(
        retired_resize.lease.token().slot_generation != original_token.slot_generation,
        "retired replacement advances slot generation");
    renderer::frame::clear_world_rt_present_trace_resources(retired_resize.retired_replaced_resources);
    retired_resize.lease.resources() =
        make_fake_frame_resources(
            resized_shape.width,
            resized_shape.height,
            resized_shape.camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken resized_token =
        adopt_test_frame_resources(retired_resize.lease);
    require(
        renderer::frame::last_successful_world_rt_present_trace_resources(pool) == nullptr,
        "adopted replacement is not successful until submitted");
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, resized_token, 6);
    const renderer::frame::WorldRtPresentTraceResources* last =
        renderer::frame::last_successful_world_rt_present_trace_resources(pool);
    require(last != nullptr, "pool exposes the last successful submitted slot");
    require_equal(static_cast<int>(last->frame.radiance.width), 640, "last successful slot width");

    bool stale_adopt_rejected = false;
    try {
        renderer::frame::mark_world_rt_frame_resources_submitted(
            pool,
            original_token,
            7);
    } catch (const std::runtime_error&) {
        stale_adopt_rejected = true;
    }
    require(stale_adopt_rejected, "stale pool token cannot mutate a replaced slot");
}

void test_world_rt_frame_resource_pool_releases_failed_checkout() {
    constexpr std::uint32_t width = 1280;
    constexpr std::uint32_t height = 720;
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape shape{
        width,
        height,
        camera_history_size};

    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult acquire =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 1);
    require(acquire.create_required, "failed-checkout fixture acquires an empty slot");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(acquire.lease);

    renderer::frame::WorldRtFrameResourcePoolAcquireResult retry =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 1);
    require(retry.create_required, "released failed checkout can be acquired again");
    require(!retry.pool_exhausted_in_flight, "released failed checkout does not exhaust the pool");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(retry.lease);
}

void test_world_rt_frame_resource_lease_is_move_only_pool_bound_and_overflow_safe() {
    const renderer::frame::WorldRtFrameResourceShape shape{1280, 720, 256};
    renderer::frame::WorldRtFrameResourcePool first_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            first_pool,
            shape,
            0,
            1);
    require(checkout.lease.valid(), "frame-resource checkout returns a valid lease");
    renderer::frame::WorldRtFrameResourceLease moved = std::move(checkout.lease);
    require(!checkout.lease.valid(), "moving a frame-resource lease invalidates the source");
    require(moved.valid(), "moving a frame-resource lease preserves the capability");

    renderer::frame::WorldRtFrameResourcePool other_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult other_checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            other_pool,
            shape,
            0,
            1);
    require(
        renderer::frame::world_rt_frame_resource_pool_descriptor_cache(
            other_pool,
            moved.token()) == nullptr,
        "a frame-resource token cannot resolve against another pool");
    bool cross_pool_rejected = false;
    try {
        renderer::frame::mark_world_rt_frame_resources_submitted(
            other_pool,
            moved.token(),
            1);
    } catch (const std::runtime_error&) {
        cross_pool_rejected = true;
    }
    require(cross_pool_rejected, "cross-pool frame-resource mutation fails closed");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        other_checkout.lease);
    renderer::frame::release_world_rt_frame_resources_after_record_failure(moved);

    first_pool.slots[0].generation = std::numeric_limits<std::uint64_t>::max();
    renderer::frame::WorldRtFrameResourcePoolAcquireResult terminal_generation =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            first_pool,
            shape,
            0,
            1);
    bool overflow_rejected = false;
    try {
        renderer::frame::release_world_rt_frame_resources_after_record_failure(
            terminal_generation.lease);
    } catch (const std::overflow_error&) {
        overflow_rejected = true;
    }
    require(overflow_rejected, "frame-resource generation exhaustion fails closed");
    require(
        terminal_generation.lease.valid(),
        "generation exhaustion preserves the checked-out lease owner");
    adopt_test_frame_resources(terminal_generation.lease);

    renderer::frame::WorldRtFrameResourcePool shutdown_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult shutdown_checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            shutdown_pool,
            shape,
            0,
            1);
    shutdown_checkout.lease.resources().camera_history.size = 256;
    renderer::device::GpuRuntimeContext no_device{};
    renderer::frame::destroy_world_rt_frame_resource_pool(
        no_device,
        shutdown_pool);
    require(
        shutdown_pool.slots.empty(),
        "pool shutdown consumes pool-owned checked-out resources");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        shutdown_checkout.lease);
    require(
        !shutdown_checkout.lease.valid(),
        "a lease can be invalidated after its owner pool has shut down");
}

void test_world_rt_frame_resource_pool_owns_slot_descriptor_caches() {
    constexpr std::uint32_t width = 1280;
    constexpr std::uint32_t height = 720;
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape shape{
        width,
        height,
        camera_history_size};

    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult first =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 2);
    renderer::frame::WorldRtDescriptorCache* first_cache = first.lease.descriptor_cache();
    require(first_cache != nullptr, "pool exposes descriptor cache for checked-out slot");
    first_cache->pool = fake_handle<VkDescriptorPool>(4101);
    first_cache->set = fake_handle<VkDescriptorSet>(4102);
    first_cache->layout = fake_handle<VkDescriptorSetLayout>(4103);
    renderer::frame::WorldRtDescriptorCacheKey first_key{};
    first_key.physical_root =
        renderer::frame::world_rt_descriptor_physical_identity(
            fake_descriptor_root_identity(4100));
    first_key.resource_slot_index = first.lease.token().slot_index;
    first_key.resource_slot_generation = first.lease.token().slot_generation;
    first_key.set = first_cache->set;
    first_key.layout = first_cache->layout;
    first_key.camera_history_range = camera_history_size;
    renderer::frame::remember_world_rt_descriptor_cache_key(
        *first_cache,
        first_key);

    first.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken first_token =
        adopt_test_frame_resources(first.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, first_token, 10);

    renderer::frame::WorldRtFrameResourcePoolAcquireResult second =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 2);
    renderer::frame::WorldRtDescriptorCache* second_cache = second.lease.descriptor_cache();
    require(second_cache != nullptr, "pool exposes descriptor cache for second slot");
    require(second_cache != first_cache, "each frame-resource slot owns a distinct descriptor cache");
    require(second_cache->pool == VK_NULL_HANDLE, "new slot descriptor cache starts empty");

    second.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken second_token =
        adopt_test_frame_resources(second.lease);
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, second_token, 11);
    first_cache =
        renderer::frame::world_rt_frame_resource_pool_descriptor_cache(pool, first_token);
    require(first_cache != nullptr, "first slot descriptor cache remains addressable after pool growth");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult reused =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 10, 2);
    renderer::frame::WorldRtDescriptorCache* reused_cache = reused.lease.descriptor_cache();
    require(
        reused_cache == first_cache,
        "reusing a retired frame-resource slot reuses its descriptor cache");
    require(
        reused_cache->key_valid,
        "same-shape slot reuse preserves descriptor generation identity for skip checks");

    adopt_test_frame_resources(reused.lease);

    const renderer::frame::WorldRtFrameResourceShape resized_shape{
        width / 2,
        height / 2,
        camera_history_size};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult replaced =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, resized_shape, 11, 2);
    renderer::frame::WorldRtDescriptorCache* replaced_cache =
        replaced.lease.descriptor_cache();
    require(replaced_cache != nullptr, "replaced slot still exposes descriptor cache");
    require(
        !replaced_cache->key_valid,
        "wrong-shape slot replacement clears stale descriptor generation identity");
    renderer::frame::clear_world_rt_present_trace_resources(
        replaced.retired_replaced_resources);
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        replaced.lease);
}

void test_world_rt_frame_resource_pool_releases_adopted_unsubmitted_failure() {
    constexpr std::uint32_t width = 1280;
    constexpr std::uint32_t height = 720;
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape shape{
        width,
        height,
        camera_history_size};

    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult submitted =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 2);
    submitted.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken submitted_token =
        adopt_test_frame_resources(submitted.lease);
    require(
        renderer::frame::last_successful_world_rt_present_trace_resources(pool) == nullptr,
        "adopted first frame is not successful before submit");
    renderer::frame::mark_world_rt_frame_resources_submitted(pool, submitted_token, 10);
    const renderer::frame::WorldRtPresentTraceResources* first_success =
        renderer::frame::last_successful_world_rt_present_trace_resources(pool);
    require(first_success != nullptr, "submitted first frame becomes last successful");
    require_equal(static_cast<int>(first_success->frame.radiance.width), 1280, "submitted first frame width");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult unsubmitted =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 2);
    unsubmitted.lease.resources() =
        make_fake_frame_resources(width, height, camera_history_size);
    const renderer::frame::WorldRtFrameResourceToken unsubmitted_token =
        adopt_test_frame_resources(unsubmitted.lease);
    const renderer::frame::WorldRtPresentTraceResources* adopted =
        renderer::frame::adopted_world_rt_frame_resources(pool, unsubmitted_token);
    require(adopted != nullptr, "adopted unsubmitted frame can be inspected by its token");
    const renderer::frame::WorldRtPresentTraceResources* still_first_success =
        renderer::frame::last_successful_world_rt_present_trace_resources(pool);
    require(still_first_success != nullptr, "last successful remains available after unsubmitted adopt");
    require_equal(
        static_cast<int>(still_first_success->frame.radiance.width),
        1280,
        "unsubmitted adopt does not replace last successful");

    renderer::frame::WorldRtPresentTraceResources abandoned =
        renderer::frame::release_world_rt_frame_resources_after_record_failure(
            pool,
            unsubmitted_token);
    require(abandoned.active, "record failure returns adopted unsubmitted resources for destruction");
    require(
        renderer::frame::adopted_world_rt_frame_resources(pool, unsubmitted_token) == nullptr,
        "record failure invalidates the adopted unsubmitted token");
    require(
        renderer::frame::last_successful_world_rt_present_trace_resources(pool) != nullptr,
        "record failure preserves the previous submitted frame as last successful");
    renderer::frame::clear_world_rt_present_trace_resources(abandoned);
}

void test_world_rt_frame_resource_pool_owns_record_failure_cleanup_transaction() {
    constexpr std::uint32_t width = 1280;
    constexpr std::uint32_t height = 720;
    constexpr VkDeviceSize camera_history_size = 256;
    const renderer::frame::WorldRtFrameResourceShape shape{
        width,
        height,
        camera_history_size};

    renderer::device::GpuRuntimeContext runtime{};
    renderer::frame::WorldRtFrameResourcePool pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 1);
    renderer::frame::WorldRtFrameResources& checked_out_resources =
        checkout.lease.resources();
    checked_out_resources.camera_history.size = camera_history_size;

    renderer::frame::release_and_destroy_world_rt_frame_resources_after_record_failure(
        runtime,
        checkout.lease);
    require_equal_u64(
        checked_out_resources.camera_history.size,
        0,
        "record failure cleanup destroys checked-out frame resources");

    renderer::frame::WorldRtFrameResourcePoolAcquireResult retry =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(pool, shape, 0, 1);
    require(retry.create_required, "record failure cleanup releases checked-out pool slot");
    const renderer::frame::WorldRtFrameResourceToken retry_token =
        adopt_test_frame_resources(retry.lease);
    renderer::frame::WorldRtPresentTraceResources abandoned =
        renderer::frame::release_world_rt_frame_resources_after_record_failure(
        pool,
        retry_token);
    require(
        renderer::frame::adopted_world_rt_frame_resources(pool, retry_token) == nullptr,
        "record failure cleanup invalidates adopted unsubmitted resources");
    renderer::frame::clear_world_rt_present_trace_resources(abandoned);
}

void test_world_rt_descriptor_frame_maps_lease_owned_physical_bindings() {
    g_descriptor_update_probe = {};
    renderer::frame::WorldRtFrameResourcePool frame_resource_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult frame_resource_checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            frame_resource_pool,
            renderer::frame::WorldRtFrameResourceShape{1280, 720, 256},
            0,
            1);
    frame_resource_checkout.lease.resources() =
        make_fake_frame_resources(1280, 720, 256);
    const renderer::frame::WorldRtFrameResources& resources =
        frame_resource_checkout.lease.resources();
    const VkBuffer section_table =
        fake_handle<VkBuffer>(201);
    const VkBuffer emitter_light_buffer = fake_handle<VkBuffer>(300);
    const VkAccelerationStructureKHR tlas =
        fake_handle<VkAccelerationStructureKHR>(301);
    const renderer::frame::WorldRtDescriptorRootIdentity root_identity =
        fake_descriptor_root_identity(300);
    const renderer::frame::WorldRtDescriptorRootSnapshot descriptor_root =
        fake_descriptor_root(
            root_identity,
            section_table,
            emitter_light_buffer,
            tlas,
            1);

    renderer::frame::WorldRtDescriptorCache cache{};
    cache.pool = fake_handle<VkDescriptorPool>(306);
    cache.set = fake_handle<VkDescriptorSet>(307);
    cache.layout = fake_handle<VkDescriptorSetLayout>(308);
    renderer::frame::WorldRtDescriptorFrameRequest request{};
    request.backend.device = fake_handle<VkDevice>(309);
    request.backend.update_descriptor_sets = fake_update_descriptor_sets;
    request.cache = &cache;
    request.layout = cache.layout;
    request.descriptor_root = &descriptor_root;
    request.frame_resource_lease = &frame_resource_checkout.lease;
    request.camera_history_range = 256;
    request.volumes = renderer::frame::WorldRtDescriptorVolumes{
        fake_handle<VkImageView>(330), fake_handle<VkImageView>(346), fake_handle<VkImageView>(347),
        fake_handle<VkImageView>(331), fake_handle<VkImageView>(334), fake_handle<VkImageView>(336), fake_handle<VkImageView>(337), fake_handle<VkImageView>(338),
        fake_handle<VkImageView>(340), fake_handle<VkImageView>(341), fake_handle<VkImageView>(342), fake_handle<VkImageView>(343), fake_handle<VkImageView>(344), fake_handle<VkImageView>(345),
        fake_handle<VkSampler>(332), fake_handle<VkSampler>(333), fake_handle<VkSampler>(335), fake_handle<VkSampler>(348), 1};

    const renderer::frame::WorldRtDescriptorFrameResult result =
        renderer::frame::resolve_world_rt_descriptor_frame(request);
    require(result.root_identity == root_identity, "descriptor result preserves lease root identity");
    require(
        result.resource_token.slot_index
                == frame_resource_checkout.lease.token().slot_index
            && result.resource_token.slot_generation
                == frame_resource_checkout.lease.token().slot_generation,
        "descriptor result preserves exact resource generation token");
    require(result.update.updated && !result.update.skipped,
        "first descriptor projection writes its immutable physical bindings");
    require_equal(g_descriptor_update_probe.call_count, 1, "descriptor update callback count");
    require_equal(
        static_cast<int>(g_descriptor_update_probe.write_count),
        static_cast<int>(renderer::frame::kWorldRtDescriptorWriteCount),
        "descriptor update writes every WORLD binding");
    require(g_descriptor_update_probe.tlas == tlas, "descriptor update maps lease-owned TLAS");
    require(g_descriptor_update_probe.radiance == resources.radiance.view,
        "descriptor update maps frame radiance");
    require(g_descriptor_update_probe.section_table == section_table
            && g_descriptor_update_probe.section_table_range == 64 * 80,
        "descriptor update maps the frame's section table");
    require(g_descriptor_update_probe.light_tree == emitter_light_buffer,
        "descriptor update maps lease-owned lighting");
    require(g_descriptor_update_probe.camera_history == resources.camera_history.buffer
            && g_descriptor_update_probe.camera_history_range == 256,
        "descriptor update maps exact camera-history allocation range");

    bool missing_cache_threw = false;
    request.cache = nullptr;
    try {
        (void)renderer::frame::resolve_world_rt_descriptor_frame(request);
    } catch (const std::runtime_error&) {
        missing_cache_threw = true;
    }
    require(missing_cache_threw, "descriptor frame rejects missing cache");
    request.cache = &cache;

    bool missing_lease_threw = false;
    request.descriptor_root = nullptr;
    try {
        (void)renderer::frame::resolve_world_rt_descriptor_frame(request);
    } catch (const std::runtime_error&) {
        missing_lease_threw = true;
    }
    require(missing_lease_threw, "descriptor frame rejects a missing descriptor root");
    request.descriptor_root = &descriptor_root;

    bool missing_resource_lease_threw = false;
    renderer::frame::WorldRtFrameResourceLease invalid_frame_resource_lease{};
    request.frame_resource_lease = &invalid_frame_resource_lease;
    try {
        (void)renderer::frame::resolve_world_rt_descriptor_frame(request);
    } catch (const std::runtime_error&) {
        missing_resource_lease_threw = true;
    }
    require(
        missing_resource_lease_threw,
        "descriptor frame rejects an invalid frame-resource lease");
    request.frame_resource_lease = &frame_resource_checkout.lease;

    bool oversized_history_threw = false;
    request.camera_history_range = 512;
    try {
        (void)renderer::frame::resolve_world_rt_descriptor_frame(request);
    } catch (const std::runtime_error&) {
        oversized_history_threw = true;
    }
    require(oversized_history_threw, "descriptor frame rejects an oversized camera-history range");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        frame_resource_checkout.lease);
}

void test_world_rt_descriptor_frame_resolver_reuses_cached_descriptor_frame() {
    g_descriptor_update_probe = {};
    renderer::frame::WorldRtFrameResourcePool frame_resource_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult frame_resource_checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            frame_resource_pool,
            renderer::frame::WorldRtFrameResourceShape{1280, 720, 256},
            0,
            1);
    frame_resource_checkout.lease.resources() =
        make_fake_frame_resources(1280, 720, 256);
    const VkBuffer section_table =
        fake_handle<VkBuffer>(1201);
    const VkBuffer emitter_light_buffer = fake_handle<VkBuffer>(1206);
    const VkAccelerationStructureKHR tlas =
        fake_handle<VkAccelerationStructureKHR>(1304);

    renderer::frame::WorldRtDescriptorCache cache{};
    cache.pool = fake_handle<VkDescriptorPool>(1301);
    cache.set = fake_handle<VkDescriptorSet>(1302);
    cache.layout = fake_handle<VkDescriptorSetLayout>(1303);
    const renderer::frame::WorldRtDescriptorRootIdentity root_identity =
        fake_descriptor_root_identity(1300);
    const renderer::frame::WorldRtDescriptorRootSnapshot descriptor_root =
        fake_descriptor_root(
            root_identity,
            section_table,
            emitter_light_buffer,
            tlas,
            2);
    renderer::frame::WorldRtDescriptorFrameRequest request{};
    request.backend.device = fake_handle<VkDevice>(1305);
    request.backend.update_descriptor_sets = fake_update_descriptor_sets;
    request.cache = &cache;
    request.layout = cache.layout;
    request.descriptor_root = &descriptor_root;
    request.frame_resource_lease = &frame_resource_checkout.lease;
    request.camera_history_range = 256;
    request.volumes = renderer::frame::WorldRtDescriptorVolumes{
        fake_handle<VkImageView>(330), fake_handle<VkImageView>(346), fake_handle<VkImageView>(347),
        fake_handle<VkImageView>(331), fake_handle<VkImageView>(334), fake_handle<VkImageView>(336), fake_handle<VkImageView>(337), fake_handle<VkImageView>(338),
        fake_handle<VkImageView>(340), fake_handle<VkImageView>(341), fake_handle<VkImageView>(342), fake_handle<VkImageView>(343), fake_handle<VkImageView>(344), fake_handle<VkImageView>(345),
        fake_handle<VkSampler>(332), fake_handle<VkSampler>(333), fake_handle<VkSampler>(335), fake_handle<VkSampler>(348), 1};

    const renderer::frame::WorldRtDescriptorFrameResult first =
        renderer::frame::resolve_world_rt_descriptor_frame(request);
    require(first.set == cache.set, "descriptor frame resolver returns cached set");
    require(first.acquire.cache_hit && !first.acquire.created,
        "descriptor frame resolver consumes only a prewarmed descriptor set");
    require(first.update.updated && !first.update.skipped,
        "first exact generation writes descriptors");
    require_equal(g_descriptor_update_probe.call_count, 1,
        "first exact generation issues one descriptor update");

    const renderer::frame::WorldRtDescriptorRootIdentity next_frame_identity =
        root_identity;
    const renderer::frame::WorldRtDescriptorRootSnapshot next_frame_descriptor_root =
        fake_descriptor_root(
            next_frame_identity,
            section_table,
            emitter_light_buffer,
            tlas,
            2);
    request.descriptor_root = &next_frame_descriptor_root;
    const renderer::frame::WorldRtDescriptorFrameResult second =
        renderer::frame::resolve_world_rt_descriptor_frame(request);
    require(!second.update.updated && second.update.skipped,
        "a new frame transaction over identical physical generations skips descriptor writes");
    require(second.root_identity == next_frame_identity,
        "descriptor result still reports the current frame transaction root");
    require_equal(g_descriptor_update_probe.call_count, 1,
        "exact descriptor cache hit performs no Vulkan update");

    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        frame_resource_checkout.lease);
    renderer::frame::WorldRtFrameResourcePoolAcquireResult recreated_checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            frame_resource_pool,
            renderer::frame::WorldRtFrameResourceShape{1280, 720, 256},
            0,
            1);
    recreated_checkout.lease.resources() =
        make_fake_frame_resources(1280, 720, 256);
    request.frame_resource_lease = &recreated_checkout.lease;
    const renderer::frame::WorldRtDescriptorFrameResult recreated_resource =
        renderer::frame::resolve_world_rt_descriptor_frame(request);
    require(
        recreated_resource.update.updated && !recreated_resource.update.skipped,
        "resource-slot recreation invalidates the exact descriptor key");
    require_equal(g_descriptor_update_probe.call_count, 2,
        "new resource generation performs one fresh descriptor update");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        recreated_checkout.lease);
}

void test_world_rt_descriptor_frame_rewrites_same_handle_after_tlas_identity_change() {
    g_descriptor_update_probe = {};
    const VkAccelerationStructureKHR stable_tlas_handle =
        fake_handle<VkAccelerationStructureKHR>(2101);
    const std::uint32_t previous_tlas_count = 8;
    const std::uint32_t updated_tlas_count = 12;

    renderer::frame::WorldRtFrameResourcePool frame_resource_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult frame_resource_checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            frame_resource_pool,
            renderer::frame::WorldRtFrameResourceShape{1280, 720, 256},
            0,
            1);
    frame_resource_checkout.lease.resources() =
        make_fake_frame_resources(1280, 720, 256);
    const VkBuffer section_table =
        fake_handle<VkBuffer>(2301);
    const VkBuffer emitter_light_buffer = fake_handle<VkBuffer>(2306);

    renderer::frame::WorldRtDescriptorCache descriptor_cache{};
    descriptor_cache.pool = fake_handle<VkDescriptorPool>(2401);
    descriptor_cache.set = fake_handle<VkDescriptorSet>(2402);
    descriptor_cache.layout = fake_handle<VkDescriptorSetLayout>(2403);

    const renderer::frame::WorldRtDescriptorRootIdentity initial_identity =
        fake_descriptor_root_identity(2400, previous_tlas_count);
    const renderer::frame::WorldRtDescriptorRootSnapshot initial_descriptor_root =
        fake_descriptor_root(
            initial_identity,
            section_table,
            emitter_light_buffer,
            stable_tlas_handle,
            3);
    renderer::frame::WorldRtDescriptorFrameRequest request{};
    request.backend.device = fake_handle<VkDevice>(2601);
    request.backend.update_descriptor_sets = fake_update_descriptor_sets;
    request.cache = &descriptor_cache;
    request.layout = descriptor_cache.layout;
    request.descriptor_root = &initial_descriptor_root;
    request.frame_resource_lease = &frame_resource_checkout.lease;
    request.camera_history_range = 256;
    request.volumes = renderer::frame::WorldRtDescriptorVolumes{
        fake_handle<VkImageView>(330), fake_handle<VkImageView>(346), fake_handle<VkImageView>(347),
        fake_handle<VkImageView>(331), fake_handle<VkImageView>(334), fake_handle<VkImageView>(336), fake_handle<VkImageView>(337), fake_handle<VkImageView>(338),
        fake_handle<VkImageView>(340), fake_handle<VkImageView>(341), fake_handle<VkImageView>(342), fake_handle<VkImageView>(343), fake_handle<VkImageView>(344), fake_handle<VkImageView>(345),
        fake_handle<VkSampler>(332), fake_handle<VkSampler>(333), fake_handle<VkSampler>(335), fake_handle<VkSampler>(348), 1};
    const renderer::frame::WorldRtDescriptorFrameResult initial_frame =
        renderer::frame::resolve_world_rt_descriptor_frame(request);
    require(initial_frame.update.updated, "initial TLAS identity populates descriptor cache");

    renderer::frame::WorldRtDescriptorRootIdentity updated_identity =
        initial_identity;
    ++updated_identity.tlas_content_generation;
    updated_identity.blas_instance_count = updated_tlas_count;
    const renderer::frame::WorldRtDescriptorRootSnapshot updated_descriptor_root =
        fake_descriptor_root(
            updated_identity,
            section_table,
            emitter_light_buffer,
            stable_tlas_handle,
            3);
    request.descriptor_root = &updated_descriptor_root;

    const renderer::frame::WorldRtDescriptorFrameResult descriptor_frame =
        renderer::frame::resolve_world_rt_descriptor_frame(request);

    require(previous_tlas_count != updated_tlas_count, "test models changed TLAS instance count");
    require(
        updated_descriptor_root.tlas->handle
            == initial_descriptor_root.tlas->handle,
        "ABA fixture keeps the same numeric TLAS handle");
    require(
        descriptor_frame.root_identity.tlas_content_generation
                == updated_identity.tlas_content_generation
            && descriptor_frame.root_identity.blas_instance_count
                == updated_tlas_count,
        "descriptor frame records the updated physical root identity despite raw-handle reuse");
    require(descriptor_frame.acquire.cache_hit, "descriptor acquire still reuses its allocated set");
    require(descriptor_frame.update.updated, "descriptor update rewrites a same-handle TLAS binding");
    require(!descriptor_frame.update.skipped, "descriptor update does not accept raw-handle ABA as identity");
    require_equal(g_descriptor_update_probe.call_count, 2,
        "same-handle ABA performs one update for each physical identity");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        frame_resource_checkout.lease);
}

void test_texture_mip_bias() {
    using renderer::frame::world_rt_texture_lod_bias;
    // DLSS Programming Guide section 3.5. At half resolution a mip
    // compensates for scaling and one more mip supplies subpixel detail.
    require(world_rt_texture_lod_bias(1920, 3840, true, 0.75f) == -2.0f, "Auto ignores saved epsilon");
    require(std::abs(world_rt_texture_lod_bias(2560, 3840, true, 0.0f) + 1.5849625f) < 1e-6f,
        "Quality keeps fractional mip levels");
    require(world_rt_texture_lod_bias(3840, 3840, true, 0.0f) == -1.0f, "DLAA keeps jitter detail");
    require(world_rt_texture_lod_bias(1920, 3840, false, 0.25f) == -1.75f, "manual correction applied once");
    require(world_rt_texture_lod_bias(3840, 0, false, -0.5f) == 0.0f, "native rendering without RR");
}

void test_world_rt_frame_constants_prepare_camera_push_and_history() {
    renderer::frame::WorldRtCurrentCameraInput camera_input{};
    camera_input.render_frame_camera_available = true;
    camera_input.camera_source = "render-frame-minecraft";
    camera_input.position[0] = 10.0f;
    camera_input.position[1] = 20.0f;
    camera_input.position[2] = -30.0f;
    camera_input.axes = looking(90.0f, -10.0f);
    camera_input.fov_degrees = 75.0f;
    camera_input.aspect_ratio = 1.5f;

    renderer::frame::WorldRtFrameConstantsInput input{};
    input.bounds.min_x = -1.0f;
    input.bounds.min_y = -2.0f;
    input.bounds.min_z = -3.0f;
    input.bounds.max_x = 4.0f;
    input.bounds.max_y = 5.0f;
    input.bounds.max_z = 6.0f;
    input.current_camera = renderer::frame::build_world_rt_current_camera_config(camera_input);
    input.previous_camera = input.current_camera;
    input.previous_camera.position[0] = 8.0f;
    input.previous_camera.position[1] = 18.0f;
    input.previous_camera.position[2] = -28.0f;
    input.width = 1280;
    input.height = 720;
    input.current_jitter_pixels_x = 0.25f;
    input.current_jitter_pixels_y = -0.125f;
    input.current_jitter_ndc_x = 0.00039f;
    input.current_jitter_ndc_y = -0.00035f;
    input.previous_jitter_pixels_x = -0.25f;
    input.previous_jitter_pixels_y = 0.125f;
    input.previous_jitter_ndc_x = -0.00039f;
    input.previous_jitter_ndc_y = 0.00035f;
    input.present_delta_seconds = 1.0 / 60.0;
    input.frame_index = 42;
    input.present_timing_available = true;
    input.motion_history_available = true;
    input.minecraft.facts_available = true;
    input.minecraft.sky_render_state_available = true;
    input.minecraft.rain_level = 0.25f;
    input.minecraft.thunder_level = 0.125f;
    input.minecraft.dimension_ambient_light = 0.2f;
    input.minecraft.day_time_available = true;
    input.minecraft.day_time = 6000;
    input.minecraft.sky_star_angle = 0.75f;
    input.minecraft.sky_star_brightness = 0.3f;
    input.minecraft.sky_end_flash_intensity = 0.55f;
    input.minecraft.sky_end_flash_x_angle = 12.0f;
    input.minecraft.sky_end_flash_y_angle = 34.0f;
    input.minecraft.fog_color[0] = 0.10f;
    input.minecraft.fog_color[1] = 0.20f;
    input.minecraft.fog_color[2] = 0.30f;
    input.minecraft.fog_color[3] = 0.90f;
    input.minecraft.fog_environmental_start = 12.0f;
    input.minecraft.fog_environmental_end = 96.0f;
    input.minecraft.fog_render_distance_start = 224.0f;
    input.minecraft.fog_render_distance_end = 256.0f;
    input.minecraft.fog_sky_end = 240.0f;
    input.minecraft.fog_cloud_end = 192.0f;
    input.minecraft.sky_color = 0x004080c0;
    input.minecraft.sunrise_and_sunset_color = 0x80ff8040;
    input.minecraft.skybox = R2_MC_SKYBOX_OVERWORLD;
    input.minecraft.fog_type = R2_MC_FOG_ATMOSPHERIC;
    input.minecraft.moon_phase = 3;
    input.minecraft.sky_flags =
        R2_MC_SKY_HAS_RENDER_STATE
        | R2_MC_SKY_SHOULD_RENDER_DARK_DISC
        | R2_MC_SKY_HAS_SUNRISE_SUNSET_COLOR;

    const renderer::frame::WorldRtPreparedFrameConstants prepared =
        renderer::frame::build_world_rt_prepared_frame_constants(input);

    require(prepared.camera_is_render_frame, "frame constants render-frame flag");
    require(prepared.motion_history_available, "frame constants motion history flag");
    require_near(prepared.push.min_bounds[0], -1.0f, "frame constants min bound");
    require_near(prepared.push.max_bounds[2], 6.0f, "frame constants max bound");
    require_equal(prepared.push.info[0], 1280, "frame constants width push");
    require_equal(prepared.push.info[1], 720, "frame constants height push");
    require_equal(prepared.push.info[3], 0, "frame constants texture ticks");
    require_near(prepared.camera_history.current_origin[0], 10.0f, "frame constants current origin");
    require_near(prepared.camera_history.previous_origin[0], 8.0f, "frame constants previous origin");
    require_near(prepared.camera_history.current_jitter[0], 0.25f, "frame constants current jitter");
    require_near(prepared.camera_history.previous_jitter[0], -0.25f, "frame constants previous jitter");
    require_near(prepared.camera_history.present_timing[1], 42.0f, "frame constants frame index");
    require_equal(prepared.camera_history.flags[0], 1, "frame constants motion flag");
    // Noon of day 0, a quarter day after the March equinox: the sun stands
    // due south, 90 degrees less the latitude (45 degrees north) plus its
    // 0.1 degree declination high. Without the Prague dataset no
    // transmittance brings its light down.
    const renderer::frame::WorldRtSkyGpuData& sky = prepared.camera_history.sky;
    require(
        std::abs(sky.sun_direction[0]) < 1.0e-6f && sky.sun_direction[2] > 0.0f
            && std::abs(std::asin(sky.sun_direction[1]) * 180.0 / std::numbers::pi - 45.0) < 0.2,
        "at noon on the equinox the sun stands due south, 45 degrees high");
    // The waning crescent (phase 3) is lit as by a sun 45 degrees from it,
    // at phase angle 135 degrees: (1 + cos i) / 2 of its disc is lit (Meeus
    // 1998, eq. 48.1), from 45 degrees off its drawn centre.
    const float sunward_cosine = sky.moon_sunward[0] * sky.moon_direction[0]
        + sky.moon_sunward[1] * sky.moon_direction[1] + sky.moon_sunward[2] * sky.moon_direction[2];
    require(
        std::abs(sky.moon_illuminance[1] - 0.1464466f) < 1.0e-6f && sky.sun_illuminance[1] == 1.0f
            && std::abs(sunward_cosine - 0.7071068f) < 1.0e-6f,
        "the sun lights the share of the moon's disc its phase angle gives");
    require(
        sky.sun_illuminance[0] == 0.0f
            && sky.background[1] == 174.0e-6f
            && sky.background[3] == 0.0f
            && prepared.sky_omissions.dataset,
        "without the Prague dataset the overworld has only the natural night sky, and says so");

    input.minecraft.skybox = R2_MC_SKYBOX_END;
    input.minecraft.sky_flags = R2_MC_SKY_HAS_RENDER_STATE;
    const renderer::frame::WorldRtSkyGpuData end_sky =
        renderer::frame::build_world_rt_prepared_frame_constants(input).camera_history.sky;
    // The red of its sky's colour decoded from sRGB, where level-15 light shows white.
    const float end_luminance =
        renderer::scene::emitter_luminance(15) * std::pow((0.07225f + 0.055f) / 1.055f, 2.4f);
    require(
        std::abs(end_sky.background[0] / end_luminance - 1.0f) < 1.0e-5f
            && end_sky.background[3] == 0.0f
            && end_sky.sun_illuminance[0] == 0.0f,
        "the End's sky is Minecraft's colour on a level-15 scale, without a sun");
    camera_input.render_frame_camera_available = false;
    const renderer::frame::WorldRtCameraConfig blocked_camera =
        renderer::frame::build_world_rt_current_camera_config(camera_input);

    input.current_camera = blocked_camera;
    const renderer::frame::WorldRtPreparedFrameConstants blocked_prepared =
        renderer::frame::build_world_rt_prepared_frame_constants(input);
    require(!blocked_prepared.camera_is_render_frame, "frame constants blocked render-frame flag");
    require(!blocked_prepared.motion_history_available, "frame constants blocked motion history");
    require_equal(blocked_prepared.camera_history.flags[0], 0, "frame constants blocked motion flag");
}

void test_world_rt_temporal_frame_state_updates_resets_and_applies() {
    renderer::frame::WorldRtTemporalFrameState state{};

    renderer::frame::update_world_rt_temporal_frame_state(state, 0, 1280, 720, 32);
    require(!state.jitter_history_available, "first frame has no jitter history");
    require_equal(
        static_cast<int>(state.jitter_sequence_index),
        0,
        "first jitter sequence index");
    require_near(state.current_jitter_pixels_x, 0.0f, "first jitter x");
    require_near(state.current_jitter_pixels_y, -1.0f / 6.0f, "first jitter y");
    require_near(state.current_jitter_ndc_x, 0.0f, "first jitter ndc x");
    require_near(
        state.current_jitter_ndc_y,
        2.0f * (-1.0f / 6.0f) / 720.0f,
        "first jitter ndc y");

    renderer::frame::update_world_rt_temporal_frame_state(state, 1, 1280, 720, 32);
    require(state.jitter_history_available, "second frame has jitter history");
    require_equal(
        static_cast<int>(state.jitter_sequence_index),
        1,
        "second jitter sequence index");
    require_near(state.previous_jitter_pixels_x, 0.0f, "second previous jitter x");
    require_near(state.previous_jitter_pixels_y, -1.0f / 6.0f, "second previous jitter y");
    require_near(state.current_jitter_pixels_x, -0.25f, "second jitter x");
    require_near(state.current_jitter_pixels_y, 1.0f / 6.0f, "second jitter y");

    renderer::frame::WorldRtFrameConstantsInput input{};
    renderer::frame::apply_world_rt_temporal_frame_state(input, state);
    require_near(input.current_jitter_pixels_x, state.current_jitter_pixels_x, "applies current jitter x");
    require_near(input.previous_jitter_pixels_y, state.previous_jitter_pixels_y, "applies previous jitter y");

    renderer::frame::reset_world_rt_temporal_frame_state(state);
    require(!state.jitter_history_available, "reset clears jitter history");
    require_equal(
        static_cast<int>(state.jitter_sequence_index),
        0,
        "reset clears jitter sequence");
    require_near(state.current_jitter_pixels_x, 0.0f, "reset clears current jitter x");
    require_near(state.previous_jitter_pixels_y, 0.0f, "reset clears previous jitter y");
}

void test_world_rt_temporal_history_key_invalidates_stale_history() {
    const renderer::frame::WorldRtTemporalHistoryKey first_key =
        renderer::frame::make_world_rt_temporal_history_key(4, 9, 1280, 720);
    const renderer::frame::WorldRtTemporalHistoryKey same_key =
        renderer::frame::make_world_rt_temporal_history_key(4, 9, 1280, 720);
    const renderer::frame::WorldRtTemporalHistoryKey changed_key =
        renderer::frame::make_world_rt_temporal_history_key(4, 10, 1280, 720);

    require(
        renderer::frame::world_rt_temporal_history_key_valid(first_key),
        "temporal history key accepts a complete identity");
    require(
        renderer::frame::world_rt_temporal_history_key_matches(first_key, same_key),
        "temporal history key matches an identical identity");
    require(
        !renderer::frame::world_rt_temporal_history_key_matches(first_key, changed_key),
        "scene change invalidates temporal history identity");

    renderer::frame::WorldRtTemporalFrameState temporal{};
    temporal.history_valid = true;
    temporal.history_key = first_key;
    temporal.jitter_history_available = true;

    renderer::frame::WorldRtFrameConstantsFrameInput input{};
    input.temporal = &temporal;
    input.width = 1280;
    input.height = 720;
    input.frame_index = 12;
    input.current_camera_frame_id = 20;
    input.previous_camera_frame_id = 19;
    input.previous_camera_available = true;
    input.history_key = changed_key;

    const renderer::frame::WorldRtFrameConstantsFrameResult prepared =
        renderer::frame::prepare_world_rt_frame_constants_frame(input);

    require(!temporal.jitter_history_available, "changed lighting identity clears jitter history");
    require(!prepared.prepared.motion_history_available, "changed lighting identity clears motion history");
    require(
        renderer::frame::world_rt_temporal_history_key_matches(
            temporal.history_key,
            changed_key),
        "prepared temporal state records the new identity");
}

void test_world_rt_frame_constants_frame_prepares_temporal_camera_history() {
    renderer::frame::WorldRtTemporalFrameState temporal{};
    const renderer::frame::WorldRtTemporalHistoryKey history_key =
        renderer::frame::make_world_rt_temporal_history_key(0, 0, 1280, 720);
    temporal.history_valid = true;
    temporal.history_key = history_key;

    renderer::frame::WorldRtFrameConstantsFrameInput input{};
    input.temporal = &temporal;
    input.history_key = history_key;
    input.bounds.min_x = -8.0f;
    input.bounds.max_x = 8.0f;
    input.current_camera.render_frame_camera_available = true;
    input.current_camera.camera_source = "render-frame-minecraft";
    input.current_camera.position[0] = 4.0f;
    input.current_camera.position[1] = 65.0f;
    input.current_camera.position[2] = -3.0f;
    input.current_camera.axes = looking(45.0f, -10.0f);
    input.current_camera.fov_degrees = 70.0f;
    input.current_camera.aspect_ratio = 16.0f / 9.0f;
    input.previous_camera = renderer::frame::build_world_rt_current_camera_config(input.current_camera);
    input.previous_camera.position[0] = 3.0f;
    input.width = 1280;
    input.height = 720;
    input.present_delta_seconds = 0.016;
    input.frame_index = 1;
    input.current_camera_frame_id = 20;
    input.previous_camera_frame_id = 19;
    input.texture_ticks = 4;
    input.previous_camera_available = true;
    input.present_timing_available = true;

    const renderer::frame::WorldRtFrameConstantsFrameResult frame =
        renderer::frame::prepare_world_rt_frame_constants_frame(input);

    require(temporal.jitter_history_available, "constants frame updates temporal jitter history");
    require(frame.prepared.camera_is_render_frame, "constants frame uses render-frame camera");
    require(frame.prepared.motion_history_available, "constants frame computes motion history");
    require_equal(frame.prepared.push.info[0], 1280, "constants frame push width");
    require_equal(frame.prepared.push.info[1], 720, "constants frame push height");
    require_equal(frame.prepared.push.info[3], 4, "constants frame push texture ticks");
    require_equal(frame.prepared.camera_history.flags[0], 1, "constants frame history motion flag");
    require_near(
        frame.prepared.camera_history.present_timing[0],
        0.016f,
        "constants frame present delta");
    require_near(
        frame.prepared.camera_history.present_timing[2],
        1.0f,
        "constants frame render-camera flag");
    require_near(
        frame.prepared.camera_history.present_timing[3],
        1.0f,
        "constants frame present-timing flag");
}

void test_world_rt_frame_constants_pre_acquire_defers_temporal_commit() {
    renderer::frame::WorldRtTemporalFrameState temporal{};
    const renderer::frame::WorldRtTemporalHistoryKey history_key =
        renderer::frame::make_world_rt_temporal_history_key(0, 0, 1280, 720);
    temporal.history_valid = true;
    temporal.history_key = history_key;

    renderer::frame::WorldRtFrameConstantsFrameInput input{};
    input.temporal = &temporal;
    input.history_key = history_key;
    input.current_camera.render_frame_camera_available = true;
    input.current_camera.camera_source = "render-frame-minecraft";
    input.current_camera.position[0] = 4.0f;
    input.current_camera.position[1] = 65.0f;
    input.current_camera.position[2] = -3.0f;
    input.current_camera.axes = looking(45.0f, -10.0f);
    input.current_camera.fov_degrees = 70.0f;
    input.current_camera.aspect_ratio = 16.0f / 9.0f;
    input.previous_camera = renderer::frame::build_world_rt_current_camera_config(input.current_camera);
    input.previous_camera.position[0] = 3.0f;
    input.width = 1280;
    input.height = 720;
    input.present_delta_seconds = 0.016;
    input.frame_index = 1;
    input.current_camera_frame_id = 20;
    input.previous_camera_frame_id = 19;
    input.texture_ticks = 4;
    input.previous_camera_available = true;
    input.present_timing_available = true;

    const renderer::frame::WorldRtPreparedFrameConstantsFrame prepared =
        renderer::frame::prepare_world_rt_frame_constants_pre_acquire(
            input,
            5,
            64,
            history_key);

    require(prepared.ready, "pre-acquire constants are ready for valid selection");
    require(!temporal.jitter_history_available, "pre-acquire constants do not advance live jitter");
    require(prepared.temporal_after.jitter_history_available, "pre-acquire artifact carries jitter state");
    require_equal(prepared.frame.prepared.push.info[3], 4, "pre-acquire constants keep texture ticks");
    require(
        renderer::frame::world_rt_prepared_frame_constants_match(
            prepared,
            5,
            64,
            1280,
            720,
            history_key,
            4),
        "pre-acquire constants match the same selection shape");
    require(
        !renderer::frame::world_rt_prepared_frame_constants_match(
            prepared,
            6,
            64,
            1280,
            720,
            history_key,
            4),
        "pre-acquire constants reject a stale selection revision");
}

void test_world_rt_frame_constants_take_the_axes_of_the_view_matrix() {
    // World to view, columns first: a camera along +z, its view rolled 90 degrees
    // about that axis, so its right is the world's -y and its up the world's -x.
    const float view[16] = {
        0.0f, -1.0f, 0.0f, 0.0f,
        -1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, -1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f};
    renderer::frame::WorldRtCurrentCameraInput camera_input{};
    camera_input.render_frame_camera_available = true;
    camera_input.camera_source = "render-frame-minecraft";
    camera_input.position[0] = 1.0f;
    camera_input.position[1] = 2.0f;
    camera_input.position[2] = 3.0f;
    camera_input.axes = renderer::scene::camera_axes_from_view(view);
    camera_input.fov_degrees = 70.0f;
    camera_input.aspect_ratio = 16.0f / 9.0f;

    renderer::frame::WorldRtFrameConstantsInput input{};
    input.camera_lights.flashlight = true;
    input.current_camera = renderer::frame::build_world_rt_current_camera_config(camera_input);
    input.previous_camera = input.current_camera;
    input.width = 1280;
    input.height = 720;

    const renderer::frame::WorldRtPreparedFrameConstants rolled =
        renderer::frame::build_world_rt_prepared_frame_constants(input);
    require_near(rolled.push.camera_right[0], 0.0f, "rolled right x");
    require_near(rolled.push.camera_right[1], -1.0f, "rolled right y");
    require_near(rolled.push.camera_right[2], 0.0f, "rolled right z");
    require_near(rolled.push.camera_up[0], -1.0f, "rolled up x");
    require_near(rolled.push.camera_up[1], 0.0f, "rolled up y");
    require_near(rolled.push.camera_up[2], 0.0f, "rolled up z");
    require_near(rolled.push.camera_forward[0], 0.0f, "rolled forward x");
    require_near(rolled.push.camera_forward[1], 0.0f, "rolled forward y");
    require_near(rolled.push.camera_forward[2], 1.0f, "rolled forward z");
    // The flashlight's mount, 0.15 m below the view's centre, rolls with it.
    require_near(rolled.camera_history.flashlight_position[0], 1.15f, "rolled light mount in metres");
    // A miner's lamp: 0.16 m up the view (the world's -x) and 0.06 m ahead,
    // aimed at the view 4.5 m ahead.
    input.camera_lights.flashlight_hat = true;
    const renderer::frame::WorldRtPreparedFrameConstants hat =
        renderer::frame::build_world_rt_prepared_frame_constants(input);
    require_near(hat.camera_history.flashlight_position[0], 0.84f, "miner's lamp above the eyes");
    require_near(hat.camera_history.flashlight_position[2], 3.06f, "miner's lamp ahead of the eyes");
    // 4.44 m on along the beam from the lamp, it is back on the view's line (x = 1).
    require_near(hat.camera_history.flashlight_position[0] + 4.44f * hat.camera_history.flashlight_direction[0]
            / hat.camera_history.flashlight_direction[2], 1.0f, "miner's lamp meets the view 4.5 m ahead");
}

void test_world_rt_frame_graph_frame_builds_record_transaction() {
    renderer::frame::WorldRtFrameResourcePool frame_resource_pool{};
    renderer::frame::WorldRtFrameResourcePoolAcquireResult frame_resource_checkout =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            frame_resource_pool,
            renderer::frame::WorldRtFrameResourceShape{640, 360, 256},
            0,
            1);
    frame_resource_checkout.lease.resources() =
        make_fake_frame_resources(640, 360, 256);
    const renderer::frame::WorldRtFrameResources& resources =
        frame_resource_checkout.lease.resources();

    renderer::frame::WorldRtPipelineFrameResult pipeline_frame{};
    pipeline_frame.pipeline = fake_handle<VkPipeline>(301);
    pipeline_frame.pipeline_layout = fake_handle<VkPipelineLayout>(302);
    pipeline_frame.sbt_callable.deviceAddress = 404;

    std::uint32_t push_constants[4] = {1, 2, 3, 4};
    renderer::frame::WorldRtFrameGraphFrameInput input{};
    input.command_buffer = fake_handle<VkCommandBuffer>(501);
    input.command_buffer_already_begun = true;
    input.pipeline_frame = &pipeline_frame;
    input.descriptor_set = fake_handle<VkDescriptorSet>(502);
    input.cmd_trace_rays = fake_cmd_trace_rays;
    input.resources = &resources;
    input.push_constants = push_constants;
    input.push_constants_size = sizeof(push_constants);
    input.push_constant_stages =
        VK_SHADER_STAGE_RAYGEN_BIT_KHR
        | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR
        | VK_SHADER_STAGE_ANY_HIT_BIT_KHR;

    const renderer::frame::WorldRtFrameGraphRecordInfo record =
        renderer::frame::build_world_rt_frame_graph_frame_record_info(input);

    require(record.command_buffer == input.command_buffer, "frame graph transaction command buffer");
    require(record.command_buffer_already_begun, "frame graph transaction begun flag");
    require(record.pipeline == pipeline_frame.pipeline, "frame graph transaction pipeline");
    require(
        record.pipeline_layout == pipeline_frame.pipeline_layout,
        "frame graph transaction pipeline layout");
    require(record.descriptor_set == input.descriptor_set, "frame graph transaction descriptor");
    require(record.cmd_trace_rays == input.cmd_trace_rays, "frame graph transaction trace function");
    require_equal_u64(
        record.shader_table.callable.deviceAddress,
        pipeline_frame.sbt_callable.deviceAddress,
        "frame graph transaction callable SBT");
    require(record.radiance.image == resources.radiance.image, "frame graph transaction radiance");
    require(
        record.motion_vector.image == resources.motion_vector.image,
        "frame graph transaction motion vectors");
    require(record.push_constants == push_constants, "frame graph transaction push constants");
    require_equal(
        static_cast<int>(record.push_constants_size),
        static_cast<int>(sizeof(push_constants)),
        "frame graph transaction push size");
    require(
        record.push_constant_stages == input.push_constant_stages,
        "frame graph transaction push stages");
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        frame_resource_checkout.lease);
}

bool within(const double actual, const double expected, const double relative) {
    return std::abs(actual - expected) <= relative * std::abs(expected);
}

// The sky's physics (frame/world_rt_sky.cpp) against its sources.
void test_world_rt_sky_matches_its_sources() {
    // WeatherAttributes: dry leaves the sky; rain blends it BlendToGray(0.6, 0.75),
    // colour 1 - 0.75, grey 0.75 * 0.6; thunder BlendToGray(0.24, 0.94), and a
    // half-rain's half thunder is all thunder's (rain less thunder is none).
    const auto rain_sky = [](const float rain, const float thunder, const float colour, const float grey,
        const float bodies, const float stars) {
        const renderer::frame::WorldRtRainSky sky = renderer::frame::world_rt_rain_sky(rain, thunder);
        return within(sky.colour, colour, 1.0e-6) && within(sky.grey, grey, 1.0e-6)
            && within(sky.bodies, bodies, 1.0e-6) && within(sky.stars, stars, 1.0e-6);
    };
    require(rain_sky(0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f), "a dry sky stays itself");
    require(rain_sky(1.0f, 0.0f, 0.25f, 0.45f, 0.0f, 0.0f), "rain blends the sky to grey and hides the discs");
    require(rain_sky(1.0f, 1.0f, 0.06f, 0.2256f, 0.0f, 0.0f), "thunder blends it further");
    require(rain_sky(0.5f, 0.5f, 0.53f, 0.1128f, 0.5f, 0.5f), "half a storm is half thunder's blend");
    // Krisciunas and Schaefer 1991, eq. 20, in foot-candles of 10.7639 lx:
    // 10^(-0.4 * 3.84) times 1.35, the opposition effect, at full moon,
    // 10^(-0.4 * 12.71904) at phase angle 180.
    require(
        within(renderer::frame::world_rt_moon_illuminance(0.0), 0.422964, 1.0e-5)
            && within(renderer::frame::world_rt_moon_illuminance(180.0), 8.79739e-5, 1.0e-5),
        "the moon's illuminance follows Krisciunas and Schaefer");
    // ITU-R BT.709: rgb (1, 1, 1) is D65 white.
    const std::array<double, 3> white = renderer::material::rec709_from_xyz(
        0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290);
    require(
        within(white[0], 1.0, 1.0e-9) && within(white[1], 1.0, 1.0e-9) && within(white[2], 1.0, 1.0e-9),
        "D65 white is Rec.709 white");
    // Darula, Kittler and Gueymard 2005, "Reference luminous solar constant
    // and solar luminance for illuminance calculations", Solar Energy 79(5):
    // 559-565: Gueymard's spectrum through the CIE's tabulated V(lambda)
    // gives 133,334 lx above the atmosphere. Through the observer's fit
    // (Wyman, Sloan and Shirley 2013) over 360-760 nm it lands within 0.2%.
    const std::array<double, 3> sun = renderer::frame::world_rt_sun_xyz_above_atmosphere();
    require(
        within(sun[1], 133334.0, 0.002),
        "the sun above the atmosphere is as bright as the luminous solar constant");
    // Meeus 1998, "Astronomical Algorithms", example 25.a: the sun on 1992
    // October 13.0 TD.
    const renderer::sky::SolarCoordinates october = renderer::sky::solar_coordinates(2448908.5);
    require(
        std::abs(october.right_ascension - 198.38083) < 1.0e-4 && std::abs(october.declination + 7.78507) < 1.0e-4,
        "the sun's place follows Meeus's example 25.a");
    // Minecraft 26.4-snapshot-2's sun sets at tick 12781.87 (its ease puts
    // it 90 degrees from noon). There the real sun's upper limb meets the
    // horizon (Meeus, ch. 15): the refracted centre stands one solar radius,
    // asin(6.957e8 m / 1 au) = 15.99', below it. Minecraft's moon_angle puts
    // every phase's moon opposite the sun; the waxing crescent (phase 5) is
    // lit from the west, where the sun has set.
    const renderer::sky::CelestialDirections sunset = renderer::sky::celestial_directions(12781.87, 0);
    const renderer::sky::CelestialDirections crescent = renderer::sky::celestial_directions(12781.87, 5);
    const double sunset_limb =
        std::asin(renderer::sky::apparent_direction(sunset.sun)[1]) + std::asin(6.957e8 / 1.495978707e11);
    require(
        std::abs(sunset_limb * 180.0 / std::numbers::pi) < 0.001
            && sunset.sun[0] * sunset.moon[0] + sunset.sun[1] * sunset.moon[1] + sunset.sun[2] * sunset.moon[2]
                < -1.0 + 1.0e-9
            && crescent.sun[0] * crescent.moon[0] + crescent.sun[1] * crescent.moon[1]
                    + crescent.sun[2] * crescent.moon[2] < -1.0 + 1.0e-9
            && crescent.moon_lit_by[0] < crescent.moon[0],
        "the sun's upper limb sets at Minecraft's sunset, every phase's moon opposite it");
    // Refraction lifts a body 34' below the horizon onto it (Meeus, ch. 15
    // and 16).
    const double below = -34.0 / 60.0 * std::numbers::pi / 180.0;
    const std::array<double, 3> lifted = renderer::sky::apparent_direction({std::cos(below), std::sin(below), 0.0});
    require(
        std::abs(std::asin(lifted[1]) * 180.0 / std::numbers::pi) < 0.01,
        "refraction lifts a body 34' below the horizon onto it");
    // Below a solid volumetric storm deck (vanilla_weather false), Prague sky
    // dims and cools to match the cloud base while direct sun_illuminance stays
    // full for cloud tops and Bohren transmission; above the deck (storm_deck 0)
    // clear blue sky is restored.
    renderer::sky::PragueSky layout{};
    layout.elevations = {-4.2, 0.0, 30.0, 90.0};
    layout.visibilities = {20.0, 59.4, 131.8};
    layout.transmittance_visibilities = {20.0, 59.4, 131.8};
    layout.transmittance_distances = 16u;
    renderer::frame::WorldRtSkyModel model{};
    model.address = 0x1000u;
    model.tables_address = 0x2000u;
    model.layout = &layout;
    renderer::frame::WorldRtSkyInput storm_in{};
    storm_in.overworld = true;
    storm_in.day_time_available = true;
    storm_in.day_time = 6000.0;
    storm_in.storm_deck = 0.97f;
    storm_in.storm_thunder = 1.0f;
    renderer::frame::WorldRtSkySettings sky_settings{};
    sky_settings.vanilla_weather = false;
    renderer::frame::WorldRtSkyOmissions omissions{};
    const renderer::frame::WorldRtSkyGpuData storm_sky =
        renderer::frame::build_world_rt_sky(storm_in, sky_settings, model, omissions);
    require(
        storm_sky.prague_view[1] < 0.05f && storm_sky.prague_view[2] > 0.05f
            && storm_sky.prague_view[2] < 0.12f && storm_sky.prague_view[3] <= 0.01f
            && within(storm_sky.sun_illuminance[0], 1.0f, 1.0e-5f),
        "storm sky dims Prague horizon below the deck while keeping sun illuminance");
    storm_in.storm_deck = 0.0f;
    storm_in.storm_thunder = 0.0f;
    const renderer::frame::WorldRtSkyGpuData clear_above =
        renderer::frame::build_world_rt_sky(storm_in, sky_settings, model, omissions);
    require(
        within(clear_above.prague_view[1], 1.0f, 1.0e-5f) && clear_above.prague_view[2] == 0.0f
            && within(clear_above.prague_view[3], 1.0f, 1.0e-5f),
        "above the storm deck clear Prague sky is restored");
}

// The black-body emitters (material/black_body_emitters.cpp) against their
// sources.
void test_black_body_emitters_match_their_sources() {
    // CIE 15:2004, table T.3: illuminant A, a Planckian radiator at 2856 K, is
    // at x 0.44757, y 0.40745. Back through the RGB to XYZ matrix of IEC
    // 61966-2-1, the black body's Rec.709 lands there to within the observer
    // fits' (Wyman, Sloan and Shirley 2013) 0.002.
    const std::array<double, 3> a = renderer::material::black_body_rec709(2856.0);
    const double x = 0.4124 * a[0] + 0.3576 * a[1] + 0.1805 * a[2];
    const double y = 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
    const double z = 0.0193 * a[0] + 0.1192 * a[1] + 0.9505 * a[2];
    require(
        std::abs(x / (x + y + z) - 0.44757) < 0.002 && std::abs(y / (x + y + z) - 0.40745) < 0.002,
        "a 2856 K black body is CIE illuminant A");
    // 1423 K lies outside Rec.709: mixed with white until its blue is 0, it
    // keeps its unit luminance.
    const std::array<double, 3> flame = renderer::material::black_body_rec709(1423.0);
    require(
        std::abs(std::min({flame[0], flame[1], flame[2]})) < 1.0e-12
            && within(0.2126 * flame[0] + 0.7152 * flame[1] + 0.0722 * flame[2], 1.0, 1.0e-3),
        "a black body outside Rec.709 enters it at its own luminance");
}

// Regression: a front can change optical depth on each frame without a
// camera cut. A preset jump or a new world cannot reuse that history.
void test_front_history() {
    using namespace renderer::frame;
    WorldRtClouds cache{};
    WorldRtCloudInput input{};
    input.overworld = true;
    input.weather.sheets[2].base = 600.0f;
    input.weather.sheets[2].coverage = 0.5f;
    input.weather.sheets[2].thickness = 3000.0f;
    const float up[3]{0.0f, 1.0f, 0.0f};
    const auto plan = [&](std::uint64_t epoch) {
        return plan_world_rt_cloud_shadow(cache, true, build_world_rt_clouds(input), up, epoch, 0.0f, true);
    };
    require(plan(1).reset_view, "no previous cloud frame");
    commit_world_rt_clouds(cache);
    input.weather.sheets[2].coverage += 0.002f;
    const auto gentle = plan(1);
    require(!gentle.reset_view && !gentle.cumulus, "smooth deck keeps view history without a cumulus field");
    commit_world_rt_clouds(cache);
    input.weather.sheets[2].coverage = 0.0f;
    input.weather.cumulus[1].coverage = 0.6f;
    const auto change = plan(1);
    require(change.reset_view && change.cumulus && change.map == 1 && change.environment == 1,
        "a new cloud field needs fresh view, light and density");
    abort_world_rt_clouds(cache);
    require(plan(1).reset_view, "an abandoned frame does not bless new clouds");
    commit_world_rt_clouds(cache);
    require(plan(2).reset_view, "changing the world invalidates the view");
}

void test_world_rt_clouds_multitier_and_jet_wrap() {
    renderer::frame::WorldRtCloudInput input{};
    input.overworld = true;
    input.visibility_km = 59.4;
    input.weather.cumulus[1].base = 1200.0f;
    input.weather.cumulus[1].depth = 8200.0f;
    input.weather.cumulus[1].coverage = 0.34f;
    input.weather.cumulus[1].anvil = 0.95f;
    input.weather.sheets[1].base = 4000.0f;
    input.weather.sheets[1].thickness = 580.0f;
    input.weather.sheets[1].coverage = 0.48f;
    input.weather.sheets[1].cell = 380.0f;
    input.weather.sheets[1].style = 0.0f;
    input.weather.sheets[2].base = 650.0f;
    input.weather.sheets[2].thickness = 9000.0f;
    input.weather.sheets[2].coverage = 0.97f;
    input.weather.sheets[2].style = 0.85f;
    input.weather.cirrus = 0.62f;
    input.weather.high[0] = 0.75f;
    input.weather.high[1] = 0.25f;
    input.weather.high[2] = 0.35f;
    input.weather.front_strength = 0.50f;
    input.weather.heading = 0.4f;
    input.air[0] = 359990.0;
    input.air[1] = -120000.0;
    const renderer::frame::WorldRtCloudGpuData gpu = renderer::frame::build_world_rt_clouds(input);
    require(within(gpu.cumulus[1][3], 0.95f, 1.0e-5f), "cumulus anvil packs into cumulus.w");
    require(within(gpu.sheet_style[2], 0.85f, 1.0e-5f) && within(gpu.sheet_style[3], 0.50f, 1.0e-5f),
        "sheet_style packs storminess and front_strength");
    require(within(gpu.high[0], 0.75f, 1.0e-5f) && within(gpu.high[1], 0.25f, 1.0e-5f)
            && within(gpu.high[2], 0.35f, 1.0e-5f) && within(gpu.high[3], 0.97f, 1.0e-5f),
        "high packs cirrus/cirrostratus/cirrocumulus shares and lower cover");
    require(within(gpu.jet[0] * gpu.jet[0] + gpu.jet[1] * gpu.jet[1], 1.0f, 1.0e-5f),
        "jet direction is unit-length");
    require(gpu.jet[2] >= 0.0f && gpu.jet[2] < static_cast<float>(renderer::frame::kWorldRtCloudDriftWrap)
            && gpu.jet[3] >= 0.0f && gpu.jet[3] < static_cast<float>(renderer::frame::kWorldRtCloudDriftWrap),
        "jet drift wraps cleanly into [0, kWorldRtCloudDriftWrap)");
    require(gpu.air[2] <= 650.0f - 180.0f + 1.0e-3f && gpu.air[3] >= 9650.0f - 1.0e-3f,
        "vertical span encloses scud/virga drop below storm base and cumulonimbus top");
}

}  // namespace

int main() {
    try {
        test_world_rt_descriptor_cache_tracks_binding_identity();
        test_world_rt_descriptor_prewarmed_acquire_contract();
        test_world_rt_frame_resource_reuse_waits_for_retire_timeline();
        test_world_rt_frame_resource_pool_keeps_in_flight_slots();
        test_world_rt_frame_resource_pool_reserves_prewarm_slots();
        test_world_rt_frame_resource_pool_prewarm_replaces_retired_wrong_shape();
        test_world_rt_frame_resource_pool_replaces_only_retired_wrong_shape();
        test_world_rt_frame_resource_pool_releases_failed_checkout();
        test_world_rt_frame_resource_lease_is_move_only_pool_bound_and_overflow_safe();
        test_world_rt_frame_resource_pool_owns_slot_descriptor_caches();
        test_world_rt_frame_resource_pool_releases_adopted_unsubmitted_failure();
        test_world_rt_frame_resource_pool_owns_record_failure_cleanup_transaction();
        test_world_rt_descriptor_frame_maps_lease_owned_physical_bindings();
        test_world_rt_descriptor_frame_resolver_reuses_cached_descriptor_frame();
        test_world_rt_descriptor_frame_rewrites_same_handle_after_tlas_identity_change();
        test_texture_mip_bias();
        test_world_rt_frame_constants_prepare_camera_push_and_history();
        test_world_rt_temporal_frame_state_updates_resets_and_applies();
        test_world_rt_sky_matches_its_sources();
        test_black_body_emitters_match_their_sources();
        test_front_history();
        test_world_rt_clouds_multitier_and_jet_wrap();
        test_world_rt_temporal_history_key_invalidates_stale_history();
        test_world_rt_frame_constants_frame_prepares_temporal_camera_history();
        test_world_rt_frame_constants_pre_acquire_defers_temporal_commit();
        test_world_rt_frame_constants_take_the_axes_of_the_view_matrix();
        test_world_rt_frame_graph_frame_builds_record_transaction();
        std::cout << "world_rt_frame_contract_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "world_rt_frame_contract_tests failed: " << error.what() << "\n";
        return 1;
    }
}
