#include "world_rt_particles.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "../device/gpu_allocator.h"
#include "../scene/gpu_hit_data.h"
#include "../scene/terrain_section_limits.h"
#include "../scene/world_rt_material_layout.h"
#include "../seam/packet_bytes.h"
#include "../seam/packet_validation.h"
#include "../seam/particle_frame_packet.h"
#include "world_rt_frame_textures.h"
#include "world_rt_quad_blas.h"

namespace renderer::frame {
namespace {

// Vanilla's particle shaders discard a texel whose alpha, times the
// vertex's, is below 0.1.
constexpr std::uint32_t kParticleAlphaCutoff = 26;

struct Inbox {
    alignas(16) std::uint8_t packets[2][R2_PARTICLE_FRAME_MAX_BYTES];
    std::size_t bytes[2]{};
    int back = 0;
    bool back_ready = false;
};

struct Plan {
    WorldRtParticleFrame frame{};
    const std::uint8_t* payload = nullptr;
    seam::ParticleFrameRegions regions{};
    std::int32_t origin[3]{};
    std::uint32_t material_count = 0;
    std::uint32_t quad_total = 0;
    std::array<bool, R2_PARTICLE_FRAME_MAX_MATERIALS> material_traced{};
    std::array<bool, R2_PARTICLE_FRAME_MAX_MATERIALS> material_sheet{};
};

// The sheets' own TLAS (prepare_world_rt_particle_sheets_tlas): its one
// instance, host-visible, its storage and scratch, made once.
struct SheetsTlas {
    device::BufferResource instance{};
    device::BufferResource storage{};
    device::BufferResource scratch{};
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
};

// One frame-submit slot's two BLASes, the sheets its frame traces and their
// instance in the frame's TLAS, and the sheets' own TLAS.
struct Slot {
    WorldRtQuadBlas solid;
    WorldRtQuadBlas sheets;
    std::uint32_t sheet_count = 0;
    VkAccelerationStructureInstanceKHR sheet_instance{};
    SheetsTlas sheets_tlas;
};

struct State {
    Inbox inbox;
    WorldRtFrameTextures textures{WorldRtFrameTextureConfig{
        R2_PARTICLE_TEXTURE_CAPACITY, 2u * 1024u * 1024u, L"r2-particle-textures", true}};
    std::array<WorldRtFrameTextureEntry, R2_PARTICLE_FRAME_MAX_NEW_TEXTURES> registrations{};
    std::atomic<std::uint64_t> packets_accepted{0};
    std::atomic<std::uint64_t> packets_rejected{0};
    // Below: the frame thread's, under the renderer's lock.
    std::vector<Slot> slots;
    Plan plan;
    std::array<scene::GpuPackedMaterial, R2_PARTICLE_FRAME_MAX_MATERIALS> packed{};
    diag::ParticleCounters counters{};
};

State& state() {
    static State instance;
    return instance;
}

std::int32_t admit(
    State& state,
    const void* const packet,
    const std::size_t used_bytes,
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation) noexcept {
    if (packet == nullptr || used_bytes < sizeof(R2PacketHeader)) {
        return R2_REJECT_BAD_PACKET_SIZE;
    }
    if (used_bytes > R2_PARTICLE_FRAME_MAX_BYTES) {
        return R2_REJECT_PACKET_TOO_LARGE;
    }
    const seam::PacketValidationResult validation =
        seam::validate_packet(packet, used_bytes, world_generation, resource_generation);
    if (!validation.ok) {
        return validation.reason;
    }
    if (validation.packet_type != R2_PKT_PARTICLE_FRAME) {
        return R2_REJECT_SCHEMA_MISMATCH;
    }
    const auto* const raw = static_cast<const std::uint8_t*>(packet);
    const R2PacketHeader header = seam::packet_copy_from<R2PacketHeader>(raw);
    const std::uint8_t* const payload = raw + header.headerBytes;
    const R2ParticleFrame frame = seam::packet_copy_from<R2ParticleFrame>(payload);
    const seam::ParticleFrameRegions regions = seam::particle_frame_regions(frame);
    for (std::uint32_t i = 0; i < frame.textureCount; ++i) {
        const R2ParticleTexture texture = seam::packet_copy_from<R2ParticleTexture>(
            payload + regions.textures + i * sizeof(R2ParticleTexture));
        state.registrations[i] = WorldRtFrameTextureEntry{
            texture.index,
            reinterpret_cast<const char*>(payload + regions.texture_ids + texture.id.offset),
            texture.id.length,
            texture.frameColumns,
            texture.frameRows};
    }
    if (!state.textures.register_textures(
            header.resourceGeneration, std::span(state.registrations.data(), frame.textureCount))) {
        return R2_REJECT_UNKNOWN_RESOURCE_GENERATION;
    }
    std::memcpy(state.inbox.packets[state.inbox.back], packet, used_bytes);
    state.inbox.bytes[state.inbox.back] = used_bytes;
    state.inbox.back_ready = true;
    return R2_REJECT_NONE;
}

// A sheet: what blends, and what glows but is no block's matter (a flame,
// a spark); a glowing block's debris stays a solid shard.
bool sheet_material(const R2ParticleMaterial& material) noexcept {
    return (material.flags & R2_PARTICLE_MATERIAL_TRANSLUCENT) != 0
        || (material.emissionLevel > 0.0f && (material.flags & R2_PARTICLE_MATERIAL_BLOCK) == 0);
}

// A particle quad as the hit shaders read it: a cutout at vanilla's alpha
// test, its vertex colour (sRGB, as MaterialTint and materialTint decode it)
// the tint and its alpha in `color`, its light level a fixed-point 8.8 value
// scaled so the luminance follows the particle's own brightness
// (emitterLuminance goes as the level squared), and, where its texture's
// specular map marks glowing texels, those alone glowing (GOAL.md G6, as an
// emitting block's). Non-block billboards take kWorldRtFlagParticleThin so
// light from behind scatters through them instead of turning backlit specks
// black when the camera looks up.
scene::GpuPackedMaterial pack_quad(
    const R2ParticleMaterial& material,
    const R2ParticleQuad& quad,
    const std::int32_t normal_map_index,
    const std::int32_t specular_map_index,
    const bool specular_emits) noexcept {
    const float level = material.emissionLevel * std::sqrt(std::clamp(quad.emissionScale, 0.0f, 1.0f));
    const bool emits = level > 0.0f;
    const bool thin_billboard = (material.flags & R2_PARTICLE_MATERIAL_BLOCK) == 0;
    scene::GpuPackedMaterial packed{};
    packed.color = quad.color;
    packed.sprite_index = static_cast<std::int32_t>(material.texture);
    packed.tint_color = quad.color & 0xFFFFFFu;
    packed.light_emission = static_cast<std::int32_t>(std::lround(level * 256.0f));
    packed.emitter_group = static_cast<std::int32_t>(
        (material.flags & R2_PARTICLE_MATERIAL_BLACK_BODY_MASK) >> R2_PARTICLE_MATERIAL_BLACK_BODY_SHIFT);
    packed.flags_layer_alpha =
        static_cast<std::uint32_t>(
            scene::kWorldRtFlagTextureSampled | scene::kWorldRtFlagCutout
            | (emits && specular_emits ? scene::kWorldRtFlagEmissionMasked : 0)
            | (thin_billboard ? scene::kWorldRtFlagParticleThin : 0))
        | (static_cast<std::uint32_t>(scene::kWorldRtLayerCutout) << 16)
        | (kParticleAlphaCutoff << 24);
    packed.face_direction_tint = 0xFFFFu << 16;
    packed.normal_map_index = normal_map_index;
    packed.specular_map_index = specular_map_index;
    return packed;
}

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

// The sheets' TLAS over its one instance, as the frame's TLAS is built
// (world_rt_tlas.cpp).
void describe_sheets_tlas(
    VkAccelerationStructureGeometryKHR& geometry,
    VkAccelerationStructureBuildGeometryInfoKHR& info,
    const VkDeviceAddress instance) {
    geometry = {};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    geometry.geometry.instances.data.deviceAddress = instance;
    info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geometry;
}

void destroy_sheets_tlas(const WorldRtTlasDevice& device, SheetsTlas& tlas) {
    device::GpuRuntimeContext runtime = device.runtime;
    if (tlas.handle != VK_NULL_HANDLE && runtime.device != VK_NULL_HANDLE
        && device.destroy_acceleration_structure != nullptr) {
        device.destroy_acceleration_structure(runtime.device, tlas.handle, nullptr);
    }
    device::destroy_buffer(runtime, tlas.storage);
    device::destroy_buffer(runtime, tlas.scratch);
    device::destroy_buffer(runtime, tlas.instance);
    tlas = {};
}

// Throws as create_buffer does.
void create_sheets_tlas(const WorldRtTlasDevice& device, SheetsTlas& tlas) {
    device::GpuRuntimeContext runtime = device.runtime;
    tlas.instance = device::create_buffer(
        runtime,
        sizeof(VkAccelerationStructureInstanceKHR),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        device::GpuMemoryPool::general,
        16);
    if (tlas.instance.mapped == nullptr) {
        throw std::runtime_error("world-rt-sheets-tlas-instance-not-mapped");
    }
    VkAccelerationStructureGeometryKHR geometry{};
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    describe_sheets_tlas(geometry, info, device::buffer_address(runtime, tlas.instance));
    const std::uint32_t instances = 1;
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    device.get_build_sizes(runtime.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &instances, &sizes);
    if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
        throw std::runtime_error("world-rt-sheets-tlas-build-sizes-empty");
    }
    tlas.storage = device::create_buffer(
        runtime,
        sizes.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        device::GpuMemoryPool::general,
        256);
    tlas.scratch = device::create_buffer(
        runtime,
        device::acceleration_structure_scratch_allocation_size(sizes.buildScratchSize, device.scratch_alignment),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        device::GpuMemoryPool::build_scratch);
    VkAccelerationStructureCreateInfoKHR create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    create_info.buffer = tlas.storage.buffer;
    create_info.size = sizes.accelerationStructureSize;
    create_info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    check(device.create_acceleration_structure(runtime.device, &create_info, nullptr, &tlas.handle),
        "vkCreateAccelerationStructureKHR sheets TLAS");
}

void include_bounds(WorldRtFrameBounds& bounds, bool& any, const float x, const float y, const float z) noexcept {
    if (!any) {
        bounds = WorldRtFrameBounds{x, y, z, x, y, z};
        any = true;
        return;
    }
    bounds.min_x = std::min(bounds.min_x, x);
    bounds.min_y = std::min(bounds.min_y, y);
    bounds.min_z = std::min(bounds.min_z, z);
    bounds.max_x = std::max(bounds.max_x, x);
    bounds.max_y = std::max(bounds.max_y, y);
    bounds.max_z = std::max(bounds.max_z, z);
}

}  // namespace

std::int32_t submit_world_rt_particle_frame(
    const void* const packet,
    const std::size_t used_bytes,
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation) noexcept {
    State& s = state();
    const std::int32_t reason = admit(s, packet, used_bytes, world_generation, resource_generation);
    (reason == R2_REJECT_NONE ? s.packets_accepted : s.packets_rejected)
        .fetch_add(1, std::memory_order_relaxed);
    return reason;
}

void set_world_rt_particle_resources(
    std::shared_ptr<const asset::ResourcePackStack> stack,
    const std::uint64_t resource_generation) noexcept {
    state().textures.set_resources(std::move(stack), resource_generation);
}

void configure_world_rt_particle_slots(const WorldRtTlasDevice& device, const std::size_t slot_count) {
    State& s = state();
    for (Slot& slot : s.slots) {
        destroy_world_rt_quad_blas(device, slot.solid);
        destroy_world_rt_quad_blas(device, slot.sheets);
        destroy_sheets_tlas(device, slot.sheets_tlas);
    }
    s.slots.clear();
    s.slots.resize(slot_count);
    s.textures.configure(device.runtime, slot_count);
    for (Slot& slot : s.slots) {
        try {
            create_world_rt_quad_blas(
                device, slot.solid, kWorldRtParticleKindCapacity, sizeof(WorldRtParticleQuadGpuData));
            create_world_rt_quad_blas(
                device, slot.sheets, kWorldRtParticleKindCapacity, sizeof(WorldRtParticleQuadGpuData));
            create_sheets_tlas(device, slot.sheets_tlas);
        } catch (const device::VulkanDeviceLostError&) {
            throw;
        } catch (...) {
            // An incomplete slot stays omitted until the renderer is
            // recreated. Allocation is never retried by a frame.
            destroy_world_rt_quad_blas(device, slot.solid);
            destroy_world_rt_quad_blas(device, slot.sheets);
            destroy_sheets_tlas(device, slot.sheets_tlas);
        }
    }
}

const WorldRtParticleFrame& prepare_world_rt_particles(
    const std::uint64_t camera_frame_id,
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation) noexcept {
    State& s = state();
    Plan& plan = s.plan;
    plan.frame = {};
    plan.payload = nullptr;
    plan.material_count = 0;
    plan.quad_total = 0;
    s.textures.plan_uploads();
    if (s.inbox.back_ready) {
        s.inbox.back ^= 1;
        s.inbox.back_ready = false;
    }
    const int front = s.inbox.back ^ 1;
    const std::uint8_t* const raw = s.inbox.packets[front];
    const R2PacketHeader header = seam::packet_copy_from<R2PacketHeader>(raw);
    if (s.inbox.bytes[front] == 0
        || header.frameId != camera_frame_id
        || header.worldGeneration != world_generation
        || header.resourceGeneration != resource_generation
        || resource_generation != s.textures.generation()) {
        // No packet of this camera, world and resources: no particles.
        ++s.counters.frames_without_packet;
        s.counters.particles = 0;
        s.counters.quads = 0;
        s.counters.sheets = 0;
        s.counters.quads_without_texture = 0;
        s.counters.quads_past_capacity = 0;
        return plan.frame;
    }
    plan.payload = raw + header.headerBytes;
    const R2ParticleFrame frame = seam::packet_copy_from<R2ParticleFrame>(plan.payload);
    plan.regions = seam::particle_frame_regions(frame);
    std::copy(std::begin(frame.origin), std::end(frame.origin), plan.origin);
    plan.material_count = frame.materialCount;
    plan.quad_total = frame.quadCount;
    std::copy(std::begin(frame.omitted), std::end(frame.omitted), s.counters.omitted);
    for (std::uint32_t material = 0; material < frame.materialCount; ++material) {
        const R2ParticleMaterial entry = seam::packet_copy_from<R2ParticleMaterial>(
            plan.payload + plan.regions.materials + material * sizeof(R2ParticleMaterial));
        plan.material_traced[material] = s.textures.traced(entry.texture);
        plan.material_sheet[material] = sheet_material(entry);
    }
    std::uint32_t solid = 0;
    std::uint32_t sheets = 0;
    std::uint32_t without_texture = 0;
    std::uint32_t past_capacity = 0;
    bool any = false;
    for (std::uint32_t index = 0; index < frame.quadCount; ++index) {
        const R2ParticleQuad quad = seam::packet_copy_from<R2ParticleQuad>(
            plan.payload + plan.regions.quads + index * sizeof(R2ParticleQuad));
        if (!plan.material_traced[quad.material]) {
            ++without_texture;
            continue;
        }
        std::uint32_t& kind = plan.material_sheet[quad.material] ? sheets : solid;
        if (kind == kWorldRtParticleKindCapacity) {
            ++past_capacity;
            continue;
        }
        ++kind;
        for (int corner = 0; corner < 4; ++corner) {
            include_bounds(plan.frame.bounds, any,
                static_cast<float>(plan.origin[0]) + quad.position[corner * 3],
                static_cast<float>(plan.origin[1]) + quad.position[corner * 3 + 1],
                static_cast<float>(plan.origin[2]) + quad.position[corner * 3 + 2]);
        }
    }
    plan.frame.quad_count = solid + sheets;
    plan.frame.sheet_count = sheets;
    plan.frame.particle_count = frame.particleCount;
    s.counters.particles = frame.particleCount;
    s.counters.quads = solid;
    s.counters.sheets = sheets;
    s.counters.quads_without_texture = without_texture;
    s.counters.quads_past_capacity = past_capacity;
    return plan.frame;
}

void record_world_rt_particles(
    const std::uint32_t slot_index,
    const VkCommandBuffer cmd,
    WorldRtFrameInstances& frame,
    WorldRtQuadBlasBuilds& builds) {
    State& s = state();
    if (slot_index >= s.slots.size() || cmd == VK_NULL_HANDLE) {
        return;
    }
    Slot& slot = s.slots[slot_index];
    slot.sheet_count = 0;
    s.textures.record(slot_index, cmd);
    const Plan& plan = s.plan;
    if (plan.frame.quad_count == 0) {
        return;
    }
    const WorldRtFrameTexturePool pool = s.textures.pool();
    if (slot.solid.capacity == 0 || slot.sheets.capacity == 0 || pool.sprite_records == 0) {
        ++s.counters.frames_omitted;
        return;
    }
    const auto material_at = [&](const std::uint32_t material) {
        return seam::packet_copy_from<R2ParticleMaterial>(
            plan.payload + plan.regions.materials + material * sizeof(R2ParticleMaterial));
    };
    constexpr int kCorners[6] = {0, 1, 2, 0, 2, 3};
    std::uint32_t counts[2] = {0, 0};
    WorldRtQuadBlas* const blases[2] = {&slot.solid, &slot.sheets};
    for (std::uint32_t index = 0; index < plan.quad_total; ++index) {
        const R2ParticleQuad quad = seam::packet_copy_from<R2ParticleQuad>(
            plan.payload + plan.regions.quads + index * sizeof(R2ParticleQuad));
        if (!plan.material_traced[quad.material]) {
            continue;
        }
        const int kind = plan.material_sheet[quad.material] ? 1 : 0;
        if (counts[kind] == kWorldRtParticleKindCapacity) {
            continue;
        }
        WorldRtQuadBlas& blas = *blases[kind];
        std::uint8_t* const staging = world_rt_quad_blas_staging(blas);
        const std::uint32_t at = counts[kind]++;
        float* const vertex = reinterpret_cast<float*>(staging) + static_cast<std::size_t>(at) * 18u;
        for (int corner = 0; corner < 6; ++corner) {
            std::memcpy(vertex + corner * 3, quad.position + kCorners[corner] * 3, sizeof(float) * 3);
        }
        const R2ParticleMaterial material = material_at(quad.material);
        reinterpret_cast<scene::GpuPackedMaterial*>(staging + blas.layout.materials)[at] = pack_quad(
            material,
            quad,
            s.textures.normal_map_index(material.texture),
            s.textures.specular_map_index(material.texture),
            s.textures.specular_emits(material.texture));
        std::memcpy(reinterpret_cast<scene::GpuPackedQuadUv*>(staging + blas.layout.uvs)[at].uv,
            quad.uv, sizeof(quad.uv));
        WorldRtParticleQuadGpuData data{};
        for (int axis = 0; axis < 3; ++axis) {
            float centre = 0.0f;
            for (int corner = 0; corner < 4; ++corner) {
                centre += quad.position[corner * 3 + axis];
            }
            data.centre_sky[axis] = static_cast<float>(plan.origin[axis]) + centre * 0.25f;
            data.motion_block[axis] = quad.motion[axis];
        }
        data.centre_sky[3] = static_cast<float>((quad.light >> 20) & 15u);
        data.motion_block[3] = static_cast<float>((quad.light >> 4) & 15u);
        std::memcpy(staging + blas.layout.extras + static_cast<std::size_t>(at) * sizeof(data), &data, sizeof(data));
    }
    // A particle row holds no emitters: emitters_offset is its quads'
    // records instead (shaders/world_rt_particles.glsl).
    const std::uint32_t custom_indices[2] = {scene::kParticleFrameCustomIndex, scene::kParticleSheetCustomIndex};
    const std::uint8_t masks[2] = {kWorldRtSceneMask, kWorldRtSheetMask};
    for (int kind = 0; kind < 2; ++kind) {
        if (counts[kind] == 0) {
            continue;
        }
        WorldRtQuadBlas& blas = *blases[kind];
        add_world_rt_quad_blas_build(builds, blas, counts[kind]);
        scene::GpuSectionHitEntry row = world_rt_quad_blas_row(blas, counts[kind], pool);
        row.emitters_offset = static_cast<std::uint32_t>(blas.layout.extras - blas.layout.materials);
        const VkAccelerationStructureInstanceKHR instance =
            world_rt_quad_blas_instance(blas, plan.origin, custom_indices[kind], masks[kind]);
        frame.add(instance, row);
        if (kind == 1) {
            slot.sheet_instance = instance;
        }
    }
    slot.sheet_count = counts[1];
    ++s.counters.frames_traced;
}

std::uint32_t world_rt_particle_sheets(const std::uint32_t slot) noexcept {
    const State& s = state();
    return slot < s.slots.size() ? s.slots[slot].sheet_count : 0u;
}

VkAccelerationStructureKHR prepare_world_rt_particle_sheets_tlas(
    const WorldRtTlasDevice& device,
    const std::uint32_t slot_index,
    WorldRtTlasBuilds& builds) {
    State& s = state();
    if (slot_index >= s.slots.size() || device.cmd_build_acceleration_structures == nullptr
        || builds.recorded || builds.count >= WorldRtTlasBuilds::kCapacity) {
        return VK_NULL_HANDLE;
    }
    Slot& slot = s.slots[slot_index];
    SheetsTlas& tlas = slot.sheets_tlas;
    if (slot.sheet_count == 0 || tlas.handle == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }
    // The slot is idle (acquire proved it), its instance written in place;
    // the sheets' BLAS build's barrier holds this build until it is done.
    std::memcpy(tlas.instance.mapped, &slot.sheet_instance, sizeof(slot.sheet_instance));
    VkAccelerationStructureGeometryKHR geometry{};
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    describe_sheets_tlas(geometry, info, device::buffer_address(device.runtime, tlas.instance));
    info.dstAccelerationStructure = tlas.handle;
    info.scratchData.deviceAddress = device::aligned_acceleration_structure_scratch_address(
        device::buffer_address(device.runtime, tlas.scratch), device.scratch_alignment);
    add_world_rt_tlas_build(builds, device.cmd_build_acceleration_structures, geometry, info, 1);
    return tlas.handle;
}

void commit_world_rt_particles(const std::uint32_t slot) noexcept {
    state().textures.commit(slot);
}

void abort_world_rt_particles(const std::uint32_t slot) noexcept {
    state().textures.abort(slot);
}

void destroy_world_rt_particles(const WorldRtTlasDevice& device) {
    State& s = state();
    s.textures.destroy(device.runtime);
    for (Slot& slot : s.slots) {
        destroy_world_rt_quad_blas(device, slot.solid);
        destroy_world_rt_quad_blas(device, slot.sheets);
        destroy_sheets_tlas(device, slot.sheets_tlas);
    }
    s.slots.clear();
    s.plan.frame = {};
    s.plan.payload = nullptr;
    s.plan.material_count = 0;
    s.plan.quad_total = 0;
}

diag::ParticleCounters world_rt_particle_counters() noexcept {
    State& s = state();
    diag::ParticleCounters counters = s.counters;
    counters.packets_accepted = s.packets_accepted.load(std::memory_order_relaxed);
    counters.packets_rejected = s.packets_rejected.load(std::memory_order_relaxed);
    const WorldRtFrameTextureCounters textures = s.textures.counters();
    counters.textures_resident = textures.resident;
    counters.textures_failed = textures.failed;
    counters.texture_conflicts = textures.conflicts;
    return counters;
}

}  // namespace renderer::frame
