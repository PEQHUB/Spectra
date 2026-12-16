#include "world_rt_entities.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

#include "../material/black_body_emitters.h"
#include "../scene/gpu_hit_data.h"
#include "../scene/terrain_section_limits.h"
#include "../scene/world_rt_material_layout.h"
#include "../seam/entity_frame_packet.h"
#include "../seam/packet_bytes.h"
#include "../seam/packet_validation.h"
#include "world_rt_frame_textures.h"
#include "world_rt_particles.h"
#include "world_rt_quad_blas.h"

namespace renderer::frame {
namespace {

// A slot's BLAS is made once, for the packet cap; frames copy and build only
// the quads they trace. The camera's hands (R2_ENTITY_RECORD_VIEW_MODEL) are
// a BLAS of their own beside it, which only the camera's rays meet.
constexpr std::uint32_t kQuadCapacity = R2_ENTITY_FRAME_MAX_QUADS;
constexpr std::uint32_t kHandQuadCapacity = 4096;

// The newest packet from Java and the one the frame reads. Fixed storage:
// accepting a packet copies it and allocates nothing. Only the render thread
// touches it (submit_world_rt_entity_frame and beginFrame), so it has no lock.
struct Inbox {
    alignas(16) std::uint8_t packets[2][R2_ENTITY_FRAME_MAX_BYTES];
    std::size_t bytes[2]{};
    // Java writes packets[back]; the frame reads the other one.
    int back = 0;
    bool back_ready = false;
};

// What prepare planned for the frame; record follows it exactly.
struct Plan {
    WorldRtEntityFrame frame{};
    const std::uint8_t* payload = nullptr;
    seam::EntityFrameRegions regions{};
    std::int32_t origin[3]{};
    std::uint64_t world_generation = 0;
    std::uint32_t material_count = 0;
    std::uint32_t entity_total = 0;
    std::uint32_t quad_total = 0;
    std::array<bool, R2_ENTITY_FRAME_MAX_MATERIALS> material_traced{};
};

// The entities of a frame recorded for tracing, which the next frame's move
// from: each one with an id, its quads and position and its quads' corners
// 0-2, less the frame's origin. Fixed storage, for the packet caps.
struct EntityHistory {
    bool valid = false;
    std::uint64_t world_generation = 0;
    std::int32_t origin[3]{};
    std::uint32_t entities = 0;
    // An entity's id, offset to sort unsigned, above its entry; sorted.
    std::array<std::uint64_t, kQuadCapacity> order{};
    std::array<std::uint32_t, kQuadCapacity> first_quad{};
    std::array<std::uint32_t, kQuadCapacity> quads{};
    std::array<float, kQuadCapacity * 3> position{};
    // By the packet's quad index.
    std::array<float, kQuadCapacity * 9> corners{};
};

std::uint64_t history_key(const std::int32_t id) noexcept {
    return static_cast<std::uint64_t>(static_cast<std::uint32_t>(id) ^ 0x80000000u) << 32;
}

// The entry of the entity with this id; -1 for none.
std::int64_t find_entity(const EntityHistory& history, const std::int32_t id) noexcept {
    const std::uint64_t key = history_key(id);
    const auto end = history.order.begin() + history.entities;
    const auto at = std::lower_bound(history.order.begin(), end, key);
    if (at == end || (*at & ~std::uint64_t{0xFFFFFFFFu}) != key) {
        return -1;
    }
    return static_cast<std::int64_t>(*at & 0xFFFFFFFFu);
}

struct State {
    Inbox inbox;
    // Entity textures with their LabPBR normal and specular maps.
    WorldRtFrameTextures textures{WorldRtFrameTextureConfig{
        R2_ENTITY_TEXTURE_CAPACITY, 8u * 1024u * 1024u, L"r2-entity-textures", true}};
    std::array<WorldRtFrameTextureEntry, R2_ENTITY_FRAME_MAX_NEW_TEXTURES> registrations{};
    std::atomic<std::uint64_t> packets_accepted{0};
    std::atomic<std::uint64_t> packets_rejected{0};
    // Below: the frame thread's, under the renderer's lock.
    std::vector<WorldRtQuadBlas> slots;
    std::vector<WorldRtQuadBlas> hand_slots;
    Plan plan;
    std::array<scene::GpuPackedMaterial, R2_ENTITY_FRAME_MAX_MATERIALS> packed{};
    diag::EntityCounters counters{};
    // The last frame submitted for tracing, and the one being recorded,
    // which replaces it once submitted.
    std::array<EntityHistory, 2> histories{};
    int traced_history = 0;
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
    if (used_bytes > R2_ENTITY_FRAME_MAX_BYTES) {
        return R2_REJECT_PACKET_TOO_LARGE;
    }
    const seam::PacketValidationResult validation =
        seam::validate_packet(packet, used_bytes, world_generation, resource_generation);
    if (!validation.ok) {
        return validation.reason;
    }
    if (validation.packet_type != R2_PKT_ENTITY_FRAME) {
        return R2_REJECT_SCHEMA_MISMATCH;
    }
    const auto* const raw = static_cast<const std::uint8_t*>(packet);
    const R2PacketHeader header = seam::packet_copy_from<R2PacketHeader>(raw);
    const std::uint8_t* const payload = raw + header.headerBytes;
    const R2EntityFrame frame = seam::packet_copy_from<R2EntityFrame>(payload);
    const seam::EntityFrameRegions regions = seam::entity_frame_regions(frame);
    for (std::uint32_t i = 0; i < frame.textureCount; ++i) {
        const R2EntityTexture texture = seam::packet_copy_from<R2EntityTexture>(
            payload + regions.textures + i * sizeof(R2EntityTexture));
        state.registrations[i] = WorldRtFrameTextureEntry{
            texture.index,
            reinterpret_cast<const char*>(payload + regions.texture_ids + texture.id.offset),
            texture.id.length,
            1,
            1};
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

// The quad's record: corner 0 and the affine motion field the motion of
// corners 0-2 (x, y, z each) fixes. For a hit p = p0 + s e1 + t e2 on the
// quad's plane, s = dot(gs, p - p0) and t = dot(gt, p - p0) with gs, gt the
// dual of the edges e1, e2, so its motion is m0 + s (m1 - m0) + t (m2 - m0).
// A quad without area moves as its corner 0.
WorldRtEntityQuadGpuData quad_record(
    const R2EntityQuad& quad,
    const float motion[9],
    const std::int32_t origin[3]) noexcept {
    float e1[3];
    float e2[3];
    for (int axis = 0; axis < 3; ++axis) {
        e1[axis] = quad.position[3 + axis] - quad.position[axis];
        e2[axis] = quad.position[6 + axis] - quad.position[axis];
    }
    const float d00 = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
    const float d01 = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2];
    const float d11 = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
    const float area = d00 * d11 - d01 * d01;
    float gs[3]{};
    float gt[3]{};
    if (area > 1e-6f * d00 * d11 && area > 0.0f) {
        for (int axis = 0; axis < 3; ++axis) {
            gs[axis] = (d11 * e1[axis] - d01 * e2[axis]) / area;
            gt[axis] = (d00 * e2[axis] - d01 * e1[axis]) / area;
        }
    }
    WorldRtEntityQuadGpuData record{};
    float* const rows[3] = {record.motion_x, record.motion_y, record.motion_z};
    for (int axis = 0; axis < 3; ++axis) {
        record.corner[axis] = static_cast<float>(origin[axis]) + quad.position[axis];
        const float m0 = motion[axis];
        const float ds = motion[3 + axis] - m0;
        const float dt = motion[6 + axis] - m0;
        for (int k = 0; k < 3; ++k) {
            rows[axis][k] = ds * gs[k] + dt * gt[k];
        }
        rows[axis][3] = m0;
    }
    return record;
}

// What vanilla's overlay mixes into a texel (OverlayTexture): its red, or white at
// the alpha its progress leaves. The alpha is how much of the texel shows.
std::uint32_t overlay_color(const std::uint32_t flags) noexcept {
    if ((flags & R2_ENTITY_MATERIAL_RED) != 0) {
        return 0xB2FF0000u;
    }
    const float progress =
        static_cast<float>((flags & R2_ENTITY_MATERIAL_WHITE_MASK) >> R2_ENTITY_MATERIAL_WHITE_SHIFT);
    return (static_cast<std::uint32_t>((1.0f - progress / 15.0f * 0.75f) * 255.0f) << 24) | 0xFFFFFFu;
}

// Entities have no light level of their own, but an EMISSIVE layer (a
// spider's eyes) glows (R2_ENTITY_MATERIAL_EMISSION_MASK, 15), all over its
// shown texels, as a block glows at its level, and so does a glowing block's
// item in the camera's hand, at its block's level. Where the texture's
// specular map marks glowing texels (a torch's flame and hot coal, not its
// stick), those alone glow, as an emitting block's. A pack's specular map
// gives the rest their smoothness and reflectance; its emission is scaled
// by their level, 0 (kWorldRtFlagEmissionMasked), so it lights nothing.
scene::GpuPackedMaterial pack_material(
    const R2EntityMaterial& material,
    const std::int32_t normal_map_index,
    const std::int32_t specular_map_index,
    const bool specular_emits) noexcept {
    const bool cutout = material.alphaCutoff > 0;
    const bool translucent = (material.flags & R2_ENTITY_MATERIAL_TRANSLUCENT) != 0;
    const std::int32_t level = static_cast<std::int32_t>(material.flags & R2_ENTITY_MATERIAL_EMISSION_MASK);
    scene::GpuPackedMaterial packed{};
    packed.color = overlay_color(material.flags);
    packed.sprite_index = static_cast<std::int32_t>(material.texture);
    packed.tint_color = material.color & 0xFFFFFFu;
    packed.light_emission = level;
    packed.flags_layer_alpha =
        static_cast<std::uint32_t>(
            scene::kWorldRtFlagTextureSampled
            | (level > 0
                    ? scene::kWorldRtFlagLight | (specular_emits ? scene::kWorldRtFlagEmissionMasked : 0)
                    : scene::kWorldRtFlagEmissionMasked)
            | (cutout ? scene::kWorldRtFlagCutout : 0)
            | (translucent ? scene::kWorldRtFlagTranslucent : 0))
        | (static_cast<std::uint32_t>(cutout ? scene::kWorldRtLayerCutout : scene::kWorldRtLayerSolid) << 16)
        | (material.alphaCutoff << 24);
    // No tint index (-1): the colour above is the tint.
    packed.face_direction_tint = 0xFFFFu << 16;
    packed.normal_map_index = normal_map_index;
    packed.specular_map_index = specular_map_index;
    return packed;
}

static_assert(kWorldRtWaterMaskCapacity == R2_ENTITY_FRAME_MAX_WATER_MASKS, "a box a packet's mask");

// The packet's water masks (R2EntityWaterMask, checked boxes) in world space:
// each corner at the origin, each edge over its squared length, and the
// bounds about all their corners.
WorldRtWaterMasks world_rt_water_masks(
    const std::uint8_t* const masks,
    const std::uint32_t count,
    const std::int32_t origin[3]) noexcept {
    WorldRtWaterMasks out{};
    out.count = std::min<std::uint32_t>(count, static_cast<std::uint32_t>(kWorldRtWaterMaskCapacity));
    float low[3]{};
    float high[3]{};
    for (std::uint32_t i = 0; i < out.count; ++i) {
        const R2EntityWaterMask mask = seam::packet_copy_from<R2EntityWaterMask>(masks + i * sizeof(R2EntityWaterMask));
        WorldRtWaterMask& box = out.boxes[i];
        for (int axis = 0; axis < 3; ++axis) {
            box.corner[axis] = static_cast<float>(origin[axis]) + mask.corner[axis];
        }
        for (int edge = 0; edge < 3; ++edge) {
            const float* e = mask.edges + 3 * edge;
            const float scale = 1.0f / (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            for (int axis = 0; axis < 3; ++axis) {
                box.edges[edge][axis] = e[axis] * scale;
            }
        }
        for (int corner = 0; corner < 8; ++corner) {
            for (int axis = 0; axis < 3; ++axis) {
                float value = box.corner[axis];
                for (int edge = 0; edge < 3; ++edge) {
                    if ((corner >> edge) & 1) {
                        value += mask.edges[3 * edge + axis];
                    }
                }
                low[axis] = (i == 0 && corner == 0) ? value : std::min(low[axis], value);
                high[axis] = (i == 0 && corner == 0) ? value : std::max(high[axis], value);
            }
        }
    }
    out.bounds = WorldRtFrameBounds{low[0], low[1], low[2], high[0], high[1], high[2]};
    return out;
}

}  // namespace

std::int32_t submit_world_rt_entity_frame(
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

void set_world_rt_entity_resources(
    std::shared_ptr<const asset::ResourcePackStack> stack,
    const std::uint64_t resource_generation) noexcept {
    state().textures.set_resources(std::move(stack), resource_generation);
}

void configure_world_rt_entity_slots(const WorldRtTlasDevice& device, const std::size_t slot_count) {
    State& s = state();
    for (std::vector<WorldRtQuadBlas>* const slots : {&s.slots, &s.hand_slots}) {
        for (WorldRtQuadBlas& slot : *slots) {
            destroy_world_rt_quad_blas(device, slot);
        }
        slots->clear();
        slots->resize(slot_count);
    }
    s.textures.configure(device.runtime, slot_count);
    for (std::size_t slot = 0; slot < slot_count; ++slot) {
        for (const auto& [blas, capacity] : {std::pair{&s.slots[slot], kQuadCapacity},
                 std::pair{&s.hand_slots[slot], kHandQuadCapacity}}) {
            try {
                create_world_rt_quad_blas(device, *blas, capacity, sizeof(WorldRtEntityQuadGpuData));
            } catch (const device::VulkanDeviceLostError&) {
                throw;
            } catch (...) {
                // An incomplete slot stays omitted until the renderer is
                // recreated. Allocation is never retried by a frame.
            }
        }
    }
}

const WorldRtEntityFrame& prepare_world_rt_entities(
    const std::uint64_t camera_frame_id,
    const std::uint64_t world_generation,
    const std::uint64_t resource_generation) noexcept {
    State& s = state();
    Plan& plan = s.plan;
    plan.frame = {};
    plan.payload = nullptr;
    plan.material_count = 0;
    plan.entity_total = 0;
    plan.quad_total = 0;
    s.histories[s.traced_history ^ 1].valid = false;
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
        // No packet of this camera, world and resources: no entities.
        ++s.counters.frames_without_packet;
        s.counters.entities = 0;
        s.counters.quads = 0;
        s.counters.quads_without_texture = 0;
        s.counters.water_masks = 0;
        return plan.frame;
    }
    plan.payload = raw + header.headerBytes;
    const R2EntityFrame frame = seam::packet_copy_from<R2EntityFrame>(plan.payload);
    plan.regions = seam::entity_frame_regions(frame);
    std::copy(std::begin(frame.origin), std::end(frame.origin), plan.origin);
    plan.world_generation = world_generation;
    plan.material_count = frame.materialCount;
    plan.entity_total = frame.entityCount;
    plan.quad_total = frame.quadCount;
    std::copy(std::begin(frame.omitted), std::end(frame.omitted), s.counters.omitted);
    for (std::uint32_t material = 0; material < frame.materialCount; ++material) {
        const R2EntityMaterial entry = seam::packet_copy_from<R2EntityMaterial>(
            plan.payload + plan.regions.materials + material * sizeof(R2EntityMaterial));
        plan.material_traced[material] = s.textures.traced(entry.texture);
    }
    float low[3]{0.0f, 0.0f, 0.0f};
    float high[3]{0.0f, 0.0f, 0.0f};
    std::uint32_t traced = 0;
    std::uint32_t without_texture = 0;
    for (std::uint32_t index = 0; index < frame.quadCount; ++index) {
        const R2EntityQuad quad = seam::packet_copy_from<R2EntityQuad>(
            plan.payload + plan.regions.quads + index * sizeof(R2EntityQuad));
        if (!plan.material_traced[quad.material]) {
            ++without_texture;
            continue;
        }
        for (int corner = 0; corner < 4; ++corner) {
            for (int axis = 0; axis < 3; ++axis) {
                const float value = quad.position[corner * 3 + axis];
                if ((traced == 0 && corner == 0) || value < low[axis]) {
                    low[axis] = value;
                }
                if ((traced == 0 && corner == 0) || value > high[axis]) {
                    high[axis] = value;
                }
            }
        }
        ++traced;
    }
    plan.frame.quad_count = traced;
    plan.frame.entity_count = frame.entityCount;
    for (std::uint32_t e = 0; e < frame.entityCount; ++e) {
        const R2EntityRecord entity = seam::packet_copy_from<R2EntityRecord>(
            plan.payload + plan.regions.entities + e * sizeof(R2EntityRecord));
        if ((entity.flags & R2_ENTITY_RECORD_VIEW_MODEL) == 0) {
            continue;
        }
        WorldRtHandInput& hand = plan.frame.hands[(entity.flags & R2_ENTITY_RECORD_OFF_HAND) != 0 ? 1 : 0];
        hand.present = true;
        for (int axis = 0; axis < 3; ++axis) {
            hand.position[axis] = static_cast<float>(plan.origin[axis]) + entity.position[axis];
        }
        hand.level = static_cast<std::int32_t>((entity.flags & R2_ENTITY_RECORD_LEVEL_MASK) >> R2_ENTITY_RECORD_LEVEL_SHIFT);
        hand.group = static_cast<std::int32_t>((entity.flags & R2_ENTITY_RECORD_GROUP_MASK) >> R2_ENTITY_RECORD_GROUP_SHIFT);
        hand.light_in_water = (entity.flags & R2_ENTITY_RECORD_LIGHT_IN_WATER) != 0;
    }
    plan.frame.water_masks = world_rt_water_masks(
        plan.payload + plan.regions.water_masks, frame.waterMaskCount, plan.origin);
    if (traced > 0) {
        plan.frame.bounds.min_x = static_cast<float>(plan.origin[0]) + low[0];
        plan.frame.bounds.min_y = static_cast<float>(plan.origin[1]) + low[1];
        plan.frame.bounds.min_z = static_cast<float>(plan.origin[2]) + low[2];
        plan.frame.bounds.max_x = static_cast<float>(plan.origin[0]) + high[0];
        plan.frame.bounds.max_y = static_cast<float>(plan.origin[1]) + high[1];
        plan.frame.bounds.max_z = static_cast<float>(plan.origin[2]) + high[2];
    }
    s.counters.entities = frame.entityCount;
    s.counters.quads = traced;
    s.counters.quads_without_texture = without_texture;
    s.counters.water_masks = plan.frame.water_masks.count;
    return plan.frame;
}

void record_world_rt_entities(
    const std::uint32_t slot_index,
    const VkCommandBuffer cmd,
    WorldRtFrameInstances& frame,
    WorldRtQuadBlasBuilds& builds) {
    State& s = state();
    if (slot_index >= s.slots.size() || cmd == VK_NULL_HANDLE) {
        return;
    }
    s.textures.record(slot_index, cmd);
    const Plan& plan = s.plan;
    if (plan.frame.quad_count == 0) {
        return;
    }
    WorldRtQuadBlas& slot = s.slots[slot_index];
    WorldRtQuadBlas& hands = s.hand_slots[slot_index];
    const WorldRtFrameTexturePool pool = s.textures.pool();
    if (slot.capacity != kQuadCapacity || pool.sprite_records == 0) {
        ++s.counters.frames_omitted;
        return;
    }

    // The quads whose texture is there, as two triangles each (012, 023),
    // with their material, corner uvs and record at the same quad index.
    for (std::uint32_t material = 0; material < plan.material_count; ++material) {
        if (plan.material_traced[material]) {
            const R2EntityMaterial entry = seam::packet_copy_from<R2EntityMaterial>(
                plan.payload + plan.regions.materials + material * sizeof(R2EntityMaterial));
            s.packed[material] = pack_material(entry,
                s.textures.normal_map_index(entry.texture),
                s.textures.specular_map_index(entry.texture),
                s.textures.specular_emits(entry.texture));
        }
    }
    // The entities' BLAS and the hands', each staged from its first quad.
    struct Target {
        WorldRtQuadBlas* blas = nullptr;
        std::uint8_t* staging = nullptr;
        std::uint32_t capacity = 0;
        std::uint32_t traced = 0;
    };
    std::array<Target, 2> targets{{
        {&slot, world_rt_quad_blas_staging(slot), slot.capacity},
        {&hands, hands.capacity == kHandQuadCapacity ? world_rt_quad_blas_staging(hands) : nullptr,
            hands.capacity == kHandQuadCapacity ? kHandQuadCapacity : 0u},
    }};
    // Each quad moves from the last frame traced (R2EntityRecord): from the
    // same quad of its entity there, or as its entity did, or not at all.
    // This frame's entities become the next one's history.
    const EntityHistory& last = s.histories[s.traced_history];
    EntityHistory& next = s.histories[s.traced_history ^ 1];
    const bool moved_from = last.valid && last.world_generation == plan.world_generation;
    float shift[3];
    for (int axis = 0; axis < 3; ++axis) {
        shift[axis] = static_cast<float>(last.origin[axis] - plan.origin[axis]);
        next.origin[axis] = plan.origin[axis];
    }
    next.world_generation = plan.world_generation;
    next.entities = 0;
    constexpr int kCorners[6] = {0, 1, 2, 0, 2, 3};
    std::uint32_t index = 0;
    for (std::uint32_t e = 0; e < plan.entity_total; ++e) {
        const R2EntityRecord entity = seam::packet_copy_from<R2EntityRecord>(
            plan.payload + plan.regions.entities + e * sizeof(R2EntityRecord));
        const bool named = (entity.flags & R2_ENTITY_RECORD_ID) != 0;
        const bool hand = (entity.flags & R2_ENTITY_RECORD_VIEW_MODEL) != 0;
        Target& target = targets[hand ? 1 : 0];
        // A hand's glowing item glows in its block's colour.
        const std::int32_t hand_group = hand
            ? static_cast<std::int32_t>((entity.flags & R2_ENTITY_RECORD_GROUP_MASK) >> R2_ENTITY_RECORD_GROUP_SHIFT)
            : 0;
        const std::int64_t was = moved_from && named ? find_entity(last, entity.id) : -1;
        const bool same = was >= 0 && last.quads[was] == entity.quadCount;
        float rigid[3]{};
        if (was >= 0 && !same) {
            for (int axis = 0; axis < 3; ++axis) {
                rigid[axis] = shift[axis] + last.position[was * 3 + axis] - entity.position[axis];
            }
        }
        if (named) {
            const std::uint32_t entry = next.entities++;
            next.order[entry] = history_key(entity.id) | entry;
            next.first_quad[entry] = index;
            next.quads[entry] = entity.quadCount;
            std::memcpy(&next.position[entry * 3], entity.position, sizeof(entity.position));
        }
        for (std::uint32_t q = 0; q < entity.quadCount; ++q, ++index) {
            const R2EntityQuad quad = seam::packet_copy_from<R2EntityQuad>(
                plan.payload + plan.regions.quads + index * sizeof(R2EntityQuad));
            std::memcpy(&next.corners[static_cast<std::size_t>(index) * 9u], quad.position, sizeof(float) * 9);
            if (!plan.material_traced[quad.material] || target.traced == target.capacity) {
                continue;
            }
            float motion[9];
            if (same) {
                const float* const from = &last.corners[static_cast<std::size_t>(last.first_quad[was] + q) * 9u];
                for (int c = 0; c < 9; ++c) {
                    motion[c] = shift[c % 3] + (from[c] - quad.position[c]);
                }
            } else {
                for (int c = 0; c < 9; ++c) {
                    motion[c] = rigid[c % 3];
                }
            }
            const WorldRtQuadBlasLayout& layout = target.blas->layout;
            const std::uint32_t at = target.traced++;
            float* const vertex = reinterpret_cast<float*>(target.staging) + static_cast<std::size_t>(at) * 18u;
            for (int corner = 0; corner < 6; ++corner) {
                std::memcpy(vertex + corner * 3, quad.position + kCorners[corner] * 3, sizeof(float) * 3);
            }
            scene::GpuPackedMaterial packed = s.packed[quad.material];
            if (packed.light_emission > 0 && hand_group > 0 && hand_group <= material::kEmitterGroupCount) {
                packed.emitter_group = hand_group;
            }
            std::memcpy(target.staging + layout.materials + static_cast<std::size_t>(at) * sizeof(packed),
                &packed, sizeof(packed));
            std::memcpy(target.staging + layout.uvs + static_cast<std::size_t>(at) * sizeof(scene::GpuPackedQuadUv),
                quad.uv, sizeof(quad.uv));
            const WorldRtEntityQuadGpuData record = quad_record(quad, motion, plan.origin);
            std::memcpy(target.staging + layout.extras + static_cast<std::size_t>(at) * sizeof(record),
                &record, sizeof(record));
        }
    }
    std::sort(next.order.begin(), next.order.begin() + next.entities);
    next.valid = true;
    // Each BLAS with quads is an instance: the entities' meets every ray of
    // the scene, the hands' only the camera's (kWorldRtViewModelMask). An
    // entity row holds no emitters: emitters_offset is its quads' records
    // instead.
    bool any = false;
    for (std::size_t t = 0; t < targets.size(); ++t) {
        const Target& target = targets[t];
        if (target.traced == 0) {
            continue;
        }
        add_world_rt_quad_blas_build(builds, *target.blas, target.traced);
        scene::GpuSectionHitEntry row = world_rt_quad_blas_row(*target.blas, target.traced, pool);
        row.emitters_offset = static_cast<std::uint32_t>(target.blas->layout.extras - target.blas->layout.materials);
        const std::uint32_t custom_index = t == 0 ? scene::kEntityFrameCustomIndex : scene::kViewModelCustomIndex;
        const std::uint8_t mask = t == 0 ? kWorldRtSceneMask : kWorldRtViewModelMask;
        frame.add(world_rt_quad_blas_instance(*target.blas, plan.origin, custom_index, mask), row);
        any = true;
    }
    if (any) {
        ++s.counters.frames_traced;
    }
}

std::array<WorldRtHandInput, 2> world_rt_entity_hands() noexcept {
    return state().plan.frame.hands;
}

const WorldRtWaterMasks& world_rt_entity_water_masks() noexcept {
    return state().plan.frame.water_masks;
}

void commit_world_rt_entities(const std::uint32_t slot) noexcept {
    State& s = state();
    s.textures.commit(slot);
    // The frame's entities, or none, are the ones the next frame's move from.
    s.traced_history ^= 1;
    s.histories[s.traced_history ^ 1].valid = false;
}

void abort_world_rt_entities(const std::uint32_t slot) noexcept {
    State& s = state();
    s.textures.abort(slot);
    s.histories[s.traced_history ^ 1].valid = false;
}

void destroy_world_rt_entities(const WorldRtTlasDevice& device) {
    State& s = state();
    s.textures.destroy(device.runtime);
    for (std::vector<WorldRtQuadBlas>* const slots : {&s.slots, &s.hand_slots}) {
        for (WorldRtQuadBlas& slot : *slots) {
            destroy_world_rt_quad_blas(device, slot);
        }
        slots->clear();
    }
    s.plan.frame = {};
    s.plan.payload = nullptr;
    s.plan.material_count = 0;
    s.plan.entity_total = 0;
    s.plan.quad_total = 0;
    s.histories[0].valid = false;
    s.histories[1].valid = false;
}

diag::EntityCounters world_rt_entity_counters() noexcept {
    State& s = state();
    diag::EntityCounters counters = s.counters;
    counters.packets_accepted = s.packets_accepted.load(std::memory_order_relaxed);
    counters.packets_rejected = s.packets_rejected.load(std::memory_order_relaxed);
    const WorldRtFrameTextureCounters textures = s.textures.counters();
    counters.textures_resident = textures.resident;
    counters.textures_failed = textures.failed;
    counters.texture_conflicts = textures.conflicts;
    return counters;
}

}  // namespace renderer::frame
