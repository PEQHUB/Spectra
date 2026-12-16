#include "entity_frame_packet.h"

#include <cmath>

#include "packet_bytes.h"

namespace renderer::seam {
namespace {

bool resource_id_byte(const std::uint8_t c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
        || c == '_' || c == '-' || c == '.' || c == '/' || c == ':';
}

}  // namespace

EntityFrameRegions entity_frame_regions(const R2EntityFrame& frame) noexcept {
    EntityFrameRegions regions{};
    regions.textures = sizeof(R2EntityFrame);
    regions.texture_ids = regions.textures
        + static_cast<std::size_t>(frame.textureCount) * sizeof(R2EntityTexture);
    regions.materials = regions.texture_ids
        + ((static_cast<std::size_t>(frame.textureIdBytes) + 3u) & ~std::size_t{3});
    regions.entities = regions.materials
        + static_cast<std::size_t>(frame.materialCount) * sizeof(R2EntityMaterial);
    regions.quads = regions.entities
        + static_cast<std::size_t>(frame.entityCount) * sizeof(R2EntityRecord);
    regions.water_masks = regions.quads
        + static_cast<std::size_t>(frame.quadCount) * sizeof(R2EntityQuad);
    regions.end = regions.water_masks
        + static_cast<std::size_t>(frame.waterMaskCount) * sizeof(R2EntityWaterMask);
    return regions;
}

EntityFramePacketView entity_frame_packet_view(
    const std::uint8_t* const payload,
    const std::size_t payload_bytes) noexcept {
    EntityFramePacketView view{};
    if (payload == nullptr || payload_bytes < sizeof(R2EntityFrame)) {
        view.error = "ENTITY_FRAME payload too small";
        return view;
    }
    view.frame = packet_copy_from<R2EntityFrame>(payload);
    const R2EntityFrame& frame = view.frame;
    if (frame.quadCount > R2_ENTITY_FRAME_MAX_QUADS
        || frame.materialCount > R2_ENTITY_FRAME_MAX_MATERIALS
        || frame.textureCount > R2_ENTITY_FRAME_MAX_NEW_TEXTURES
        || frame.textureIdBytes > frame.textureCount * R2_ENTITY_TEXTURE_ID_MAX_BYTES
        || frame.entityCount > frame.quadCount
        || frame.waterMaskCount > R2_ENTITY_FRAME_MAX_WATER_MASKS) {
        view.error = "ENTITY_FRAME counts exceed the caps";
        return view;
    }
    const EntityFrameRegions regions = entity_frame_regions(frame);
    if (regions.end != payload_bytes) {
        view.error = "ENTITY_FRAME regions do not match the payload";
        return view;
    }
    view.textures = payload + regions.textures;
    view.texture_ids = payload + regions.texture_ids;
    view.materials = payload + regions.materials;
    view.entities = payload + regions.entities;
    view.quads = payload + regions.quads;
    view.water_masks = payload + regions.water_masks;

    for (std::uint32_t i = 0; i < frame.textureCount; ++i) {
        const R2EntityTexture texture =
            packet_copy_from<R2EntityTexture>(view.textures + i * sizeof(R2EntityTexture));
        if (texture.index >= R2_ENTITY_TEXTURE_CAPACITY
            || texture.kind != R2_ENTITY_TEXTURE_KIND_FILE
            || texture.id.length == 0
            || texture.id.length > R2_ENTITY_TEXTURE_ID_MAX_BYTES
            || texture.id.offset > frame.textureIdBytes
            || frame.textureIdBytes - texture.id.offset < texture.id.length) {
            view.error = "ENTITY_FRAME texture entry is invalid";
            return view;
        }
        for (std::uint32_t c = 0; c < texture.id.length; ++c) {
            if (!resource_id_byte(view.texture_ids[texture.id.offset + c])) {
                view.error = "ENTITY_FRAME texture id is not a resource location";
                return view;
            }
        }
    }
    for (std::uint32_t i = 0; i < frame.materialCount; ++i) {
        const R2EntityMaterial material =
            packet_copy_from<R2EntityMaterial>(view.materials + i * sizeof(R2EntityMaterial));
        if (material.texture >= R2_ENTITY_TEXTURE_CAPACITY
            || material.alphaCutoff > 255u
            || (material.flags & ~R2_ENTITY_MATERIAL_KNOWN_MASK) != 0) {
            view.error = "ENTITY_FRAME material is invalid";
            return view;
        }
    }
    std::uint64_t entity_quads = 0;
    for (std::uint32_t i = 0; i < frame.entityCount; ++i) {
        const R2EntityRecord entity =
            packet_copy_from<R2EntityRecord>(view.entities + i * sizeof(R2EntityRecord));
        // A hand's own bits only with the hand.
        const bool hand_bits = (entity.flags & ~(R2_ENTITY_RECORD_ID | R2_ENTITY_RECORD_VIEW_MODEL)) != 0;
        if (entity.quadCount == 0 || (entity.flags & ~R2_ENTITY_RECORD_KNOWN_MASK) != 0
            || (hand_bits && (entity.flags & R2_ENTITY_RECORD_VIEW_MODEL) == 0)
            || !std::isfinite(entity.position[0]) || !std::isfinite(entity.position[1])
            || !std::isfinite(entity.position[2])) {
            view.error = "ENTITY_FRAME entity record is invalid";
            return view;
        }
        entity_quads += entity.quadCount;
    }
    if (entity_quads != frame.quadCount) {
        view.error = "ENTITY_FRAME entity records do not cover its quads";
        return view;
    }
    for (std::uint32_t i = 0; i < frame.quadCount; ++i) {
        const R2EntityQuad quad =
            packet_copy_from<R2EntityQuad>(view.quads + i * sizeof(R2EntityQuad));
        if (quad.material >= frame.materialCount) {
            view.error = "ENTITY_FRAME quad material is out of range";
            return view;
        }
        for (const float value : quad.position) {
            if (!std::isfinite(value)) {
                view.error = "ENTITY_FRAME quad position is not finite";
                return view;
            }
        }
    }
    for (std::uint32_t i = 0; i < frame.waterMaskCount; ++i) {
        const R2EntityWaterMask mask =
            packet_copy_from<R2EntityWaterMask>(view.water_masks + i * sizeof(R2EntityWaterMask));
        bool box = std::isfinite(mask.corner[0]) && std::isfinite(mask.corner[1]) && std::isfinite(mask.corner[2]);
        for (int edge = 0; edge < 3 && box; ++edge) {
            const float* e = mask.edges + 3 * edge;
            const float length = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
            box = std::isfinite(length) && length > 1.0e-12f;
        }
        if (!box) {
            view.error = "ENTITY_FRAME water mask is not a box";
            return view;
        }
    }
    return view;
}

}  // namespace renderer::seam
