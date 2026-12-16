#include "particle_frame_packet.h"

#include <cmath>

#include "packet_bytes.h"

namespace renderer::seam {
namespace {

bool resource_id_byte(const std::uint8_t c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
        || c == '_' || c == '-' || c == '.' || c == '/' || c == ':';
}

}  // namespace

ParticleFrameRegions particle_frame_regions(const R2ParticleFrame& frame) noexcept {
    ParticleFrameRegions regions{};
    regions.textures = sizeof(R2ParticleFrame);
    regions.texture_ids = regions.textures
        + static_cast<std::size_t>(frame.textureCount) * sizeof(R2ParticleTexture);
    regions.materials = regions.texture_ids
        + ((static_cast<std::size_t>(frame.textureIdBytes) + 3u) & ~std::size_t{3});
    regions.quads = regions.materials
        + static_cast<std::size_t>(frame.materialCount) * sizeof(R2ParticleMaterial);
    regions.end = regions.quads
        + static_cast<std::size_t>(frame.quadCount) * sizeof(R2ParticleQuad);
    return regions;
}

ParticleFramePacketView particle_frame_packet_view(
    const std::uint8_t* const payload,
    const std::size_t payload_bytes) noexcept {
    ParticleFramePacketView view{};
    if (payload == nullptr || payload_bytes < sizeof(R2ParticleFrame)) {
        view.error = "PARTICLE_FRAME payload too small";
        return view;
    }
    view.frame = packet_copy_from<R2ParticleFrame>(payload);
    const R2ParticleFrame& frame = view.frame;
    if (frame.quadCount > R2_PARTICLE_FRAME_MAX_QUADS
        || frame.materialCount > R2_PARTICLE_FRAME_MAX_MATERIALS
        || frame.textureCount > R2_PARTICLE_FRAME_MAX_NEW_TEXTURES
        || frame.textureIdBytes > frame.textureCount * R2_PARTICLE_TEXTURE_ID_MAX_BYTES
        || frame.particleCount > frame.quadCount) {
        view.error = "PARTICLE_FRAME counts exceed the caps";
        return view;
    }
    const ParticleFrameRegions regions = particle_frame_regions(frame);
    if (regions.end != payload_bytes) {
        view.error = "PARTICLE_FRAME regions do not match the payload";
        return view;
    }
    view.textures = payload + regions.textures;
    view.texture_ids = payload + regions.texture_ids;
    view.materials = payload + regions.materials;
    view.quads = payload + regions.quads;

    for (std::uint32_t i = 0; i < frame.textureCount; ++i) {
        const R2ParticleTexture texture =
            packet_copy_from<R2ParticleTexture>(view.textures + i * sizeof(R2ParticleTexture));
        if (texture.index >= R2_PARTICLE_TEXTURE_CAPACITY
            || texture.frameColumns == 0
            || texture.frameRows == 0
            || texture.id.length == 0
            || texture.id.length > R2_PARTICLE_TEXTURE_ID_MAX_BYTES
            || texture.id.offset > frame.textureIdBytes
            || frame.textureIdBytes - texture.id.offset < texture.id.length) {
            view.error = "PARTICLE_FRAME texture entry is invalid";
            return view;
        }
        for (std::uint32_t c = 0; c < texture.id.length; ++c) {
            if (!resource_id_byte(view.texture_ids[texture.id.offset + c])) {
                view.error = "PARTICLE_FRAME texture id is not a resource location";
                return view;
            }
        }
    }
    for (std::uint32_t i = 0; i < frame.materialCount; ++i) {
        const R2ParticleMaterial material =
            packet_copy_from<R2ParticleMaterial>(view.materials + i * sizeof(R2ParticleMaterial));
        if (material.texture >= R2_PARTICLE_TEXTURE_CAPACITY
            || (material.flags & ~R2_PARTICLE_MATERIAL_KNOWN_MASK) != 0
            || !(material.emissionLevel >= 0.0f && material.emissionLevel <= 15.0f)) {
            view.error = "PARTICLE_FRAME material is invalid";
            return view;
        }
    }
    for (std::uint32_t i = 0; i < frame.quadCount; ++i) {
        const R2ParticleQuad quad =
            packet_copy_from<R2ParticleQuad>(view.quads + i * sizeof(R2ParticleQuad));
        if (quad.material >= frame.materialCount) {
            view.error = "PARTICLE_FRAME quad material is out of range";
            return view;
        }
        for (const float value : quad.position) {
            if (!std::isfinite(value)) {
                view.error = "PARTICLE_FRAME quad position is not finite";
                return view;
            }
        }
        for (const float value : quad.motion) {
            if (!std::isfinite(value)) {
                view.error = "PARTICLE_FRAME quad motion is not finite";
                return view;
            }
        }
        if (!(quad.emissionScale >= 0.0f && quad.emissionScale <= 1.0f)) {
            view.error = "PARTICLE_FRAME quad emission scale is out of range";
            return view;
        }
    }
    return view;
}

}  // namespace renderer::seam
