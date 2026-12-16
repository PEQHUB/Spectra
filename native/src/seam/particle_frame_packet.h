#pragma once

#include <cstddef>
#include <cstdint>

#include "r2/r2_packet.h"

namespace renderer::seam {

// Where each region of a PARTICLE_FRAME payload (contracts/include/r2/
// r2_packet.h) starts, in bytes from the payload, as its counts place them;
// `end` is the payload size they imply.
struct ParticleFrameRegions {
    std::size_t textures = 0;
    std::size_t texture_ids = 0;
    std::size_t materials = 0;
    std::size_t quads = 0;
    std::size_t end = 0;
};

ParticleFrameRegions particle_frame_regions(const R2ParticleFrame& frame) noexcept;

// The regions of one PARTICLE_FRAME payload, in the packet's own bytes;
// records are read with packet_copy_from because the payload carries no
// alignment promise beyond 4 bytes.
struct ParticleFramePacketView {
    const char* error = nullptr;  // null when the payload is well formed
    R2ParticleFrame frame{};
    const std::uint8_t* textures = nullptr;  // R2ParticleTexture[frame.textureCount]
    const std::uint8_t* texture_ids = nullptr;  // frame.textureIdBytes UTF-8 bytes
    const std::uint8_t* materials = nullptr;  // R2ParticleMaterial[frame.materialCount]
    const std::uint8_t* quads = nullptr;  // R2ParticleQuad[frame.quadCount]

    bool ok() const noexcept { return error == nullptr; }
};

// Checks the payload's counts against the ABI caps and its own size, every
// texture entry, material and quad, and that every float is finite and in
// its range. Allocates nothing.
ParticleFramePacketView particle_frame_packet_view(
    const std::uint8_t* payload,
    std::size_t payload_bytes) noexcept;

}  // namespace renderer::seam
