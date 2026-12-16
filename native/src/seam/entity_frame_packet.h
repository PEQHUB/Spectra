#pragma once

#include <cstddef>
#include <cstdint>

#include "r2/r2_packet.h"

namespace renderer::seam {

// Where each region of an ENTITY_FRAME payload (contracts/include/r2/
// r2_packet.h) starts, in bytes from the payload, as its counts place them;
// `end` is the payload size they imply.
struct EntityFrameRegions {
    std::size_t textures = 0;
    std::size_t texture_ids = 0;
    std::size_t materials = 0;
    std::size_t entities = 0;
    std::size_t quads = 0;
    std::size_t water_masks = 0;
    std::size_t end = 0;
};

EntityFrameRegions entity_frame_regions(const R2EntityFrame& frame) noexcept;

// The regions of one ENTITY_FRAME payload, in the packet's own bytes; records
// are read with packet_copy_from because the payload carries no alignment
// promise beyond 4 bytes.
struct EntityFramePacketView {
    const char* error = nullptr;  // null when the payload is well formed
    R2EntityFrame frame{};
    const std::uint8_t* textures = nullptr;  // R2EntityTexture[frame.textureCount]
    const std::uint8_t* texture_ids = nullptr;  // frame.textureIdBytes UTF-8 bytes
    const std::uint8_t* materials = nullptr;  // R2EntityMaterial[frame.materialCount]
    const std::uint8_t* entities = nullptr;  // R2EntityRecord[frame.entityCount]
    const std::uint8_t* quads = nullptr;  // R2EntityQuad[frame.quadCount]
    const std::uint8_t* water_masks = nullptr;  // R2EntityWaterMask[frame.waterMaskCount]

    bool ok() const noexcept { return error == nullptr; }
};

// Checks the payload's counts against the ABI caps and its own size, every
// texture entry, material, entity record (whose quads add up to the frame's)
// and quad index, that every position is finite and that every water mask
// is a box: finite, its edges of some length.
// Allocates nothing.
EntityFramePacketView entity_frame_packet_view(
    const std::uint8_t* payload,
    std::size_t payload_bytes) noexcept;

}  // namespace renderer::seam
