#pragma once

#include <vector>

#include "texture/texture_mips.h"

// The relief a LabPBR normal map implies where its pack gives it no height.
// A pack's normals are the slopes of the surface its textures show, so they
// integrate to that surface's heights: the pack's own information, the same
// bumps its normals shade, not new ones.

namespace renderer::texture {

// What alpha 0 of a height map stands for by default (m): a quarter of a
// block, Spectra's "Displacement depth" at its start.
constexpr float kReliefReferenceDepth = 0.25f;

// Whether no frame of the normal map has a height: alpha 255 throughout.
bool normal_frames_lack_height(const std::vector<Rgba8Image>& frames);

// Writes the heights a normal map's slopes integrate to into its alpha, as a
// LabPBR height map holds them: 255 at its highest point, lower by the depth
// below it over `depth_metres` (m), clamped at 0. The image spans
// `world_width_m` by `world_height_m` metres (1x1 for a single block texture,
// WxH for a stitched WxH CTM repeat sheet). The slopes are integrated in the
// Fourier domain at the image's own size (Frankot and Chellappa 1988), with
// the non-periodic boundary jump removed first (Moisan 2011) so no seam rings
// along edges. Only the waves a texture's bumps are kept, those shorter than
// half a metre (2 cycles/m, in full from 4), so the heights stand as the
// pack's own slopes imply, a few centimetres, and a dune a sheet's slopes lean
// along does not sink a block.
//
// False, with the image as it was, where a side is under 4 texels, where it
// is over 2048 x 2048, where its normals are flat, or where its relief is too
// shallow to show as one step of alpha.
bool derive_height_from_normals(
    Rgba8Image& normal,
    float depth_metres,
    float world_width_m = 1.0f,
    float world_height_m = 1.0f);

}  // namespace renderer::texture
