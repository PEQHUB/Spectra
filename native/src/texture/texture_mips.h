#pragma once

#include <cstdint>
#include <vector>

// Mip chains for a texture's images, built once when it loads. Each texel of
// a level is the mean of the level-0 texels it covers; what is averaged, and
// how, follows what each image encodes.

namespace renderer::texture {

// One RGBA8 image, rows top to bottom, 4 bytes a texel.
struct Rgba8Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> texels;
};

// Level 0 first, down to 1x1; level n is max(1, size >> n).
using MipChain = std::vector<Rgba8Image>;

std::uint32_t mip_level_count(std::uint32_t width, std::uint32_t height);

// sRGB colour with straight alpha: averaged in linear light, weighted by
// alpha (as if premultiplied), so transparent texels lend no colour. A clear
// texel, at every level and in level 0, takes the colour around it, so that
// filtering across a cut-out's edge (kelp, leaves, flowers) does not blend
// in the black its clear texels hold.
MipChain build_colour_mips(Rgba8Image level0);

// A LabPBR normal and specular map pair (shaderLABS LabPBR Material Standard
// 1.3). Either may be empty (width 0); a specular map is folded with its
// normal map only when both have the same size.
//
// Normal (R, G: tangent-space x, y with z = sqrt(1 - x^2 - y^2); B: material
// AO; A: height): normals are averaged as unit vectors and stored
// renormalised; AO and height are averaged. Texels with R = G = 0 carry no
// normal and count as flat.
//
// Specular (R: perceptual smoothness s, GGX alpha = (1 - s)^2; G: F0 0-229 or
// a metal 230-255; B: porosity 0-64 or subsurface 65-255; A: emission 0-254,
// 255 none): alpha^2 is averaged; G and B are averaged only within the
// class most of the texels hold, so a level never holds a code none of its
// texels had; emission is averaged with 255 read as 0, which keeps the light
// a level gives off.
//
// The length r the averaged normal loses widens the specular lobe: a von
// Mises-Fisher distribution of mean length r has concentration
// kappa = (3r - r^3) / (1 - r^2) (Banerjee, Dhillon, Ghosh and Sra 2005).
// For small angles it is a Gaussian of variance 1/kappa per slope axis,
// 2/kappa in all, and slope variances add: Beckmann's mean square slope m^2
// becomes m^2 + 2/kappa. GGX's alpha^2 takes the same sum, as alpha stands
// for Beckmann's m (Walter, Marschner, Li and Torrance 2007); that
// correspondence is an approximation, coarser for wide lobes and at grazing
// angles, where GGX's longer tail holds more of the spread.
struct MaterialMipChains {
    MipChain normal;
    MipChain specular;
};
MaterialMipChains build_material_mips(Rgba8Image normal_level0, Rgba8Image specular_level0);

// What Ultra's carving marches through (rtxpt/relief_surface.h) for a
// LabPBR normal map whose pack ships heights (its alpha), as depths in 1/255
// of the relief's full range (255 less the height): per level, R the least
// depth of the level-0 texels a texel covers, G the least of its own and its
// eight neighbours' R (the blend between texel centres reaches into them),
// B their mean depth, A their deepest. Neighbours past an edge wrap where the
// texture tiles, else the edge's own stand in.
MipChain build_relief_bounds(const Rgba8Image& normal_level0, bool wraps);

}  // namespace renderer::texture
