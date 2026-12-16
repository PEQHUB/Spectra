#pragma once

#include <array>
#include <cstdint>
#include <optional>

namespace renderer::asset {
class ResourcePackStack;
}

namespace renderer::sky {

// The End's sky as vanilla draws it (SkyRenderer.buildEndSky): the packs'
// textures/environment/end_sky.png on each face of a cube about the camera,
// UVs 0 to 16 across a face, so the texture repeats 16 times along each edge,
// nearest and repeating, its texels times the vertex colour 0xFF282828
// (position_tex_color: 40/255 in the sRGB the screen shows). The frame's sky
// cube has 1024 texels a face, 64 a repeat, so the texture is kept as 64 x 64
// cells, each the mean radiance of the texels whose centres fall in it:
// exactly 2 x 2 of vanilla's 128 x 128. A texel shows at level-15 light's
// luminance for white, as the mod shows Minecraft's other sky colours
// (frame/world_rt_sky.cpp, dimension_sky), over black where it is clear.
inline constexpr std::uint32_t kEndSkyCells = 64;

struct EndSkyGrid {
    // Per cell, row after row from the texture's top: rgb its radiance
    // (cd/m^2, linear Rec.709), w 1.
    std::array<float, kEndSkyCells * kEndSkyCells * 4> cells{};
};

// The grid of the packs' End sky, or none where no pack has the texture or
// it does not decode.
std::optional<EndSkyGrid> end_sky_grid(const asset::ResourcePackStack& stack) noexcept;

}  // namespace renderer::sky
