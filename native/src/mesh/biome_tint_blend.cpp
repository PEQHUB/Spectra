#include "biome_tint_blend.h"

#include "biome_climate.h"
#include "r2/r2_packet.h"

namespace renderer::mesh {

// BiomeSpecialEffects.GrassColorModifier.SWAMP.modifyColor (26.4):
// BIOME_INFO_NOISE.get(x * 0.0225, z * 0.0225) as a double < -0.1 picks
// 0x4C763C, otherwise 0x6A7039. The colour resolver passes the column's
// integer block x and z. NONE returns the base colour and DARK_FOREST's
// ((c & 0xFEFEFE) + 0x28340A) >> 1 is position independent, so the table's
// Biome.getGrassColor(0, 0) is exact for both.
std::uint32_t biome_grass_color(
    const BiomeColorEntry& biome,
    const int block_x,
    const int block_z) noexcept {
    if (biome.grass_modifier != R2_GRASS_MODIFIER_SWAMP) {
        return biome.grass & 0xFFFFFFu;
    }
    const double noise = biome_info_noise().get(
        static_cast<double>(block_x) * 0.0225,
        static_cast<double>(block_z) * 0.0225);
    return noise < -0.1 ? 0x4C763Cu : 0x6A7039u;
}

}  // namespace renderer::mesh
