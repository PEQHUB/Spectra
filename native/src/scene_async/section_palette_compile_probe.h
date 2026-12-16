#pragma once
#include <string>

namespace renderer::scene_async {
    enum class SectionPaletteUnavailableKind {
        Empty,
        NoSurface,
        Unavailable,
    };

    struct SectionPaletteContentProbe {
        int non_air_cells = 0;
        int missing_registry_cells = 0;
        int invalid_palette_cells = 0;
    };

    struct SectionPaletteAssetProbe {
        int palette_count = 0;
        int non_air_cells = 0;
        int registry_missing_palette = 0;
        int air_palette = 0;
        int non_air_palette = 0;
        int blockstates_present = 0;
        int blockstates_missing = 0;
        int applications_present = 0;
        int applications_missing = 0;
        std::string first_non_air_block;
        std::string first_missing_blockstates;
        std::string first_missing_application;
    };


}  // namespace renderer::scene_async
