#ifndef NATIVE_RENDERER_SCENE_SECTION_OPACITY_MICROMAP_H
#define NATIVE_RENDERER_SCENE_SECTION_OPACITY_MICROMAP_H

#include <array>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace renderer::texture {
class TextureStore;
}

namespace renderer::scene {

// The finest subdivision a section's micromap triangle takes: 4^7 micro-
// triangles (4 KiB), allowing two extra opaque-only refinement levels over the
// base level 5 on 16x16 cut-out faces.
inline constexpr std::uint32_t kSectionOpacityMicromapMaxLevel = 7;

// A section BLAS's opacity (VK_EXT_opacity_micromap), which lets traversal
// decide a cut-out where world_rt.rahit and the shadow queries'
// shadowSurfacePasses would decide it the same way at every point: a
// micro-triangle is opaque where every level-0 texel it touches is at or
// above the material's alpha cutoff in every frame, transparent where every
// one is below it, and unknown, for the shaders to test, elsewhere.
struct SectionOpacityMicromap {
    // Per triangle (quad q's are 2q and 2q + 1): the index of its micromap
    // triangle, or a VK_OPACITY_MICROMAP_SPECIAL_INDEX. Empty when every
    // triangle is fully opaque.
    std::vector<std::int32_t> triangle_index;
    // The micromap's triangles and their 4-state data; empty when every
    // triangle has a special index.
    std::vector<VkMicromapTriangleEXT> triangles;
    std::vector<std::uint8_t> data;
    // The micromap's triangles by subdivision level, and the BLAS triangles
    // that name one, by its level (4-state format).
    std::vector<VkMicromapUsageEXT> triangle_usage;
    std::vector<VkMicromapUsageEXT> reference_usage;
};

// What a BLAS made of a section's triangles, in their order, names their
// opacity by, as the section's own BLAS does: each triangle's index (a
// device address of int32s that lasts as the section's BLAS does; 0 where
// every triangle is fully opaque or the device has no micromaps), the
// micromap the indices name (none where all are special) and how many of
// the triangles name a micromap triangle of each subdivision level
// (SectionOpacityMicromap::reference_usage).
struct SectionOpacityReference {
    VkDeviceAddress indices = 0;
    VkMicromapEXT micromap = VK_NULL_HANDLE;
    std::array<VkMicromapUsageEXT, kSectionOpacityMicromapMaxLevel + 1> usage{};
    std::uint32_t usage_count = 0;
};

// From the section's material and UV records (world_rt_material_layout.h):
// translucent quads, whose any-hit shaders attenuate rather than test, are
// unknown throughout; without a texture store, so are cut-outs. max_level 0
// gives special indices alone.
SectionOpacityMicromap build_section_opacity_micromap(
    const std::vector<std::int32_t>& materials,
    const std::vector<float>& uvs,
    int quad_count,
    const renderer::texture::TextureStore* textures,
    std::uint32_t max_level);

// Gives up the micromap where the device had no memory for it: its
// triangles are left to the shaders, as they were before micromaps, and the
// fallback is counted (section_opacity_micromap_fallbacks).
void leave_section_opacity_to_shaders(SectionOpacityMicromap& opacity) noexcept;
// Since the process started.
std::uint64_t section_opacity_micromap_fallbacks() noexcept;

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_OPACITY_MICROMAP_H
