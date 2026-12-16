#include "scene_frame_root.h"

#include <utility>

namespace renderer::scene {

renderer::frame::WorldRtDescriptorRootSnapshot build_scene_frame_descriptor_root(
    const SceneFrameRoot& root,
    const VkBuffer section_table,
    const VkDeviceSize section_table_range,
    const std::uint64_t section_table_generation,
    std::shared_ptr<const renderer::frame::WorldRtLightingGpuBindingSnapshot> lighting,
    std::shared_ptr<const renderer::frame::WorldRtTlasGpuBindingSnapshot> tlas) {
    renderer::frame::WorldRtDescriptorRootSnapshot snapshot{};
    snapshot.identity.world_generation = root.generations.world_generation;
    snapshot.identity.dimension_id_hash = root.generations.dimension_id_hash;
    snapshot.identity.resource_generation = root.generations.resource_generation;
    snapshot.identity.static_scene_generation =
        root.generations.static_scene_generation;
    snapshot.identity.section_table_generation = section_table_generation;
    if (lighting != nullptr) {
        snapshot.identity.lighting_allocation_generation =
            lighting->allocation_generation;
    }
    if (tlas != nullptr) {
        snapshot.identity.tlas_allocation_generation = tlas->allocation_generation;
        snapshot.identity.tlas_content_generation = tlas->content_generation;
        snapshot.identity.blas_instance_count = tlas->instance_count;
    }
    snapshot.section_table = section_table;
    snapshot.section_table_range = section_table_range;
    snapshot.lighting = std::move(lighting);
    snapshot.tlas = std::move(tlas);
    return snapshot;
}

}  // namespace renderer::scene
