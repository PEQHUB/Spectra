#include "section_palette_admission_lane.h"
#include "mesh/block_render_resolver.h"
#include "scene/native_asset_mesh_table.h"
#include <algorithm>

namespace renderer::scene_async {
std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry>
SectionPaletteAdmissionLane::block_state_registry() const {
    std::lock_guard<std::mutex> lock(assets_mutex_);
    return registry_snapshot_;
}

std::shared_ptr<renderer::texture::TextureStore> SectionPaletteAdmissionLane::textures() const {
    std::lock_guard<std::mutex> lock(assets_mutex_);
    return textures_snapshot_;
}

void SectionPaletteAdmissionLane::set_block_state_registry(
    std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry> registry,
    const std::uint64_t resource_generation) {
    auto transaction = authority_transactions_.acquire();
    if (resource_generation < authority_transactions_.resource_generation_locked()) return;
    {
        std::lock_guard<std::mutex> lock(assets_mutex_);
        registry_snapshot_ = std::move(registry);
        registry_resource_generation_ = resource_generation;
        block_render_cache_snapshot_ = renderer::mesh::make_block_render_resolver_cache();
        native_asset_mesh_cache_snapshot_ =
            renderer::scene::make_native_asset_mesh_table_cache();
    }
    request_asset_prewarm();
    notify_retry_progress();
}


void SectionPaletteAdmissionLane::begin_resource_transition(std::uint64_t generation) {
    if (generation == 0) return;
    authority_transactions_.advance_resource_generation(compile_journal_, generation);
    {
        std::lock_guard<std::mutex> lock(assets_mutex_);
        current_resource_generation_ = std::max(current_resource_generation_, generation);
    }
    notify_work();
}

void SectionPaletteAdmissionLane::set_resource_stack(
    std::shared_ptr<const renderer::asset::ResourcePackStack> stack,
    std::shared_ptr<renderer::texture::TextureStore> textures,
    std::uint64_t generation) {
    begin_resource_transition(generation);
    {
        auto transaction = authority_transactions_.acquire();
        if (generation < authority_transactions_.resource_generation_locked()) return;
        {
        std::lock_guard<std::mutex> lock(assets_mutex_);
        resource_stack_snapshot_ = std::move(stack);
        resource_stack_generation_ = generation;
        current_resource_generation_ = std::max(current_resource_generation_, generation);
        block_render_cache_snapshot_ = renderer::mesh::make_block_render_resolver_cache();
        native_asset_mesh_cache_snapshot_ = renderer::scene::make_native_asset_mesh_table_cache();
        textures_snapshot_ = std::move(textures);
        }
    }
    request_asset_prewarm();
    notify_retry_progress();
}

}  // namespace renderer::scene_async
