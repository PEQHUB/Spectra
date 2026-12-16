// Root adapter: asset invalidation retires the terrain's proxies, built from the old assets.
void invalidate_resource_generation_scene(std::uint64_t generation) {
    constexpr const char* reason = "resource-pack-generation-changed";
    g_section_palette_admission_lane.begin_resource_transition(
        generation);
    invalidate_render_frame_submission(reason);
    invalidate_present_trace(reason);
    cancel_scene_transition_work(reason);
    retire_all_native_section_proxies_on_world_change(reason);
}
