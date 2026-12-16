SectionProxyStagingResult SectionProxyStore::stage(
    std::vector<SectionProxyStagingRequest> requests) {
    std::uint64_t staging_generation = generation_;
    std::uint64_t staging_access_generation = access_generation_;
    std::uint64_t staging_next_handle = next_handle_;
    auto result = stage_native_section_proxy_slots(
        active_slots_,
        std::move(requests),
        staging_next_handle,
        staging_generation,
        staging_access_generation,
        &index());
    next_handle_ = staging_next_handle;
    if (result.active_metadata_changed) ++generation_;
    for (const std::size_t index : result.reused_indices) {
        note_record_changed(index);
    }
    return result;
}

