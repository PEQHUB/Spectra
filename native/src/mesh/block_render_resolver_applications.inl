#pragma once

BlockModelResolver make_block_render_resolver(const seam::DecodedBlockStateRegistry& registry,
                                              BlockStatesSource blockstates_source) {
    return make_block_render_resolver(
        registry,
        std::move(blockstates_source),
        make_block_render_resolver_cache());
}

BlockModelResolver make_block_render_resolver(
    const seam::DecodedBlockStateRegistry& registry,
    BlockStatesSource blockstates_source,
    std::shared_ptr<BlockRenderResolverCache> cache) {

    if (!cache) {
        cache = make_block_render_resolver_cache();
    }
    return [&registry,
            blockstates_source = std::move(blockstates_source),
            cache = std::move(cache)](
               std::uint32_t block_state_id)
               -> std::optional<std::vector<asset::ModelApplication>> {
        {
            std::unique_lock<std::mutex> lock(cache->mutex);
            for (;;) {
                const auto cached = cache->applications_by_state_id.find(block_state_id);
                if (cached != cache->applications_by_state_id.end()) {
                    ++cache->stats.application_hit_count;
                    return cached->second;
                }
                const auto [loading_it, inserted] =
                    cache->loading_state_ids.insert(block_state_id);
                if (inserted) {
                    (void)loading_it;
                    ++cache->stats.application_uncached_lookup_count;
                    break;
                }
                cache->changed.wait(lock);
            }
        }

        try {
            ModelApplications selected;
            const seam::BlockStateEntry* entry = registry.lookup(block_state_id);
            if (entry == nullptr) throw std::runtime_error("block-state-id-outside-registry");
            if (!entry->is_air() && !entry->invisible()) {
                const auto definition = load_blockstates_definition(cache, entry->block_name, blockstates_source);
                if (!definition) throw std::runtime_error("blockstates-definition-missing:" + entry->block_name);
                auto applications = asset::select_model_applications(*definition, asset::parse_variant_key(entry->variant_key));
                if (!applications.empty()) selected = std::move(applications);
            }
            {
                std::lock_guard<std::mutex> lock(cache->mutex);
                cache->applications_by_state_id[block_state_id] = selected;
                cache->loading_state_ids.erase(block_state_id);
                ++cache->stats.application_store_count;
                cache->changed.notify_all();
            }
            return selected;
        } catch (...) {
            std::lock_guard<std::mutex> lock(cache->mutex);
            cache->loading_state_ids.erase(block_state_id);
            cache->changed.notify_all();
            throw;
        }
    };
}

