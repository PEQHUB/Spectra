#pragma once

inline bool quads_mark_emission(
    const NativeAssetMeshBuildContext& context,
    const std::shared_ptr<const std::vector<asset::BakedQuad>>& quads) {
    return quads != nullptr
        && std::any_of(quads->begin(), quads->end(), [&context](const asset::BakedQuad& quad) {
               return quad.texture != asset::kNoTexture
                   && context.texture_marks_emission(quad.texture);
           });
}

// The registry's blocks' property values (asset::CtmBlockDomains), made
// once per cache.
inline std::shared_ptr<const asset::CtmBlockDomains> ctm_block_domains(
    const seam::DecodedBlockStateRegistry& registry,
    const std::shared_ptr<NativeAssetMeshTableCache>& cache) {
    const auto make = [&registry] {
        auto domains = std::make_shared<asset::CtmBlockDomains>();
        for (const seam::BlockStateEntry& entry : registry.entries) {
            domains->add_state(entry.block_name, asset::parse_variant_key(entry.variant_key));
        }
        return std::shared_ptr<const asset::CtmBlockDomains>(std::move(domains));
    };
    if (!cache) {
        return make();
    }
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (!cache->ctm_domains) {
        cache->ctm_domains = make();
    }
    return cache->ctm_domains;
}

// The connected-texture rules the state's quads meet, if any. A failure
// leaves the state without them.
inline std::shared_ptr<const asset::CtmStateRules> prepare_ctm_state(
    const NativeAssetMeshBuildContext& context,
    const seam::BlockStateEntry& entry,
    const NativePreparedBlockStateMesh& prepared) noexcept {
    if (context.ctm_rules == nullptr || context.ctm_domains == nullptr) {
        return nullptr;
    }
    try {
        std::vector<asset::TextureHandle> sprites;
        const auto add = [&sprites](const std::shared_ptr<const std::vector<asset::BakedQuad>>& quads) {
            if (quads != nullptr) {
                for (const asset::BakedQuad& quad : *quads) {
                    sprites.push_back(quad.texture);
                }
            }
        };
        add(prepared.baked_quads);
        for (const NativePreparedWeightedGroup& group : prepared.weighted_groups) {
            for (const NativePreparedWeightedAlternative& alternative : group.alternatives) {
                add(alternative.baked_quads);
            }
        }
        std::sort(sprites.begin(), sprites.end());
        sprites.erase(std::unique(sprites.begin(), sprites.end()), sprites.end());
        return context.ctm_rules->for_state(
            entry.block_name, asset::parse_variant_key(entry.variant_key), sprites, *context.ctm_domains);
    } catch (...) {
        context.ctm_rules->add_failed_state();
        return nullptr;
    }
}

// The overlay rules that match the state as a block, for the cells beside
// theirs (asset::CtmRules::for_neighbour). A failure leaves it unmatched.
inline std::shared_ptr<const asset::CtmNeighbourMatches> prepare_ctm_neighbour(
    const NativeAssetMeshBuildContext& context,
    const seam::BlockStateEntry& entry) noexcept {
    if (context.ctm_rules == nullptr || context.ctm_domains == nullptr) {
        return nullptr;
    }
    try {
        return context.ctm_rules->for_neighbour(
            entry.block_name, asset::parse_variant_key(entry.variant_key), *context.ctm_domains);
    } catch (...) {
        context.ctm_rules->add_failed_state();
        return nullptr;
    }
}

// What a model lies on of its cell's faces: all its parts together, and of a
// weighted group what every alternative lies on, as any of them may be the
// cell's. Null for nothing.
inline std::shared_ptr<const mesh::ModelFaceCover> prepare_face_cover(
    const NativePreparedBlockStateMesh& prepared) {
    mesh::ModelFaceCover cover{};
    if (prepared.baked_quads != nullptr) {
        for (const asset::BakedQuad& quad : *prepared.baked_quads) {
            mesh::section_add_quad_cover(quad, cover);
        }
    }
    for (const NativePreparedWeightedGroup& group : prepared.weighted_groups) {
        mesh::ModelFaceCover common{};
        for (auto& rows : common.faces) {
            rows.fill(0xFFFFu);
        }
        for (const NativePreparedWeightedAlternative& alternative : group.alternatives) {
            mesh::ModelFaceCover own{};
            if (alternative.baked_quads != nullptr) {
                for (const asset::BakedQuad& quad : *alternative.baked_quads) {
                    mesh::section_add_quad_cover(quad, own);
                }
            }
            for (std::size_t face = 0; face < 6u; ++face) {
                for (std::size_t row = 0; row < 16u; ++row) {
                    common.faces[face][row] &= own.faces[face][row];
                }
            }
        }
        for (std::size_t face = 0; face < 6u; ++face) {
            for (std::size_t row = 0; row < 16u; ++row) {
                cover.faces[face][row] |= common.faces[face][row];
            }
        }
    }
    for (const auto& rows : cover.faces) {
        for (const std::uint16_t row : rows) {
            if (row != 0u) {
                return std::make_shared<const mesh::ModelFaceCover>(cover);
            }
        }
    }
    return nullptr;
}

inline NativePreparedBlockStateMesh prepare_block_state(
    NativeAssetMeshBuildContext& context,
    const seam::DecodedBlockStateRegistry& registry,
    std::uint32_t block_state_id) {
    NativePreparedBlockStateMesh prepared{};
    prepared.block_state_id = block_state_id;

    const seam::BlockStateEntry* entry = registry.lookup(block_state_id);
    if (entry == nullptr) {
        prepared.failed = true;
        ++context.stats.failed_state_count;
        prepared.blocker = "block-state-id-outside-registry";
        return prepared;
    }
    prepared.block_name = entry->block_name;
    prepared.variant_key = entry->variant_key;
    prepared.ctm_neighbour = prepare_ctm_neighbour(context, *entry);
    prepared.solid = entry->solid();
    prepared.light_emission = static_cast<std::uint8_t>(entry->light_emission());
    if (prepared.light_emission > 0) {
        prepared.emitter_group = material::block_emitter_group(entry->block_name);
    }
    if (entry->is_air()) {
        prepared.blocker = "air-block-state";
        return prepared;
    }

    if (entry->invisible()) {
        prepared.blocker = "invisible-block-state"; // static intent only; body closure is independent
        return prepared;
    }
    const std::optional<std::string> blockstates_json =
        blockstates_for(context, entry->block_name);
    if (!blockstates_json.has_value()) {
        prepared.failed = true;
        ++context.stats.failed_state_count;
        prepared.blocker = "blockstates-definition-missing";
        return prepared;
    }

    std::vector<asset::ModelApplication> applications;
    try {
        applications =
            asset::select_model_applications(
                *blockstates_json,
                asset::parse_variant_key(entry->variant_key));
    } catch (...) {
        prepared.failed = true;
        prepared.blocker = "blockstates-selection-failed";
        ++context.stats.failed_state_count;
        return prepared;
    }
    if (applications.empty()) {
        prepared.blocker = "blockstates-selected-empty";
        return prepared;
    }

    try {
        if (applications_have_weighted_choices(applications)) {
            prepared.weighted_groups = prepare_weighted_groups(context, applications);
            prepared.renderable =
                std::any_of(
                    prepared.weighted_groups.begin(),
                    prepared.weighted_groups.end(),
                    [](const NativePreparedWeightedGroup& group) {
                        return std::any_of(
                            group.alternatives.begin(),
                            group.alternatives.end(),
                            [](const NativePreparedWeightedAlternative& alternative) {
                                return alternative.baked_quads != nullptr
                                    && !alternative.baked_quads->empty();
                            });
                    });
            prepared.occludes = weighted_groups_guarantee_full_cube_occlusion(
                prepared.weighted_groups);
        } else {
            prepared.baked_quads = compose_applications(context, applications);
            prepared.renderable =
                prepared.baked_quads != nullptr && !prepared.baked_quads->empty();
            prepared.occludes =
                prepared.renderable && mesh::section_exact_full_cube(*prepared.baked_quads);
        }
    } catch (...) {
        prepared.failed = true;
        prepared.blocker = "block-model-bake-failed";
        prepared.baked_quads.reset();
        prepared.weighted_groups.clear();
        prepared.renderable = false;
        prepared.occludes = false;
        ++context.stats.failed_state_count;
        return prepared;
    }

    // Block.shouldRenderFace: a full-cube model hides its neighbours' faces
    // only when the engine's occlusion shape is a full block too (not glass
    // or leaves), and skips faces against its own block where the engine
    // does.
    prepared.full_cube = prepared.occludes;
    prepared.occludes = prepared.occludes && !entry->not_occluding();
    if (prepared.renderable && !prepared.occludes && entry->can_occlude()) {
        prepared.face_cover = prepare_face_cover(prepared);
    }
    prepared.skip_own_faces = entry->skip_own_faces();
    if (prepared.renderable) {
        prepared.ctm = prepare_ctm_state(context, *entry, prepared);
    }
    // An emitting state glows where its textures' emission maps mark, if
    // any of them has one (GOAL.md G2), else all over: its model's, and the
    // connected-texture tiles its quads can show (a candle's flame).
    if (prepared.renderable && prepared.light_emission > 0 && context.texture_marks_emission) {
        prepared.emission_masked = quads_mark_emission(context, prepared.baked_quads);
        for (const NativePreparedWeightedGroup& group : prepared.weighted_groups) {
            for (const NativePreparedWeightedAlternative& alternative : group.alternatives) {
                prepared.emission_masked =
                    prepared.emission_masked || quads_mark_emission(context, alternative.baked_quads);
            }
        }
        if (!prepared.emission_masked && prepared.ctm != nullptr) {
            prepared.emission_masked = std::any_of(prepared.ctm->tiles.begin(), prepared.ctm->tiles.end(),
                [&context](const asset::TextureHandle tile) { return context.texture_marks_emission(tile); });
        }
    }
    if (prepared.renderable) {
        prepared.blocker.clear();
        ++context.stats.renderable_state_count;
    } else {
        prepared.blocker = "block-model-baked-empty";
    }
    return prepared;
}

// A state the shared cache lacks, prepared once whichever table asks first:
// the others wait for it.
inline std::shared_ptr<const NativePreparedBlockStateMesh> prepare_block_state_cached(
    NativeAssetMeshBuildContext& context,
    const seam::DecodedBlockStateRegistry& registry,
    std::uint32_t block_state_id) {
    if (!context.prepared_cache) {
        return std::make_shared<const NativePreparedBlockStateMesh>(
            prepare_block_state(context, registry, block_state_id));
    }

    {
        std::unique_lock<std::mutex> lock(context.prepared_cache->mutex);
        for (;;) {
            const auto cached =
                context.prepared_cache->prepared_by_state_id.find(block_state_id);
            if (cached != context.prepared_cache->prepared_by_state_id.end()) {
                ++context.prepared_cache->stats.prepared_hit_count;
                ++context.stats.shared_prepared_state_hit_count;
                if (cached->second->renderable) {
                    ++context.stats.renderable_state_count;
                }
                if (cached->second->failed) {
                    ++context.stats.failed_state_count;
                }
                context.stats.weighted_group_count += cached->second->weighted_groups.size();
                return cached->second;
            }
            const auto [loading_it, inserted] =
                context.prepared_cache->loading_state_ids.insert(block_state_id);
            if (inserted) {
                (void)loading_it;
                ++context.prepared_cache->stats.prepared_uncached_lookup_count;
                break;
            }
            context.prepared_cache->changed.wait(lock);
        }
    }

    std::shared_ptr<const NativePreparedBlockStateMesh> prepared;
    try {
        prepared = std::make_shared<const NativePreparedBlockStateMesh>(
            prepare_block_state(context, registry, block_state_id));
    } catch (...) {
        std::lock_guard<std::mutex> lock(context.prepared_cache->mutex);
        context.prepared_cache->loading_state_ids.erase(block_state_id);
        context.prepared_cache->changed.notify_all();
        throw;
    }

    {
        std::lock_guard<std::mutex> lock(context.prepared_cache->mutex);
        context.prepared_cache->prepared_by_state_id.emplace(block_state_id, prepared);
        context.prepared_cache->loading_state_ids.erase(block_state_id);
        ++context.prepared_cache->stats.prepared_store_count;
        if (prepared->renderable && prepared->light_emission > 0 && !prepared->emission_masked) {
            ++context.prepared_cache->stats.unmapped_emitter_state_count;
        }
        ++context.stats.prepared_state_store_count;
        context.prepared_cache->changed.notify_all();
    }
    return prepared;
}

