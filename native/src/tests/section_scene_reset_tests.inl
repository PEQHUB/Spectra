void test_authority_capacity_and_reload_transactions() {
    SectionAuthorityTransactions owner;
    SectionCompileJournal journal;
    auto claim = satisfy(journal, "1,2,-3");
    SectionProxyStore store;
    auto ready = build(journal, store, claim);
    require(owner.advance_resource_generation(journal, 8), "reload advances debt atomically");
    require(!owner.advance_resource_generation(journal, 7), "late reload cannot regress generation");
    require(journal.snapshot().entries[0].resource_generation == 8,
        "reload re-arms debt at the new compile generation");
    cleanup_owner = &owner;
    destroyed = 0;
    auto stale = publish_compiled_section_proxies(journal, store, ready, 4, destroy,
        &owner.publication_mutex());
    require(stale.published == 0 && destroyed == 1, "reload rejects old GPU result with unlocked cleanup");
    cleanup_owner = nullptr;
}

void test_staging_failure_preserves_active_revision_and_handle_ids() {
    SectionCompileJournal journal;
    SectionProxyStore store;
    auto old = satisfy(journal, "1,2,-3");
    auto ready = build(journal, store, old);
    publish_compiled_section_proxies(journal, store, ready, 8, destroy);
    const auto generation = store.generation();
    auto replacement = satisfy(journal, "1,2,-3", 2, 2);
    auto new_section = satisfy(journal, "2,2,-3");
    auto malformed = satisfy(journal, "3,2,-3");
    auto reuse = request(replacement);
    reuse.status.native_hash = "replacement-source";
    auto bad = request(malformed);
    bad.geometry.vertices.pop_back();
    bool failed = false;
    try { stage_compiled_section_proxies(journal, store, {reuse, request(new_section), bad}); }
    catch (const std::runtime_error&) { failed = true; }
    require(failed && store.generation() == generation && store.active_slots().size() == 1,
        "invalid later geometry preserves the committed scene generation");
    require(store.active_slots()[0].palette_sequence_id == old.sequence_id
        && store.active_slots()[0].palette_journal_revision == old.journal_revision
        && store.active_slots()[0].source_hash == "source", "failed batch cannot refresh active metadata");
    auto staged = stage_compiled_section_proxies(journal, store, {request(new_section)});
    require(staged.queued == 1 && staged.pending_slots[0].handle == 2,
        "failed batch cannot consume physical slot identities");
    auto refreshed = stage_compiled_section_proxies(journal, store, {reuse});
    require(refreshed.reused == 1 && store.generation() == generation + 1
        && store.active_slots()[0].source_hash == "replacement-source",
        "successful exact reuse publishes its metadata and generation together");
}

void test_world_clear_fences_retention_and_old_completions() {
    SectionAuthorityTransactions owner;
    SectionCompileJournal journal;
    SectionCompileDesired desired{};
    desired.dimension = "hash:aabbccddeeff0011";
    desired.section_key = "1,2,-3";
    desired.identity_key = desired.dimension + "|" + desired.section_key;
    desired.world_generation = 1;
    desired.resource_generation = 7;
    desired.sequence_id = desired.section_generation = 1;
    require(journal.desire(desired).accepted, "old world debt");
    auto claim = journal.try_claim(7);
    require(claim.has_value(), "old world compile claimed");
    bool invalidated = false;
    owner.clear_world(journal, [&] { invalidated = true; });
    require(invalidated && journal.summary_snapshot().desired_count == 0,
        "world clear drops all debt and invalidates ready work");
    require(journal.finish(*claim, SectionCompileFinishDisposition::satisfied)
        == SectionCompileFinishResult::stale,
        "old completion cannot resurrect ready work after world clear");
    desired.world_generation = 2;
    require(journal.desire(desired).accepted && journal.try_claim(7)->world_generation == 2,
        "destination compile belongs to destination world");
}

void test_transient_rearm_clears_ready_before_new_claims() {
    SectionCompileJournal journal;
    auto old = satisfy(journal, "1,2,-3");
    std::promise<void> entered, release, attempting;
    auto proceed = release.get_future().share();
    bool ready_cleared = false;
    auto reset = std::async(std::launch::async, [&] {
        return journal.rearm_all([&] {
            entered.set_value();
            proceed.wait();
            ready_cleared = true;
        });
    });
    entered.get_future().wait();
    auto compile = std::async(std::launch::async, [&] {
        attempting.set_value();
        auto claim = journal.try_claim(7);
        return claim.has_value() && ready_cleared && claim->journal_revision != old.journal_revision;
    });
    attempting.get_future().wait();
    const bool blocked = compile.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout;
    release.set_value();
    const auto rearmed = reset.get();
    const bool fenced = compile.get();
    require(blocked && rearmed == 1 && fenced, "ready invalidation completes before rearmed debt can become claimed");
}
