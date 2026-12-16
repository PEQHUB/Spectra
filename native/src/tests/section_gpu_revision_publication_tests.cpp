#include "scene_async/section_revision_publication.h"
#include "scene_async/section_authority_transactions.h"
#include "scene/committed_scene_generation.h"
#include "section_scene_test_support.h"

#include <condition_variable>
#include <exception>
#include <future>
#include <iostream>
#include <mutex>
#include <thread>

namespace {
using namespace renderer::scene_async;
using namespace renderer::scene;
using renderer::tests::require;

SectionCompileJournal* cleanup_journal = nullptr;
int destroyed = 0;
bool cleanup_fails = false;
SectionAuthorityTransactions* cleanup_owner = nullptr;

void destroy(NativeSectionProxySlot& slot) {
    std::unique_lock<std::mutex> transaction;
    if (cleanup_owner) transaction = cleanup_owner->acquire();
    if (cleanup_journal) cleanup_journal->summary_snapshot(); // Must be unlocked.
    ++destroyed;
    if (cleanup_fails) throw std::runtime_error("injected cleanup failure");
    slot = {};
}

SectionCompileClaim satisfy(SectionCompileJournal& journal, const char* key,
    std::uint64_t sequence = 1, std::uint64_t section = 1,
    std::uint64_t resource = 7) {
    SectionCompileDesired desired{};
    desired.dimension = "hash:aabbccddeeff0011";
    desired.section_key = key;
    desired.identity_key = desired.dimension + "|" + key;
    desired.world_generation = 1;
    desired.resource_generation = resource;
    desired.section_generation = section;
    desired.sequence_id = sequence;
    desired.content_hash = section;
    require(journal.desire(desired).accepted, "desire accepted");
    auto claim = journal.try_claim(resource);
    require(claim.has_value(), "claim exists");
    require(journal.finish(*claim, SectionCompileFinishDisposition::satisfied)
        == SectionCompileFinishResult::satisfied, "claim satisfied");
    return *claim;
}

SectionProxyStagingRequest request(const SectionCompileClaim& claim) {
    SectionProxyStagingRequest result{};
    result.status = renderer::tests::proxy_status(claim.section_key, "source");
    result.geometry = renderer::tests::proxy_geometry(claim.section_key, "geometry");
    result.palette_identity_key = claim.identity_key;
    result.palette_sequence_id = claim.sequence_id;
    result.palette_resource_generation = claim.resource_generation;
    result.section_generation = claim.section_generation;
    result.world_generation = claim.world_generation;
    result.journal_revision = claim.journal_revision;
    return result;
}

std::vector<NativeSectionProxySlot> build(SectionCompileJournal& journal,
    SectionProxyStore& store, const SectionCompileClaim& claim) {
    auto staged = stage_compiled_section_proxies(journal, store, {request(claim)});
    require(staged.queued == 1, "current stage queued");
    for (auto& slot : staged.pending_slots) renderer::tests::mark_proxy_resources_built(slot);
    return std::move(staged.pending_slots);
}

void test_rearm_between_precheck_and_mutation() {
    SectionCompileJournal journal;
    SectionProxyStore store;
    auto claim = satisfy(journal, "1,2,-3");
    auto ready = build(journal, store, claim);
    require(journal.compiled_ready_current(claim.identity_key, 1, 7, 1, 1,
        claim.journal_revision), "precheck current");
    require(journal.rearm(claim.identity_key), "same-sequence rearm");
    auto staged = stage_compiled_section_proxies(journal, store, {request(claim)});
    require(staged.queued == 0 && staged.skipped == 1
        && staged.cancel_identity_keys.empty(), "stale stage has no effects");
    cleanup_journal = &journal;
    destroyed = 0;
    auto result = publish_compiled_section_proxies(journal, store, ready, 4, destroy);
    require(result.published == 0 && result.discarded == 1
        && destroyed == 1 && ready.empty(), "stale GPU input destroyed once outside lock");
    require(store.active_slots().empty() && store.retired_slots().empty()
        && store.generation() == 0, "stale publication leaves scene untouched");
    require(journal.summary_snapshot().debt_count == 1, "new debt preserved");
    cleanup_journal = nullptr;
}

void test_mixed_batch_and_exact_tuple() {
    SectionCompileJournal journal;
    SectionProxyStore store;
    auto a = satisfy(journal, "1,2,-3");
    auto ready = build(journal, store, a);
    auto b = satisfy(journal, "2,2,-3");
    auto more = build(journal, store, b);
    ready.push_back(std::move(more[0]));
    journal.rearm(a.identity_key);
    cleanup_journal = &journal;
    destroyed = 0;
    auto result = publish_compiled_section_proxies(journal, store, ready, 4, destroy);
    require(result.inserted == 1 && result.discarded == 1 && destroyed == 1,
        "mixed batch commits only current tuple");
    require(store.active_slots()[0].palette_journal_revision == b.journal_revision,
        "GPU publication carries revision");
    auto valid = request(b);
    for (int field = 0; field < 7; ++field) {
        auto invalid = valid;
        switch (field) {
        case 0: invalid.world_generation++; break;
        case 1: invalid.palette_resource_generation++; break;
        case 2: invalid.section_generation++; break;
        case 3: invalid.palette_sequence_id++; break;
        case 4: invalid.journal_revision++; break;
        case 5: invalid.palette_identity_key = "missing"; break;
        case 6: invalid.world_generation = 0; break;
        }
        auto staged = stage_compiled_section_proxies(journal, store, {invalid});
        require(staged.accepted == 0 && staged.skipped == 1, "every tuple field required");
    }
    store.destroy_active(destroy);
    cleanup_journal = nullptr;
}

void test_reuse_refreshes_immutable_scene() {
    SectionCompileJournal journal;
    SectionProxyStore store;
    CommittedSceneGenerationOwner owner;
    auto old = satisfy(journal, "1,2,-3");
    auto ready = build(journal, store, old);
    publish_compiled_section_proxies(journal, store, ready, 4, destroy);
    owner.publish(1, 7, store.generation(), store.access_generation(), store.active_slots());
    auto before = owner.acquire();
    auto current = satisfy(journal, "1,2,-3", 2, 2);
    auto generation = store.generation();
    auto reused = stage_compiled_section_proxies(journal, store, {request(current)});
    require(reused.reused == 1 && store.generation() == generation + 1,
        "same geometry refreshes visible metadata generation");
    require(owner.publish(1, 7, store.generation(), store.access_generation(), store.active_slots())
        == CommittedScenePublishResult::Published, "immutable publication advances");
    require(owner.acquire()->active_slots[0].section_generation == 2
        && before->active_slots[0].section_generation == 1, "old snapshot remains immutable");
    generation = store.generation();
    stage_compiled_section_proxies(journal, store, {request(current)});
    require(store.generation() == generation, "identical tuple does not republish");
    auto replacement = satisfy(journal, "1,2,-3", 3, 3, 8);
    auto staged = stage_compiled_section_proxies(journal, store, {request(replacement)});
    require(staged.queued == 1 && staged.reused == 0
        && store.active_slots()[0].palette_resource_generation == 7,
        "new resource generation cannot relabel old allocation");
    store.destroy_active(destroy);
}

void test_duplicate_reuse_and_exception_ownership() {
    SectionCompileJournal journal;
    SectionProxyStore store;
    auto old = satisfy(journal, "1,2,-3");
    auto ready = build(journal, store, old);
    auto duplicate = ready;
    duplicate[0].handle += 100;
    duplicate[0].blas = {};
    duplicate[0].hit_data = {};
    renderer::tests::mark_proxy_resources_built(duplicate[0]);
    publish_compiled_section_proxies(journal, store, ready, 4, destroy);
    auto current = satisfy(journal, "1,2,-3", 2, 2);
    duplicate[0].palette_sequence_id = 2;
    duplicate[0].section_generation = 2;
    duplicate[0].palette_journal_revision = current.journal_revision;
    auto generation = store.generation();
    cleanup_journal = &journal;
    destroyed = 0;
    auto result = publish_compiled_section_proxies(journal, store, duplicate, 4, destroy);
    require(result.reused == 1 && destroyed == 1 && store.generation() == generation + 1
        && store.active_slots()[0].section_generation == 2, "duplicate refreshes complete tuple");
    auto bad = satisfy(journal, "2,2,-3");
    auto invalid = build(journal, store, bad);
    invalid[0].hit_data.built = false;
    destroyed = 0;
    bool threw = false;
    try { publish_compiled_section_proxies(journal, store, invalid, 4, destroy); }
    catch (const std::runtime_error&) { threw = true; }
    require(threw && destroyed == 1 && store.active_slots().size() == 1,
        "publication exception cleans unconsumed ownership");
    cleanup_journal = nullptr;
    store.destroy_active(destroy);
}

void test_cleanup_failure_preserves_owner() {
    SectionCompileJournal journal;
    SectionProxyStore store;
    auto claim = satisfy(journal, "1,2,-3");
    auto ready = build(journal, store, claim);
    journal.rearm(claim.identity_key);
    cleanup_fails = true;
    bool threw = false;
    try { publish_compiled_section_proxies(journal, store, ready, 4, destroy); }
    catch (const std::runtime_error&) { threw = true; }
    cleanup_fails = false;
    require(threw && store.retired_slots().size() == 1
        && store.retired_slots()[0].blas.built, "failed destruction retains physical owner");
    store.destroy_retired(destroy);
}

void test_publication_serializes_rearm() {
    SectionCompileJournal journal;
    auto claim = satisfy(journal, "1,2,-3");
    SectionCompilePublicationToken token{claim.identity_key, 1, 7, 1, 1, claim.journal_revision};
    std::mutex mutex;
    std::condition_variable cv;
    bool entered = false, attempted = false;
    std::atomic<bool> rearmed = false;
    std::thread writer([&] {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return entered; });
        attempted = true;
        cv.notify_all();
        lock.unlock();
        journal.rearm(claim.identity_key);
        rearmed = true;
    });
    bool protected_commit = false;
    journal.with_compiled_ready_publication_mask({&token, 1}, [&](auto mask, const auto&) {
        std::unique_lock lock(mutex);
        entered = true;
        cv.notify_all();
        cv.wait(lock, [&] { return attempted; });
        protected_commit = mask[0] && !rearmed;
    });
    writer.join();
    require(protected_commit && rearmed, "rearm cannot interleave with publication mutation");
}

void test_resolved_no_surface_is_durable_and_revision_qualified() {
    SectionCompileJournal journal;
    SectionProxyStore store;
    auto old = satisfy(journal, "1,2,-3");
    auto ready = build(journal, store, old);
    publish_compiled_section_proxies(journal, store, ready, 4, destroy);
    journal.rearm(old.identity_key);
    auto claim = journal.try_claim(7);
    require(claim.has_value(), "resolution claim exists");
    require(journal.finish(*claim, SectionCompileFinishDisposition::resolved_no_surface)
        == SectionCompileFinishResult::resolved_no_surface, "verified resolution committed");
    SectionCompilePublicationToken resolution{claim->identity_key, 1, 7, 1, 1,
        claim->journal_revision, true};
    auto retired = retire_resolved_section_proxy(journal, store, resolution,
        claim->dimension, claim->section_key);
    const std::vector<std::string> identities{claim->identity_key};
    require(retired.retired && journal.resolved_without_surface_mask(identities, 1, 7)[0] == 1,
        "retirement preserves no-surface proof rather than tombstoning truth");
    require(!journal.compiled_ready_current(claim->identity_key, 1, 7, 1, 1,
        claim->journal_revision), "no-surface result cannot stage geometry");
    journal.rearm(claim->identity_key);
    require(!retire_resolved_section_proxy(journal, store, resolution,
        claim->dimension, claim->section_key).retired
        && journal.resolved_without_surface_mask(identities, 1, 7)[0] == 0,
        "rearm invalidates no-surface proof");
    auto replacement = journal.try_claim(7);
    require(replacement.has_value(), "a replacement was claimed");
    require(journal.finish(*replacement, SectionCompileFinishDisposition::blocked)
        == SectionCompileFinishResult::blocked, "a terminal failure is counted");
    require(journal.resolved_without_surface_mask(identities, 1, 7)[0] == 1
        && journal.resolved_without_surface_mask(identities, 1, 8)[0] == 0,
        "only the failed resource revision settles");
    store.destroy_retired(destroy);
}
#include "section_scene_reset_tests.inl"
}  // namespace

int main() {
    try {
        test_staging_failure_preserves_active_revision_and_handle_ids();
        test_world_clear_fences_retention_and_old_completions();
        test_transient_rearm_clears_ready_before_new_claims();
        test_rearm_between_precheck_and_mutation();
        test_mixed_batch_and_exact_tuple();
        test_reuse_refreshes_immutable_scene();
        test_duplicate_reuse_and_exception_ownership();
        test_cleanup_failure_preserves_owner();
        test_publication_serializes_rearm();
        test_authority_capacity_and_reload_transactions();
        test_resolved_no_surface_is_durable_and_revision_qualified();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "section_gpu_revision_publication_tests passed\n";
}
