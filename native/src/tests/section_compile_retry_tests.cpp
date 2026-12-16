#include "scene_async/section_compile_journal.h"
#include "scene_async/section_palette_ready_queue.h"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {
using namespace renderer::scene_async;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

SectionCompileDesired desired(const std::string& key, std::uint64_t sequence = 1) {
    SectionCompileDesired value{};
    value.dimension = "overworld";
    value.section_key = key;
    value.identity_key = "overworld|" + key;
    value.world_generation = 1;
    value.resource_generation = 7;
    value.section_generation = sequence;
    value.sequence_id = sequence;
    value.content_hash = sequence;
    return value;
}

void test_retries_wait_for_progress_and_preserve_accounting() {
    SectionCompileJournal journal;
    require(journal.desire(desired("retry")).accepted, "initial debt accepted");
    for (int cycle = 0; cycle < 3; ++cycle) {
        auto claim = journal.try_claim(7);
        require(claim.has_value(), "retry debt claimable");
        require(journal.finish(*claim, SectionCompileFinishDisposition::retry)
            == SectionCompileFinishResult::retry_wait, "failure waits without progress");
        const auto waiting = journal.summary_snapshot();
        require(waiting.debt_count == 0 && waiting.in_flight_count == 0
            && waiting.retry_wait_count == 1, "retry wait accounting exact");
        require(!journal.try_claim(7), "no polling retry before progress");
        journal.advance_retry_epoch();
        const auto rearmed = journal.summary_snapshot();
        require(rearmed.debt_count == 1 && rearmed.retry_wait_count == 0,
            "progress after finish rearms waiter");
    }
    auto claim = journal.try_claim(7);
    require(claim.has_value(), "final debt claimable");
    journal.finish(*claim, SectionCompileFinishDisposition::satisfied);
    const auto done = journal.summary_snapshot();
    require(done.debt_count == 0 && done.in_flight_count == 0
        && done.retry_wait_count == 0 && done.satisfied_count == 1
        && done.claim_total_count == 4, "repeated retries converge without lost debt");
}

void test_progress_before_finish_is_not_lost() {
    SectionCompileJournal journal;
    journal.desire(desired("race"));
    auto claim = journal.try_claim(7);
    require(claim.has_value(), "race claimed");
    journal.advance_retry_epoch();
    require(journal.finish(*claim, SectionCompileFinishDisposition::retry)
        == SectionCompileFinishResult::requeued, "in-flight progress preserves retry");
    auto retry = journal.try_claim(7);
    require(retry.has_value() && retry->claim_id != claim->claim_id,
        "race immediately claimable with fresh claim identity");
}

void test_progress_cannot_resurrect_superseded_or_removed_claims() {
    SectionCompileJournal journal;
    journal.desire(desired("edited"));
    auto old = journal.try_claim(7);
    require(old.has_value(), "old edit claimed");
    journal.advance_retry_epoch();
    journal.desire(desired("edited", 2));
    require(journal.finish(*old, SectionCompileFinishDisposition::retry)
        == SectionCompileFinishResult::stale, "old retry cannot replace newer content");
    auto current = journal.try_claim(7);
    require(current.has_value() && current->section_generation == 2, "new edit survives");
    journal.tombstone(current->identity_key, current->sequence_id);
    journal.advance_retry_epoch();
    require(journal.finish(*current, SectionCompileFinishDisposition::satisfied)
        == SectionCompileFinishResult::stale, "a removed claim finishes nothing");
    require(!journal.try_claim(7) && journal.summary_snapshot().desired_count == 0,
        "progress cannot resurrect tombstoned work");
}

void test_capacity_rejection_preserves_existing_debt() {
    const auto first = desired("alpha");
    const auto second = desired("bravo", 2);
    const auto bytes = sizeof(SectionCompileDesired) + first.dimension.size()
        + first.section_key.size() + first.identity_key.size();
    for (bool limit_bytes : {false, true}) {
        SectionCompileJournal journal(limit_bytes ? 8 : 1,
            limit_bytes ? bytes : SectionCompileJournal::kDefaultMetadataByteCapacity);
        require(journal.desire(first).accepted, "first limited debt accepted");
        const auto rejected = journal.desire(second);
        require(!rejected.accepted && rejected.capacity_full, "capacity failure explicit");
        const auto retained = journal.snapshot();
        require(retained.desired_count == 1 && retained.debt_count == 1
            && retained.entries.front().identity_key == first.identity_key
            && retained.metadata_bytes == bytes, "rejection preserves debt and byte accounting");
        require(journal.tombstone(first.identity_key, first.sequence_id), "removal releases metadata");
        require(journal.desire(second).accepted, "capacity reusable after removal");
    }
}

SectionPaletteReadyAdmission ready(const std::string& key, std::uint64_t sequence) {
    SectionPaletteReadyAdmission value{};
    value.dimension = "overworld";
    value.section_key = key;
    value.identity_key = "overworld|" + key;
    value.sequence_id = sequence;
    value.resource_generation = 7;
    value.admission.available = true;
    value.admission.geometry.quad_count = 1;
    value.admission.geometry.vertices.resize(18);
    return value;
}

void test_nonblocking_full_push_preserves_content_and_accounting() {
    SectionPaletteReadyQueue queue(1, 1024, 4096);
    require(queue.push(ready("first", 1)).accepted, "default push accepts");
    const auto before = queue.counts_snapshot();
    require(!queue.push(ready("second", 2), false).accepted, "full push returns rejection");
    const auto after = queue.counts_snapshot();
    require(after.ready_count == before.ready_count && after.ready_total_count == before.ready_total_count
        && after.ready_primitive_count == before.ready_primitive_count
        && after.ready_payload_byte_count == before.ready_payload_byte_count
        && after.capacity_wait_count == before.capacity_wait_count, "rejected push leaves queue unchanged");
    require(queue.push(ready("first", 3), false).accepted, "replacement fits full queue");
    require(!queue.remove_older("overworld|first", 3), "equal stamp prunes nothing");
    auto drained = queue.drain(1);
    require(drained.size() == 1 && drained.front().section_key == "first"
        && drained.front().sequence_id == 3,
        "accepted replacement retains its content");
    require(!queue.push(ready("second", 2), false).accepted, "drain retains detached capacity");
    drained.front().admission = {};
    require(queue.release_reservation(drained.front().reservation), "consumption releases capacity");
    require(queue.push(ready("second", 2), false).accepted, "consumption permits nonblocking retry");
    require(queue.remove_older("overworld|second", 3), "older removal reports released capacity");
    require(queue.push(ready("second", 4), false).accepted, "pruned slot reusable");
    require(queue.remove_stale("overworld|second", 4), "tombstone reports capacity release");
}

}  // namespace

int main() {
    try {
        test_retries_wait_for_progress_and_preserve_accounting();
        test_progress_before_finish_is_not_lost();
        test_progress_cannot_resurrect_superseded_or_removed_claims();
        test_capacity_rejection_preserves_existing_debt();
        test_nonblocking_full_push_preserves_content_and_accounting();
    } catch (const std::exception& error) {
        std::cerr << "section_compile_retry_tests failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
