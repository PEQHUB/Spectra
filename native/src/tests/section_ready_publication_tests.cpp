#include "scene_async/section_compile_journal.h"
#include "scene_async/section_palette_ready_queue.h"
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {
using namespace renderer::scene_async;
static_assert(!std::is_copy_constructible_v<SectionPaletteReadyAdmission>);
static_assert(std::is_nothrow_move_assignable_v<SectionPaletteReadyAdmission>);
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
SectionCompileDesired desired(const std::string& key, std::uint64_t sequence = 1,
    std::uint64_t world = 1, std::uint64_t resource = 7,
    std::uint64_t section = 11, std::uint64_t hash = 101) {
    SectionCompileDesired value{};
    value.dimension = "overworld";
    value.section_key = key;
    value.identity_key = "overworld|" + key;
    value.world_generation = world;
    value.resource_generation = resource;
    value.section_generation = section;
    value.sequence_id = sequence;
    value.content_hash = hash;
    return value;
}
SectionPaletteReadyAdmission ready(const std::string& key,
    std::uint64_t sequence = 1, int quads = 1, std::size_t vertex_floats = 18) {
    SectionPaletteReadyAdmission value{};
    value.dimension = "overworld";
    value.section_key = key;
    value.identity_key = "overworld|" + key;
    value.sequence_id = sequence;
    value.resource_generation = 7;
    value.section_generation = 11;
    value.admission.available = true;
    value.admission.geometry.quad_count = quads;
    value.admission.geometry.vertices.resize(vertex_floats);
    return value;
}
SectionPaletteReadyAdmission ready_from_claim(const SectionCompileClaim& claim,
    std::size_t vertex_floats = 18) {
    auto value = ready(claim.section_key, claim.sequence_id, 1, vertex_floats);
    value.dimension = claim.dimension;
    value.identity_key = claim.identity_key;
    value.world_generation = claim.world_generation;
    value.journal_revision = claim.journal_revision;
    value.resource_generation = claim.resource_generation;
    value.section_generation = claim.section_generation;
    return value;
}
bool compiled_current(const SectionCompileJournal& journal, const SectionPaletteReadyAdmission& value) {
    return journal.compiled_ready_current(value.identity_key, value.world_generation,
        value.resource_generation, value.section_generation, value.sequence_id, value.journal_revision);
}
void test_drain_refill_and_nonblocking_transfer() {
    SectionPaletteReadyQueue queue(2, 4, 256);
    require(queue.push(ready("a", 1)).accepted, "first ready accepted");
    require(queue.push(ready("b", 2)).accepted, "second ready accepted");
    auto detached = queue.drain(1);
    require(detached.size() == 1 && detached.front().section_key == "a", "drain detaches one payload");
    const auto held = queue.counts_snapshot();
    require(held.ready_count == 1 && held.detached_reserved_count == 1
        && held.ready_primitive_count == 2 && held.detached_reserved_primitive_count == 2
        && held.ready_payload_byte_count == 72 && held.detached_reserved_payload_byte_count == 72,
        "drain atomically transfers exact count and payload charges");
    require(!queue.push(ready("c", 3), false).accepted, "refill cannot steal detached capacity");
    require(!queue.requeue_front(std::move(detached)), "front transfer frees no capacity");
    const auto returned = queue.counts_snapshot();
    require(returned.ready_count == 2 && returned.detached_reserved_count == 0
        && returned.ready_primitive_count == 4 && returned.ready_payload_byte_count == 144,
        "front requeue restores exact queued charges");
    auto back = queue.drain(1);
    require(back.size() == 1 && !queue.requeue_back(std::move(back)), "back transfer frees no capacity");
}
void test_detached_count_primitive_byte_and_oversized_limits() {
    {
        SectionPaletteReadyQueue queue(1, 0, 0);
        require(queue.push(ready("count")).accepted, "count fixture accepted");
        auto held = queue.drain(1);
        require(!queue.push(ready("next", 2), false).accepted, "detached item consumes count capacity");
        held.front().admission = {};
        require(queue.release_reservation(held.front().reservation), "consumption releases reservation");
        require(!queue.release_reservation(held.front().reservation), "reservation releases exactly once");
        require(queue.push(ready("next", 2), false).accepted, "released count capacity reusable");
    }
    {
        SectionPaletteReadyQueue queue(2, 2, 0);
        require(queue.push(ready("primitive")).accepted, "primitive fixture accepted");
        auto held = queue.drain(1);
        require(!queue.push(ready("next", 2), false).accepted, "detached primitive charge bounded");
    }
    {
        SectionPaletteReadyQueue queue(2, 0, 71);
        require(queue.push(ready("bytes")).accepted, "bounded byte-oversized singleton accepted");
        auto held = queue.drain(1);
        require(!queue.push(ready("next", 2), false).accepted, "detached bytes prevent second oversized singleton");
    }
    {
        SectionPaletteReadyQueue queue(2, 1, 71);
        require(queue.push(ready("oversized")).accepted, "single oversized admission makes progress");
        auto held = queue.drain(1);
        require(!queue.push(ready("second", 2), false).accepted, "oversized rule uses combined count");
        held.clear();
        const auto released = queue.counts_snapshot();
        require(released.detached_reserved_count == 0 && released.detached_reserved_primitive_count == 0
            && released.detached_reserved_payload_byte_count == 0, "destruction releases all moved costs");
        require(queue.push(ready("second", 2), false).accepted, "destroyed singleton capacity reusable");
    }
}
void test_clear_invalidates_detached_lease_and_preserves_new_epoch() {
    SectionPaletteReadyQueue queue(2, 8, 1024);
    require(queue.push(ready("old", 1)).accepted, "old item accepted");
    auto stale = queue.drain(1);
    queue.clear();
    require(queue.push(ready("new", 2)).accepted, "new epoch accepts fresh work");
    require(!queue.requeue_front(std::move(stale)), "old epoch cannot resurrect cleared work");
    const auto snapshot = queue.counts_snapshot();
    require(snapshot.ready_count == 1 && snapshot.detached_reserved_count == 0
        && snapshot.ready_primitive_count == 2 && snapshot.ready_payload_byte_count == 72,
        "stale release cannot alter new accounting");
}
void test_queue_and_cross_queue_lease_lifetimes() {
    std::optional<SectionPaletteReadyAdmission> held;
    {
        SectionPaletteReadyQueue queue;
        require(queue.push(ready("lifetime")).accepted, "lifetime item accepted");
        auto detached = queue.drain(1);
        held.emplace(std::move(detached.front()));
    }
    held.reset();
    SectionPaletteReadyQueue source, destination;
    require(source.push(ready("foreign")).accepted, "foreign fixture accepted");
    auto foreign = source.drain(1);
    bool rejected = false;
    try { (void)destination.requeue_back(std::move(foreign)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && destination.counts_snapshot().ready_count == 0, "foreign lease rejected without destination mutation");
    require(source.counts_snapshot().detached_reserved_count == 0, "foreign rejection releases origin charge");
}
void test_ready_tuple_order_includes_world_and_journal_revision() {
    SectionPaletteReadyQueue queue;
    auto old = ready("same", 9);
    old.world_generation = 3; old.journal_revision = 40;
    require(queue.push(std::move(old), false).accepted, "old tuple accepted");
    auto current = ready("same", 9, 2, 36);
    current.world_generation = 4; current.journal_revision = 41;
    require(queue.push(std::move(current), false).accepted, "new world replaces same sequence");
    auto revision = ready("same", 9, 3, 54);
    revision.world_generation = 4; revision.journal_revision = 42;
    require(queue.push(std::move(revision), false).accepted, "new revision replaces same world and sequence");
    auto stale = ready("same", 9);
    stale.world_generation = 4; stale.journal_revision = 41;
    require(!queue.push(std::move(stale), false).accepted, "old revision rejected explicitly");
    auto result = queue.drain(1);
    require(result.size() == 1 && result.front().world_generation == 4
        && result.front().journal_revision == 42 && result.front().admission.geometry.quad_count == 3,
        "latest tuple retains its own payload");
}
void test_stop_and_explicit_unreserved_capacity_failure() {
    SectionPaletteReadyQueue queue(1, 0, 0);
    queue.request_stop();
    require(!queue.push(ready("stopped"), false).accepted, "stop rejects even an empty queue");
    queue.reset_stop_requested();
    require(queue.push(ready("held")).accepted, "reset enables admission");
    auto held = queue.drain(1);
    queue.request_stop();
    require(queue.requeue_back(std::move(held)), "stopped return releases real capacity");
    require(queue.counts_snapshot().detached_reserved_count == 0 && queue.counts_snapshot().ready_count == 0,
        "stopped return cannot resurrect work");
    queue.reset_stop_requested();
    require(queue.push(ready("occupant")).accepted, "occupant accepted");
    std::deque<SectionPaletteReadyAdmission> unreserved;
    unreserved.push_back(ready("overflow"));
    bool rejected = false;
    try { queue.requeue_front(std::move(unreserved)); }
    catch (const std::length_error&) { rejected = true; }
    require(rejected && queue.counts_snapshot().ready_count == 1, "unreserved overflow fails without waiting or displacing content");
}
void test_obsolete_return_reports_actual_capacity_progress() {
    SectionPaletteReadyQueue queue(2, 0, 0);
    require(queue.push(ready("same", 1)).accepted, "old fixture accepted");
    auto obsolete = queue.drain(1);
    require(queue.push(ready("same", 2), false).accepted, "newer queued fixture accepted");
    require(queue.requeue_back(std::move(obsolete)), "discarded old lease reports actual progress");
    require(queue.counts_snapshot().ready_count == 1 && queue.counts_snapshot().detached_reserved_count == 0,
        "obsolete return releases only detached ownership");
    auto current = queue.drain(1);
    require(current.size() == 1 && current.front().sequence_id == 2, "newer queued content preserved");
}
void test_superseded_claim_finishes_nothing() {
    SectionCompileJournal journal;
    require(journal.desire(desired("stale")).accepted, "stale fixture accepted");
    const auto claim = journal.try_claim(7);
    require(claim.has_value(), "stale fixture claimed");
    require(journal.desire(desired("stale", 2, 1, 7, 12, 102)).accepted, "new desire supersedes claim");
    require(journal.finish(*claim, SectionCompileFinishDisposition::satisfied)
        == SectionCompileFinishResult::stale, "stale claim finishes nothing");
}
// The journal finishes a claim, then the worker queues its mesh.
bool hand_off(SectionCompileJournal& journal, SectionPaletteReadyQueue& queue,
    const SectionCompileClaim& claim, SectionPaletteReadyAdmission admission) {
    return journal.finish(claim, SectionCompileFinishDisposition::satisfied)
            == SectionCompileFinishResult::satisfied
        && queue.push(std::move(admission), false).accepted;
}
void test_handoff_tuple_stays_current_only_for_its_journal_revision() {
    SectionCompileJournal journal;
    SectionPaletteReadyQueue queue;
    require(journal.desire(desired("tuple")).accepted, "tuple accepted");
    auto claim = journal.try_claim(7);
    require(claim.has_value(), "tuple claimed");
    require(hand_off(journal, queue, *claim, ready_from_claim(*claim)), "handoff completes claim");
    auto ready_item = queue.drain(1);
    require(ready_item.size() == 1 && compiled_current(journal, ready_item.front()), "handed-off tuple current");
    require(journal.rearm("overworld|tuple"), "rearm revises journal");
    require(!compiled_current(journal, ready_item.front()), "rearm invalidates identical ready tuple");
    auto rearmed = journal.try_claim(7);
    require(rearmed.has_value() && rearmed->sequence_id == claim->sequence_id, "rearm retains sequence");
    require(hand_off(journal, queue, *rearmed, ready_from_claim(*rearmed, 36)),
        "new revision handoff succeeds");
    auto current = queue.drain(1);
    require(current.size() == 1 && compiled_current(journal, current.front())
        && current.front().admission.geometry.vertices.size() == 36, "current revision keeps its payload");
    require(journal.desire(desired("tuple", 1, 1, 8, 11, 101)).changed, "resource change revises desire");
    require(!compiled_current(journal, current.front()), "resource change invalidates detached tuple");
    auto resource_claim = journal.try_claim(8);
    require(resource_claim.has_value(), "resource debt claimed");
    require(hand_off(journal, queue, *resource_claim, ready_from_claim(*resource_claim)),
        "resource handoff succeeds");
    auto resource_item = queue.drain(1);
    require(resource_item.size() == 1, "resource ready detached");
    require(journal.desire(desired("tuple", 1, 2, 9, 11, 101)).changed, "world change revises desire");
    require(!compiled_current(journal, resource_item.front()), "world change invalidates former tuple");
}
void test_mesh_queued_after_a_newer_change_is_never_current() {
    SectionCompileJournal journal;
    SectionPaletteReadyQueue queue;
    require(journal.desire(desired("barrier")).accepted, "barrier accepted");
    const auto claim = journal.try_claim(7);
    require(claim.has_value(), "barrier claimed");
    require(journal.finish(*claim, SectionCompileFinishDisposition::satisfied)
        == SectionCompileFinishResult::satisfied, "the claim finishes");
    require(journal.desire(desired("barrier", 1, 1, 8, 11, 101)).changed,
        "a newer change lands before the mesh is queued");
    require(queue.push(ready_from_claim(*claim), false).accepted, "the older mesh still queues");
    auto detached = queue.drain(1);
    require(detached.size() == 1 && !compiled_current(journal, detached.front()),
        "publication sees the older mesh as stale");
}
}  // namespace
int main() {
    try {
        test_drain_refill_and_nonblocking_transfer();
        test_detached_count_primitive_byte_and_oversized_limits();
        test_clear_invalidates_detached_lease_and_preserves_new_epoch();
        test_queue_and_cross_queue_lease_lifetimes();
        test_ready_tuple_order_includes_world_and_journal_revision();
        test_stop_and_explicit_unreserved_capacity_failure();
        test_obsolete_return_reports_actual_capacity_progress();
        test_superseded_claim_finishes_nothing();
        test_handoff_tuple_stays_current_only_for_its_journal_revision();
        test_mesh_queued_after_a_newer_change_is_never_current();
    } catch (const std::exception& error) {
        std::cerr << "section_ready_publication_tests failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
