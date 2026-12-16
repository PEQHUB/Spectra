#include "scene_async/section_compile_journal.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

void require(const bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

renderer::scene_async::SectionCompileDesired desired(
    std::string identity,
    const std::uint64_t sequence,
    const std::uint64_t section_generation,
    const std::uint64_t resource_generation = 7,
    const std::uint64_t content_hash = 1) {
    renderer::scene_async::SectionCompileDesired value{};
    value.dimension = "overworld";
    value.section_key = identity;
    value.identity_key = "overworld|" + identity;
    value.world_generation = 1;
    value.resource_generation = resource_generation;
    value.section_generation = section_generation;
    value.sequence_id = sequence;
    value.content_hash = content_hash;
    value.section_x = static_cast<int>(sequence);
    return value;
}

renderer::scene_async::SectionCompileDesired at(
    std::string identity, const std::uint64_t sequence, const int x, const int y, const int z) {
    auto value = desired(std::move(identity), sequence, sequence);
    value.section_x = x;
    value.section_y = y;
    value.section_z = z;
    return value;
}

renderer::scene_async::SectionCompileCamera camera_at(
    const std::uint64_t sequence, const int x, const int y, const int z) {
    return renderer::scene_async::SectionCompileCamera{sequence, 0, x, y, z, 2};
}

std::int64_t horizontal(const int x, const int z, const renderer::scene_async::SectionCompileCamera& camera) {
    const std::int64_t dx = x - camera.section_x;
    const std::int64_t dz = z - camera.section_z;
    return dx * dx + dz * dz;
}

void satisfy(
    renderer::scene_async::SectionCompileJournal& journal,
    const renderer::scene_async::SectionCompileClaim& claim) {
    require(
        journal.finish(
            claim,
            renderer::scene_async::SectionCompileFinishDisposition::satisfied)
            == renderer::scene_async::SectionCompileFinishResult::satisfied,
        "claim satisfies");
}

void test_claims_take_the_debt_nearest_the_camera() {
    renderer::scene_async::SectionCompileJournal journal;
    require(journal.desire(at("far", 1, 9, 0, 0)).accepted, "far debt accepted");
    require(journal.desire(at("high", 2, 1, 5, 0)).accepted, "high debt accepted");
    require(journal.desire(at("low", 3, 1, -1, 0)).accepted, "low debt accepted");
    require(journal.desire(at("diagonal", 4, 1, 0, 1)).accepted, "diagonal debt accepted");
    require(journal.desire(at("west", 5, -6, 0, 0)).accepted, "west debt accepted");
    auto other_assets = at("other-assets", 6, 0, 0, 0);
    other_assets.resource_generation = 8;
    require(journal.desire(other_assets).accepted, "other assets debt accepted");

    const auto camera = camera_at(10, 0, 0, 0);
    const auto first = journal.try_claim(7, camera);
    require(first.has_value() && first->section_key == "low", "nearest column, nearest height");
    require(first->terrain_work_rank.ring_rank == 1
        && first->terrain_work_rank.priority_origin_epoch == 10, "claim ranked around the camera");
    const auto second = journal.try_claim(7, camera);
    require(second.has_value() && second->section_key == "high", "column before height");
    const auto third = journal.try_claim(7, camera);
    require(third.has_value() && third->section_key == "diagonal", "next column out");

    // The camera moved: the remaining debt orders around it, nothing re-ranked.
    const auto fourth = journal.try_claim(7, camera_at(12, -6, 0, 0));
    require(fourth.has_value() && fourth->section_key == "west", "moved camera claims nearest");
    auto elsewhere = camera;
    elsewhere.dimension_hash = 5;
    require(journal.desire(at("newer", 7, 9, 0, 1)).accepted, "newer debt accepted");
    const auto fifth = journal.try_claim(7, elsewhere);
    require(fifth.has_value() && fifth->section_key == "far", "no debt in the camera's dimension: oldest");
    const auto sixth = journal.try_claim(7);
    require(sixth.has_value() && sixth->section_key == "newer", "no camera: oldest");
    require(!journal.try_claim(7, camera).has_value(), "other assets' debt is never claimed");
    const auto seventh = journal.try_claim(8, camera);
    require(seventh.has_value() && seventh->section_key == "other-assets", "its own assets claim it");
    require(journal.summary_snapshot().debt_count == 0, "all debt claimed once");
}

// A limited residency horizon holds debt beyond it back, the oldest-debt
// fallback included, until the camera comes within reach of it. CPU completion
// alone does not make a section resident or admit its replacement beyond it.
void test_claims_stay_within_the_residency_horizon() {
    renderer::scene_async::SectionCompileJournal journal;
    require(journal.desire(at("compiled", 1, 9, 1, 1)).accepted, "initial debt accepted");
    const auto first = journal.try_claim(7);
    require(first.has_value(), "section claimed");
    satisfy(journal, *first);
    require(journal.desire(at("beyond", 2, 9, 0, 0)).accepted, "beyond debt accepted");
    require(journal.desire(at("edge", 3, 4, 0, -4)).accepted, "edge debt accepted");
    require(journal.desire(at("compiled", 4, 9, 1, 1)).accepted, "replacement accepted");
    auto camera = camera_at(10, 0, 0, 0);
    camera.max_ring_chunks = 4;
    const auto edge = journal.try_claim(7, camera);
    require(edge.has_value() && edge->section_key == "edge", "debt on the horizon is claimed");
    require(!journal.try_claim(7, camera).has_value(),
        "unpublished sections and their replacements wait beyond the horizon");
    camera = camera_at(11, 5, 0, 0);
    camera.max_ring_chunks = 4;
    const auto beyond = journal.try_claim(7, camera);
    require(beyond.has_value() && beyond->section_key == "beyond", "the camera brought it within");
    const auto replacement = journal.try_claim(7, camera);
    require(replacement.has_value() && replacement->section_key == "compiled",
        "the camera also brought the unpublished replacement within reach");
}

// A section the GPU budget refused waits for retry progress (room in the
// budget) instead of being meshed and refused again at once.
// Far from the camera the rock waits for the surfaces in view; beside it, it does not.
void test_claims_take_the_surface_before_what_is_underground() {
    renderer::scene_async::SectionCompileJournal journal;
    const auto section = [&](std::string name, const std::uint64_t sequence, const int x, const bool underground) {
        auto value = at(std::move(name), sequence, x, 0, 0);
        if (underground) {
            value.base_terrain_work_rank.flags |= renderer::seam::kTerrainWorkFlagUnderground;
        }
        require(journal.desire(value).accepted, "debt accepted");
    };
    section("near rock", 1, 1, true);
    section("rock", 2, 10, true);
    section("far surface", 3, 30, false);
    const auto camera = camera_at(10, 0, 0, 0);
    const auto first = journal.try_claim(7, camera);
    require(first.has_value() && first->section_key == "near rock", "underground beside the camera first");
    const auto second = journal.try_claim(7, camera);
    require(second.has_value() && second->section_key == "far surface", "a far surface before nearer rock");
    const auto third = journal.try_claim(7, camera);
    require(third.has_value() && third->section_key == "rock", "the rock once no surface is left");
    require(renderer::seam::compare_terrain_work_rank(second->terrain_work_rank, third->terrain_work_rank) < 0,
        "built in the same order");
    auto newer_camera = third->terrain_work_rank;
    newer_camera.priority_origin_epoch += 1;
    require(renderer::seam::compare_terrain_work_rank(second->terrain_work_rank, newer_camera) < 0,
        "a surface before rock claimed for a newer camera");
}

void test_budget_refused_section_waits_for_retry_progress() {
    renderer::scene_async::SectionCompileJournal journal;
    require(journal.desire(at("refused", 1, 1, 0, 0)).accepted, "debt accepted");
    const auto claim = journal.try_claim(7);
    require(claim.has_value(), "section claimed");
    satisfy(journal, *claim);
    require(!journal.rearm(claim->identity_key, true, true), "a refused section is no debt yet");
    require(!journal.try_claim(7).has_value(), "it waits for retry progress");
    journal.advance_retry_epoch();
    const auto retry = journal.try_claim(7);
    require(retry.has_value() && retry->journal_revision > claim->journal_revision,
        "retry progress makes its revision debt again");
}

// The column index under claims, a moving camera, removals, newer content
// and retries: every claim is a nearest one and every section's debt is
// claimed exactly once.
void test_every_debt_is_claimed_once_nearest_first() {
    renderer::scene_async::SectionCompileJournal journal;
    struct Section {
        int x;
        int y;
        int z;
        std::uint64_t sequence;
    };
    std::map<std::string, Section> debt;
    std::uint64_t sequence = 0;
    for (int x = -3; x <= 3; ++x) {
        for (int z = -3; z <= 3; ++z) {
            for (int y = 0; y < 3; ++y) {
                const std::string key = std::to_string(x) + "," + std::to_string(y) + "," + std::to_string(z);
                debt[key] = Section{x, y, z, ++sequence};
                require(journal.desire(at(key, sequence, x, y, z)).accepted, "grid debt accepted");
            }
        }
    }
    const std::size_t sections = debt.size();
    std::size_t removed_count = 0;
    std::map<std::string, int> claimed;
    for (int step = 0; !debt.empty(); ++step) {
        const auto camera = camera_at(static_cast<std::uint64_t>(step / 7 + 1),
            step / 7 % 5 - 2, 1, 2 - step / 11 % 5);
        std::int64_t nearest = std::numeric_limits<std::int64_t>::max();
        int nearest_height = std::numeric_limits<int>::max();
        for (const auto& [key, section] : debt) {
            const std::int64_t distance = horizontal(section.x, section.z, camera);
            const int height = std::abs(section.y - camera.section_y);
            if (distance < nearest || (distance == nearest && height < nearest_height)) {
                nearest = distance;
                nearest_height = height;
            }
        }
        const auto claim = journal.try_claim(7, camera);
        require(claim.has_value(), "remaining debt claims");
        const auto found = debt.find(claim->section_key);
        require(found != debt.end() && found->second.sequence == claim->sequence_id, "claim is current debt");
        require(horizontal(claim->section_x, claim->section_z, camera) == nearest
            && std::abs(claim->section_y - camera.section_y) == nearest_height, "claim is nearest");
        debt.erase(found);
        if (step % 9 == 4) {
            // Newer content while meshing: the section is debt again.
            const std::string key = claim->section_key;
            debt[key] = Section{claim->section_x, claim->section_y, claim->section_z, ++sequence};
            require(journal.desire(at(key, sequence, claim->section_x, claim->section_y,
                claim->section_z)).accepted, "newer content accepted");
        } else if (step % 9 == 7) {
            require(journal.finish(*claim, renderer::scene_async::SectionCompileFinishDisposition::retry)
                == renderer::scene_async::SectionCompileFinishResult::retry_wait, "retry waits");
            journal.advance_retry_epoch();
            debt[claim->section_key] = Section{claim->section_x, claim->section_y,
                claim->section_z, claim->sequence_id};
        } else {
            satisfy(journal, *claim);
            ++claimed[claim->section_key];
        }
        if (step % 13 == 5 && !debt.empty()) {
            const auto removed = std::next(debt.begin(), static_cast<std::ptrdiff_t>(step % debt.size()));
            require(journal.tombstone("overworld|" + removed->first, 0), "removal withdraws debt");
            debt.erase(removed);
            ++removed_count;
        }
    }
    require(!journal.try_claim(7, camera_at(99, 0, 0, 0)).has_value(), "no debt left behind");
    require(claimed.size() + removed_count == sections, "every section meshed or removed");
    for (const auto& [key, count] : claimed) {
        require(count == 1, "each section meshed once");
    }
    require(journal.summary_snapshot().debt_count == 0, "debt accounting drains");
}

void test_latest_generation_supersedes_queued_and_in_flight_work() {
    renderer::scene_async::SectionCompileJournal journal;
    require(journal.desire(desired("a", 100, 10, 7, 1)).accepted, "old A accepted");
    auto old_claim = journal.try_claim(7);
    require(old_claim.has_value(), "old A claimed");

    require(journal.desire(desired("a", 101, 11, 7, 2)).accepted, "new A accepted");
    require(
        journal.finish(
            *old_claim,
            renderer::scene_async::SectionCompileFinishDisposition::satisfied)
            == renderer::scene_async::SectionCompileFinishResult::stale,
        "old in-flight completion is stale");
    auto new_claim = journal.try_claim(7);
    require(new_claim.has_value(), "new A remains debt");
    require(new_claim->section_generation == 11, "new section generation claimed");
    require(new_claim->sequence_id == 101, "new sequence claimed");
    require(new_claim->content_hash == 2, "new content claimed");
    satisfy(journal, *new_claim);

    require(journal.desire(desired("b", 200, 20, 7, 20)).accepted, "old B accepted");
    require(journal.desire(desired("b", 201, 21, 7, 21)).accepted, "new B accepted");
    auto b = journal.try_claim(7);
    require(b.has_value() && b->section_generation == 21, "only newest queued tuple claims");
}

void test_tombstone_wins_over_queued_and_in_flight_work() {
    renderer::scene_async::SectionCompileJournal journal;
    require(journal.desire(desired("queued", 10, 10)).accepted, "queued debt accepted");
    journal.tombstone("overworld|queued", 10);
    require(!journal.try_claim(7).has_value(), "tombstoned queued debt is removed");
    const auto stale = journal.desire(desired("queued", 10, 10));
    require(!stale.accepted && stale.stale, "tombstone rejects equal sequence");
    require(journal.desire(desired("queued", 11, 11)).accepted, "newer reload is accepted");
    auto queued = journal.try_claim(7);
    require(queued.has_value(), "newer reload claims");
    satisfy(journal, *queued);

    require(journal.desire(desired("flight", 20, 20)).accepted, "flight debt accepted");
    auto flight = journal.try_claim(7);
    require(flight.has_value(), "flight debt claimed");
    journal.tombstone("overworld|flight", 20);
    require(
        journal.finish(
            *flight,
            renderer::scene_async::SectionCompileFinishDisposition::satisfied)
            == renderer::scene_async::SectionCompileFinishResult::stale,
        "tombstone invalidates in-flight completion");
    const auto snapshot = journal.snapshot();
    require(snapshot.desired_count == 1 && snapshot.satisfied_count == 1, "no flight row survives");
}

void test_resource_reload_rearms_retained_authority_without_resend() {
    renderer::scene_async::SectionCompileJournal journal;
    require(journal.desire(desired("done", 1, 1, 7, 11)).accepted, "done accepted");
    auto done = journal.try_claim(7);
    require(done.has_value(), "done claimed");
    satisfy(journal, *done);
    require(journal.desire(desired("flight", 2, 2, 7, 22)).accepted, "flight accepted");
    auto flight = journal.try_claim(7);
    require(flight.has_value(), "flight claimed");
    require(journal.desire(desired("removed", 3, 3, 7, 33)).accepted, "removed accepted");
    journal.tombstone("overworld|removed", 3);

    require(journal.rearm_resource_generation(1, 8) == 2, "retained rows rearm");
    require(
        journal.finish(
            *flight,
            renderer::scene_async::SectionCompileFinishDisposition::satisfied)
            == renderer::scene_async::SectionCompileFinishResult::stale,
        "old resource completion is stale");
    require(!journal.try_claim(7).has_value(), "old resource assets cannot claim");
    auto first = journal.try_claim(8);
    auto second = journal.try_claim(8);
    require(first.has_value() && second.has_value(), "both retained rows claim for reload");
    require(first->resource_generation == 8 && second->resource_generation == 8, "new assets used");
    require(first->section_generation != 0 && second->section_generation != 0, "authority stamps preserved");
    require(journal.snapshot().desired_count == 2, "tombstone is not resurrected");
}

void test_same_hash_never_masks_generation_debt() {
    renderer::scene_async::SectionCompileJournal journal;
    require(journal.desire(desired("same", 1, 1, 7, 55)).accepted, "initial accepted");
    auto initial = journal.try_claim(7);
    require(initial.has_value(), "initial claimed");
    satisfy(journal, *initial);

    const auto exact = journal.desire(desired("same", 1, 1, 7, 55));
    require(exact.accepted && exact.already_satisfied, "exact satisfied tuple is a no-op");
    require(!journal.try_claim(7).has_value(), "exact tuple creates no debt");

    require(journal.desire(desired("same", 2, 2, 7, 55)).accepted, "new section generation accepted");
    auto section_reload = journal.try_claim(7);
    require(section_reload.has_value() && section_reload->section_generation == 2, "same hash recompiles section generation");
    satisfy(journal, *section_reload);

    require(journal.rearm_resource_generation(1, 8) == 1, "resource generation creates debt");
    auto resource_reload = journal.try_claim(8);
    require(resource_reload.has_value() && resource_reload->content_hash == 55, "same hash recompiles resources");
}

}  // namespace

int main() {
    try {
        test_claims_take_the_debt_nearest_the_camera();
        test_claims_stay_within_the_residency_horizon();
        test_claims_take_the_surface_before_what_is_underground();
        test_budget_refused_section_waits_for_retry_progress();
        test_every_debt_is_claimed_once_nearest_first();
        test_latest_generation_supersedes_queued_and_in_flight_work();
        test_tombstone_wins_over_queued_and_in_flight_work();
        test_resource_reload_rearms_retained_authority_without_resend();
        test_same_hash_never_masks_generation_debt();
    } catch (const std::exception& error) {
        std::cerr << "section_compile_journal_tests failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
