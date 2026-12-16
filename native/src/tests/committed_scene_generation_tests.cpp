#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../scene/committed_scene_generation.h"

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

renderer::scene::NativeSectionProxySlot slot(
    std::string dimension,
    std::string section_key,
    std::uint64_t handle) {
    renderer::scene::NativeSectionProxySlot value{};
    value.active = true;
    value.non_empty = true;
    value.dimension = std::move(dimension);
    value.section_key = std::move(section_key);
    value.handle = handle;
    value.palette_resource_generation = 1;
    value.quad_count = 1;
    value.blas.built = true;
    value.blas.handle = reinterpret_cast<VkAccelerationStructureKHR>(
        static_cast<std::uintptr_t>(handle));
    value.blas.address = static_cast<VkDeviceAddress>(handle);
    value.blas.triangle_count = 2;
    value.hit_data.built = true;
    value.hit_data.material_count = 1;
    value.hit_data.uv_count = 1;
    return value;
}

void test_initial_generation_is_empty() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    const auto generation = owner.acquire();
    require(generation != nullptr, "initial committed generation must exist");
    require(generation->world_generation == 0, "initial world generation");
    require(generation->scene_generation == 0, "initial scene generation");
    require(generation->active_slots.empty(), "initial committed scene must be empty");
}

void test_publication_is_immutable_across_frame_acquisitions() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    const std::vector<renderer::scene::NativeSectionProxySlot> first_slots{
        slot("minecraft:overworld", "0,4,0", 17)};
    require(
        owner.publish(3, 1, 11, 19, first_slots)
            == renderer::scene::CommittedScenePublishResult::Published,
        "new generation must publish");

    const auto first_frame = owner.acquire();
    const auto second_frame = owner.acquire();
    require(first_frame == second_frame, "stable frames must share one committed generation");
    require(first_frame->active_slots.size() == 1, "first generation slot count");
    require(first_frame->ready_slot_count == 1, "first generation ready slot count");
    require(
        first_frame->copied_slot_indices.size() == 1,
        "initial publication copies its one immutable record");

    std::vector<renderer::scene::NativeSectionProxySlot> second_slots = first_slots;
    second_slots.push_back(slot("minecraft:overworld", "1,4,0", 18));
    require(
        owner.publish(3, 1, 12, 21, second_slots)
            == renderer::scene::CommittedScenePublishResult::Published,
        "advanced scene generation must publish");

    const auto next_frame = owner.acquire();
    require(next_frame != first_frame, "advanced scene must swap generation ownership");
    require(next_frame->active_slots.size() == 2, "advanced generation slot count");
    require(next_frame->ready_slot_count == 2, "advanced generation ready slot count");
    require(
        next_frame->active_slots.record(0) == first_frame->active_slots.record(0),
        "unchanged slot record must be structurally shared with prior root");
    require(
        next_frame->copied_slot_indices.size() == 1,
        "delta publication copies only the inserted slot record");
    require(first_frame->active_slots.size() == 1, "held frame generation must remain immutable");
    require(first_frame->active_slots[0].handle == 17, "held generation preserves slot data");

    std::vector<renderer::scene::NativeSectionProxySlot> changed_slots = second_slots;
    changed_slots[1].generation = 1;
    changed_slots[1].quad_count = 2;
    require(
        owner.publish(3, 1, 13, 22, changed_slots)
            == renderer::scene::CommittedScenePublishResult::Published,
        "single-record scene delta must publish");
    const auto changed_frame = owner.acquire();
    require(
        changed_frame->active_slots.record(0) == next_frame->active_slots.record(0),
        "unaffected record remains shared across a replacement delta");
    require(
        changed_frame->active_slots.record(1) != next_frame->active_slots.record(1),
        "changed record receives a new immutable owner");
    require(
        changed_frame->copied_slot_indices.size() == 1,
        "replacement delta copies only the changed record");
    require(
        next_frame->active_slots[1].quad_count == 1,
        "held prior root remains immutable after delta promotion");
}

void test_named_changes_copy_only_their_records() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    std::vector<renderer::scene::NativeSectionProxySlot> slots;
    for (std::uint64_t index = 0; index < 200; ++index) {
        slots.push_back(slot("minecraft:overworld", std::to_string(index) + ",4,0", index + 1));
    }
    require(
        owner.publish(5, 1, 1, 1, slots) == renderer::scene::CommittedScenePublishResult::Published,
        "full baseline must publish");
    const auto baseline = owner.acquire();

    slots[130].generation = 2;
    slots[130].quad_count = 2;
    slots.push_back(slot("minecraft:overworld", "200,4,0", 201));
    const std::vector<std::size_t> changed{130, 5};
    require(
        owner.publish(5, 1, 2, 2, slots, &changed)
            == renderer::scene::CommittedScenePublishResult::Published,
        "named changes must publish");
    const auto next = owner.acquire();
    require(next->active_slots.size() == 201, "the appended slot is part of the table");
    require(
        next->copied_slot_indices == std::vector<std::size_t>({130, 200}),
        "only the changed and the new slot are copied");
    require(
        next->active_slots.record(5) == baseline->active_slots.record(5)
            && next->active_slots.record(129) == baseline->active_slots.record(129),
        "named but unchanged and unnamed records stay shared");
    require(next->active_slots[130].quad_count == 2, "the changed record is current");
    require(baseline->active_slots[130].quad_count == 1, "the held generation is untouched");
    require(next->active_slots[200].handle == 201, "the new record is current");
    require(next->ready_slot_count == 200, "counts follow the changed records");
}

void test_structural_sharing_uses_exact_publication_identity() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    renderer::scene::NativeSectionProxySlot baseline_slot =
        slot("minecraft:overworld", "0,4,0", 17);
    baseline_slot.source_hash = "world-source-a";
    baseline_slot.palette_identity_key = "minecraft:overworld|0,4,0";
    baseline_slot.palette_sequence_id = 41;
    baseline_slot.proxy_hash = "proxy-a";
    baseline_slot.blas_hash = "blas-a";
    require(
        owner.publish(3, 1, 11, 19, {baseline_slot})
            == renderer::scene::CommittedScenePublishResult::Published,
        "exact-identity baseline must publish");
    const auto baseline = owner.acquire();

    renderer::scene::NativeSectionProxySlot scheduling_only = baseline_slot;
    scheduling_only.last_use_generation = 900;
    require(
        owner.publish(3, 1, 12, 20, {scheduling_only})
            == renderer::scene::CommittedScenePublishResult::Published,
        "scheduling-only generation must publish");
    const auto scheduling_generation = owner.acquire();
    require(
        scheduling_generation->active_slots.record(0)
            == baseline->active_slots.record(0),
        "mutable scheduling bookkeeping must not copy immutable scene facts");

    const auto require_identity_replacement = [&owner, &scheduling_generation](
                                                  renderer::scene::NativeSectionProxySlot changed,
                                                  std::uint64_t scene_generation,
                                                  const char* message) {
        require(
            owner.publish(3, 1, scene_generation, scene_generation, {changed})
                == renderer::scene::CommittedScenePublishResult::Published,
            "identity mutation must publish");
        const auto published = owner.acquire();
        require(
            published->active_slots.record(0)
                != scheduling_generation->active_slots.record(0),
            message);
    };

    renderer::scene::NativeSectionProxySlot changed_source = baseline_slot;
    changed_source.source_hash = "world-source-b";
    require_identity_replacement(
        std::move(changed_source),
        13,
        "source identity change must replace the immutable record");

    renderer::scene::NativeSectionProxySlot changed_palette_identity = baseline_slot;
    changed_palette_identity.palette_identity_key = "minecraft:overworld|1,4,0";
    require_identity_replacement(
        std::move(changed_palette_identity),
        14,
        "palette identity change must replace the immutable record");

    renderer::scene::NativeSectionProxySlot changed_palette_sequence = baseline_slot;
    changed_palette_sequence.palette_sequence_id = 42;
    require_identity_replacement(
        std::move(changed_palette_sequence),
        15,
        "palette sequence change must replace the immutable record");
}

void test_stale_and_duplicate_publications_do_not_replace_current() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    const std::vector<renderer::scene::NativeSectionProxySlot> slots{
        slot("minecraft:overworld", "0,4,0", 7)};
    require(
        owner.publish(8, 1, 30, 40, slots)
            == renderer::scene::CommittedScenePublishResult::Published,
        "baseline generation must publish");
    const auto baseline = owner.acquire();

    require(
        owner.publish(8, 1, 30, 999, {})
            == renderer::scene::CommittedScenePublishResult::Unchanged,
        "access-only change must not redefine scene identity");
    require(owner.acquire() == baseline, "duplicate publication must preserve pointer identity");
    require(
        owner.publish(8, 1, 29, 41, {})
            == renderer::scene::CommittedScenePublishResult::RejectedStale,
        "older scene generation must be rejected");
    require(
        owner.publish(7, 1, 1000, 42, {})
            == renderer::scene::CommittedScenePublishResult::RejectedStale,
        "older world generation must be rejected");
    require(owner.acquire() == baseline, "stale publication must preserve current generation");
}

void test_resource_generation_is_part_of_publication_identity() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    auto first = slot("minecraft:overworld", "0,4,0", 7);
    require(
        owner.publish(8, 1, 30, 40, {first})
            == renderer::scene::CommittedScenePublishResult::Published,
        "baseline resource generation must publish");
    const auto baseline = owner.acquire();

    auto second = slot("minecraft:overworld", "0,4,0", 8);
    second.palette_resource_generation = 2;
    require(
        owner.publish(8, 2, 30, 41, {second})
            == renderer::scene::CommittedScenePublishResult::Published,
        "resource change must publish even when scene generation is unchanged");
    const auto reloaded = owner.acquire();
    require(reloaded != baseline, "resource change must replace publication identity");
    require(reloaded->resource_generation == 2, "published resource generation");
    require(reloaded->resource_generation_consistent, "matching slot resource generation");

    first.palette_resource_generation = 1;
    require(
        owner.publish(8, 3, 31, 42, {first})
            == renderer::scene::CommittedScenePublishResult::Published,
        "inconsistent publication remains observable and fail-closed");
    const auto inconsistent = owner.acquire();
    require(!inconsistent->resource_generation_consistent, "stale slot is classified");
    require(inconsistent->ready_slot_count == 0, "stale slot cannot count as trace ready");
}

void test_world_transition_accepts_empty_new_world_and_rejects_old_world() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    require(
        owner.publish(2, 1, 50, 60, {slot("minecraft:overworld", "0,4,0", 5)})
            == renderer::scene::CommittedScenePublishResult::Published,
        "old world generation must publish");
    require(
        owner.publish(3, 1, 0, 0, {})
            == renderer::scene::CommittedScenePublishResult::Published,
        "new world may restart scene numbering and publish empty state");
    const auto transitioned = owner.acquire();
    require(transitioned->world_generation == 3, "world transition generation");
    require(transitioned->scene_generation == 0, "world transition scene reset");
    require(transitioned->active_slots.empty(), "new world starts without old geometry");
    require(
        owner.publish(2, 1, 51, 61, {slot("minecraft:overworld", "1,4,0", 6)})
            == renderer::scene::CommittedScenePublishResult::RejectedStale,
        "old-world completion must never republish");
}

void test_ready_count_uses_the_canonical_trace_resource_contract() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    renderer::scene::NativeSectionProxySlot valid =
        slot("minecraft:overworld", "0,4,0", 1);
    renderer::scene::NativeSectionProxySlot missing_address =
        slot("minecraft:overworld", "1,4,0", 2);
    missing_address.blas.address = 0;
    renderer::scene::NativeSectionProxySlot missing_materials =
        slot("minecraft:overworld", "2,4,0", 3);
    missing_materials.hit_data.material_count = 0;
    renderer::scene::NativeSectionProxySlot missing_uvs =
        slot("minecraft:overworld", "3,4,0", 4);
    missing_uvs.hit_data.uv_count = 0;

    require(
        owner.publish(
            4,
            1,
            1,
            1,
            {valid, missing_address, missing_materials, missing_uvs})
            == renderer::scene::CommittedScenePublishResult::Published,
        "canonical readiness fixture must publish");
    require(
        owner.acquire()->ready_slot_count == 1,
        "only a slot satisfying the canonical trace-resource contract is ready");
}

void test_reset_releases_publication_and_allows_renderer_reinit() {
    renderer::scene::CommittedSceneGenerationOwner owner;
    require(
        owner.publish(9, 1, 90, 100, {slot("minecraft:the_nether", "0,2,0", 99)})
            == renderer::scene::CommittedScenePublishResult::Published,
        "pre-reset generation must publish");
    owner.reset();
    const auto reset = owner.acquire();
    require(reset->active_slots.empty(), "reset clears published handles");
    require(reset->world_generation == 0, "reset clears world generation");
    require(
        owner.publish(1, 1, 1, 1, {slot("minecraft:overworld", "0,4,0", 1)})
            == renderer::scene::CommittedScenePublishResult::Published,
        "renderer reinit can publish after reset");
}

}  // namespace

int main() {
    try {
        test_initial_generation_is_empty();
        test_publication_is_immutable_across_frame_acquisitions();
        test_structural_sharing_uses_exact_publication_identity();
        test_named_changes_copy_only_their_records();
        test_stale_and_duplicate_publications_do_not_replace_current();
        test_resource_generation_is_part_of_publication_identity();
        test_world_transition_accepts_empty_new_world_and_rejects_old_world();
        test_ready_count_uses_the_canonical_trace_resource_contract();
        test_reset_releases_publication_and_allows_renderer_reinit();
    } catch (const std::exception& error) {
        std::cerr << "committed_scene_generation_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "committed_scene_generation_tests passed\n";
    return 0;
}
